"""app.py - Stage 5 Human-in-the-Loop Cadastral Verification Workbench (Streamlit)."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import datetime, timezone
from typing import List

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from exporters import export_all_bundle
from geocore import build_parcel_ring, reconstruct_and_validate
from models import BeaconRow, GeodeticConfig, SurveyPlanDocument
from qc_gatekeeper import evaluate_export_gate, review_fingerprint
from template_registry import get_template, template_names
from vision_pipeline import (
    compute_sha256,
    detect_table_blocks,
    detect_vertical_columns,
    extract_block_to_beacons,
    get_available_ocr_engine,
    rectify_table_block,
    segment_rows_by_ink_projection,
)

st.set_page_config(page_title="Kenya Cadastral F/R Digitizer", layout="wide")

parser = argparse.ArgumentParser(description="Kenyan cadastral verification workbench")
parser.add_argument("--template", help="Initial coordinate template")
args = parser.parse_args()
try:
    initial_template = get_template(args.template).name if args.template is not None else None
except ValueError as exc:
    st.error(str(exc))
    st.stop()


def load_default_document() -> SurveyPlanDocument:
    for candidate in ("sample_reconstructed.json", "sample_ground_truth.json"):
        if os.path.exists(candidate):
            with open(candidate, "r", encoding="utf-8") as f:
                return SurveyPlanDocument.from_dict(json.load(f))

    cfg = GeodeticConfig(
        crs_type="CASSINI",
        zone_or_belt="37E",
        axis_convention="Y_THEN_X",
        coord_unit="m",
        dist_unit="m",
        easting_prefix=70000.0,
        northing_prefix=-10000.0,
        rollover_block=10000.0,
        parcel_id="Parcel_001",
        stated_area=0.915,
        stated_area_unit="ha",
    )
    beacons = [
        BeaconRow(0, "BN1", "2450.00", "-9960.00", "90 00 00", "120.00"),
        BeaconRow(1, "BN2", "2570.00", "9960.00", "180 00 00", "80.00"),
        BeaconRow(2, "BN3", "2570.00", "0040.00", "270 00 00", "90.00"),
        BeaconRow(3, "BN4", "2480.00", "0040.00", "315 00 00", "42.43"),
        BeaconRow(4, "BN5", "2450.00", "0010.00", "00 00 00", "50.00"),
    ]
    return reconstruct_and_validate(SurveyPlanDocument("FR_DEMO_37E", "synthetic", "demo", cfg, beacons))


if "doc" not in st.session_state:
    st.session_state.doc = load_default_document()
if "sheet_pool" not in st.session_state:
    st.session_state.sheet_pool = []

doc: SurveyPlanDocument = st.session_state.doc
ocr_engine_name, ocr_reader_fn = get_available_ocr_engine()

st.title("Cadastral F/R Plan Digitization & Geodetic Verification Workbench")
st.caption(
    f"Academic Geomatics Prototype (Cap 299 Fixed-Boundary Standards) | "
    f"Active OCR Engine: **{ocr_engine_name}**"
)

# ---------- Sidebar: Plan Metadata & Kenyan Geodetic Configuration ----------
with st.sidebar:
    st.header("1. Load Plan / Scan")
    uploaded_img = st.file_uploader("Upload F/R Scan (JPG, PNG, TIF)", type=["jpg", "jpeg", "png", "tif", "tiff"])
    uploaded_json = st.file_uploader("Or Load Saved Audit JSON", type=["json"])

    if uploaded_json is not None:
        loaded = SurveyPlanDocument.from_dict(json.load(uploaded_json))
        if st.session_state.get("template_upload_id") != uploaded_json.file_id:
            st.session_state.coordinate_template = getattr(loaded.config, "template_name", None)
            st.session_state.template_upload_id = uploaded_json.file_id
        st.session_state.doc = reconstruct_and_validate(loaded)
        st.session_state.sheet_pool = []
        doc = st.session_state.doc

    if st.button("Reset to Demo Plan (FR_SYNTH_37E_001)"):
        st.session_state.doc = load_default_document()
        st.session_state.sheet_pool = []
        st.session_state.pop("coordinate_template", None)
        st.rerun()

    st.divider()
    st.header("2. Geodetic CRS & Table Rules")
    plan_id = st.text_input("F/R Plan Number", value=doc.plan_id)
    parcel_id = st.text_input("Target Parcel ID", value=doc.config.parcel_id or "")

    unit_opts = ["m", "imperial_ft", "clarke_ft"]
    if "coordinate_template" not in st.session_state:
        st.session_state.coordinate_template = initial_template or getattr(doc.config, "template_name", None)
    try:
        saved_name = st.session_state.coordinate_template
        if saved_name is not None:
            get_template(saved_name)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    selected_name = st.selectbox(
        "Coordinate Template", (None, *template_names()), key="coordinate_template",
        format_func=lambda name: name if name is not None else "Manual settings",
    )
    template = get_template(selected_name) if selected_name is not None else None
    if template is None:
        crs_type = st.selectbox("CRS Projection", ["CASSINI", "UTM_ARC1960"], index=0 if doc.config.crs_type == "CASSINI" else 1)
        zone_opts = ["33E", "35E", "37E", "39E", "41E"] if crs_type == "CASSINI" else ["36S", "37S", "36N", "37N"]
        default_z = zone_opts.index(doc.config.zone_or_belt) if doc.config.zone_or_belt in zone_opts else 0
        zone_or_belt = st.selectbox("Belt / UTM Zone", zone_opts, index=default_z)
        axis_opts = ["Y_THEN_X", "X_THEN_Y", "E_THEN_N", "N_THEN_E"]
        axis_conv = st.selectbox("Column Axis Order", axis_opts, index=axis_opts.index(doc.config.axis_convention))
        coord_unit = st.selectbox("Coordinate Unit", unit_opts, index=unit_opts.index(doc.config.coord_unit))
    else:
        crs_type, zone_or_belt = template.crs_type, template.zone_or_belt
        axis_conv, coord_unit = template.axis_convention, template.units
        st.caption(f"{crs_type} {zone_or_belt} · {axis_conv} · {coord_unit}")
    dist_unit = st.selectbox("Distance Unit", unit_opts, index=unit_opts.index(doc.config.dist_unit))

    col_s1, col_s2 = st.columns(2)
    header_sign_e = col_s1.selectbox("Header Sign E/Y", [1, -1], index=0 if doc.config.header_sign_e == 1 else 1)
    header_sign_n = col_s2.selectbox("Header Sign N/X", [1, -1], index=0 if doc.config.header_sign_n == 1 else 1)

    implied_decimals = st.selectbox(
        "Implied Decimal Places (cm sub-col)",
        [0, 2],
        index=0 if doc.config.implied_decimals == 0 else 1,
    )

    e_prefix = st.number_input("Easting De-truncation Prefix", value=float(doc.config.easting_prefix), step=1000.0)
    n_prefix = st.number_input("Northing De-truncation Prefix", value=float(doc.config.northing_prefix), step=1000.0)
    rollover_block = st.number_input("Grid Rollover Block (0=off)", value=float(doc.config.rollover_block), step=1000.0)

    col_a1, col_a2 = st.columns([2, 1])
    stated_area = col_a1.number_input("Stated Plan Area", value=float(doc.config.stated_area or 0.0), format="%.4f")
    area_units = ["ha", "acres", "m2"]
    stated_area_unit = col_a2.selectbox("Unit", area_units, index=area_units.index(doc.config.stated_area_unit))

# ---------- Stage 1 & 2: Uploaded Scan Segmentation & Live OCR Extraction ----------
if uploaded_img is not None:
    with st.expander("Stage 1 & 2: Uploaded F/R Sheet Layout & Live OCR Extraction", expanded=True):
        raw_bytes = uploaded_img.getvalue()
        file_arr = np.asarray(bytearray(raw_bytes), dtype=np.uint8)
        sheet_bgr = cv2.imdecode(file_arr, cv2.IMREAD_COLOR)

        if sheet_bgr is not None:
            deskewed, blocks = detect_table_blocks(sheet_bgr)
            vis = deskewed.copy()
            for blk in blocks:
                x1, y1, x2, y2 = blk.bbox
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 180, 0), 4)
                cv2.putText(vis, f"BLOCK {blk.block_id}", (x1 + 8, max(28, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 140, 0), 2)

            c_scan, c_blk = st.columns([3, 2])
            c_scan.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), caption=f"Detected {len(blocks)} Table Block(s)", use_container_width=True)

            if blocks:
                sel_id = c_blk.selectbox("Inspect & Extract Table Block", [b.block_id for b in blocks])
                chosen = blocks[sel_id]
                rect = rectify_table_block(chosen.crop_bgr)
                hdr_y, col_edges, subcols = detect_vertical_columns(rect)
                spans = segment_rows_by_ink_projection(rect, hdr_y, col_edges)

                vis_blk = rect.copy()
                if hdr_y > 0:
                    cv2.line(vis_blk, (0, hdr_y), (vis_blk.shape[1], hdr_y), (255, 0, 0), 2)
                for cx in col_edges:
                    cv2.line(vis_blk, (cx, 0), (cx, vis_blk.shape[0]), (0, 200, 0), 1)
                for ry1, ry2, grp in spans:
                    cv2.rectangle(vis_blk, (2, ry1), (vis_blk.shape[1] - 2, ry2),
                                  (0, 140, 255) if grp % 2 == 0 else (200, 80, 0), 1)

                c_blk.info(f"Columns: {len(col_edges)-1} | cm Sub-cols: {subcols} | Segmented Rows: {len(spans)}")

                if ocr_reader_fn is None:
                    c_blk.warning("No OCR library detected. Run `pip install rapidocr-onnxruntime` to enable live cell reading.")
                else:
                    if c_blk.button(f"Run OCR on Block {sel_id} & Populate Table", type="primary"):
                        with st.spinner(f"Reading {len(spans)} segmented rows via {ocr_engine_name}..."):
                            hdrs, extracted_beacons = extract_block_to_beacons(chosen, ocr_reader_fn)
                            st.session_state.sheet_pool = extracted_beacons
                            st.session_state.doc = SurveyPlanDocument(
                                plan_id=os.path.splitext(uploaded_img.name)[0],
                                source_image_path=uploaded_img.name,
                                source_sha256="uploaded_stream",
                                config=doc.config,
                                beacons=extracted_beacons,
                            )
                            st.success(f"Extracted {len(extracted_beacons)} rows (Headers: {hdrs}).")
                            st.rerun()

                c_blk.image(cv2.cvtColor(vis_blk, cv2.COLOR_BGR2RGB), caption=f"Rectified Block {sel_id}", use_container_width=True)

# ---------- Optional Multi-Station Parcel Ring Filter ----------
if st.session_state.sheet_pool:
    with st.expander("Parcel Boundary Ring Selector (Filter Specific Parcel from Multi-Station Sheet)", expanded=True):
        ring_input = st.text_input(
            "Enter Ordered Boundary Station IDs (comma-separated, e.g. 764, 765, 766, 739)",
            value="",
        )
        col_r1, col_r2 = st.columns([1, 3])
        if col_r1.button("Isolate Parcel Ring") and ring_input.strip():
            station_ids = [s.strip() for s in ring_input.split(",") if s.strip()]
            try:
                ring_beacons = build_parcel_ring(st.session_state.sheet_pool, station_ids)
                st.session_state.doc.beacons = ring_beacons
                st.rerun()
            except KeyError as ke:
                col_r2.error(str(ke))
        if col_r2.button("Show All Extracted Sheet Stations"):
            st.session_state.doc.beacons = list(st.session_state.sheet_pool)
            st.rerun()

# ---------- Stage 5: Interactive Coordinate & Traverse Verification Grid ----------
st.subheader("Stage 5: Beacon Coordinate & Traverse Verification Table")
st.caption("Edit any raw coordinate, bearing, distance, or curvilinear flag below. Geodetic checks update automatically.")

STATUS_BADGE = {"GREEN": "🟢 GREEN", "AMBER": "🟡 AMBER", "RED": "🔴 RED"}

rows_data = [
    {
        "Status": STATUS_BADGE.get(b.status, b.status),
        "Station": b.station_id,
        "Raw Col 1 (Y/E)": b.raw_col_1,
        "Raw Col 2 (X/N)": b.raw_col_2,
        "Bearing to Next": b.raw_bearing_to_next or "",
        "Dist to Next": b.raw_dist_to_next or "",
        "Curvilinear": b.is_curvilinear,
        "OCR Conf": round(b.ocr_confidence, 2),
        "Reconstructed E (m)": b.easting_m,
        "Reconstructed N (m)": b.northing_m,
        "Audit Notes": "; ".join(b.notes),
    }
    for b in doc.beacons
]

edited_df = st.data_editor(
    pd.DataFrame(rows_data),
    num_rows="dynamic",
    use_container_width=True,
    disabled=["Status", "OCR Conf", "Reconstructed E (m)", "Reconstructed N (m)", "Audit Notes"],
    key="beacon_editor",
)

new_beacons: List[BeaconRow] = []
for idx, r in edited_df.iterrows():
    stn = str(r.get("Station", "")).strip()
    c1 = str(r.get("Raw Col 1 (Y/E)", "")).strip()
    c2 = str(r.get("Raw Col 2 (X/N)", "")).strip()
    if not (stn and c1 and c2):
        continue
    old_b = doc.beacons[idx] if idx < len(doc.beacons) else None
    brg_val = str(r.get("Bearing to Next", "")).strip() or None
    dst_val = str(r.get("Dist to Next", "")).strip() or None
    new_beacons.append(
        BeaconRow(
            row_idx=len(new_beacons),
            station_id=stn,
            raw_col_1=c1,
            raw_col_2=c2,
            raw_bearing_to_next=brg_val,
            raw_dist_to_next=dst_val,
            ocr_confidence=old_b.ocr_confidence if old_b else 1.0,
            has_strikethrough=old_b.has_strikethrough if old_b else False,
            is_curvilinear=bool(r.get("Curvilinear", False)),
        )
    )

updated_cfg = GeodeticConfig(
    crs_type=crs_type,
    zone_or_belt=zone_or_belt,
    axis_convention=axis_conv,
    coord_unit=coord_unit,
    dist_unit=dist_unit,
    header_sign_e=int(header_sign_e),
    header_sign_n=int(header_sign_n),
    implied_decimals=int(implied_decimals),
    easting_prefix=float(e_prefix),
    northing_prefix=float(n_prefix),
    rollover_block=float(rollover_block),
    parcel_id=parcel_id or None,
    stated_area=float(stated_area) if stated_area > 0 else None,
    stated_area_unit=stated_area_unit,
)
if template is not None:
    updated_cfg = template.configure(updated_cfg)

try:
    updated_doc = SurveyPlanDocument(
        plan_id=plan_id,
        source_image_path=doc.source_image_path,
        source_sha256=doc.source_sha256,
        config=updated_cfg,
        beacons=new_beacons,
        review_signoff=doc.review_signoff,
    )
    updated_doc = reconstruct_and_validate(updated_doc)
    st.session_state.doc = updated_doc
    doc = updated_doc
    calc_error = None
except Exception as exc:
    calc_error = str(exc)

if calc_error:
    st.warning(f"Geodetic Reconstruction Notice: {calc_error}")
elif doc.audit is not None:
    audit = doc.audit
    st.divider()
    st.subheader("Stage 4: Self-Auditing Geodetic Validation & Geometry")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Overall Verdict", STATUS_BADGE.get(audit.overall_status, audit.overall_status))
    m2.metric(
        "Computed Area (Ha)",
        f"{audit.computed_area_ha:.4f} Ha",
        delta=f"{audit.area_diff_pct:.3f}% vs plan" if audit.area_diff_pct is not None else None,
    )
    m3.metric("Imperial Area", audit.computed_area_arp, delta=f"{audit.computed_area_m2:.2f} m²")
    prec_txt = f"1 : {audit.traverse_precision_ratio:,.0f}" if audit.traverse_precision_ratio else "Exact / N/A"
    m4.metric("Traverse Misclosure", f"{audit.traverse_linear_misclosure_m:.4f} m", delta=prec_txt)

    col_plot, col_legs = st.columns([1, 1])

    with col_plot:
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        es = [b.easting_m for b in doc.beacons if b.easting_m is not None]
        ns = [b.northing_m for b in doc.beacons if b.northing_m is not None]
        if len(es) >= 3:
            ax.plot(es + [es[0]], ns + [ns[0]], "-k", linewidth=1.8, zorder=2)
            ax.fill(es, ns, color="#2b8cbe", alpha=0.14)
            color_map = {"GREEN": "#1a9850", "AMBER": "#fdae61", "RED": "#d73027"}
            for b in doc.beacons:
                ax.scatter(b.easting_m, b.northing_m, color=color_map.get(b.status, "blue"), s=75, zorder=3)
                ax.annotate(f" {b.station_id}", (b.easting_m, b.northing_m), fontsize=9, fontweight="bold")
        ax.set_title(f"{doc.plan_id} ({doc.config.crs_type} {doc.config.zone_or_belt})")
        ax.set_xlabel("Easting (m)")
        ax.set_ylabel("Northing (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, linestyle="--", alpha=0.4)
        st.pyplot(fig)

    with col_legs:
        st.markdown("**Boundary Leg Inverse-Join Verification**")
        leg_rows = [
            {
                "Leg": f"{lg.from_station} → {lg.to_station}",
                "Calc Brg (°)": round(lg.calc_bearing_deg, 4),
                "Plan Brg (°)": round(lg.printed_bearing_deg, 4),
                "dBrg (\")": lg.bearing_diff_sec,
                "Calc Dist (m)": lg.calc_dist_m,
                "Plan Dist (m)": lg.printed_dist_m,
                "dDist (m)": lg.dist_diff_m,
                "OK": "✅" if lg.ok else "❌",
            }
            for lg in audit.leg_checks
        ]
        st.dataframe(pd.DataFrame(leg_rows), use_container_width=True, hide_index=True)

    gate = evaluate_export_gate(doc)
    st.divider()
    st.subheader("Stage 6: Quality-Controlled Exports")
    for issue in gate.issues:
        if issue.severity == "BLOCK":
            st.error(f"{issue.code}: {issue.message}")
        elif issue.severity == "REVIEW":
            st.warning(f"{issue.code}: {issue.message}")
        else:
            st.info(f"{issue.code}: {issue.message}")

    if gate.review_required and not any(issue.severity == "BLOCK" for issue in gate.issues):
        with st.form("qc_review_signoff"):
            reviewer = st.text_input("Reviewer name / identifier")
            acknowledge = st.checkbox("I inspected the flagged source rows and approve this reviewed output.")
            submitted = st.form_submit_button("Record QC sign-off")
        if submitted:
            if not reviewer.strip() or not acknowledge:
                st.error("Enter a reviewer identifier and confirm the review before signing off.")
            else:
                doc.review_signoff = {
                    "reviewer": reviewer.strip(),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "fingerprint": review_fingerprint(doc),
                }
                st.session_state.doc = doc
                st.rerun()

    gate = evaluate_export_gate(doc)
    if not gate.can_export:
        st.info("Exports are unavailable until blocking QC issues are corrected and any required review is recorded.")
    else:
        with tempfile.TemporaryDirectory() as tmp_dir:
            paths = export_all_bundle(doc, out_dir=tmp_dir)
            d1, d2, d3, d4 = st.columns(4)
            with open(paths["csv"], "rb") as f:
                d1.download_button("Download CSV Coordinates", f.read(), file_name=os.path.basename(paths["csv"]), mime="text/csv")
            with open(paths["dxf"], "rb") as f:
                d2.download_button("Download Local-CRS DXF (CAD)", f.read(), file_name=os.path.basename(paths["dxf"]), mime="application/dxf")
            with open(paths["geojson"], "rb") as f:
                d3.download_button("Download WGS 84 GeoJSON", f.read(), file_name=os.path.basename(paths["geojson"]), mime="application/geo+json")
            with open(paths["audit_json"], "rb") as f:
                d4.download_button("Download Audit Log JSON", f.read(), file_name=os.path.basename(paths["audit_json"]), mime="application/json")
