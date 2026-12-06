"""run_pipeline.py - Thin End-to-End CLI Orchestrator (Stages 1-4 & 6).
Delegates all vision/OCR work to `vision_pipeline.py` and geodetic math to `geocore.py`.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from typing import List

import cv2

from exporters import export_all_bundle, local_to_wgs84
from geocore import build_parcel_ring, reconstruct_and_validate
from models import BeaconRow, GeodeticConfig, SurveyPlanDocument
from qc_gatekeeper import evaluate_export_gate
from template_registry import get_template
from vision_pipeline import (
    clean_cadastral_coord_text as clean_coord_token,
    clean_cadastral_station_text as clean_station_token,
    compute_sha256,
    detect_table_blocks,
    extract_block_to_beacons,
    get_available_ocr_engine,
)

__all__ = ["clean_coord_token", "clean_station_token", "main"]


def save_extracted_schedule_csv(beacons: List[BeaconRow], out_csv: str) -> str:
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["row_idx", "station_id", "raw_col_1", "raw_col_2", "raw_bearing", "raw_dist", "ocr_confidence"],
        )
        writer.writeheader()
        for b in beacons:
            writer.writerow({
                "row_idx": b.row_idx,
                "station_id": b.station_id,
                "raw_col_1": b.raw_col_1,
                "raw_col_2": b.raw_col_2,
                "raw_bearing": b.raw_bearing_to_next or "",
                "raw_dist": b.raw_dist_to_next or "",
                "ocr_confidence": round(b.ocr_confidence, 3),
            })
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Kenyan Cadastral F/R Plan End-to-End Digitization CLI")
    parser.add_argument("--image", default="189_81.jpg.jpeg", help="Path to scanned F/R plan image")
    parser.add_argument("--plan-id", default="FR_189_81", help="F/R Plan identifier")
    parser.add_argument("--parcel-id", default="Parcel_765", help="Target parcel identifier")
    parser.add_argument("--block", default="0", help="Block index (e.g. '0') or 'all' to pool coordinate blocks")
    parser.add_argument("--template", help="Named CRS template (sets CRS, zone, axis and unit)")
    parser.add_argument("--crs", choices=["CASSINI", "UTM_ARC1960"], default="CASSINI")
    parser.add_argument("--zone", default="37E", help="Cassini belt (e.g. 37E) or UTM zone (e.g. 37S)")
    parser.add_argument("--axis", choices=["Y_THEN_X", "X_THEN_Y", "E_THEN_N", "N_THEN_E"], default="N_THEN_E")
    parser.add_argument("--unit", choices=["m", "imperial_ft", "clarke_ft"], default="m")
    parser.add_argument("--sign-e", type=int, choices=[1, -1], default=-1)
    parser.add_argument("--sign-n", type=int, choices=[1, -1], default=-1)
    parser.add_argument("--decimals", type=int, choices=[0, 2], default=2)
    parser.add_argument("--stations", default="", help="Ordered comma-separated Station IDs for parcel ring")
    parser.add_argument("--list-stations", action="store_true", help="Print extracted station schedule and exit")
    parser.add_argument("--stated-area", type=float, default=None)
    parser.add_argument("--area-unit", choices=["ha", "acres", "m2"], default="ha")
    parser.add_argument("--out-dir", default="exports")
    args = parser.parse_args()
    try:
        template = get_template(args.template) if args.template is not None else None
    except ValueError as exc:
        parser.error(str(exc))

    if not os.path.exists(args.image):
        raise FileNotFoundError(f"Scan image not found: {args.image}")

    t0 = time.perf_counter()
    print(f"[Stage 1] Conditioning & detecting table blocks on '{args.image}'...")
    sheet_bgr = cv2.imread(args.image)
    _, blocks = detect_table_blocks(sheet_bgr)
    if not blocks:
        raise RuntimeError("No coordinate table blocks detected on sheet.")

    engine_name, ocr_fn = get_available_ocr_engine()
    if ocr_fn is None:
        raise RuntimeError("No OCR backend installed. Run: python -m pip install rapidocr-onnxruntime")

    target_blocks = blocks if args.block.strip().lower() == "all" else [blocks[int(args.block)]]
    print(f"[Stage 2] Extracting {len(target_blocks)} block(s) via {engine_name}...")

    extracted: List[BeaconRow] = []
    for blk in target_blocks:
        def on_prog(curr: int, total: int, preview: str, bid: int = blk.block_id) -> None:
            sys.stdout.write(f"\r  Block {bid}: [{curr}/{total}] {preview:<34s}")
            sys.stdout.flush()

        _, blk_rows = extract_block_to_beacons(blk, ocr_fn, progress_cb=on_prog)
        print()
        if args.block.strip().lower() == "all" and len(blk_rows) < 5:
            continue
        for r in blk_rows:
            r.row_idx = len(extracted)
            extracted.append(r)

    raw_csv = save_extracted_schedule_csv(
        extracted, os.path.join(args.out_dir, f"{args.plan_id}_block{args.block}_extracted.csv")
    )
    print(f"          Saved full extracted schedule ({len(extracted)} rows) -> {raw_csv}")

    if args.list_stations:
        print("\n--- EXTRACTED STATION SCHEDULE ---")
        for b in extracted:
            print(f"  Row {b.row_idx:3d} | Station={b.station_id:<8s} | Col1={b.raw_col_1:<10s} | Col2={b.raw_col_2:<10s} | Conf={b.ocr_confidence:.2f}")
        return

    if args.stations.strip():
        ring_ids = [s.strip() for s in args.stations.split(",") if s.strip()]
        print(f"          Filtering ordered parcel boundary ring: {ring_ids}")
        try:
            beacons = build_parcel_ring(extracted, ring_ids)
        except KeyError as exc:
            print(f"\n[Warning] {exc}")
            print(f"          Check '{raw_csv}' or run with `--list-stations` to inspect cursive station IDs.")
            return
    else:
        beacons = [b for b in extracted if b.raw_col_1 and b.raw_col_2]

    cfg = GeodeticConfig(
        crs_type=args.crs,
        zone_or_belt=args.zone,
        axis_convention=args.axis,
        coord_unit=args.unit,
        dist_unit=args.unit,
        header_sign_e=args.sign_e,
        header_sign_n=args.sign_n,
        implied_decimals=args.decimals,
        parcel_id=args.parcel_id,
        stated_area=args.stated_area,
        stated_area_unit=args.area_unit,
    )
    if template is not None:
        cfg = template.configure(cfg)
        cfg.dist_unit = template.units

    doc = SurveyPlanDocument(
        plan_id=args.plan_id,
        source_image_path=args.image,
        source_sha256=compute_sha256(args.image),
        config=cfg,
        beacons=beacons,
    )

    print("[Stage 3 & 4] Running deterministic geodetic reconstruction & self-audit...")
    doc = reconstruct_and_validate(doc)
    assert doc.audit is not None

    print(f"\n--- GEODETIC RECONSTRUCTION SUMMARY ({args.plan_id}) ---")
    print(f"  Stations Reconstructed : {len(doc.beacons)}")
    print(f"  Computed Area          : {doc.audit.computed_area_m2:.3f} m2 ({doc.audit.computed_area_ha:.4f} Ha | {doc.audit.computed_area_arp})")
    print(f"  Topology Valid         : {doc.audit.topology_valid} (Self-Intersects={doc.audit.self_intersects})")
    print(f"  Overall Audit Verdict  : {doc.audit.overall_status}")

    if doc.beacons and doc.beacons[0].easting_m is not None and doc.beacons[0].northing_m is not None:
        lon0, lat0 = local_to_wgs84(
            doc.beacons[0].easting_m, doc.beacons[0].northing_m, cfg.crs_type, cfg.zone_or_belt,
            template=template,
        )
        print(f"  First Beacon WGS 84    : {lat0:.6f}°, {lon0:.6f}° (Station {doc.beacons[0].station_id})")

    gate = evaluate_export_gate(doc)
    if not gate.can_export:
        print("[Stage 6] Export blocked by QC gate:")
        for issue in gate.issues:
            print(f"  [{issue.severity}] {issue.code}: {issue.message}")
        print("Correct the issues and use the review workbench for any required human sign-off.")
        raise SystemExit(2)

    print("[Stage 6] Writing QC-approved CAD, GIS, CSV, and Audit JSON deliverables...")
    outputs = export_all_bundle(doc, out_dir=args.out_dir)
    for fmt, path in outputs.items():
        print(f"  [{fmt.upper():10s}] -> {path}")
    print(f"\nCompleted in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
