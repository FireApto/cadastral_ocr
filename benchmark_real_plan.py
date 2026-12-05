"""benchmark_real_plan.py - Real-Plan Ground-Truth Accuracy & Geodetic Benchmark
for Survey of Kenya F/R 189/81 (Nyeri Municipality, Cassini-Soldner Belt 37E).
"""
from __future__ import annotations

import csv
import json
import os
from typing import Dict, List, Tuple

from exporters import export_all_bundle, local_to_wgs84
from geocore import reconstruct_and_validate
from models import BeaconRow, GeodeticConfig, SurveyPlanDocument
from run_pipeline import clean_coord_token, clean_station_token

# Ground-truth rows transcribed directly from F/R 189/81 Block 0 high-res scan
# Columns on sheet: Station | -Y (Northings) | -X (Eastings) (implied 2 decimal cm)
FR_189_81_VERIFIED_STATIONS: Dict[str, Tuple[str, str]] = {
    "98":  ("4648332", "526869"),
    "99":  ("4646707", "528590"),
    "936": ("4646115", "527198"),
    "937": ("4644881", "527840"),
    "938": ("4645868", "528971"),
    "939": ("4644435", "530393"),
    "940": ("4643439", "529558"),
}


def levenshtein_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        return levenshtein_distance(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (0 if ca == cb else 1)))
        prev = curr
    return prev[-1]


def evaluate_ocr_csv(csv_path: str) -> None:
    if not os.path.exists(csv_path):
        print(f"[Info] '{csv_path}' not found; skipping CSV comparison.")
        return

    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_stn: Dict[str, Dict[str, str]] = {}
    for r in rows:
        stn_clean = clean_station_token(r.get("Station", ""))
        if stn_clean in FR_189_81_VERIFIED_STATIONS and stn_clean not in by_stn:
            by_stn[stn_clean] = r

    total_chars = 0
    raw_edits = 0
    clean_edits = 0
    exact_raw = 0
    exact_clean = 0
    total_cells = 0

    print("\n--- F/R 189/81 CELL-LEVEL OCR ACCURACY BENCHMARK ---")
    for stn_id, (gt_y, gt_x) in FR_189_81_VERIFIED_STATIONS.items():
        rec = by_stn.get(stn_id)
        if not rec:
            continue
        raw_y = rec.get("Raw Col 1 (Y/E)", "").strip()
        raw_x = rec.get("Raw Col 2 (X/N)", "").strip()
        norm_y = clean_coord_token(raw_y)
        norm_x = clean_coord_token(raw_x)

        for gt_val, r_val, n_val in ((gt_y, raw_y, norm_y), (gt_x, raw_x, norm_x)):
            total_cells += 1
            total_chars += len(gt_val)
            raw_edits += levenshtein_distance(gt_val, r_val)
            clean_edits += levenshtein_distance(gt_val, n_val)
            if r_val == gt_val:
                exact_raw += 1
            if n_val == gt_val:
                exact_clean += 1

        print(
            f"  Stn {stn_id:>3s} | GT=({gt_y}, {gt_x}) | "
            f"RawOCR=({raw_y!r}, {raw_x!r}) -> Cleaned=({norm_y}, {norm_x})"
        )

    if total_chars > 0:
        raw_cer = (raw_edits / total_chars) * 100.0
        clean_cer = (clean_edits / total_chars) * 100.0
        print(f"\n  Evaluated Cells           : {total_cells} coordinate cells ({total_chars} ground-truth digits)")
        print(f"  Raw OCR Char Error Rate   : {raw_cer:.2f}% | Exact Cell Match: {exact_raw}/{total_cells} ({exact_raw/total_cells*100:.1f}%)")
        print(f"  Post-Cleaned Char Error   : {clean_cer:.2f}% | Exact Cell Match: {exact_clean}/{total_cells} ({exact_clean/total_cells*100:.1f}%)")


def run_nyeri_parcel_ground_truth() -> None:
    """Reconstruct closed 4-beacon quadrilateral (937 -> 938 -> 939 -> 940) from F/R 189/81."""
    ring_order = ["937", "938", "939", "940"]
    beacons: List[BeaconRow] = []
    for idx, stn_id in enumerate(ring_order):
        y_str, x_str = FR_189_81_VERIFIED_STATIONS[stn_id]
        beacons.append(
            BeaconRow(
                row_idx=idx,
                station_id=stn_id,
                raw_col_1=y_str,
                raw_col_2=x_str,
                ocr_confidence=0.96,
            )
        )

    cfg = GeodeticConfig(
        crs_type="CASSINI",
        zone_or_belt="37E",
        axis_convention="N_THEN_E",   # Sheet columns: -Y (Northings), -X (Eastings)
        coord_unit="m",
        dist_unit="m",
        header_sign_e=-1,
        header_sign_n=-1,
        implied_decimals=2,
        easting_prefix=0.0,
        northing_prefix=0.0,
        rollover_block=10000.0,
        parcel_id="Nyeri_Plot_937_940",
        stated_area=0.0297,
        stated_area_unit="ha",
    )

    doc = SurveyPlanDocument(
        plan_id="FR_189_81_NYERI",
        source_image_path="189_81.jpg.jpeg",
        source_sha256="fr_189_81_verified_benchmark",
        config=cfg,
        beacons=beacons,
    )
    doc = reconstruct_and_validate(doc)
    assert doc.audit is not None

    with open("fr_189_81_ground_truth.json", "w", encoding="utf-8") as f:
        f.write(doc.to_json(indent=2))

    print("\n--- F/R 189/81 NYERI PARCEL RECONSTRUCTION & WGS 84 PROJECTION ---")
    for b in doc.beacons:
        lon, lat = local_to_wgs84(float(b.easting_m), float(b.northing_m), "CASSINI", "37E")  # type: ignore[arg-type]
        print(
            f"  Station {b.station_id}: Cassini 37E (E={b.easting_m:.2f} m, N={b.northing_m:.2f} m) "
            f"-> WGS 84 ({lat:.6f}°, {lon:.6f}°) | {b.status}"
        )

    print(f"\n  Computed Area   : {doc.audit.computed_area_m2:.4f} m2 ({doc.audit.computed_area_ha:.4f} Ha | {doc.audit.computed_area_arp})")
    print(f"  Stated Area     : {doc.audit.stated_area_m2:.4f} m2 (Diff: {doc.audit.area_diff_pct:.3f}%)")
    print(f"  Topology Valid  : {doc.audit.topology_valid} | Overall Verdict: {doc.audit.overall_status}")

    paths = export_all_bundle(doc, out_dir="exports")
    print("\n--- EXPORTED REAL-PLAN CAD & GIS DELIVERABLES ---")
    for k, v in paths.items():
        print(f"  [{k.upper():10s}] -> {v}")


if __name__ == "__main__":
    evaluate_ocr_csv("2026-12-04T12-58_export.csv")
    run_nyeri_parcel_ground_truth()