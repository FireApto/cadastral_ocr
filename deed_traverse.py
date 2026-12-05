"""deed_traverse.py - Kenyan Deed Plan & Bearing-Distance Traverse Reconstruction Engine.
Supports closed and open cadastral traverses (Survey Act Cap 299), DMS/compact bearing
parsing, Imperial/Clarke's foot conversion, forward coordinate propagation, Bowditch
(compass rule) misclosure adjustment, and integration with `SurveyPlanDocument` exports.
"""
from __future__ import annotations

import argparse
import math
import os
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from exporters import export_all_bundle, local_to_wgs84
from geocore import reconstruct_and_validate, to_metres
from models import BeaconRow, GeodeticConfig, SurveyPlanDocument


@dataclass
class TraverseLegInput:
    """Single boundary leg from a Kenyan Deed Plan or F/R traverse table."""
    from_station: str
    to_station: str
    raw_bearing: str
    raw_distance: str
    is_curvilinear: bool = False


@dataclass
class TraverseAdjustmentResult:
    """Detailed forward traverse and Bowditch adjustment audit summary."""
    perimeter_m: float
    delta_e_m: float
    delta_n_m: float
    linear_misclosure_m: float
    precision_ratio: Optional[float]
    bowditch_applied: bool
    adjusted_coords_m: List[Tuple[str, float, float]]


def parse_survey_bearing_deg(raw: str) -> float:
    """Parse Kenyan cadastral bearing strings into decimal degrees [0, 360).
    Supports:
      - '90 15 30' or '90° 15\' 30"' (Degrees Minutes Seconds)
      - '90.1530' (compact DDD.MMSS surveyor notation when >= 4 fractional digits)
      - '90.258333' (decimal degrees when < 4 fractional digits)
    """
    s = raw.strip()
    if not s:
        raise ValueError("Empty bearing string.")

    cleaned = re.sub(r"""[°'"dDmMsS]+""", " ", s).strip()
    parts = [p for p in cleaned.split() if p]

    if len(parts) >= 2:
        deg = float(parts[0])
        mins = float(parts[1])
        secs = float(parts[2]) if len(parts) >= 3 else 0.0
        if mins >= 60.0 or secs >= 60.0:
            raise ValueError(f"Invalid DMS minutes/seconds in bearing '{raw}'.")
        sign = -1.0 if deg < 0 else 1.0
        val = sign * (abs(deg) + mins / 60.0 + secs / 3600.0)
        return val % 3600.0 if False else val % 360.0

    token = parts[0]
    if "." in token:
        whole_str, frac_str = token.split(".", 1)
        if len(frac_str) >= 4 and frac_str.isdigit():
            deg = float(whole_str)
            mins = float(frac_str[:2])
            secs_digits = frac_str[2:]
            secs = float(secs_digits[:2] + ("." + secs_digits[2:] if len(secs_digits) > 2 else ""))
            if mins >= 60.0 or secs >= 60.0:
                raise ValueError(f"Invalid compact DDD.MMSS bearing '{raw}'.")
            sign = -1.0 if deg < 0 else 1.0
            return (sign * (abs(deg) + mins / 60.0 + secs / 3600.0)) % 360.0

    return float(token) % 360.0


def compute_deed_traverse(
    start_easting: float,
    start_northing: float,
    legs: Sequence[TraverseLegInput],
    coord_unit: str = "m",
    dist_unit: str = "m",
    apply_bowditch: bool = True,
    close_to_start: bool = True,
) -> TraverseAdjustmentResult:
    """Propagate coordinates along a sequence of Deed Plan bearing-distance legs
    and optionally apply Bowditch (compass rule) closure adjustment.
    """
    if len(legs) < 3 and close_to_start:
        raise ValueError("A closed Deed Plan parcel requires at least 3 boundary legs.")

    e0_m = to_metres(start_easting, coord_unit)
    n0_m = to_metres(start_northing, coord_unit)

    dists_m: List[float] = []
    raw_d_e: List[float] = []
    raw_d_n: List[float] = []

    for leg in legs:
        brg = parse_survey_bearing_deg(leg.raw_bearing)
        dist = to_metres(float(leg.raw_distance.strip().replace(",", "")), dist_unit)
        if dist <= 0:
            raise ValueError(f"Non-positive leg distance on {leg.from_station} -> {leg.to_station}: {dist}")
        rad = math.radians(brg)
        dists_m.append(dist)
        raw_d_e.append(dist * math.sin(rad))
        raw_d_n.append(dist * math.cos(rad))

    perimeter_m = sum(dists_m)
    sum_de = sum(raw_d_e)
    sum_dn = sum(raw_d_n)
    linear_misclosure_m = math.hypot(sum_de, sum_dn) if close_to_start else 0.0
    precision_ratio = (perimeter_m / linear_misclosure_m) if linear_misclosure_m > 1e-9 else None

    do_adjust = bool(apply_bowditch and close_to_start and perimeter_m > 0)
    corr_e = [(-sum_de * (d / perimeter_m)) if do_adjust else 0.0 for d in dists_m]
    corr_n = [(-sum_dn * (d / perimeter_m)) if do_adjust else 0.0 for d in dists_m]

    coords: List[Tuple[str, float, float]] = [(legs[0].from_station, round(e0_m, 4), round(n0_m, 4))]
    curr_e, curr_n = e0_m, n0_m

    stop_idx = len(legs) - 1 if (close_to_start and legs[-1].to_station == legs[0].from_station) else len(legs)
    for i in range(stop_idx):
        curr_e += raw_d_e[i] + corr_e[i]
        curr_n += raw_d_n[i] + corr_n[i]
        coords.append((legs[i].to_station, round(curr_e, 4), round(curr_n, 4)))

    return TraverseAdjustmentResult(
        perimeter_m=round(perimeter_m, 4),
        delta_e_m=round(sum_de, 4),
        delta_n_m=round(sum_dn, 4),
        linear_misclosure_m=round(linear_misclosure_m, 4),
        precision_ratio=round(precision_ratio, 1) if precision_ratio is not None else None,
        bowditch_applied=do_adjust,
        adjusted_coords_m=coords,
    )


def build_deed_plan_document(
    plan_id: str,
    parcel_id: str,
    crs_type: str,
    zone_or_belt: str,
    start_easting: float,
    start_northing: float,
    legs: Sequence[TraverseLegInput],
    coord_unit: str = "m",
    dist_unit: str = "m",
    stated_area: Optional[float] = None,
    stated_area_unit: str = "ha",
    apply_bowditch: bool = True,
) -> Tuple[SurveyPlanDocument, TraverseAdjustmentResult]:
    """Reconstruct a complete, audited `SurveyPlanDocument` from Deed Plan traverse legs."""
    trav = compute_deed_traverse(
        start_easting=start_easting,
        start_northing=start_northing,
        legs=legs,
        coord_unit=coord_unit,
        dist_unit=dist_unit,
        apply_bowditch=apply_bowditch,
        close_to_start=True,
    )

    beacons: List[BeaconRow] = []
    for idx, (stn_id, e_m, n_m) in enumerate(trav.adjusted_coords_m):
        leg = legs[idx] if idx < len(legs) else None
        beacons.append(
            BeaconRow(
                row_idx=idx,
                station_id=stn_id,
                raw_col_1=f"{e_m:.4f}",
                raw_col_2=f"{n_m:.4f}",
                raw_bearing_to_next=leg.raw_bearing if leg else None,
                raw_dist_to_next=str(round(to_metres(float(leg.raw_distance), dist_unit), 4)) if leg else None,
                ocr_confidence=1.0,
                is_curvilinear=leg.is_curvilinear if leg else False,
            )
        )

    cfg = GeodeticConfig(
        crs_type=crs_type,
        zone_or_belt=zone_or_belt,
        axis_convention="E_THEN_N",
        coord_unit="m",
        dist_unit="m",
        header_sign_e=1,
        header_sign_n=1,
        implied_decimals=0,
        easting_prefix=0.0,
        northing_prefix=0.0,
        rollover_block=0.0,
        parcel_id=parcel_id,
        stated_area=stated_area,
        stated_area_unit=stated_area_unit,
    )

    doc = SurveyPlanDocument(
        plan_id=plan_id,
        source_image_path="deed_plan_traverse",
        source_sha256="deed_plan_deterministic_traverse",
        config=cfg,
        beacons=beacons,
    )
    doc = reconstruct_and_validate(doc)
    return doc, trav


def run_demo_deed_plan(out_dir: str = "exports") -> None:
    """Demonstrate Deed Plan traverse reconstruction on a 4-beacon Cassini 37E parcel."""
    demo_legs = [
        TraverseLegInput("DP1", "DP2", "90 00 00", "100.00"),
        TraverseLegInput("DP2", "DP3", "180 00 00", "50.00"),
        TraverseLegInput("DP3", "DP4", "270 00 00", "100.01"),
        TraverseLegInput("DP4", "DP1", "00 00 00", "50.00"),
    ]
    doc, trav = build_deed_plan_document(
        plan_id="DP_DEMO_37E_001",
        parcel_id="LR_12345_67",
        crs_type="CASSINI",
        zone_or_belt="37E",
        start_easting=-5250.00,
        start_northing=-46400.00,
        legs=demo_legs,
        stated_area=0.5000,
        stated_area_unit="ha",
        apply_bowditch=True,
    )
    assert doc.audit is not None
    print(f"--- DEED PLAN TRAVERSE AUDIT ({doc.plan_id}) ---")
    print(f"  Perimeter          : {trav.perimeter_m:.4f} m")
    print(f"  Raw Misclosure     : {trav.linear_misclosure_m:.4f} m (1 : {trav.precision_ratio:,.0f})")
    print(f"  Bowditch Adjusted  : {trav.bowditch_applied}")
    print(f"  Computed Area      : {doc.audit.computed_area_m2:.3f} m2 ({doc.audit.computed_area_ha:.4f} Ha | {doc.audit.computed_area_arp})")
    lon0, lat0 = local_to_wgs84(doc.beacons[0].easting_m, doc.beacons[0].northing_m, "CASSINI", "37E")  # type: ignore[arg-type]
    print(f"  Datum Beacon WGS84 : {lat0:.6f}°, {lon0:.6f}°")

    paths = export_all_bundle(doc, out_dir=out_dir)
    for fmt, p in paths.items():
        print(f"  [{fmt.upper():10s}] -> {p}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kenyan Deed Plan Bearing-Distance Traverse Tool")
    parser.add_argument("--out-dir", default="exports")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    run_demo_deed_plan(out_dir=args.out_dir)