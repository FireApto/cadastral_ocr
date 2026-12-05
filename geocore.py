"""geocore.py - Stage 3 (Geodetic Rules) and Stage 4 (Self-Auditing Validation).
Pure deterministic math with zero OCR or UI dependencies.
Canonical internal axes: E = Easting, N = Northing (metres).
"""
from __future__ import annotations

import copy
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from models import (
    AuditReport,
    AxisConvention,
    BeaconRow,
    GeodeticConfig,
    LegValidation,
    LinearUnit,
    SurveyPlanDocument,
    ValidationStatus,
)

UNIT_FACTORS: Dict[LinearUnit, float] = {
    "m": 1.0,
    "imperial_ft": 0.3048,
    "clarke_ft": 1.0 / 3.28086933,
}

SQM_PER_HA = 10000.0
SQM_PER_ACRE = 4046.8564224


def to_metres(value: float, unit: LinearUnit) -> float:
    return value * UNIT_FACTORS[unit]


def m2_to_ha(area_m2: float) -> float:
    return area_m2 / SQM_PER_HA


def m2_to_acres(area_m2: float) -> float:
    return area_m2 / SQM_PER_ACRE


def m2_to_arp(area_m2: float) -> Tuple[int, int, float]:
    """Convert square metres to historical Acres, Roods, Perches (1 Ac = 4 Rd = 160 P)."""
    total_acres = m2_to_acres(area_m2)
    acres = int(math.floor(total_acres))
    rem_acres = total_acres - acres
    total_roods = rem_acres * 4.0
    roods = int(math.floor(total_roods))
    perches = (total_roods - roods) * 40.0
    if round(perches, 2) >= 40.0:
        perches = 0.0
        roods += 1
    if roods >= 4:
        roods = 0
        acres += 1
    return acres, roods, round(perches, 2)


def area_to_m2(value: float, unit: str) -> float:
    if unit == "m2":
        return value
    if unit == "ha":
        return value * SQM_PER_HA
    if unit == "acres":
        return value * SQM_PER_ACRE
    raise ValueError(f"Unsupported area unit: {unit}")


# ---------- Stage 3: Geodetic Reconstruction Rules ----------

def map_axes(
    col_1: Sequence[str],
    col_2: Sequence[str],
    convention: AxisConvention,
) -> Tuple[List[str], List[str]]:
    if convention in ("Y_THEN_X", "E_THEN_N"):
        return list(col_1), list(col_2)
    if convention in ("X_THEN_Y", "N_THEN_E"):
        return list(col_2), list(col_1)
    raise ValueError(f"Unknown axis convention: {convention}")


def parse_native_magnitude(num_str: str, implied_decimals: int = 0) -> float:
    """Parse unsigned numeric string, applying implied decimal places when historical
    Survey of Kenya tables omit the decimal point between metres and centimetres.
    """
    val = abs(float(num_str))
    if implied_decimals > 0 and "." not in num_str:
        val /= 10.0 ** implied_decimals
    return val


def inherit_signs(
    cells: Sequence[str],
    has_nonzero_prefix: bool = False,
    header_sign: int = 1,
    implied_decimals: int = 0,
) -> List[Tuple[int, float, bool]]:
    """Parse coordinate magnitudes and propagate signs from column headers or upper rows."""
    running_sign = -1 if header_sign < 0 else 1
    results: List[Tuple[int, float, bool]] = []

    for idx, raw in enumerate(cells):
        token = raw.strip().replace(",", "").replace(" ", "")
        if not token:
            raise ValueError(f"Empty coordinate cell at row {idx}")

        if token.startswith("-"):
            running_sign = -1
            inherited = False
            num_str = token[1:]
        elif token.startswith("+"):
            running_sign = 1
            inherited = False
            num_str = token[1:]
        else:
            num_str = token
            if header_sign < 0:
                running_sign = -1
                inherited = True
            elif has_nonzero_prefix and idx > 0:
                inherited = True
            else:
                running_sign = 1
                inherited = False

        magnitude = parse_native_magnitude(num_str, implied_decimals=implied_decimals)
        results.append((running_sign, magnitude, inherited))

    return results


def detruncate(
    sign: int,
    magnitude: float,
    prefix: float,
    was_inherited: bool = False,
    header_sign: int = 1,
) -> float:
    """Restore omitted leading digits without double-negative inversion."""
    abs_prefix = abs(prefix)
    abs_mag = abs(magnitude)

    if header_sign < 0 and was_inherited:
        effective_sign = -1
    elif prefix != 0.0 and was_inherited:
        effective_sign = -1 if prefix < 0 else 1
    else:
        effective_sign = -1 if sign < 0 else 1

    return effective_sign * (abs_prefix + abs_mag)


def resolve_grid_rollovers(
    values_native: Sequence[float],
    legs_native: Sequence[Optional[float]],
    block_size: float = 10000.0,
    tol_native: float = 150.0,
) -> Tuple[List[float], List[bool]]:
    """Detect and resolve 10,000 (or 100,000) grid-line rollovers in native units."""
    n = len(values_native)
    if n == 0 or block_size <= 0:
        return list(values_native), [False] * n

    adjusted = list(values_native)
    rolled = [False] * n
    cumulative_offset = 0.0

    for i in range(n - 1):
        leg = legs_native[i]
        candidate = values_native[i + 1] + cumulative_offset
        if leg is not None:
            diff = candidate - adjusted[i]
            if abs(diff) > leg + tol_native:
                k = round(diff / block_size)
                if k != 0 and abs(diff - k * block_size) <= leg + tol_native:
                    cumulative_offset -= k * block_size
                    candidate = values_native[i + 1] + cumulative_offset
                    rolled[i + 1] = True
        adjusted[i + 1] = candidate

    return adjusted, rolled


def parse_bearing(raw: str) -> float:
    """Parse Kenyan cadastral bearings into decimal degrees [0, 360)."""
    s = raw.strip()
    if not s:
        raise ValueError("Empty bearing string")

    dms_match = re.match(
        r"^(\d{1,3})\s*[°ºd\-\s]\s*(\d{1,2})\s*['’m\-\s]?\s*(\d{1,2}(?:\.\d+)?)?\s*[\"”s]?$",
        s,
    )
    if dms_match and not re.match(r"^\d+\.\d+$", s):
        deg = float(dms_match.group(1))
        mins = float(dms_match.group(2))
        secs = float(dms_match.group(3) or 0.0)
        if deg > 360 or mins >= 60 or secs >= 60:
            raise ValueError(f"Invalid DMS values in bearing: {raw}")
        return (deg + mins / 60.0 + secs / 3600.0) % 360.0

    compact_match = re.match(r"^(\d{1,3})\.(\d{2})(\d{2}(?:\.\d+)?)$", s)
    if compact_match:
        deg = float(compact_match.group(1))
        mins = float(compact_match.group(2))
        secs = float(compact_match.group(3))
        if deg > 360 or mins >= 60 or secs >= 60:
            raise ValueError(f"Invalid compact DDD.MMSS bearing: {raw}")
        return (deg + mins / 60.0 + secs / 3600.0) % 360.0

    if re.match(r"^\d{1,3}$", s):
        deg = float(s)
        if deg > 360:
            raise ValueError(f"Bearing exceeds 360 degrees: {raw}")
        return deg % 360.0

    raise ValueError(f"Unrecognized bearing format: {raw}")


def build_parcel_ring(
    all_extracted_beacons: Sequence[BeaconRow],
    ordered_station_ids: Sequence[str],
    leg_overrides: Optional[Dict[Tuple[str, str], Tuple[Optional[str], Optional[str]]]] = None,
) -> List[BeaconRow]:
    """Select an ordered closed parcel ring of Station IDs from a multi-station F/R sheet
    (such as extracting Parcel 765's 4-6 corners out of 250+ tabulated stations).
    `leg_overrides` optionally maps (from_id, to_id) -> (raw_bearing, raw_distance).
    """
    lookup: Dict[str, BeaconRow] = {}
    for b in all_extracted_beacons:
        key = b.station_id.strip().upper()
        if key and key not in lookup:
            lookup[key] = b

    ring: List[BeaconRow] = []
    n = len(ordered_station_ids)
    for idx, raw_id in enumerate(ordered_station_ids):
        key = raw_id.strip().upper()
        if key not in lookup:
            raise KeyError(f"Station '{raw_id}' not found in extracted sheet stations.")
        row = copy.deepcopy(lookup[key])
        row.row_idx = idx

        next_id = ordered_station_ids[(idx + 1) % n].strip().upper()
        if leg_overrides and (key, next_id) in leg_overrides:
            brg_str, dst_str = leg_overrides[(key, next_id)]
            row.raw_bearing_to_next = brg_str
            row.raw_dist_to_next = dst_str
        ring.append(row)

    return ring


# ---------- Stage 4: Geodetic Cross-Validation ----------

def inverse_join(e1: float, n1: float, e2: float, n2: float) -> Tuple[float, float]:
    de = e2 - e1
    dn = n2 - n1
    bearing = math.degrees(math.atan2(de, dn)) % 360.0
    distance = math.hypot(de, dn)
    return bearing, distance


def angle_diff_deg(a: float, b: float) -> float:
    diff = abs(a - b) % 360.0
    return min(diff, 360.0 - diff)


def check_legs(
    beacons: Sequence[BeaconRow],
    bear_tol_sec: float = 60.0,
    dist_tol_m: float = 0.05,
) -> List[LegValidation]:
    """Check 1: Compare inverse-join bearings/distances against printed plan values.
    Supports distance-only checks (when bearings are absent on the diagram) as well
    as full bearing + distance checks.
    """
    n = len(beacons)
    results: List[LegValidation] = []

    for i in range(n):
        b1 = beacons[i]
        b2 = beacons[(i + 1) % n]

        if b1.easting_m is None or b1.northing_m is None or b2.easting_m is None or b2.northing_m is None:
            raise ValueError(f"Missing metric coordinates on leg {i + 1}")

        calc_b, calc_d = inverse_join(b1.easting_m, b1.northing_m, b2.easting_m, b2.northing_m)

        if b1.is_curvilinear or (b1.bearing_deg is None and b1.dist_m is None):
            results.append(
                LegValidation(
                    leg_idx=i + 1,
                    from_station=b1.station_id,
                    to_station=b2.station_id,
                    calc_bearing_deg=round(calc_b, 6),
                    printed_bearing_deg=b1.bearing_deg or 0.0,
                    bearing_diff_sec=0.0,
                    effective_bear_tol_sec=bear_tol_sec,
                    calc_dist_m=round(calc_d, 4),
                    printed_dist_m=b1.dist_m or 0.0,
                    dist_diff_m=0.0,
                    positional_err_m=0.0,
                    ok=True,
                    skipped_curvilinear=True,
                )
            )
            continue

        # Distance-only diagram check (common on F/R sheets where diagram prints lengths only)
        if b1.bearing_deg is None and b1.dist_m is not None:
            dd_m = abs(calc_d - b1.dist_m)
            results.append(
                LegValidation(
                    leg_idx=i + 1,
                    from_station=b1.station_id,
                    to_station=b2.station_id,
                    calc_bearing_deg=round(calc_b, 6),
                    printed_bearing_deg=0.0,
                    bearing_diff_sec=0.0,
                    effective_bear_tol_sec=bear_tol_sec,
                    calc_dist_m=round(calc_d, 4),
                    printed_dist_m=round(b1.dist_m, 4),
                    dist_diff_m=round(dd_m, 4),
                    positional_err_m=round(dd_m, 4),
                    ok=dd_m <= dist_tol_m,
                    skipped_curvilinear=False,
                )
            )
            continue

        assert b1.bearing_deg is not None and b1.dist_m is not None
        db_sec = angle_diff_deg(calc_b, b1.bearing_deg) * 3600.0
        dd_m = abs(calc_d - b1.dist_m)

        short_leg_sec = math.degrees(math.atan2(dist_tol_m, max(calc_d, 1e-6))) * 3600.0
        eff_bear_tol = max(bear_tol_sec, short_leg_sec)

        pred_e = b1.easting_m + b1.dist_m * math.sin(math.radians(b1.bearing_deg))
        pred_n = b1.northing_m + b1.dist_m * math.cos(math.radians(b1.bearing_deg))
        pos_err = math.hypot(b2.easting_m - pred_e, b2.northing_m - pred_n)

        ok = (db_sec <= eff_bear_tol and dd_m <= dist_tol_m) or (pos_err <= dist_tol_m)
        results.append(
            LegValidation(
                leg_idx=i + 1,
                from_station=b1.station_id,
                to_station=b2.station_id,
                calc_bearing_deg=round(calc_b, 6),
                printed_bearing_deg=round(b1.bearing_deg, 6),
                bearing_diff_sec=round(db_sec, 1),
                effective_bear_tol_sec=round(eff_bear_tol, 1),
                calc_dist_m=round(calc_d, 4),
                printed_dist_m=round(b1.dist_m, 4),
                dist_diff_m=round(dd_m, 4),
                positional_err_m=round(pos_err, 4),
                ok=ok,
                skipped_curvilinear=False,
            )
        )

    return results


def traverse_closure(printed_legs: Sequence[Tuple[float, float]]) -> Tuple[float, float, float, Optional[float]]:
    sum_de = 0.0
    sum_dn = 0.0
    perimeter = 0.0
    for bearing_deg, dist_m in printed_legs:
        rad = math.radians(bearing_deg)
        sum_de += dist_m * math.sin(rad)
        sum_dn += dist_m * math.cos(rad)
        perimeter += dist_m
    linear_err = math.hypot(sum_de, sum_dn)
    precision_denom = round(perimeter / linear_err, 1) if linear_err > 1e-9 else None
    return round(sum_de, 4), round(sum_dn, 4), round(linear_err, 4), precision_denom


def shoelace_area(pts_m: Sequence[Tuple[float, float]]) -> float:
    n = len(pts_m)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        e1, n1 = pts_m[i]
        e2, n2 = pts_m[(i + 1) % n]
        acc += e1 * n2 - e2 * n1
    return abs(acc) / 2.0


def _segments_intersect(
    p1: Tuple[float, float], p2: Tuple[float, float],
    p3: Tuple[float, float], p4: Tuple[float, float],
) -> bool:
    def orient(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return (orient(p1, p2, p3) * orient(p1, p2, p4) < 0.0) and (orient(p3, p4, p1) * orient(p3, p4, p2) < 0.0)


def check_topology(pts_m: Sequence[Tuple[float, float]], min_angle_deg: float = 2.0) -> Dict[str, object]:
    n = len(pts_m)
    duplicates: List[int] = []
    spikes: List[int] = []
    intersects = False

    for i in range(n):
        p_prev = pts_m[(i - 1) % n]
        p_curr = pts_m[i]
        p_next = pts_m[(i + 1) % n]

        d1 = math.hypot(p_curr[0] - p_prev[0], p_curr[1] - p_prev[1])
        d2 = math.hypot(p_next[0] - p_curr[0], p_next[1] - p_curr[1])

        if d2 < 1e-4:
            duplicates.append(i)
            continue
        if d1 >= 1e-4:
            b_in, _ = inverse_join(p_prev[0], p_prev[1], p_curr[0], p_curr[1])
            b_out, _ = inverse_join(p_curr[0], p_curr[1], p_next[0], p_next[1])
            if abs(180.0 - angle_diff_deg(b_in, b_out)) < min_angle_deg:
                spikes.append(i)

    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _segments_intersect(pts_m[i], pts_m[(i + 1) % n], pts_m[j], pts_m[(j + 1) % n]):
                intersects = True
                break

    valid = (not intersects) and (len(duplicates) == 0) and (len(spikes) == 0)
    return {
        "valid": valid,
        "self_intersects": intersects,
        "duplicate_vertices": duplicates,
        "sharp_spikes": spikes,
    }


# ---------- End-to-End Orchestrator (Stages 3 + 4) ----------

def reconstruct_and_validate(
    doc: SurveyPlanDocument,
    bear_tol_sec: float = 60.0,
    dist_tol_m: float = 0.05,
    area_tol_pct: float = 0.5,
) -> SurveyPlanDocument:
    cfg: GeodeticConfig = doc.config
    beacons = doc.beacons
    if len(beacons) < 3:
        raise ValueError("A closed land parcel requires at least 3 boundary beacons.")

    e_cells, n_cells = map_axes([b.raw_col_1 for b in beacons], [b.raw_col_2 for b in beacons], cfg.axis_convention)

    e_parsed = inherit_signs(
        e_cells,
        has_nonzero_prefix=(cfg.easting_prefix != 0.0),
        header_sign=cfg.header_sign_e,
        implied_decimals=cfg.implied_decimals,
    )
    n_parsed = inherit_signs(
        n_cells,
        has_nonzero_prefix=(cfg.northing_prefix != 0.0),
        header_sign=cfg.header_sign_n,
        implied_decimals=cfg.implied_decimals,
    )

    e_native_raw = [detruncate(s, m, cfg.easting_prefix, inh, cfg.header_sign_e) for s, m, inh in e_parsed]
    n_native_raw = [detruncate(s, m, cfg.northing_prefix, inh, cfg.header_sign_n) for s, m, inh in n_parsed]

    legs_native: List[Optional[float]] = []
    for b in beacons:
        b.notes.clear()
        if b.raw_bearing_to_next:
            b.bearing_deg = parse_bearing(b.raw_bearing_to_next)
        if b.raw_dist_to_next:
            raw_d = float(b.raw_dist_to_next.strip().replace(",", ""))
            legs_native.append(raw_d)
            b.dist_m = to_metres(raw_d, cfg.dist_unit)
        else:
            legs_native.append(None)

    tol_native = dist_tol_m / UNIT_FACTORS[cfg.coord_unit] + 50.0
    e_native, e_rolled = resolve_grid_rollovers(e_native_raw, legs_native, cfg.rollover_block, tol_native)
    n_native, n_rolled = resolve_grid_rollovers(n_native_raw, legs_native, cfg.rollover_block, tol_native)

    for i, b in enumerate(beacons):
        b.easting_native = round(e_native[i], 4)
        b.northing_native = round(n_native[i], 4)
        b.easting_m = round(to_metres(e_native[i], cfg.coord_unit), 4)
        b.northing_m = round(to_metres(n_native[i], cfg.coord_unit), 4)
        b.sign_inherited_e = e_parsed[i][2]
        b.sign_inherited_n = n_parsed[i][2]
        b.rollover_applied_e = e_rolled[i]
        b.rollover_applied_n = n_rolled[i]

        if b.sign_inherited_e or b.sign_inherited_n:
            b.notes.append("Sign inherited from header or upper row")
        if b.rollover_applied_e or b.rollover_applied_n:
            b.notes.append(f"Auto-resolved {cfg.rollover_block:g} grid rollover")
        if b.has_strikethrough:
            b.notes.append("Strikethrough/overwrite detected in scan")
        if b.ocr_confidence < 0.85:
            b.notes.append(f"Low OCR confidence ({b.ocr_confidence:.2f})")

    leg_results = check_legs(beacons, bear_tol_sec=bear_tol_sec, dist_tol_m=dist_tol_m)
    rectilinear_legs = [
        (b.bearing_deg, b.dist_m)
        for b in beacons
        if not b.is_curvilinear and b.bearing_deg is not None and b.dist_m is not None
    ]
    mis_e, mis_n, mis_lin, prec_ratio = traverse_closure(rectilinear_legs)

    pts_m = [(b.easting_m, b.northing_m) for b in beacons]  # type: ignore[misc]
    area_m2 = shoelace_area(pts_m)
    ac_i, rd_i, pe_f = m2_to_arp(area_m2)

    stated_m2: Optional[float] = None
    area_diff_m2: Optional[float] = None
    area_diff_pct: Optional[float] = None
    area_ok = True
    if cfg.stated_area is not None and cfg.stated_area > 0:
        stated_m2 = area_to_m2(cfg.stated_area, cfg.stated_area_unit)
        area_diff_m2 = round(area_m2 - stated_m2, 3)
        area_diff_pct = round((abs(area_diff_m2) / stated_m2) * 100.0, 3)
        area_ok = area_diff_pct <= area_tol_pct

    topo = check_topology(pts_m)

    for i, b in enumerate(beacons):
        leg_ok = leg_results[i].ok
        prev_leg_ok = leg_results[(i - 1) % len(beacons)].ok
        topo_hit = (i in topo["duplicate_vertices"]) or (i in topo["sharp_spikes"])  # type: ignore[operator]

        if not leg_ok or not prev_leg_ok or topo_hit or topo["self_intersects"]:
            b.status = "RED"
        elif (
            b.ocr_confidence < 0.85
            or b.has_strikethrough
            or b.sign_inherited_e
            or b.sign_inherited_n
            or b.rollover_applied_e
            or b.rollover_applied_n
        ):
            b.status = "AMBER"
        else:
            b.status = "GREEN"

    statuses = {b.status for b in beacons}
    overall: ValidationStatus = "GREEN"
    if "RED" in statuses or not area_ok or not topo["valid"]:
        overall = "RED"
    elif "AMBER" in statuses:
        overall = "AMBER"

    doc.audit = AuditReport(
        leg_checks=leg_results,
        traverse_misclosure_e_m=mis_e,
        traverse_misclosure_n_m=mis_n,
        traverse_linear_misclosure_m=mis_lin,
        traverse_precision_ratio=prec_ratio,
        computed_area_m2=round(area_m2, 3),
        computed_area_ha=round(m2_to_ha(area_m2), 4),
        computed_area_acres=round(m2_to_acres(area_m2), 4),
        computed_area_arp=f"{ac_i} Ac {rd_i} Rd {pe_f} P",
        stated_area_m2=round(stated_m2, 3) if stated_m2 is not None else None,
        area_diff_m2=area_diff_m2,
        area_diff_pct=area_diff_pct,
        topology_valid=bool(topo["valid"]),
        self_intersects=bool(topo["self_intersects"]),
        duplicate_vertices=list(topo["duplicate_vertices"]),  # type: ignore[arg-type]
        sharp_spikes=list(topo["sharp_spikes"]),              # type: ignore[arg-type]
        overall_status=overall,
    )
    return doc