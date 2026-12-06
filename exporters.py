"""exporters.py - Stage 6 CAD, GIS, Tabular, and Audit Provenance Exporters.
Supports:
  1. CSV coordinate sheet (.csv)
  2. Local-CRS CAD drawing (.dxf) with separate layers (ezdxf or built-in ASCII DXF)
  3. WGS 84 GeoJSON (.geojson) with exact Kenyan Cassini-Soldner (Clarke 1858) &
     UTM Arc 1960 (Clarke 1880 Mod) inverse projection + Helmert datum shift
  4. Signed JSON Provenance Audit Log (.json)
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
from typing import Dict, List, Tuple

from models import SurveyPlanDocument
from qc_gatekeeper import evaluate_export_gate
from template_registry import (
    DEFAULT_DATUM_SHIFT as KENYA_TO_WGS84_SHIFT,
    ELLIPSOIDS,
    CoordinateTemplate,
    ProjectionParameters,
    projection_parameters,
    template_for_config,
)


# ---------- Kenyan Ellipsoids & Datum Transformation (Local -> WGS 84) ----------

def _meridian_arc(phi_rad: float, a: float, e2: float) -> float:
    e4 = e2 * e2
    e6 = e4 * e2
    return a * (
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * phi_rad
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * math.sin(2.0 * phi_rad)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * math.sin(4.0 * phi_rad)
        - (35.0 * e6 / 3072.0) * math.sin(6.0 * phi_rad)
    )


def _footpoint_latitude(m_arc: float, a: float, e2: float) -> float:
    e4 = e2 * e2
    e6 = e4 * e2
    mu = m_arc / (a * (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0))
    e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))
    e1_2 = e1 * e1
    e1_3 = e1_2 * e1
    e1_4 = e1_2 * e1_2
    return (
        mu
        + (1.5 * e1 - 27.0 * e1_3 / 32.0) * math.sin(2.0 * mu)
        + (21.0 * e1_2 / 16.0 - 55.0 * e1_4 / 32.0) * math.sin(4.0 * mu)
        + (151.0 * e1_3 / 96.0) * math.sin(6.0 * mu)
        + (1097.0 * e1_4 / 512.0) * math.sin(8.0 * mu)
    )


def cassini_to_geodetic(
    easting_m: float, northing_m: float, belt_str: str, *, projection: ProjectionParameters | None = None,
) -> Tuple[float, float]:
    """Inverse Cassini-Soldner (Clarke 1858) -> (lat_deg, lon_deg)."""
    m = re.match(r"^(\d{2})", belt_str.strip())
    if not m:
        raise ValueError(f"Invalid Cassini central meridian belt: {belt_str}")
    lon0_deg = float(m.group(1))
    lon0 = math.radians(lon0_deg)

    projection = projection or projection_parameters("CASSINI", belt_str)
    a, f = ELLIPSOIDS[projection.ellipsoid]
    e2 = 2.0 * f - f * f

    false_easting, false_northing = projection.origin_offsets_m
    phi1 = _footpoint_latitude((northing_m - false_northing) / projection.scale_factor, a, e2)
    sin_p1 = math.sin(phi1)
    cos_p1 = math.cos(phi1)
    tan_p1 = math.tan(phi1)

    n1 = a / math.sqrt(1.0 - e2 * sin_p1 * sin_p1)
    t1 = tan_p1 * tan_p1
    r1 = a * (1.0 - e2) / ((1.0 - e2 * sin_p1 * sin_p1) ** 1.5)
    d = (easting_m - false_easting) / (n1 * projection.scale_factor)
    d2 = d * d

    lat = phi1 - (n1 * tan_p1 / r1) * (d2 / 2.0 - (1.0 + 3.0 * t1) * (d2 * d2) / 24.0)
    lon = lon0 + (d - t1 * (d2 * d) / 3.0 + (1.0 + 3.0 * t1) * t1 * (d2 * d2 * d) / 15.0) / cos_p1
    return math.degrees(lat), math.degrees(lon)


def utm_arc1960_to_geodetic(
    easting_m: float, northing_m: float, zone_str: str, *, projection: ProjectionParameters | None = None,
) -> Tuple[float, float]:
    """Inverse UTM Arc 1960 (Clarke 1880 Modified) -> (lat_deg, lon_deg)."""
    m = re.match(r"^(\d{2})([NSns])$", zone_str.strip())
    if not m:
        raise ValueError(f"Invalid UTM zone (expected e.g. '37S' or '36N'): {zone_str}")
    zone_num = int(m.group(1))
    projection = projection or projection_parameters("UTM_ARC1960", zone_str)
    a, f = ELLIPSOIDS[projection.ellipsoid]
    e2 = 2.0 * f - f * f
    ep2 = e2 / (1.0 - e2)
    k0 = projection.scale_factor

    false_easting, false_northing = projection.origin_offsets_m
    x = easting_m - false_easting
    y = northing_m - false_northing
    lon0 = math.radians(6.0 * zone_num - 183.0)

    phi1 = _footpoint_latitude(y / k0, a, e2)
    sin_p1 = math.sin(phi1)
    cos_p1 = math.cos(phi1)
    tan_p1 = math.tan(phi1)

    n1 = a / math.sqrt(1.0 - e2 * sin_p1 * sin_p1)
    t1 = tan_p1 * tan_p1
    c1 = ep2 * cos_p1 * cos_p1
    r1 = a * (1.0 - e2) / ((1.0 - e2 * sin_p1 * sin_p1) ** 1.5)
    d = x / (n1 * k0)
    d2 = d * d

    lat = phi1 - (n1 * tan_p1 / r1) * (
        d2 / 2.0
        - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1 * c1 - 9.0 * ep2) * (d2 * d2) / 24.0
        + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1 * t1 - 252.0 * ep2 - 3.0 * c1 * c1) * (d2 ** 3) / 720.0
    )
    lon = lon0 + (
        d
        - (1.0 + 2.0 * t1 + c1) * (d2 * d) / 6.0
        + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1 * c1 + 8.0 * ep2 + 24.0 * t1 * t1) * (d2 * d2 * d) / 120.0
    ) / cos_p1
    return math.degrees(lat), math.degrees(lon)


def _geodetic_to_ecef(lat_deg: float, lon_deg: float, a: float, f: float) -> Tuple[float, float, float]:
    e2 = 2.0 * f - f * f
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    n_val = a / math.sqrt(1.0 - e2 * sin_lat * sin_lat)
    return (
        n_val * cos_lat * math.cos(lon),
        n_val * cos_lat * math.sin(lon),
        n_val * (1.0 - e2) * sin_lat,
    )


def _ecef_to_geodetic(x: float, y: float, z: float, a: float, f: float) -> Tuple[float, float]:
    e2 = 2.0 * f - f * f
    b = a * (1.0 - f)
    ep2 = (a * a - b * b) / (b * b)
    p = math.hypot(x, y)
    theta = math.atan2(z * a, p * b)
    lat = math.atan2(
        z + ep2 * b * (math.sin(theta) ** 3),
        p - e2 * a * (math.cos(theta) ** 3),
    )
    lon = math.atan2(y, x)
    return math.degrees(lat), math.degrees(lon)


def local_to_wgs84(
    easting_m: float,
    northing_m: float,
    crs_type: str,
    zone_or_belt: str,
    shift_xyz: Tuple[float, float, float] | None = None,
    *,
    template: CoordinateTemplate | None = None,
) -> Tuple[float, float]:
    """Project local Kenyan coordinates (Cassini or UTM Arc 1960) to WGS 84 (lon, lat)."""
    projection = None
    if template is not None:
        if (crs_type, zone_or_belt) != (template.crs_type, template.zone_or_belt):
            raise ValueError(f"Coordinate template {template.name!r} does not match the requested CRS")
        projection = template.projection
    if crs_type == "CASSINI":
        lat_loc, lon_loc = cassini_to_geodetic(easting_m, northing_m, zone_or_belt, projection=projection)
    elif crs_type == "UTM_ARC1960":
        lat_loc, lon_loc = utm_arc1960_to_geodetic(easting_m, northing_m, zone_or_belt, projection=projection)
    else:
        raise ValueError(f"Unsupported CRS type: {crs_type}")

    projection = projection or projection_parameters(crs_type, zone_or_belt)
    a_loc, f_loc = ELLIPSOIDS[projection.ellipsoid]
    if shift_xyz is None:
        shift_xyz = projection.datum_shift_xyz_m
    x, y, z = _geodetic_to_ecef(lat_loc, lon_loc, a_loc, f_loc)
    a_wgs, f_wgs = ELLIPSOIDS["WGS84"]
    lat_wgs, lon_wgs = _ecef_to_geodetic(x + shift_xyz[0], y + shift_xyz[1], z + shift_xyz[2], a_wgs, f_wgs)
    return round(lon_wgs, 8), round(lat_wgs, 8)


# ---------- Stage 6 File Writers ----------

def export_csv(doc: SurveyPlanDocument, out_path: str) -> str:
    """Export validated beacons to CSV with native & metric coordinates and audit notes."""
    fieldnames = [
        "sequence",
        "station_id",
        "easting_m",
        "northing_m",
        "easting_native",
        "northing_native",
        "native_unit",
        "bearing_to_next_deg",
        "dist_to_next_m",
        "status",
        "ocr_confidence",
        "notes",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, b in enumerate(doc.beacons, start=1):
            writer.writerow({
                "sequence": idx,
                "station_id": b.station_id,
                "easting_m": b.easting_m,
                "northing_m": b.northing_m,
                "easting_native": b.easting_native,
                "northing_native": b.northing_native,
                "native_unit": doc.config.coord_unit,
                "bearing_to_next_deg": round(b.bearing_deg, 6) if b.bearing_deg is not None else "",
                "dist_to_next_m": round(b.dist_m, 4) if b.dist_m is not None else "",
                "status": b.status,
                "ocr_confidence": round(b.ocr_confidence, 3),
                "notes": "; ".join(b.notes),
            })
    return out_path


def _write_ascii_dxf_r12(doc: SurveyPlanDocument, out_path: str) -> None:
    """Zero-dependency valid ASCII DXF R12 writer with layered parcel geometry & labels."""
    pts = [(float(b.easting_m), float(b.northing_m), b.station_id) for b in doc.beacons]  # type: ignore[arg-type]
    lines: List[str] = [
        "0", "SECTION", "2", "ENTITIES",
        "0", "POLYLINE", "8", "BOUNDARY_LINES", "62", "1", "66", "1", "70", "1",
    ]
    for e, n, _ in pts:
        lines.extend(["0", "VERTEX", "8", "BOUNDARY_LINES", "10", f"{e:.4f}", "20", f"{n:.4f}", "30", "0.0"])
    lines.extend(["0", "SEQEND"])

    for e, n, stn_id in pts:
        lines.extend([
            "0", "POINT", "8", "BEACON_POINTS", "62", "3",
            "10", f"{e:.4f}", "20", f"{n:.4f}", "30", "0.0",
            "0", "TEXT", "8", "BEACON_LABELS", "62", "2",
            "10", f"{e + 0.5:.4f}", "20", f"{n + 0.5:.4f}", "30", "0.0",
            "40", "1.2", "1", stn_id,
        ])

    if doc.audit and pts:
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        label = f"{doc.plan_id} ({doc.config.parcel_id or 'PARCEL'}) - {doc.audit.computed_area_ha:.4f} Ha"
        lines.extend([
            "0", "TEXT", "8", "PARCEL_METADATA", "62", "4",
            "10", f"{cx:.4f}", "20", f"{cy:.4f}", "30", "0.0",
            "40", "1.5", "1", label,
        ])

    lines.extend(["0", "ENDSEC", "0", "EOF"])
    with open(out_path, "w", encoding="ascii", errors="replace") as f:
        f.write("\n".join(lines) + "\n")


def export_dxf(doc: SurveyPlanDocument, out_path: str) -> str:
    """Export local-CRS CAD drawing (.dxf) with separate boundary, beacon, and text layers."""
    try:
        import ezdxf  # type: ignore

        dxf = ezdxf.new("R2010")
        msp = dxf.modelspace()
        dxf.layers.add("BOUNDARY_LINES", color=1)
        dxf.layers.add("BEACON_POINTS", color=3)
        dxf.layers.add("BEACON_LABELS", color=2)
        dxf.layers.add("PARCEL_METADATA", color=4)

        pts = [(float(b.easting_m), float(b.northing_m)) for b in doc.beacons]  # type: ignore[arg-type]
        msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": "BOUNDARY_LINES"})

        for b in doc.beacons:
            e, n = float(b.easting_m), float(b.northing_m)  # type: ignore[arg-type]
            msp.add_point((e, n), dxfattribs={"layer": "BEACON_POINTS"})
            msp.add_text(b.station_id, dxfattribs={"layer": "BEACON_LABELS", "height": 1.2}).set_placement((e + 0.5, n + 0.5))

        if doc.audit and pts:
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            meta = f"{doc.plan_id} | {doc.config.crs_type} {doc.config.zone_or_belt} | {doc.audit.computed_area_ha:.4f} Ha"
            msp.add_text(meta, dxfattribs={"layer": "PARCEL_METADATA", "height": 1.5}).set_placement((cx, cy))

        dxf.saveas(out_path)
    except ImportError:
        _write_ascii_dxf_r12(doc, out_path)
    return out_path


def export_geojson(
    doc: SurveyPlanDocument,
    out_path: str,
    shift_xyz: Tuple[float, float, float] | None = None,
) -> str:
    """Export WGS 84 (EPSG:4326) GeoJSON FeatureCollection with Polygon + Beacon Points."""
    template = template_for_config(doc.config)
    if shift_xyz is None:
        shift_xyz = template.projection.datum_shift_xyz_m if template else KENYA_TO_WGS84_SHIFT
    ring_wgs84: List[List[float]] = []
    point_features: List[Dict[str, object]] = []

    for b in doc.beacons:
        lon, lat = local_to_wgs84(
            float(b.easting_m),   # type: ignore[arg-type]
            float(b.northing_m),  # type: ignore[arg-type]
            doc.config.crs_type,
            doc.config.zone_or_belt,
            shift_xyz=shift_xyz,
            template=template,
        )
        ring_wgs84.append([lon, lat])
        point_features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {
                "station_id": b.station_id,
                "local_easting_m": b.easting_m,
                "local_northing_m": b.northing_m,
                "status": b.status,
            },
        })

    if ring_wgs84 and ring_wgs84[0] != ring_wgs84[-1]:
        ring_wgs84.append(list(ring_wgs84[0]))

    polygon_feature = {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [ring_wgs84]},
        "properties": {
            "plan_id": doc.plan_id,
            "parcel_id": doc.config.parcel_id,
            "source_crs": f"{doc.config.crs_type}_{doc.config.zone_or_belt}",
            "datum_shift_xyz_m": list(shift_xyz),
            "area_m2": doc.audit.computed_area_m2 if doc.audit else None,
            "area_ha": doc.audit.computed_area_ha if doc.audit else None,
            "overall_status": doc.audit.overall_status if doc.audit else None,
        },
    }

    fc = {"type": "FeatureCollection", "features": [polygon_feature] + point_features}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(fc, f, indent=2)
    return out_path


def export_audit_log(doc: SurveyPlanDocument, out_path: str) -> str:
    """Write the complete geodetic provenance and validation audit log."""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc.to_json(indent=2))
    return out_path


def export_all_bundle(doc: SurveyPlanDocument, out_dir: str = "exports") -> Dict[str, str]:
    """Generate the full 4-file Stage 6 bundle only when the QC gate permits it."""
    gate = evaluate_export_gate(doc)
    if not gate.can_export:
        details = "; ".join(f"{issue.code}: {issue.message}" for issue in gate.issues)
        raise ValueError(f"Export blocked by QC gate. {details}")
    template_for_config(doc.config)
    os.makedirs(out_dir, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", f"{doc.plan_id}_{doc.config.parcel_id or 'parcel'}").strip("_")
    return {
        "csv": export_csv(doc, os.path.join(out_dir, f"{stem}.csv")),
        "dxf": export_dxf(doc, os.path.join(out_dir, f"{stem}.dxf")),
        "geojson": export_geojson(doc, os.path.join(out_dir, f"{stem}.geojson")),
        "audit_json": export_audit_log(doc, os.path.join(out_dir, f"{stem}_audit.json")),
    }
