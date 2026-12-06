from dataclasses import dataclass

import pytest
from pyproj import Geod
from pyproj.transformer import TransformerGroup

from exporters import local_to_wgs84
from template_registry import get_template


@pytest.mark.parametrize("zone, epsg, points", [
    ("36N", 21096, [(680_000, 50_000), (785_000, 320_000)]),
    ("37N", 21097, [(320_000, 130_000), (620_000, 245_000)]),
    ("36S", 21036, [(695_000, 9_910_000), (795_000, 9_940_000)]),
    ("37S", 21037, [(410_000, 9_860_000), (585_000, 9_670_000)]),
])
def test_arc1960_utm_to_wgs84_matches_pyproj(zone, epsg, points):
    group = TransformerGroup(epsg, 4326, always_xy=True, allow_ballpark=False)
    # EPSG:1284 is the Kenya onshore datum operation used by the exporter.
    # Select it explicitly because PROJ also offers other Arc 1960 datum shifts.
    matching = [
        transformer for transformer in group.transformers
        if any(operation.to_json_dict().get("id") == {"authority": "EPSG", "code": 1284}
               for operation in transformer.operations)
    ]
    assert len(matching) == 1, f"Expected one EPSG:1284 operation for EPSG:{epsg}"
    reference = matching[0]
    template = get_template(f"utm-arc1960-{zone.lower()}")

    # Synthetic projection inputs exercise the comparison with PROJ.
    # This tolerance covers numerical agreement and the exporter's decimal rounding.
    for easting_m, northing_m in points:
        expected = reference.transform(easting_m, northing_m, errcheck=True)
        actual = local_to_wgs84(easting_m, northing_m, "UTM_ARC1960", zone, template=template)
        assert actual == pytest.approx(expected, abs=1e-7, rel=0), (zone, easting_m, northing_m)


@dataclass(frozen=True)
class CassiniControlPoint:
    template_name: str
    easting_m: float
    northing_m: float
    wgs84_lon: float
    wgs84_lat: float
    tolerance_m: float


VERIFIED_CASSINI_CONTROL_POINTS: tuple[CassiniControlPoint, ...] = ()


@pytest.mark.skip(reason="Waiting for verified Cassini control points and their acceptance tolerance")
def test_cassini_to_wgs84_against_verified_control_points():
    assert VERIFIED_CASSINI_CONTROL_POINTS, "Supply verified control points before enabling this test"
    geod = Geod(ellps="WGS84")
    for point in VERIFIED_CASSINI_CONTROL_POINTS:
        template = get_template(point.template_name)
        assert template.crs_type == "CASSINI"
        lon, lat = local_to_wgs84(
            point.easting_m, point.northing_m, template.crs_type, template.zone_or_belt, template=template,
        )
        _, _, error_m = geod.inv(lon, lat, point.wgs84_lon, point.wgs84_lat)
        assert error_m <= point.tolerance_m, point
