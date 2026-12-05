"""test_geocore.py - Unit tests covering Kenyan cadastral rules and bug regressions."""
import math
import pytest

from geocore import (
    check_topology,
    detruncate,
    inherit_signs,
    m2_to_arp,
    parse_bearing,
    reconstruct_and_validate,
    traverse_closure,
)
from models import BeaconRow, GeodeticConfig, SurveyPlanDocument


def test_double_negative_detruncate_bug_fixed():
    """Negative Nairobi Cassini prefix (-140000) + '-452.18' must stay -140452.18."""
    parsed = inherit_signs(["-452.18", "460.00"], has_nonzero_prefix=True)
    vals = [detruncate(s, m, -140000.0, inh) for s, m, inh in parsed]
    assert vals == pytest.approx([-140452.18, -140460.00])


def test_zero_crossing_sign_inheritance():
    """Near Equator (prefix=0), '-12.50' followed by unsigned '15.20' must stay +15.20."""
    parsed = inherit_signs(["-12.50", "15.20", "-3.00"], has_nonzero_prefix=False)
    vals = [detruncate(s, m, 0.0, inh) for s, m, inh in parsed]
    assert vals == pytest.approx([-12.50, 15.20, -3.00])


def test_compact_ddd_mmss_and_dms_bearing_parsing():
    assert parse_bearing("124.3520") == pytest.approx(124 + 35 / 60 + 20 / 3600)
    assert parse_bearing("124° 35' 20\"") == pytest.approx(124 + 35 / 60 + 20 / 3600)
    assert parse_bearing("90-00-00") == pytest.approx(90.0)
    with pytest.raises(ValueError):
        parse_bearing("124.7500")  # 75 minutes is invalid


def test_traverse_closure_uses_printed_legs_not_ring_tautology():
    # Open triangle that fails to close by 10 m East
    mis_e, mis_n, lin, ratio = traverse_closure([(0.0, 100.0), (90.0, 110.0), (225.0, math.hypot(100, 100))])
    assert mis_e == pytest.approx(10.0, abs=1e-3)
    assert mis_n == pytest.approx(0.0, abs=1e-3)
    assert lin == pytest.approx(10.0, abs=1e-3)
    assert ratio is not None


def test_grid_rollover_and_short_urban_chamfer_pass():
    """Parcel crosses a 10,000 m grid line (9985 -> 0015) and includes a 3.0 m chamfer
    with 1.5 cm coordinate rounding. Both must pass cleanly."""
    cfg = GeodeticConfig(
        crs_type="CASSINI",
        zone_or_belt="37E",
        axis_convention="Y_THEN_X",
        coord_unit="m",
        dist_unit="m",
        easting_prefix=20000.0,
        northing_prefix=-130000.0,
        rollover_block=10000.0,
        stated_area=0.49955,
        stated_area_unit="ha",
    )
    # 100 m x 50 m lot with a 3 m x 3 m corner chamfer (area = 5000 - 4.5 = 4995.5 m2 = 0.49955 ha)
    # Easting crosses 30,000 m boundary from 29,985.00 to 30,085.00
    beacons = [
        BeaconRow(0, "B1", "9985.00", "-100.00", "90.0000", "97.00"),
        BeaconRow(1, "B2", "0082.00", "100.00", "135.0000", "4.24"),   # 3x3 chamfer (sqrt(18)=4.2426)
        BeaconRow(2, "B3", "0085.00", "103.00", "180.0000", "47.00"),
        BeaconRow(3, "B4", "0085.00", "150.00", "270.0000", "100.00"),
        BeaconRow(4, "B5", "9985.00", "150.00", "0.0000", "50.00"),
    ]
    doc = SurveyPlanDocument("FR_123_45", "plan.tif", "deadbeef", cfg, beacons)
    out = reconstruct_and_validate(doc, bear_tol_sec=60.0, dist_tol_m=0.05)

    assert out.beacons[1].rollover_applied_e is True
    assert out.beacons[1].easting_m == pytest.approx(30082.0)
    assert out.audit is not None
    assert all(leg.ok for leg in out.audit.leg_checks)
    assert out.audit.computed_area_m2 == pytest.approx(4995.5)


def test_imperial_feet_and_acres_roods_perches():
    ac, rd, pe = m2_to_arp(4046.8564224 * 2.5)  # 2.5 Acres = 2 Ac 2 Rd 0 P
    assert (ac, rd, pe) == (2, 2, 0.0)


def test_topology_catches_bowtie_and_collinear_spike():
    bowtie = [(0.0, 0.0), (100.0, 50.0), (100.0, 0.0), (0.0, 50.0)]
    res_bow = check_topology(bowtie)
    assert res_bow["self_intersects"] is True
    assert res_bow["valid"] is False

    spike = [(0.0, 0.0), (50.0, 0.0), (25.0, 0.01), (0.0, 50.0)]
    res_spike = check_topology(spike)
    assert 1 in res_spike["sharp_spikes"]
    assert res_spike["valid"] is False