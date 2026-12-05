"""test_deed_traverse.py - Automated Unit Tests for Deed Plan Bearing-Distance Traverses."""
import math

from deed_traverse import (
    TraverseLegInput,
    build_deed_plan_document,
    parse_survey_bearing_deg,
)


def test_bearing_formats():
    assert math.isclose(parse_survey_bearing_deg("90 30 00"), 90.5, abs_tol=1e-6)
    assert math.isclose(parse_survey_bearing_deg("""90° 30' 00\""""), 90.5, abs_tol=1e-6)
    assert math.isclose(parse_survey_bearing_deg("90.3000"), 90.5, abs_tol=1e-6)
    assert math.isclose(parse_survey_bearing_deg("360 00 00"), 0.0, abs_tol=1e-6)


def test_closed_traverse_bowditch_and_area():
    legs = [
        TraverseLegInput("B1", "B2", "90 00 00", "100.00"),
        TraverseLegInput("B2", "B3", "180 00 00", "60.00"),
        TraverseLegInput("B3", "B4", "270 00 00", "100.02"),
        TraverseLegInput("B4", "B1", "00 00 00", "60.00"),
    ]
    doc, trav = build_deed_plan_document(
        plan_id="DP_TEST_01",
        parcel_id="Plot_99",
        crs_type="CASSINI",
        zone_or_belt="37E",
        start_easting=1000.0,
        start_northing=-2000.0,
        legs=legs,
        stated_area=0.6000,
        stated_area_unit="ha",
        apply_bowditch=True,
    )
    assert math.isclose(trav.linear_misclosure_m, 0.02, abs_tol=1e-4)
    assert trav.bowditch_applied is True
    assert doc.audit is not None
    assert math.isclose(doc.audit.computed_area_ha, 0.6000, abs_tol=1e-4)
    assert doc.audit.topology_valid is True


def test_imperial_feet_deed_traverse():
    legs = [
        TraverseLegInput("A", "B", "0 00 00", "200.0"),
        TraverseLegInput("B", "C", "90 00 00", "300.0"),
        TraverseLegInput("C", "D", "180 00 00", "200.0"),
        TraverseLegInput("D", "A", "270 00 00", "300.0"),
    ]
    doc, _ = build_deed_plan_document(
        plan_id="DP_IMP_01",
        parcel_id="Plot_Imp",
        crs_type="CASSINI",
        zone_or_belt="37E",
        start_easting=0.0,
        start_northing=0.0,
        legs=legs,
        coord_unit="imperial_ft",
        dist_unit="imperial_ft",
        stated_area=5574.18,
        stated_area_unit="m2",
    )
    assert doc.audit is not None
    assert math.isclose(doc.audit.computed_area_m2, 5574.1824, abs_tol=1e-2)