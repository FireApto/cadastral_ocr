import io
import json
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import exporters
import run_pipeline
import template_registry
import vision_pipeline
from exporters import export_geojson, local_to_wgs84
from models import GeodeticConfig, SurveyPlanDocument
from qc_gatekeeper import evaluate_export_gate, review_fingerprint
from template_registry import get_template, template_for_config, template_names
from test_qc_gatekeeper import make_doc


@pytest.mark.parametrize("name", template_names())
def test_bundled_template_matches_manual_projection(name):
    template = get_template(name)
    false_easting, false_northing = template.projection.origin_offsets_m
    easting = false_easting + 80_000
    northing = false_northing - 130_000 if name.endswith("s") else false_northing + 130_000
    args = (easting, northing, template.crs_type, template.zone_or_belt)
    assert local_to_wgs84(*args, template=template) == local_to_wgs84(*args)


def test_unknown_template_is_reported_before_processing(monkeypatch, capsys):
    with pytest.raises(ValueError, match="Unknown coordinate template 'missing'"):
        get_template("missing")
    monkeypatch.setattr(sys, "argv", ["run_pipeline.py", "--template", "missing"])
    with pytest.raises(SystemExit) as exc:
        run_pipeline.main()
    assert exc.value.code == 2
    assert "Unknown coordinate template 'missing'" in capsys.readouterr().err


def test_template_name_alone_invalidates_amber_signoff_and_round_trips(monkeypatch):
    doc = make_doc(confidence=0.5)
    original = get_template("cassini-37e")
    alias = replace(original, name="cassini-37e-test-alias")
    monkeypatch.setitem(template_registry._TEMPLATES, alias.name, alias)
    doc.config = original.configure(doc.config)
    doc.review_signoff = {
        "reviewer": "Test reviewer",
        "timestamp": "2026-01-01T00:00:00+00:00",
        "fingerprint": review_fingerprint(doc),
    }
    restored = SurveyPlanDocument.from_dict(json.loads(doc.to_json()))
    assert restored.config == doc.config
    assert evaluate_export_gate(restored).can_export

    restored.config = alias.configure(restored.config)
    result = evaluate_export_gate(restored)
    assert not result.can_export
    assert any(issue.code == "QC_REVIEW_STALE" for issue in result.issues)


def test_template_overrides_reach_geojson_and_registry_edits_require_review(monkeypatch):
    doc = make_doc()
    template = get_template("cassini-37e")
    projection = replace(template.projection, origin_offsets_m=(100.0, 200.0), datum_shift_xyz_m=(0.0, 0.0, 0.0))
    modified = replace(template, projection=projection)
    monkeypatch.setitem(template_registry._TEMPLATES, template.name, modified)
    doc.config = modified.configure(doc.config)
    output = io.StringIO()
    monkeypatch.setattr(exporters, "open", lambda *args, **kwargs: nullcontext(output), raising=False)
    export_geojson(doc, "output.geojson")
    polygon, point, *_ = json.loads(output.getvalue())["features"]
    beacon = doc.beacons[0]
    expected = local_to_wgs84(beacon.easting_m - 100, beacon.northing_m - 200, "CASSINI", "37E", (0, 0, 0))
    assert point["geometry"]["coordinates"] == list(expected)
    assert polygon["properties"]["datum_shift_xyz_m"] == [0, 0, 0]

    monkeypatch.setitem(template_registry._TEMPLATES, template.name, template)
    with pytest.raises(ValueError, match="Reapply the template and review the plan"):
        template_for_config(doc.config)


@pytest.mark.parametrize("flags, expected", [
    ([], ("CASSINI", "37E", "N_THEN_E", "m", None)),
    (["--crs", "UTM_ARC1960", "--zone", "36N", "--axis", "N_THEN_E", "--unit", "clarke_ft"],
     ("UTM_ARC1960", "36N", "N_THEN_E", "clarke_ft", None)),
    (["--template", "utm-arc1960-37s"], ("UTM_ARC1960", "37S", "E_THEN_N", "m", "utm-arc1960-37s")),
])
def test_cli_configures_manual_flags_or_template(monkeypatch, flags, expected):
    class ReachedReconstruction(Exception):
        pass

    monkeypatch.setattr(sys, "argv", ["run_pipeline.py", *flags])
    monkeypatch.setattr(run_pipeline.os.path, "exists", lambda _: True)
    monkeypatch.setattr(run_pipeline.cv2, "imread", lambda _: None)
    monkeypatch.setattr(run_pipeline, "detect_table_blocks", lambda _: (None, [SimpleNamespace(block_id=0)]))
    monkeypatch.setattr(run_pipeline, "get_available_ocr_engine", lambda: ("test", object()))
    monkeypatch.setattr(run_pipeline, "extract_block_to_beacons", lambda *args, **kwargs: (None, []))
    monkeypatch.setattr(run_pipeline, "save_extracted_schedule_csv", lambda _, path: path)
    monkeypatch.setattr(run_pipeline, "compute_sha256", lambda _: "test-hash")

    def check_config(doc):
        cfg = doc.config
        assert (cfg.crs_type, cfg.zone_or_belt, cfg.axis_convention, cfg.coord_unit,
                getattr(cfg, "template_name", None)) == expected
        assert cfg.dist_unit == cfg.coord_unit
        assert cfg.header_sign_e == cfg.header_sign_n == -1
        if expected[-1] is None:
            assert type(cfg) is GeodeticConfig
        else:
            assert template_for_config(cfg).name == expected[-1]
        raise ReachedReconstruction

    monkeypatch.setattr(run_pipeline, "reconstruct_and_validate", check_config)
    with pytest.raises(ReachedReconstruction):
        run_pipeline.main()


def test_workbench_startup_template_and_sidebar_selection(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(vision_pipeline, "get_available_ocr_engine", lambda: ("test", None))
    path = Path(__file__).with_name("app.py")
    monkeypatch.setattr(sys, "argv", [str(path), "--template", "utm-arc1960-37s"])
    app = AppTest.from_file(str(path), default_timeout=20).run()
    assert not app.exception
    assert app.session_state.doc.config.template_name == "utm-arc1960-37s"

    app.selectbox(key="coordinate_template").set_value("cassini-37e").run()
    assert not app.exception
    assert app.session_state.doc.config.template_name == "cassini-37e"
