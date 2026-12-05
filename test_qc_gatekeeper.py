from dataclasses import replace

from geocore import reconstruct_and_validate
from models import BeaconRow, GeodeticConfig, SurveyPlanDocument
from qc_gatekeeper import evaluate_export_gate, review_fingerprint


def make_doc(confidence=1.0):
    beacons = [
        BeaconRow(0, "A", "0", "0", ocr_confidence=confidence),
        BeaconRow(1, "B", "100", "0", ocr_confidence=confidence),
        BeaconRow(2, "C", "100", "50", ocr_confidence=confidence),
        BeaconRow(3, "D", "0", "50", ocr_confidence=confidence),
    ]
    doc = SurveyPlanDocument(
        "TEST", "scan.png", "source-hash", GeodeticConfig(axis_convention="Y_THEN_X"), beacons
    )
    return reconstruct_and_validate(doc)


def test_green_document_can_export_without_signoff():
    result = evaluate_export_gate(make_doc())
    assert result.can_export is True
    assert result.review_required is False


def test_amber_document_requires_current_reviewer_signoff():
    doc = make_doc(confidence=0.5)
    before = evaluate_export_gate(doc)
    assert before.can_export is False
    assert before.review_required is True

    doc.review_signoff = {
        "reviewer": "Surveyor A",
        "timestamp": "2026-01-01T00:00:00+00:00",
        "fingerprint": review_fingerprint(doc),
    }
    assert evaluate_export_gate(doc).can_export is True

    doc.beacons[0].raw_col_1 = "1"
    stale = evaluate_export_gate(doc)
    assert stale.can_export is False
    assert any(issue.code == "QC_REVIEW_STALE" for issue in stale.issues)


def test_red_document_is_blocked_even_if_signed():
    doc = make_doc()
    doc.audit = replace(doc.audit, overall_status="RED")
    doc.review_signoff = {
        "reviewer": "Surveyor A",
        "timestamp": "2026-01-01T00:00:00+00:00",
        "fingerprint": review_fingerprint(doc),
    }
    result = evaluate_export_gate(doc)
    assert result.can_export is False
    assert any(issue.code == "QC_OVERALL_RED" for issue in result.issues)
