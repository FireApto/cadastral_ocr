"""Explicit quality-control checks and export gating for cadastral plan documents.

This module deliberately does not invent legal accuracy thresholds. It consumes the
checks already computed by geocore and requires a reviewer decision for AMBER plans.
RED plans remain blocked until the underlying data/checks are corrected.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import List, Optional

from models import SurveyPlanDocument


@dataclass(frozen=True)
class QCIssue:
    code: str
    severity: str  # INFO, REVIEW, BLOCK
    message: str


@dataclass(frozen=True)
class QCGateResult:
    can_export: bool
    issues: List[QCIssue]
    review_required: bool
    review_current: bool


def review_fingerprint(doc: SurveyPlanDocument) -> str:
    """Fingerprint the source and operator-confirmed inputs so edits stale sign-off."""
    inputs = {
        "plan_id": doc.plan_id,
        "source_sha256": doc.source_sha256,
        "config": asdict(doc.config),
        "beacons": [
            {
                "station_id": b.station_id,
                "raw_col_1": b.raw_col_1,
                "raw_col_2": b.raw_col_2,
                "raw_bearing_to_next": b.raw_bearing_to_next,
                "raw_dist_to_next": b.raw_dist_to_next,
                "has_strikethrough": b.has_strikethrough,
                "is_curvilinear": b.is_curvilinear,
                "ocr_confidence": b.ocr_confidence,
            }
            for b in doc.beacons
        ],
    }
    payload = json.dumps(inputs, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def evaluate_export_gate(doc: SurveyPlanDocument) -> QCGateResult:
    """Return actionable QC issues and decide if an export may be offered.

    GREEN documents can export. AMBER documents need a current human sign-off.
    RED documents (or missing audits/failed geometry checks) cannot export.
    """
    issues: List[QCIssue] = []
    audit = doc.audit
    if audit is None:
        return QCGateResult(False, [QCIssue("QC_AUDIT_MISSING", "BLOCK", "Run reconstruction and validation before export.")], False, False)

    if audit.overall_status == "RED":
        issues.append(QCIssue("QC_OVERALL_RED", "BLOCK", "Overall validation is RED. Correct the underlying issue before export."))
    if not audit.topology_valid or audit.self_intersects:
        issues.append(QCIssue("QC_TOPOLOGY_INVALID", "BLOCK", "Parcel topology is invalid or self-intersecting."))
    failed_legs = [leg for leg in audit.leg_checks if not leg.ok and not leg.skipped_curvilinear]
    if failed_legs:
        issues.append(QCIssue("QC_LEG_MISMATCH", "BLOCK", f"{len(failed_legs)} straight boundary leg check(s) failed."))
    review_required = audit.overall_status == "AMBER" or any(b.status in ("AMBER", "RED") for b in doc.beacons)
    if review_required and not any(issue.severity == "BLOCK" for issue in issues):
        issues.append(QCIssue("QC_HUMAN_REVIEW_REQUIRED", "REVIEW", "Inspect flagged rows and record reviewer sign-off before export."))

    signoff: Optional[dict] = doc.review_signoff
    current = bool(
        signoff
        and signoff.get("reviewer", "").strip()
        and signoff.get("fingerprint") == review_fingerprint(doc)
    )
    if review_required and current:
        issues.append(QCIssue("QC_REVIEW_RECORDED", "INFO", f"Reviewed by {signoff['reviewer']} on {signoff.get('timestamp', 'unknown date')}."))
    elif signoff and not current:
        issues.append(QCIssue("QC_REVIEW_STALE", "REVIEW", "Inputs changed since sign-off; review is no longer current."))

    blocked = any(issue.severity == "BLOCK" for issue in issues)
    can_export = not blocked and (not review_required or current)
    return QCGateResult(can_export, issues, review_required, current)
