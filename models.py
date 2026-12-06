"""models.py - Typed state contracts and JSON serialization across Stages 0-6."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional


CRSType = Literal["CASSINI", "UTM_ARC1960"]
AxisConvention = Literal["Y_THEN_X", "X_THEN_Y", "E_THEN_N", "N_THEN_E"]
LinearUnit = Literal["m", "imperial_ft", "clarke_ft"]
AreaUnit = Literal["ha", "acres", "m2"]
ValidationStatus = Literal["GREEN", "AMBER", "RED"]


@dataclass
class GeodeticConfig:
    """Plan-level geodetic parameters confirmed by metadata or operator."""
    crs_type: CRSType = "CASSINI"
    zone_or_belt: str = "37E"                  # e.g., '35E', '37E', '39E' or '36S', '37S'
    axis_convention: AxisConvention = "Y_THEN_X"  # Kenyan Cassini standard: Y=Easting, X=Northing
    coord_unit: LinearUnit = "m"
    dist_unit: LinearUnit = "m"
    header_sign_e: int = 1                     # Set to -1 when column header is '-Y' or '-E'
    header_sign_n: int = 1                     # Set to -1 when column header is '-X' or '-N'
    implied_decimals: int = 0                  # Set to 2 when cm sub-column has no decimal point
    easting_prefix: float = 0.0                # Omitted leading digits (in coord_unit)
    northing_prefix: float = 0.0
    rollover_block: float = 10000.0            # Grid truncation block (10,000 m/ft); 0 disables
    parcel_id: Optional[str] = None            # e.g., 'Parcel No. 765'
    stated_area: Optional[float] = None
    stated_area_unit: AreaUnit = "ha"


@dataclass(kw_only=True)
class TemplateGeodeticConfig(GeodeticConfig):
    """Template identity included in the audit JSON and QC fingerprint."""

    template_name: str
    template_signature: str


@dataclass
class RawOCRCell:
    """Raw cell extraction from Stage 2 before geodetic reconstruction."""
    row_idx: int
    col_name: str
    raw_text: str
    confidence: float
    bbox: List[int]
    has_strikethrough: bool = False


@dataclass
class BeaconRow:
    """Single boundary corner / traverse station progressing from raw OCR to metric CRS."""
    row_idx: int
    station_id: str
    raw_col_1: str
    raw_col_2: str
    raw_bearing_to_next: Optional[str] = None
    raw_dist_to_next: Optional[str] = None
    ocr_confidence: float = 1.0
    has_strikethrough: bool = False
    is_curvilinear: bool = False

    # Populated by Stage 3 (geocore.reconstruct_and_validate)
    easting_native: Optional[float] = None
    northing_native: Optional[float] = None
    easting_m: Optional[float] = None
    northing_m: Optional[float] = None
    bearing_deg: Optional[float] = None
    dist_m: Optional[float] = None
    sign_inherited_e: bool = False
    sign_inherited_n: bool = False
    rollover_applied_e: bool = False
    rollover_applied_n: bool = False
    status: ValidationStatus = "GREEN"
    notes: List[str] = field(default_factory=list)


@dataclass
class LegValidation:
    """Result of inverse-join check between Beacon i and Beacon i+1."""
    leg_idx: int
    from_station: str
    to_station: str
    calc_bearing_deg: float
    printed_bearing_deg: float
    bearing_diff_sec: float
    effective_bear_tol_sec: float
    calc_dist_m: float
    printed_dist_m: float
    dist_diff_m: float
    positional_err_m: float
    ok: bool
    skipped_curvilinear: bool = False


@dataclass
class AuditReport:
    """Stage 4 mathematical audit summary stored in the final provenance log."""
    leg_checks: List[LegValidation]
    traverse_misclosure_e_m: float
    traverse_misclosure_n_m: float
    traverse_linear_misclosure_m: float
    traverse_precision_ratio: Optional[float]
    computed_area_m2: float
    computed_area_ha: float
    computed_area_acres: float
    computed_area_arp: str
    stated_area_m2: Optional[float]
    area_diff_m2: Optional[float]
    area_diff_pct: Optional[float]
    topology_valid: bool
    self_intersects: bool
    duplicate_vertices: List[int]
    sharp_spikes: List[int]
    overall_status: ValidationStatus


@dataclass
class SurveyPlanDocument:
    """Top-level stateful document persisted across the pipeline."""
    plan_id: str
    source_image_path: str
    source_sha256: str
    config: GeodeticConfig
    beacons: List[BeaconRow]
    audit: Optional[AuditReport] = None
    review_signoff: Optional[Dict[str, str]] = None

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SurveyPlanDocument":
        config_data = data["config"]
        config_type = TemplateGeodeticConfig if "template_name" in config_data else GeodeticConfig
        cfg = config_type(**config_data)
        beacons = [BeaconRow(**b) for b in data["beacons"]]
        audit_data = data.get("audit")
        audit = None
        if audit_data:
            legs = [LegValidation(**l) for l in audit_data["leg_checks"]]
            audit = AuditReport(**{**audit_data, "leg_checks": legs})
        return cls(
            plan_id=data["plan_id"],
            source_image_path=data["source_image_path"],
            source_sha256=data["source_sha256"],
            config=cfg,
            beacons=beacons,
            audit=audit,
            review_signoff=data.get("review_signoff"),
        )
