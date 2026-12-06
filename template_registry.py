"""Load the bundled coordinate templates and legacy projection defaults."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from typing import get_args

from models import AxisConvention, CRSType, GeodeticConfig, LinearUnit, TemplateGeodeticConfig


@dataclass(frozen=True)
class ProjectionParameters:
    ellipsoid: str
    origin_offsets_m: tuple[float, float]
    datum_shift_xyz_m: tuple[float, float, float]
    scale_factor: float


@dataclass(frozen=True)
class CoordinateTemplate:
    name: str
    crs_type: CRSType
    zone_or_belt: str
    units: LinearUnit
    axis_convention: AxisConvention
    projection: ProjectionParameters

    @property
    def signature(self) -> str:
        """Identify the resolved template, including its source and target ellipsoids."""
        values = (asdict(self), ELLIPSOIDS[self.projection.ellipsoid], ELLIPSOIDS["WGS84"])
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode("utf-8")).hexdigest()

    def configure(self, config: GeodeticConfig) -> TemplateGeodeticConfig:
        fields = asdict(config)
        fields.update(
            crs_type=self.crs_type,
            zone_or_belt=self.zone_or_belt,
            axis_convention=self.axis_convention,
            coord_unit=self.units,
            template_name=self.name,
            template_signature=self.signature,
        )
        return TemplateGeodeticConfig(**fields)


with Path(__file__).with_name("templates.json").open(encoding="utf-8") as source:
    _DATA = json.load(source)

_dx, _dy, _dz = _DATA["datum_shift_xyz_m"]
DEFAULT_DATUM_SHIFT = (_dx, _dy, _dz)
ELLIPSOIDS = {
    name: (values["semi_major_axis_m"], 1.0 / values["inverse_flattening"])
    for name, values in _DATA["ellipsoids"].items()
}


def projection_parameters(crs_type: str, zone_or_belt: str, **overrides) -> ProjectionParameters:
    """Resolve projection parameters for a manually configured or named CRS."""
    values = {**_DATA["projection_defaults"][crs_type], **overrides}
    offsets = values["origin_offsets_m"]
    if isinstance(offsets, dict):
        offsets = offsets[zone_or_belt.strip()[-1:].upper()]
    easting, northing = offsets
    dx, dy, dz = values.get("datum_shift_xyz_m", DEFAULT_DATUM_SHIFT)
    ellipsoid = values["ellipsoid"]
    if ellipsoid not in ELLIPSOIDS:
        raise ValueError(f"Unknown ellipsoid: {ellipsoid}")
    scale = values["scale_factor"]
    if not all(isfinite(value) for value in (easting, northing, dx, dy, dz, scale)) or scale <= 0:
        raise ValueError(f"Invalid projection parameters for {crs_type} {zone_or_belt}")
    return ProjectionParameters(ellipsoid, (easting, northing), (dx, dy, dz), scale)


_TEMPLATES: dict[str, CoordinateTemplate] = {}
for _entry in _DATA["templates"]:
    _name = _entry["name"]
    if not isinstance(_name, str) or not _name.strip() or _name in _TEMPLATES:
        raise ValueError(f"Invalid or duplicate coordinate template name: {_name!r}")
    _crs, _zone = _entry["crs_type"], _entry["zone_or_belt"]
    _units, _axis = _entry["units"], _entry["axis_convention"]
    if _crs not in get_args(CRSType) or _units not in get_args(LinearUnit) or _axis not in get_args(AxisConvention):
        raise ValueError(f"Unsupported CRS, unit or axis convention in template {_name!r}")
    _zone_pattern = r"\d{2}E" if _crs == "CASSINI" else r"(?:0[1-9]|[1-5]\d|60)[NS]"
    if not re.fullmatch(_zone_pattern, _zone):
        raise ValueError(f"Invalid belt or zone {_zone!r} in template {_name!r}")
    _TEMPLATES[_name] = CoordinateTemplate(
        _name, _crs, _zone, _units, _axis,
        projection_parameters(_crs, _zone, **_entry.get("projection", {})),
    )


def template_names() -> tuple[str, ...]:
    return tuple(_TEMPLATES)


def get_template(name: str) -> CoordinateTemplate:
    try:
        return _TEMPLATES[name]
    except KeyError:
        available = ", ".join(template_names())
        raise ValueError(f"Unknown coordinate template {name!r}. Available templates: {available}") from None


def template_for_config(config: GeodeticConfig) -> CoordinateTemplate | None:
    if not isinstance(config, TemplateGeodeticConfig):
        return None
    template = get_template(config.template_name)
    if template.configure(config) != config:
        raise ValueError(
            f"Coordinate template {template.name!r} has changed or does not match the plan configuration. "
            "Reapply the template and review the plan."
        )
    return template
