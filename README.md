# Cadastral OCR and Geodetic Verification Prototype

An experimental Python/Streamlit workbench for extracting coordinate/traverse tables from Kenyan cadastral plan scans, reconstructing parcel geometry, and reviewing/exporting the results. It is a decision-support prototype—not a substitute for a licensed surveyor's review or statutory certification.

## Features

- Table-block detection, image conditioning, and OCR with RapidOCR (or optional PaddleOCR/Tesseract backends).
- Coordinate cleanup, Kenyan-style axis/sign/de-truncation rules, Cassini-Soldner and Arc 1960 UTM configuration.
- Traverse/area/topology checks and row-level `GREEN` / `AMBER` / `RED` statuses.
- CSV, DXF, GeoJSON, and JSON audit exports.
- QC gate: RED or invalid geometry is blocked; AMBER results require a reviewer sign-off tied to the exact input fingerprint. Any changed plan/configuration/coordinate inputs invalidate the sign-off.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the workbench:

```bash
streamlit run app.py
```

The project also supports command-line processing:

```bash
python run_pipeline.py --image path/to/scan.jpg --list-stations
```

Use `python run_pipeline.py --help` for options. The CLI blocks exports that require human review; use the Streamlit workbench to inspect flags and record sign-off.

Named coordinate templates are defined in `templates.json`. Select one in the workbench sidebar or pass its name at startup.

```bash
streamlit run app.py -- --template cassini-37e
python run_pipeline.py --image path/to/scan.jpg --template utm-arc1960-37s
```

In the CLI, `--template` supplies the CRS, zone or belt, axis order, and units in place of `--crs`, `--zone`, `--axis`, and `--unit`. Sheet-specific signs and de-truncation settings still require operator input. Cassini templates retain the existing projection parameters pending verification against surveyed control points.

## Optional OCR/export dependencies

RapidOCR is installed by the default requirements. If desired, install `paddleocr` or `pytesseract` as an alternate OCR backend; Tesseract also requires its system executable. `ezdxf` can be installed to use the ezdxf DXF writer; a basic ASCII DXF fallback is present.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The Arc 1960 UTM tests compare the four Kenyan zones with PROJ using EPSG operation 1284. Cassini verification is skipped until surveyed control points and an acceptance tolerance are available.

The included benchmark and tests do not establish production accuracy across all plan eras, scan qualities, or survey types. Add representative, held-out, human-verified plans before using results operationally.

## QC and export behavior

- `GREEN`: exports can be generated, subject to operator responsibility.
- `AMBER`: a reviewer identifier and explicit acknowledgement are required. Sign-off becomes stale when relevant source/configuration/coordinate inputs change.
- `RED`, missing audit, invalid topology, or failed non-curvilinear leg checks: export is blocked until corrected.

The gate uses existing computational checks and does **not** claim a universal traverse-precision standard. Survey-specific thresholds, CRS/datum transformations, and statutory requirements must be confirmed against authoritative documentation and the plan's context. An app sign-off is an audit trace, not a digital signature or legal certification.
