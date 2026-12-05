"""vision_pipeline.py - Stage 1 (Multi-Block Layout & Wave Rectification) and
Stage 2 (Vertical Column Splitting & Ink-Projection Row Segmentation).
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from models import BeaconRow, RawOCRCell
from vision_prep import (
    compute_sha256,
    deskew_sheet,
    detect_strikethrough,
    enhance_contrast_clahe,
    extract_ruling_lines,
    find_1d_peaks,
    suppress_red_stamps,
)

__all__ = [
    "TableBlock",
    "compute_sha256",
    "suppress_red_stamps",
    "enhance_contrast_clahe",
    "deskew_sheet",
    "extract_ruling_lines",
    "detect_strikethrough",
    "detect_table_blocks",
    "rectify_table_block",
    "detect_vertical_columns",
    "segment_rows_by_ink_projection",
    "merge_metric_subcolumns",
    "detect_grid_mesh",
    "dewarp_grid_mesh",
    "extract_table_cells",
    "cells_to_beacon_rows",
    "clean_cadastral_coord_text",
    "clean_cadastral_station_text",
    "get_available_ocr_engine",
    "extract_block_to_beacons",
]

HEADER_NOISE_WORDS = ("station", "northing", "easting", "class", "beacon", "line", "bearing", "distance")


@dataclass
class TableBlock:
    """Single coordinate or traverse table detected on a full F/R sheet."""
    block_id: int
    bbox: Tuple[int, int, int, int]
    crop_bgr: np.ndarray
    rectified_bgr: Optional[np.ndarray] = None
    header_y: int = 0
    col_edges: List[int] = field(default_factory=list)
    subcol_pairs: List[Tuple[int, int]] = field(default_factory=list)
    row_spans: List[Tuple[int, int, int]] = field(default_factory=list)


def detect_table_blocks(sheet_bgr: np.ndarray, pad_px: int = 8) -> Tuple[np.ndarray, List[TableBlock]]:
    """Detect all coordinate/traverse table frames on a full Survey of Kenya F/R sheet."""
    deskewed, _ = deskew_sheet(enhance_contrast_clahe(suppress_red_stamps(sheet_bgr)))
    gray = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY)
    sheet_h, sheet_w = gray.shape
    gray[: int(0.015 * sheet_h), :] = 255
    gray[-int(0.015 * sheet_h) :, :] = 255
    gray[:, : int(0.015 * sheet_w)] = 255
    gray[:, -int(0.015 * sheet_w) :] = 255
    h_lines, v_lines = extract_ruling_lines(gray, horiz_div=22, vert_div=28)
    grid_closed = cv2.dilate(cv2.bitwise_or(h_lines, v_lines), np.ones((9, 9), np.uint8), iterations=1)
    contours, _ = cv2.findContours(grid_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if (w > 0.45 * sheet_w and h > 0.45 * sheet_h) or w < 0.06 * sheet_w or h < 0.035 * sheet_h:
            continue
        v_cov = float(np.mean(np.max(v_lines[y : y + h, x : x + w], axis=0) > 0))
        h_cov = float(np.mean(np.max(h_lines[y : y + h, x : x + w], axis=1) > 0))
        if v_cov < 0.02 or h_cov < 0.01:
            continue
        candidates.append((
            max(0, x - pad_px),
            max(0, y - pad_px),
            min(sheet_w, x + w + pad_px),
            min(sheet_h, y + h + pad_px),
        ))

    candidates.sort(key=lambda b: (round(b[1] / max(1, sheet_h * 0.15)), b[0]))
    blocks = [
        TableBlock(block_id=i, bbox=box, crop_bgr=deskewed[box[1]:box[3], box[0]:box[2]].copy())
        for i, box in enumerate(candidates)
    ]
    return deskewed, blocks


def rectify_table_block(block_bgr: np.ndarray, num_strips: int = 12) -> np.ndarray:
    """Straighten wavy vertical ruling lines across a tall coordinate table block."""
    gray = cv2.cvtColor(block_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if h < 60 or w < 60:
        return block_bgr

    _, v_lines = extract_ruling_lines(gray, horiz_div=10, vert_div=10)
    min_col_w = max(12, w // 28)
    target_xs = find_1d_peaks(np.sum(v_lines > 0, axis=0).astype(np.float32), min_col_w, 0.28)
    if len(target_xs) < 2:
        return block_bgr

    strip_ys = np.linspace(0, h - 1, num_strips + 1, dtype=int)
    anchor_ys: List[float] = []
    src_x_grid: List[List[float]] = []
    search_rad = max(8, min_col_w // 2)

    for s in range(num_strips):
        y0, y1 = strip_ys[s], strip_ys[s + 1]
        if y1 <= y0 + 4:
            continue
        strip_proj = np.sum(v_lines[y0:y1, :] > 0, axis=0).astype(np.float32)
        row_xs: List[float] = []
        for tx in target_xs:
            lo, hi = max(0, tx - search_rad), min(w, tx + search_rad + 1)
            local = strip_proj[lo:hi]
            if local.size > 0 and np.max(local) > 0:
                weights = local ** 2
                cx = float(np.sum(np.arange(lo, hi, dtype=np.float32) * weights) / np.sum(weights))
            else:
                cx = float(tx)
            row_xs.append(cx)
        anchor_ys.append(0.5 * (y0 + y1))
        src_x_grid.append(row_xs)

    if len(anchor_ys) < 2:
        return block_bgr

    full_tx = np.array([0.0] + [float(x) for x in target_xs] + [float(w - 1)], dtype=np.float32)
    src_mat = np.array([[0.0] + rx + [float(w - 1)] for rx in src_x_grid], dtype=np.float32)
    y_idx = np.arange(h, dtype=np.float32)
    interp_cols = np.column_stack([np.interp(y_idx, anchor_ys, src_mat[:, c]) for c in range(len(full_tx))])

    x_idx = np.arange(w, dtype=np.float32)
    map_x = np.vstack([np.interp(x_idx, full_tx, interp_cols[r, :]) for r in range(h)]).astype(np.float32)
    map_y = np.broadcast_to(y_idx[:, None], (h, w)).astype(np.float32)
    return cv2.remap(block_bgr, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def detect_vertical_columns(rectified_bgr: np.ndarray) -> Tuple[int, List[int], List[Tuple[int, int]]]:
    """Locate header bottom line, vertical column edges, and metre|cm sub-column pairs."""
    gray = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    h_lines, v_lines = extract_ruling_lines(gray, horiz_div=6, vert_div=8)

    h_peaks = find_1d_peaks(np.sum(h_lines > 0, axis=1).astype(np.float32), max(10, h // 60), 0.40)
    hdr_candidates = [py for py in h_peaks if 0.02 * h <= py <= 0.14 * h]
    header_y = max(hdr_candidates) if hdr_candidates else (h_peaks[0] if h_peaks and h_peaks[0] < 0.14 * h else 0)

    v_proj = np.sum(v_lines[header_y:, :] > 0, axis=0).astype(np.float32)
    col_edges = find_1d_peaks(v_proj, max(8, w // 55), 0.22)
    if len(col_edges) < 2:
        col_edges = [0, w - 1]

    header_v = np.sum(v_lines[: max(1, header_y), :] > 0, axis=0).astype(np.float32)
    subcol_pairs: List[Tuple[int, int]] = []
    for c in range(1, len(col_edges) - 1):
        prev_w = col_edges[c] - col_edges[c - 1]
        curr_w = col_edges[c + 1] - col_edges[c]
        div_x = col_edges[c]
        in_hdr = header_y > 5 and np.max(header_v[max(0, div_x - 3) : min(w, div_x + 4)]) > header_y * 0.45
        if curr_w < 0.48 * prev_w and not in_hdr:
            subcol_pairs.append((c - 1, c))

    return header_y, col_edges, subcol_pairs


def segment_rows_by_ink_projection(
    rectified_bgr: np.ndarray, header_y: int, col_edges: List[int]
) -> List[Tuple[int, int, int]]:
    """Slice data rows below `header_y` via horizontal ink projection (no row lines needed)."""
    gray = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    block_sz = max(21, (min(h, w) // 35) | 1)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_sz, 14)

    h_lines, v_lines = extract_ruling_lines(gray, horiz_div=6, vert_div=8)
    ink[cv2.dilate(v_lines, np.ones((5, 5), np.uint8), iterations=1) > 0] = 0

    x_start = max(0, min(col_edges[0] + 4 if len(col_edges) >= 2 else 4, w - 1))
    x_end = max(x_start + 1, min(col_edges[-1] - 4 if len(col_edges) >= 2 else w - 4, w))

    bottom_peaks = [py for py in find_1d_peaks(np.sum(h_lines > 0, axis=1), 15, 0.45) if py > 0.85 * h]
    y_end = bottom_peaks[0] - 3 if bottom_peaks else h - 3
    y_start = min(max(header_y + 4, 0), y_end)

    body_ink = (ink[y_start:y_end, x_start:x_end] > 0).astype(np.float32)
    if body_ink.size == 0:
        return []

    raw_proj = np.sum(body_ink, axis=1)
    sigma = 0.9
    rad = max(1, int(round(3.0 * sigma)))
    kx = np.arange(-rad, rad + 1, dtype=np.float32)
    kern = np.exp(-0.5 * (kx / sigma) ** 2)
    smooth_proj = np.convolve(raw_proj, kern / np.sum(kern), mode="same")

    nonzero = smooth_proj[smooth_proj > 0]
    if nonzero.size == 0:
        return []

    active = smooth_proj > max(2.0, float(np.percentile(nonzero, 22)) * 0.45)
    raw_bands: List[Tuple[int, int]] = []
    in_band, b_start = False, 0
    for idx, val in enumerate(active):
        if val and not in_band:
            in_band, b_start = True, idx
        elif not val and in_band:
            in_band = False
            if idx - b_start >= 4:
                raw_bands.append((b_start, idx))
    if in_band and (len(active) - b_start) >= 4:
        raw_bands.append((b_start, len(active)))
    if not raw_bands:
        return []

    med_h = float(np.median([b[1] - b[0] for b in raw_bands]))
    refined: List[Tuple[int, int]] = []
    for b0, b1 in raw_bands:
        bh = b1 - b0
        if med_h >= 7.0 and bh > 1.75 * med_h:
            n_splits = max(2, int(round(bh / med_h)))
            for k in range(n_splits):
                refined.append((int(round(b0 + k * bh / n_splits)), int(round(b0 + (k + 1) * bh / n_splits))))
        else:
            refined.append((b0, b1))

    gaps = [refined[i + 1][0] - refined[i][1] for i in range(len(refined) - 1)]
    group_break = max((float(np.median(gaps)) if gaps else 4.0) * 1.75, med_h * 0.55)

    spans: List[Tuple[int, int, int]] = []
    grp, pad_y = 0, max(2, int(round(med_h * 0.18)))
    for i, (b0, b1) in enumerate(refined):
        if i > 0 and (b0 - refined[i - 1][1]) > group_break:
            grp += 1
        spans.append((max(y_start, y_start + b0 - pad_y), min(y_end, y_start + b1 + pad_y), grp))
    return spans


def merge_metric_subcolumns(row_cells: List[RawOCRCell], subcol_pairs: List[Tuple[int, int]]) -> List[RawOCRCell]:
    """Combine split [whole_metres | 2-digit_cm] sub-columns into decimal strings."""
    if not subcol_pairs:
        return row_cells
    pair_map = dict(subcol_pairs)
    skip_cols = {cm for _, cm in subcol_pairs}
    merged: List[RawOCRCell] = []

    for c_idx, cell in enumerate(row_cells):
        if c_idx in skip_cols:
            continue
        if c_idx in pair_map and pair_map[c_idx] < len(row_cells):
            cm_cell = row_cells[pair_map[c_idx]]
            whole = cell.raw_text.replace(" ", "").replace(",", "")
            cents = cm_cell.raw_text.replace(" ", "").replace(",", "")
            combined = f"{whole}.{cents.zfill(2)[:2]}" if (whole and cents and "." not in whole) else f"{whole}{cents}".strip()
            merged.append(RawOCRCell(
                row_idx=cell.row_idx,
                col_name=cell.col_name,
                raw_text=combined,
                confidence=min(cell.confidence, cm_cell.confidence),
                bbox=[cell.bbox[0], min(cell.bbox[1], cm_cell.bbox[1]), cm_cell.bbox[2], max(cell.bbox[3], cm_cell.bbox[3])],
                has_strikethrough=cell.has_strikethrough or cm_cell.has_strikethrough,
            ))
        else:
            merged.append(cell)
    return merged


# ---------- Backward-Compatible Grid Helpers (Used by synthetic_plan.py) ----------

def detect_grid_mesh(
    horiz_lines: np.ndarray, vert_lines: np.ndarray, cluster_tol: int = 22
) -> Optional[np.ndarray]:
    intersections = cv2.dilate(cv2.bitwise_and(horiz_lines, vert_lines), np.ones((5, 5), np.uint8), iterations=1)
    num_labels, _, _, centroids = cv2.connectedComponentsWithStats(intersections)
    if num_labels < 5:
        return None
    pts = centroids[1:]

    def cluster_1d(vals: np.ndarray, tol: int) -> List[float]:
        sv = np.sort(vals)
        clusters = [[sv[0]]]
        for v in sv[1:]:
            if abs(v - np.mean(clusters[-1])) <= tol:
                clusters[-1].append(v)
            else:
                clusters.append([v])
        return [float(np.mean(c)) for c in clusters]

    row_ys, col_xs = cluster_1d(pts[:, 1], cluster_tol), cluster_1d(pts[:, 0], cluster_tol)
    if len(row_ys) < 2 or len(col_xs) < 2:
        return None

    mesh = np.zeros((len(row_ys), len(col_xs), 2), dtype=np.float32)
    for r_idx, ry in enumerate(row_ys):
        for c_idx, cx in enumerate(col_xs):
            dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - ry)
            nearest = int(np.argmin(dists))
            mesh[r_idx, c_idx] = pts[nearest] if dists[nearest] <= cluster_tol * 2 else [cx, ry]
    return mesh


def dewarp_grid_mesh(img: np.ndarray, mesh: np.ndarray) -> Tuple[np.ndarray, List[int], List[int]]:
    n_rows, n_cols, _ = mesh.shape
    row_h = [int(round(np.median(mesh[r + 1, :, 1] - mesh[r, :, 1]))) for r in range(n_rows - 1)]
    col_w = [int(round(np.median(mesh[:, c + 1, 0] - mesh[:, c, 0]))) for c in range(n_cols - 1)]

    y_edges, x_edges = [0], [0]
    for h in row_h:
        y_edges.append(y_edges[-1] + max(h, 16))
    for w in col_w:
        x_edges.append(x_edges[-1] + max(w, 24))

    out_h, out_w = y_edges[-1], x_edges[-1]
    map_x = np.zeros((out_h, out_w), dtype=np.float32)
    map_y = np.zeros((out_h, out_w), dtype=np.float32)

    for r in range(n_rows - 1):
        for c in range(n_cols - 1):
            y0, y1, x0, x1 = y_edges[r], y_edges[r + 1], x_edges[c], x_edges[c + 1]
            u = np.linspace(0.0, 1.0, x1 - x0, dtype=np.float32)[None, :, None]
            v = np.linspace(0.0, 1.0, y1 - y0, dtype=np.float32)[:, None, None]
            tl, tr, bl, br = mesh[r, c], mesh[r, c + 1], mesh[r + 1, c], mesh[r + 1, c + 1]
            src_xy = (1 - v) * (1 - u) * tl + (1 - v) * u * tr + v * (1 - u) * bl + v * u * br
            map_x[y0:y1, x0:x1] = src_xy[:, :, 0]
            map_y[y0:y1, x0:x1] = src_xy[:, :, 1]

    dewarped = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return dewarped, y_edges, x_edges


def extract_table_cells(
    table_crop_bgr: np.ndarray,
    col_names: List[str],
    ocr_fn: Callable[[np.ndarray], Tuple[str, float]],
    pad_px: int = 5,
) -> List[List[RawOCRCell]]:
    deskewed, _ = deskew_sheet(enhance_contrast_clahe(suppress_red_stamps(table_crop_bgr)))
    h_lines, v_lines = extract_ruling_lines(cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY))
    mesh = detect_grid_mesh(h_lines, v_lines)
    if mesh is None:
        raise RuntimeError("Grid mesh detection failed.")

    dewarped_bgr, y_edges, x_edges = dewarp_grid_mesh(deskewed, mesh)
    dewarped_gray = cv2.cvtColor(dewarped_bgr, cv2.COLOR_BGR2GRAY)
    dw_h, dw_v = extract_ruling_lines(dewarped_gray)
    ruling_mask = cv2.dilate(cv2.bitwise_or(dw_h, dw_v), np.ones((3, 3), np.uint8), iterations=1)
    clean_ocr = dewarped_bgr.copy()
    clean_ocr[ruling_mask > 0] = (255, 255, 255)

    n_rows, n_cols = len(y_edges) - 1, min(len(x_edges) - 1, len(col_names))
    img_h, img_w = clean_ocr.shape[:2]

    rows: List[List[RawOCRCell]] = []
    for r in range(n_rows):
        row_cells: List[RawOCRCell] = []
        for c in range(n_cols):
            x1, y1 = max(0, x_edges[c] - pad_px), max(0, y_edges[r] - pad_px)
            x2, y2 = min(img_w, x_edges[c + 1] + pad_px), min(img_h, y_edges[r + 1] + pad_px)
            txt, conf = ocr_fn(clean_ocr[y1:y2, x1:x2])
            strike = detect_strikethrough(dewarped_gray[y1:y2, x1:x2])
            row_cells.append(RawOCRCell(r, col_names[c], txt.strip(), float(conf), [x1, y1, x2, y2], strike))
        rows.append(row_cells)
    return rows


def cells_to_beacon_rows(table_rows: List[List[RawOCRCell]], skip_header_rows: int = 1) -> List[BeaconRow]:
    beacons: List[BeaconRow] = []
    for row in table_rows[skip_header_rows:]:
        by_col = {cell.col_name: cell for cell in row}
        stn, c1, c2 = by_col.get("STATION"), by_col.get("COL_1"), by_col.get("COL_2")
        brg, dst = by_col.get("BEARING"), by_col.get("DISTANCE")
        if not (stn and c1 and c2):
            continue
        if not (stn.raw_text.strip() or c1.raw_text.strip() or c2.raw_text.strip()):
            continue
        beacons.append(BeaconRow(
            row_idx=len(beacons),
            station_id=stn.raw_text,
            raw_col_1=c1.raw_text,
            raw_col_2=c2.raw_text,
            raw_bearing_to_next=brg.raw_text if brg and brg.raw_text else None,
            raw_dist_to_next=dst.raw_text if dst and dst.raw_text else None,
            ocr_confidence=min(cell.confidence for cell in row),
            has_strikethrough=any(cell.has_strikethrough for cell in row),
        ))
    return beacons


def clean_cadastral_coord_text(raw: str) -> str:
    """Normalize OCR output for Kenyan coordinate columns (strip spaces, fix digit lookalikes)."""
    s = raw.strip().replace(" ", "").replace(",", "")
    if not s:
        return ""
    trans = str.maketrans({
        "O": "0", "o": "0", "D": "0", "Q": "0",
        "I": "1", "l": "1",
        "S": "5", "s": "5",
        "B": "8",
    })
    s = s.translate(trans)
    s = re.sub(r"[^0-9.\-+]", "", s)
    sign = "-" if s.startswith("-") else ("+" if s.startswith("+") else "")
    digits = re.sub(r"[\-+]", "", s)
    return f"{sign}{digits}" if re.search(r"\d", digits) else ""


def clean_cadastral_station_text(raw: str) -> str:
    """Normalize station IDs (strip punctuation, fix cursive '9' misread as J/q/g/y)."""
    s = re.sub(r"[^0-9A-Za-z]", "", raw.strip())
    if re.match(r"^[Jjqgy](\d{2,3}[a-zA-Z]?)$", s):
        return "9" + s[1:]
    return s


def get_available_ocr_engine() -> Tuple[str, Optional[Callable[[np.ndarray], Tuple[str, float]]]]:
    """Auto-detect an installed local OCR backend using fast padded single-line recognition."""
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore

        engine = RapidOCR()

        def rapid_reader(cell_bgr: np.ndarray) -> Tuple[str, float]:
            if cell_bgr.size == 0 or cell_bgr.shape[0] < 4 or cell_bgr.shape[1] < 4:
                return "", 0.0
            up = cv2.resize(cell_bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            padded = cv2.copyMakeBorder(up, 10, 10, 14, 14, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            try:
                res, _ = engine(padded, use_det=False, use_cls=False, use_rec=True)
            except TypeError:
                res, _ = engine(padded)
            if not res:
                return "", 0.0
            texts: List[str] = []
            confs: List[float] = []
            for item in res:
                if len(item) >= 3:
                    texts.append(str(item[1]).strip())
                    confs.append(float(item[2]))
                elif len(item) == 2:
                    texts.append(str(item[0]).strip())
                    confs.append(float(item[1]))
            return " ".join(t for t in texts if t), (min(confs) if confs else 0.0)

        return "RapidOCR (Fast Line-Rec)", rapid_reader
    except Exception:
        pass

    try:
        from paddleocr import PaddleOCR  # type: ignore

        engine = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)

        def paddle_reader(cell_bgr: np.ndarray) -> Tuple[str, float]:
            if cell_bgr.size == 0:
                return "", 0.0
            res = engine.ocr(cell_bgr, det=False, cls=False)
            if not res or not res[0]:
                return "", 0.0
            texts = [str(line[0]).strip() for line in res[0]]
            confs = [float(line[1]) for line in res[0]]
            return " ".join(texts), (min(confs) if confs else 0.0)

        return "PaddleOCR (Fast Line-Rec)", paddle_reader
    except Exception:
        pass

    try:
        import pytesseract  # type: ignore

        def tess_reader(cell_bgr: np.ndarray) -> Tuple[str, float]:
            if cell_bgr.size == 0:
                return "", 0.0
            gray = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2GRAY)
            txt = pytesseract.image_to_string(gray, config="--psm 7").strip()
            return txt, (0.88 if txt else 0.0)

        return "Tesseract OCR", tess_reader
    except Exception:
        return "None (install rapidocr-onnxruntime)", None


def extract_block_to_beacons(
    block: TableBlock,
    ocr_fn: Callable[[np.ndarray], Tuple[str, float]],
    pad_x: int = 3,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[List[str], List[BeaconRow]]:
    """Rectify a TableBlock, slice rows with vertical padding, filter header noise,
    and return (column_labels, list_of_BeaconRows).
    """
    rect = rectify_table_block(block.crop_bgr)
    header_y, col_edges, subcol_pairs = detect_vertical_columns(rect)
    row_spans = segment_rows_by_ink_projection(rect, header_y, col_edges)

    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    _, v_lines = extract_ruling_lines(gray, horiz_div=8, vert_div=8)
    v_mask = cv2.dilate(v_lines, np.ones((3, 3), np.uint8), iterations=1)
    clean_bgr = rect.copy()
    clean_bgr[v_mask > 0] = (255, 255, 255)

    n_cols = len(col_edges) - 1
    active_cols = min(n_cols, 3) if n_cols == 4 else min(n_cols, 5)
    headers = [f"COL_{c}" for c in range(active_cols)]

    total_rows = len(row_spans)
    beacons: List[BeaconRow] = []

    for r_idx, (y1, y2, _) in enumerate(row_spans):
        ry1 = max(header_y + 1, y1 - 3)
        ry2 = min(h, y2 + 3)
        raw_row: List[RawOCRCell] = []
        for c in range(active_cols):
            x1 = max(0, col_edges[c] + pad_x)
            x2 = min(w, col_edges[c + 1] - pad_x)
            if x2 <= x1 + 2 or ry2 <= ry1 + 2:
                raw_row.append(RawOCRCell(r_idx, headers[c], "", 0.0, [x1, ry1, x2, ry2], False))
                continue
            txt, conf = ocr_fn(clean_bgr[ry1:ry2, x1:x2])
            strike = detect_strikethrough(gray[ry1:ry2, x1:x2])
            raw_row.append(RawOCRCell(r_idx, headers[c], txt.strip(), float(conf), [x1, ry1, x2, ry2], strike))

        merged = merge_metric_subcolumns(raw_row, subcol_pairs)
        if len(merged) >= 3:
            joined_lower = " ".join(m.raw_text.lower() for m in merged[:3])
            if any(word in joined_lower for word in HEADER_NOISE_WORDS):
                continue

            stn_txt = clean_cadastral_station_text(merged[0].raw_text)
            c1_txt = clean_cadastral_coord_text(merged[1].raw_text)
            c2_txt = clean_cadastral_coord_text(merged[2].raw_text)
            if stn_txt or c1_txt or c2_txt:
                brg_txt = merged[3].raw_text.strip() if len(merged) >= 5 and merged[3].raw_text.strip() else None
                dst_txt = merged[4].raw_text.strip() if len(merged) >= 5 and merged[4].raw_text.strip() else None
                beacons.append(
                    BeaconRow(
                        row_idx=len(beacons),
                        station_id=stn_txt or f"STN_{len(beacons) + 1}",
                        raw_col_1=c1_txt,
                        raw_col_2=c2_txt,
                        raw_bearing_to_next=brg_txt,
                        raw_dist_to_next=dst_txt,
                        ocr_confidence=min(cell.confidence for cell in merged[:3]),
                        has_strikethrough=any(cell.has_strikethrough for cell in merged[:3]),
                    )
                )

        if progress_cb is not None:
            preview = f"{beacons[-1].station_id}: {beacons[-1].raw_col_1} | {beacons[-1].raw_col_2}" if beacons else "scanning..."
            progress_cb(r_idx + 1, total_rows, preview)

    return headers, beacons


def run_layout_diagnostic(image_path: str) -> None:
    """Detect all table blocks on a full F/R scan, rectify each, and save overlay images."""
    sheet = cv2.imread(image_path)
    if sheet is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    deskewed, blocks = detect_table_blocks(sheet)
    vis_sheet = deskewed.copy()
    print(f"Detected {len(blocks)} tabular block(s) on '{os.path.basename(image_path)}':")

    for blk in blocks:
        x1, y1, x2, y2 = blk.bbox
        rect = rectify_table_block(blk.crop_bgr)
        hdr_y, col_edges, subcols = detect_vertical_columns(rect)
        row_spans = segment_rows_by_ink_projection(rect, hdr_y, col_edges)

        print(
            f"  [Block {blk.block_id}] bbox=({x1},{y1},{x2},{y2}) | "
            f"Cols={len(col_edges)-1} (Subcols={subcols}) | Rows={len(row_spans)}"
        )
        cv2.rectangle(vis_sheet, (x1, y1), (x2, y2), (0, 180, 0), 3)
        cv2.putText(vis_sheet, f"BLOCK {blk.block_id}", (x1 + 6, max(24, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 140, 0), 2, cv2.LINE_AA)

        vis_blk = rect.copy()
        if hdr_y > 0:
            cv2.line(vis_blk, (0, hdr_y), (vis_blk.shape[1], hdr_y), (255, 0, 0), 2)
        for cx in col_edges:
            cv2.line(vis_blk, (cx, 0), (cx, vis_blk.shape[0]), (0, 200, 0), 1)
        for ry1, ry2, grp in row_spans:
            cv2.rectangle(vis_blk, (2, ry1), (vis_blk.shape[1] - 2, ry2),
                          (0, 140, 255) if grp % 2 == 0 else (200, 80, 0), 1)
        cv2.imwrite(f"debug_block_{blk.block_id}_segmented.png", vis_blk)

    cv2.imwrite("debug_sheet_blocks.png", vis_sheet)
    print("Saved 'debug_sheet_blocks.png' and 'debug_block_*_segmented.png'.")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "189_81.jpg.jpeg"
    run_layout_diagnostic(target)