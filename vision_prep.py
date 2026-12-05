"""vision_prep.py - Image preprocessing, red-stamp removal, deskewing, and line extraction."""
from __future__ import annotations

import hashlib
from typing import List, Tuple

import cv2
import numpy as np


def compute_sha256(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def suppress_red_stamps(bgr_img: np.ndarray) -> np.ndarray:
    """Remove red cancellation/check ink stamps in HSV space while preserving black text."""
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    mask_low = cv2.inRange(hsv, np.array([0, 65, 50]), np.array([12, 255, 255]))
    mask_high = cv2.inRange(hsv, np.array([168, 65, 50]), np.array([180, 255, 255]))
    red_mask = cv2.dilate(cv2.bitwise_or(mask_low, mask_high), np.ones((3, 3), np.uint8), iterations=1)
    return cv2.inpaint(bgr_img, red_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)


def enhance_contrast_clahe(bgr_img: np.ndarray) -> np.ndarray:
    """Normalize uneven illumination on yellowed paper or faded diazo scans."""
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_norm = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 16)).apply(l_chan)
    return cv2.cvtColor(cv2.merge((l_norm, a_chan, b_chan)), cv2.COLOR_LAB2BGR)


def deskew_sheet(bgr_img: np.ndarray, max_skew_deg: float = 8.0) -> Tuple[np.ndarray, float]:
    """Estimate global scan rotation from horizontal table lines and rotate upright."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    h, w = gray.shape
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, 120, minLineLength=max(80, w // 10), maxLineGap=15)
    if lines is None:
        return bgr_img, 0.0

    angles: List[float] = []
    for ln in lines.reshape(-1, 4):
        x1, y1, x2, y2 = int(ln[0]), int(ln[1]), int(ln[2]), int(ln[3])
        dx, dy = x2 - x1, y2 - y1
        if abs(dx) > abs(dy) * 3:
            ang = float(np.degrees(np.arctan2(dy, dx)))
            if abs(ang) <= max_skew_deg:
                angles.append(ang)

    if not angles or abs(float(np.median(angles))) < 0.08:
        return bgr_img, 0.0

    med_ang = float(np.median(angles))
    rot_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), med_ang, 1.0)
    deskewed = cv2.warpAffine(bgr_img, rot_m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return deskewed, round(med_ang, 3)


def extract_ruling_lines(
    gray_img: np.ndarray, horiz_div: int = 18, vert_div: int = 18
) -> Tuple[np.ndarray, np.ndarray]:
    """Isolate horizontal and vertical table lines with 5 px wave/skew tolerance."""
    block_size = max(21, (min(gray_img.shape) // 40) | 1)
    binary_inv = cv2.adaptiveThreshold(
        gray_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, 12
    )
    h, w = binary_inv.shape
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(18, w // horiz_div), 1))
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(18, h // vert_div)))

    horiz_tol = cv2.dilate(binary_inv, np.ones((5, 1), np.uint8), iterations=1)
    vert_tol = cv2.dilate(binary_inv, np.ones((1, 5), np.uint8), iterations=1)
    return (
        cv2.morphologyEx(horiz_tol, cv2.MORPH_OPEN, horiz_kernel),
        cv2.morphologyEx(vert_tol, cv2.MORPH_OPEN, vert_kernel),
    )


def find_1d_peaks(profile: np.ndarray, min_dist: int, rel_thresh: float = 0.35) -> List[int]:
    if profile.size == 0 or np.max(profile) <= 0:
        return []
    above = np.where(profile >= float(np.max(profile)) * rel_thresh)[0]
    if above.size == 0:
        return []
    splits = np.where(np.diff(above) > max(2, min_dist // 2))[0] + 1
    peaks: List[int] = []
    for cl in np.split(above, splits):
        best = int(cl[np.argmax(profile[cl])])
        if not peaks or (best - peaks[-1]) >= min_dist:
            peaks.append(best)
        elif profile[best] > profile[peaks[-1]]:
            peaks[-1] = best
    return peaks


def detect_strikethrough(cell_gray: np.ndarray) -> bool:
    h, w = cell_gray.shape
    if h < 10 or w < 12:
        return False
    _, inv = cv2.threshold(cell_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mid = inv[int(h * 0.35) : int(h * 0.65), :]
    return bool(np.max(np.mean(mid > 0, axis=1)) > 0.90)