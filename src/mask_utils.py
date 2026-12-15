from typing import List, Optional, Tuple
import cv2
import numpy as np
from shapely.geometry import Polygon


def mask_to_polygon(
    mask: np.ndarray,
    eps_frac: float = 0.015,
    min_area: float = 16.0,
) -> Optional[List[List[float]]]:
    """Convert a binary instance mask (H, W) into a clean 4..12 vertex polygon."""
    m = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    if area < min_area:
        return None

    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, eps_frac * peri, True)
    pts = approx.reshape(-1, 2).astype(float)

    # Check if 4-point quad captures almost the whole contour (solar modules are quads)
    if len(pts) != 4:
        hull = cv2.convexHull(cnt)
        # Try binary search for eps that yields 4 vertices
        lo, hi = 0.005, 0.12
        best4 = None
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            cand = cv2.approxPolyDP(hull, mid * cv2.arcLength(hull, True), True)
            if len(cand) == 4:
                best4 = cand.reshape(-1, 2).astype(float)
                break
            elif len(cand) > 4:
                lo = mid
            else:
                hi = mid
        if best4 is not None:
            p4 = Polygon(best4)
            pc = Polygon(cnt.reshape(-1, 2))
            if not p4.is_valid:
                p4 = p4.buffer(0)
            if not pc.is_valid:
                pc = pc.buffer(0)
            if p4.area > 0 and pc.area > 0:
                iou = p4.intersection(pc).area / p4.union(pc).area
                if iou >= 0.96:
                    pts = best4

    if len(pts) < 3:
        rect = cv2.minAreaRect(cnt)
        pts = cv2.boxPoints(rect).astype(float)

    if len(pts) > 50:
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        pts = approx.reshape(-1, 2).astype(float)

    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.area < min_area:
        rect = cv2.minAreaRect(cnt)
        pts = cv2.boxPoints(rect).astype(float)

    return [[round(float(x), 1), round(float(y), 1)] for x, y in pts]


def foreground_fraction(pts: List[List[float]], fg_mask: np.ndarray) -> float:
    """Compute fraction of polygon area covered by non-black foreground mask."""
    h, w = fg_mask.shape[:2]
    arr = np.asarray(pts, dtype=np.int32)
    if len(arr) == 2:
        x0, y0 = min(arr[0, 0], arr[1, 0]), min(arr[0, 1], arr[1, 1])
        x1, y1 = max(arr[0, 0], arr[1, 0]), max(arr[0, 1], arr[1, 1])
        x0c, y0c = max(0, x0), max(0, y0)
        x1c, y1c = min(w, x1), min(h, y1)
        if x1c <= x0c or y1c <= y0c:
            return 0.0
        area = max(1, (x1 - x0) * (y1 - y0))
        return float(fg_mask[y0c:y1c, x0c:x1c].sum()) / float(area)

    x0 = max(0, int(arr[:, 0].min()))
    y0 = max(0, int(arr[:, 1].min()))
    x1 = min(w, int(arr[:, 0].max()) + 1)
    y1 = min(h, int(arr[:, 1].max()) + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    sub_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    shifted = arr - np.array([[x0, y0]], dtype=np.int32)
    cv2.fillPoly(sub_mask, [shifted], 1)
    tot = float(sub_mask.sum())
    if tot <= 0:
        return 0.0
    inter = float(np.logical_and(sub_mask > 0, fg_mask[y0:y1, x0:x1]).sum())
    return inter / tot
