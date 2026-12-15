from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from src.mask_utils import mask_to_polygon
from src.metrics import points_to_polygon, polygon_iou


def solid_foreground_mask(img_bgr: np.ndarray, thr: int = 6, min_comp_area: int = 64) -> np.ndarray:
    """Compute filled non-black foreground mask for de-identified solar imagery."""
    m = (img_bgr.max(axis=2) > thr).astype(np.uint8)
    k3 = np.ones((3, 3), dtype=np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k3)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    for c in cnts:
        if cv2.contourArea(c) >= min_comp_area:
            cv2.drawContours(out, [c], -1, 1, thickness=-1)
    return out > 0


def _rasterize_pts(pts: List[List[float]], h: int, w: int) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float32)
    m = np.zeros((h, w), dtype=np.uint8)
    if len(arr) == 2:
        x0 = max(0, int(round(min(arr[0, 0], arr[1, 0]))))
        y0 = max(0, int(round(min(arr[0, 1], arr[1, 1]))))
        x1 = min(w, int(round(max(arr[0, 0], arr[1, 0]))))
        y1 = min(h, int(round(max(arr[0, 1], arr[1, 1]))))
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] = 1
    elif len(arr) >= 3:
        cv2.fillPoly(m, [np.round(arr).astype(np.int32)], 1)
    return m > 0


def snap_objs_to_foreground(
    objs: List[dict],
    fg_solid: np.ndarray,
    dilate_px: int = 0,
    min_keep_ratio: float = 0.65,
    expand_px: int = 3,
) -> List[dict]:
    """Trim predicted module polygons cleanly to the de-identified non-black foreground and expand tight edges."""
    h, w = fg_solid.shape[:2]
    if dilate_px > 0:
        k = np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), dtype=np.uint8)
        fg_use = cv2.dilate(fg_solid.astype(np.uint8), k) > 0
    else:
        fg_use = fg_solid

    snapped = []
    for o in objs:
        pmask = _rasterize_pts(o["points"], h, w)
        area_orig = int(pmask.sum())
        if area_orig == 0:
            continue
        inter = pmask & fg_use
        area_inter = int(inter.sum())
        if area_inter >= area_orig * min_keep_ratio and area_inter < area_orig * 0.995:
            new_pts = mask_to_polygon(inter.astype(np.uint8))
            if new_pts is not None:
                o2 = dict(o)
                o2["points"] = new_pts
                snapped.append(o2)
                continue
        snapped.append(o)
    if expand_px > 0 and snapped:
        snapped = expand_objs_into_fg(snapped, fg_solid, max_px=expand_px)
    return snapped


def expand_objs_into_fg(
    objs: List[dict],
    fg_solid: np.ndarray,
    max_px: int = 2,
) -> List[dict]:
    """Expand predicted polygons up to max_px into uncovered non-black foreground without merging neighbors."""
    if max_px <= 0 or not objs:
        return objs
    h, w = fg_solid.shape[:2]
    id_map = np.zeros((h, w), dtype=np.int32)
    bboxes = []
    for idx, o in enumerate(objs, start=1):
        arr = np.asarray(o["points"], dtype=np.float32)
        if len(arr) == 2:
            x0 = max(0, int(round(min(arr[0, 0], arr[1, 0]))))
            y0 = max(0, int(round(min(arr[0, 1], arr[1, 1]))))
            x1 = min(w, int(round(max(arr[0, 0], arr[1, 0]))))
            y1 = min(h, int(round(max(arr[0, 1], arr[1, 1]))))
            if x1 > x0 and y1 > y0:
                id_map[y0:y1, x0:x1] = idx
                bboxes.append((x0, y0, x1 - 1, y1 - 1))
            else:
                bboxes.append(None)
        elif len(arr) >= 3:
            ipts = np.round(arr).astype(np.int32).reshape(-1, 2)
            cv2.fillPoly(id_map, [ipts], idx)
            x0, y0 = np.maximum(ipts.min(axis=0), 0)
            x1, y1 = np.minimum(ipts.max(axis=0), [w - 1, h - 1])
            bboxes.append((int(x0), int(y0), int(x1), int(y1)))
        else:
            bboxes.append(None)

    if not (fg_solid & (id_map == 0)).any():
        return objs

    cur = id_map.copy()
    for _ in range(max_px):
        avail = fg_solid & (cur == 0)
        if not avail.any():
            break
        cand = np.zeros_like(cur)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ys0, ys1 = max(0, -dy), h - max(0, dy)
            xs0, xs1 = max(0, -dx), w - max(0, dx)
            yd0, yd1 = max(0, dy), h - max(0, -dy)
            xd0, xd1 = max(0, dx), w - max(0, -dx)
            nbr = cur[ys0:ys1, xs0:xs1]
            dst = cand[yd0:yd1, xd0:xd1]
            m = (dst == 0) & (nbr > 0)
            dst[m] = nbr[m]
        fill_m = avail & (cand > 0)
        if not fill_m.any():
            break
        cur[fill_m] = cand[fill_m]

    out = []
    pad = max_px + 2
    for idx, (o, bb) in enumerate(zip(objs, bboxes), start=1):
        if bb is None:
            out.append(o)
            continue
        x0 = max(0, bb[0] - pad)
        y0 = max(0, bb[1] - pad)
        x1 = min(w, bb[2] + pad + 1)
        y1 = min(h, bb[3] + pad + 1)
        sub_cur = (cur[y0:y1, x0:x1] == idx)
        sub_orig = (id_map[y0:y1, x0:x1] == idx)
        if int(sub_cur.sum()) > int(sub_orig.sum()):
            new_pts = mask_to_polygon(sub_cur.astype(np.uint8))
            if new_pts is not None:
                o2 = dict(o)
                o2["points"] = [[round(float(px) + x0, 1), round(float(py) + y0, 1)] for px, py in new_pts]
                out.append(o2)
                continue
        out.append(o)
    return out


def rescue_missing_panels(
    objs: List[dict],
    fg_solid: np.ndarray,
    min_area_px: int = 180,
    rel_med_frac: float = 0.25,
    min_rect_ratio: float = 0.58,
    max_exist_iou: float = 0.25,
) -> List[dict]:
    """Recover missed solar_panel modules from uncovered solid non-black regions."""
    h, w = fg_solid.shape[:2]
    pred_union = np.zeros((h, w), dtype=bool)
    exist_polys = []
    panel_areas = []

    for o in objs:
        m = _rasterize_pts(o["points"], h, w)
        pred_union |= m
        p = points_to_polygon(o["points"])
        if p is not None:
            exist_polys.append(p)
            panel_areas.append(p.area)

    uncovered = (fg_solid & (~pred_union)).astype(np.uint8)
    k3 = np.ones((3, 3), dtype=np.uint8)
    uncovered = cv2.morphologyEx(uncovered, cv2.MORPH_OPEN, k3)

    med_area = float(np.median(panel_areas)) if panel_areas else 0.0
    area_thr = max(float(min_area_px), rel_med_frac * med_area) if med_area > 0 else float(min_area_px)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(uncovered, connectivity=8)
    rescued = list(objs)
    for lid in range(1, num_labels):
        area = float(stats[lid, cv2.CC_STAT_AREA])
        if area < area_thr:
            continue
        comp_mask = (labels == lid).astype(np.uint8)
        cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        rect_area = max(1.0, rw * rh)
        if area / rect_area < min_rect_ratio:
            continue

        pts = mask_to_polygon(comp_mask)
        if pts is None:
            continue
        poly = points_to_polygon(pts)
        if poly is None:
            continue
        if any(polygon_iou(poly, ep)[0] >= max_exist_iou for ep in exist_polys):
            continue

        rescued.append({
            "label": "solar_panel",
            "points": pts,
            "conf": 0.99,
            "fg_frac": 1.0,
            "rescued": True,
        })
        exist_polys.append(poly)
    return rescued
