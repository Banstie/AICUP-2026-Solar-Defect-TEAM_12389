import collections
import math
from typing import Dict, List, Optional, Tuple
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

CLASSES = ("solar_panel", "hotspot", "crack")
ANOMALY = ("hotspot", "crack")


def points_to_polygon(points) -> Optional[Polygon]:
    """Convert submission/labelme points to a valid Shapely polygon (or None if invalid/zero-area)."""
    if not isinstance(points, (list, tuple)) or len(points) < 2 or len(points) > 100:
        return None
    if len(points) == 2:
        (x0, y0), (x1, y1) = points[0], points[1]
        poly = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    else:
        poly = Polygon(points)
        if not poly.is_valid:
            poly = poly.buffer(0)
    if poly.is_empty or poly.area <= 0:
        return None
    return poly


def polygon_iou(a: Polygon, b: Polygon) -> Tuple[float, float]:
    """Return (iou, inter_area) between two valid polygons."""
    if not a.intersects(b):
        return 0.0, 0.0
    inter = a.intersection(b).area
    if inter <= 0.0:
        return 0.0, 0.0
    union = a.area + b.area - inter
    if union <= 0.0:
        return 0.0, 0.0
    return inter / union, inter


def evaluate_tiou(
    gt_by_image: Dict[str, List[dict]],
    pred_by_image: Dict[str, List[dict]],
) -> dict:
    """Exact implementation of AI CUP 2026 F1_TIoU (Section 5 of evaluation kit README)."""
    all_images = sorted(set(gt_by_image.keys()) | set(pred_by_image.keys()))
    r_sums = {c: 0.0 for c in CLASSES}
    s_sums = {c: 0.0 for c in CLASSES}
    gt_counts = {c: 0 for c in CLASSES}
    pred_counts = {c: 0 for c in CLASSES}

    for img_id in all_images:
        gts = gt_by_image.get(img_id, [])
        preds = pred_by_image.get(img_id, [])

        for c in CLASSES:
            gt_objs = [o for o in gts if o.get("label") == c]
            pred_objs = [o for o in preds if o.get("label") == c]
            gt_counts[c] += len(gt_objs)
            pred_counts[c] += len(pred_objs)
            if not gt_objs or not pred_objs:
                continue

            gt_polys = [points_to_polygon(o.get("points")) for o in gt_objs]
            pred_polys = [points_to_polygon(o.get("points")) for o in pred_objs]

            # Precompute bounding boxes for fast intersection pruning
            gt_bounds = [gp.bounds if gp is not None else None for gp in gt_polys]
            pred_bounds = [pp.bounds if pp is not None else None for pp in pred_polys]

            # Pairwise intersection & IoU matrix for valid polygons
            inter_mat = [[0.0] * len(pred_polys) for _ in range(len(gt_polys))]
            iou_mat = [[0.0] * len(pred_polys) for _ in range(len(gt_polys))]
            for gi, gp in enumerate(gt_polys):
                if gp is None:
                    continue
                gx0, gy0, gx1, gy1 = gt_bounds[gi]
                for pi, pp in enumerate(pred_polys):
                    if pp is None:
                        continue
                    px0, py0, px1, py1 = pred_bounds[pi]
                    if px1 <= gx0 or gx1 <= px0 or py1 <= gy0 or gy1 <= py0:
                        continue
                    iou, inter = polygon_iou(gp, pp)
                    inter_mat[gi][pi] = inter
                    iou_mat[gi][pi] = iou

            # 1. Recall r(g)
            for gi, gp in enumerate(gt_polys):
                if gp is None:
                    continue
                best_pi = -1
                best_inter = 0.0
                for pi in range(len(pred_polys)):
                    inter = inter_mat[gi][pi]
                    if inter > best_inter:
                        best_inter = inter
                        best_pi = pi
                if best_pi >= 0:
                    r_sums[c] += iou_mat[gi][best_pi] * (best_inter / gp.area)

            # 2. Precision s(p) + 3. Duplicate filtering
            best_for_gt: Dict[int, Tuple[float, int]] = {}  # gi -> (best_s, best_pi)
            for pi, pp in enumerate(pred_polys):
                if pp is None:
                    continue
                best_gi = -1
                best_inter = 0.0
                for gi in range(len(gt_polys)):
                    inter = inter_mat[gi][pi]
                    if inter > best_inter:
                        best_inter = inter
                        best_gi = gi
                if best_gi < 0:
                    continue
                gp = gt_polys[best_gi]
                other_gts = [
                    gt_polys[k]
                    for k in range(len(gt_polys))
                    if k != best_gi and inter_mat[k][pi] > 0.0
                ]
                if other_gts:
                    other_union = unary_union(other_gts) if len(other_gts) > 1 else other_gts[0]
                    other_area = pp.intersection(other_union).difference(gp).area
                    o_frac = other_area / pp.area
                else:
                    o_frac = 0.0
                s_val = iou_mat[best_gi][pi] * max(0.0, 1.0 - o_frac)
                prev = best_for_gt.get(best_gi)
                if prev is None or s_val > prev[0]:
                    best_for_gt[best_gi] = (s_val, pi)

            for s_val, _ in best_for_gt.values():
                s_sums[c] += s_val

    details = {}
    active_f1s = []
    for c in CLASSES:
        gc = gt_counts[c]
        pc = pred_counts[c]
        rc = r_sums[c] / gc if gc > 0 else 0.0
        prc = s_sums[c] / pc if pc > 0 else 0.0
        f1 = (2.0 * rc * prc / (rc + prc)) if (rc + prc) > 0 else 0.0
        details[f"R_{c}"] = rc
        details[f"P_{c}"] = prc
        details[f"TIoU_{c}"] = f1
        details[f"gt_{c}"] = gc
        details[f"pred_{c}"] = pc
        if gc > 0 or pc > 0:
            active_f1s.append(f1)

    f1_tiou = sum(active_f1s) / len(active_f1s) if active_f1s else 0.0
    details["F1_TIoU"] = f1_tiou
    return details


def match_anomalies(
    gt_by_image: Dict[str, List[dict]],
    pred_by_image: Dict[str, List[dict]],
    iou_thresh: float = 0.5,
) -> List[Tuple[str, str, dict, Optional[dict], float]]:
    """Greedy 1-to-1 matching (Section 6) per image & anomaly class.
    Returns list of (img_id, label, gt_obj, matched_pred_obj_or_None, iou).
    """
    results = []
    for img_id in sorted(gt_by_image.keys()):
        gts = gt_by_image.get(img_id, [])
        preds = pred_by_image.get(img_id, [])
        for c in ANOMALY:
            gt_objs = [o for o in gts if o.get("label") == c]
            pred_objs = [o for o in preds if o.get("label") == c]
            gt_polys = [points_to_polygon(o.get("points")) for o in gt_objs]
            pred_polys = [points_to_polygon(o.get("points")) for o in pred_objs]

            pairs = []
            for gi, gp in enumerate(gt_polys):
                if gp is None:
                    continue
                for pi, pp in enumerate(pred_polys):
                    if pp is None:
                        continue
                    iou, _ = polygon_iou(gp, pp)
                    if iou >= iou_thresh:
                        pairs.append((-iou, gi, pi, iou))
            pairs.sort()

            used_g, used_p = set(), set()
            matched_pred = {}
            matched_iou = {}
            for _, gi, pi, iou in pairs:
                if gi not in used_g and pi not in used_p:
                    used_g.add(gi)
                    used_p.add(pi)
                    matched_pred[gi] = pred_objs[pi]
                    matched_iou[gi] = iou

            for gi, gobj in enumerate(gt_objs):
                results.append((img_id, c, gobj, matched_pred.get(gi), matched_iou.get(gi, 0.0)))
    return results
