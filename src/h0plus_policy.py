"""Portable Clean-3ch FP32-Polish H0+, safe_1to1 fallback swap, EO1536 pure swap, and morph relabeling."""

from __future__ import annotations

import collections
import copy
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon

from src.ir_clean_3ch import ir_to_clean_3ch
from src.ir_preprocess import nonblack_mask
from src.mask_rescue import rescue_missing_panels, snap_objs_to_foreground, solid_foreground_mask
from src.mask_utils import foreground_fraction, mask_to_polygon
from src.metrics import points_to_polygon, polygon_iou
from src.stage3_meta import merge_same_mod_proposals


def to_valid_poly(pts) -> Optional[Polygon]:
    arr = np.asarray(pts, dtype=np.float32)
    if len(arr) < 3:
        if len(arr) == 2:
            x0, y0 = float(min(arr[0, 0], arr[1, 0])), float(min(arr[0, 1], arr[1, 1]))
            x1, y1 = float(max(arr[0, 0], arr[1, 0])), float(max(arr[0, 1], arr[1, 1]))
            arr = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
        else:
            return None
    poly = Polygon(arr)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.area <= 0:
        return None
    return poly


def poly_iou_fast(p1: Optional[Polygon], p2: Optional[Polygon]) -> float:
    if p1 is None or p2 is None or p1.area <= 0 or p2.area <= 0:
        return 0.0
    b1, b2 = p1.bounds, p2.bounds
    if b1[2] <= b2[0] or b1[0] >= b2[2] or b1[3] <= b2[1] or b1[1] >= b2[3]:
        return 0.0
    inter = p1.intersection(p2).area
    if inter <= 0.0:
        return 0.0
    return float(inter / max(p1.area + p2.area - inter, 1e-9))


def max_pairwise_io_min(objs: List[dict]) -> float:
    polys = []
    for o in objs:
        p = to_valid_poly(o["points"])
        if p is not None:
            polys.append((p, p.bounds, float(p.area)))
    max_val = 0.0
    for i in range(len(polys)):
        pi, bi, ai = polys[i]
        for j in range(i + 1, len(polys)):
            pj, bj, aj = polys[j]
            if bi[2] <= bj[0] or bi[0] >= bj[2] or bi[3] <= bj[1] or bi[1] >= bj[3]:
                continue
            inter = pi.intersection(pj).area
            if inter > 0.0:
                v = float(inter / max(min(ai, aj), 1e-9))
                if v > max_val:
                    max_val = v
    return max_val


def match_1to1_polys(objs_a: List[dict], objs_b: List[dict], iou_thr: float = 0.5) -> Tuple[dict, dict]:
    pa = [points_to_polygon(o["points"]) for o in objs_a]
    pb = [points_to_polygon(o["points"]) for o in objs_b]
    pairs = []
    for i, a in enumerate(pa):
        if a is None:
            continue
        for j, b in enumerate(pb):
            if b is None:
                continue
            iou, _ = polygon_iou(a, b)
            if iou >= iou_thr:
                pairs.append((-iou, i, j))
    pairs.sort()
    ua, ub = set(), set()
    a2b, b2a = {}, {}
    for _, i, j in pairs:
        if i not in ua and j not in ub:
            ua.add(i)
            ub.add(j)
            a2b[i] = j
            b2a[j] = i
    return a2b, b2a


def apply_morph_relabel(
    base: dict,
    scores: dict,
    props_polys: dict,
    base_polys: dict,
    domains: dict,
    cutoff: float,
    rounded_thr: float,
    reason: str,
    scope: str = "all",
):
    flips = {}
    tally = collections.defaultdict(collections.Counter)
    morph_tally = collections.defaultdict(collections.Counter)

    for k in sorted(scores.keys()):
        dom = domains[k]
        if scope != "all" and dom != scope:
            continue
        pp = props_polys[k]
        bp = base_polys[k]
        cands = [i for i, sc in scores[k].items() if float(sc[0]) >= cutoff]
        tally[dom]["selected_proposals"] += len(cands)
        tally[dom]["rounding_band"] += sum(float(rounded_thr) <= float(sc[0]) < cutoff for sc in scores[k].values())

        hs = [i for i, o in enumerate(base[k]) if o["label"] == "hotspot"]
        normals = [i for i, o in enumerate(base[k]) if o["label"] == "solar_panel"]
        pairs = []
        eligible_new = 0
        for i in cands:
            p = pp[i]
            if p is None:
                tally[dom]["invalid_proposal"] += 1
                continue
            if any(bp[j] is not None and polygon_iou(p, bp[j])[0] >= 0.50 for j in hs):
                tally[dom]["overlaps_existing_G0_hotspot"] += 1
                continue
            eligible_new += 1
            for j in normals:
                q = bp[j]
                if q is not None:
                    iou, _ = polygon_iou(p, q)
                    if iou >= 0.50:
                        pairs.append((-iou, -float(scores[k][i][0]), i, j))
        used_i, used_j = set(), set()
        for _, _, i, j in sorted(pairs):
            if i in used_i or j in used_j:
                continue
            if any(bp[h] is not None and polygon_iou(bp[j], bp[h])[0] >= 0.50 for h in hs):
                continue
            if any(polygon_iou(bp[j], bp[h])[0] >= 0.50 for h in used_j):
                continue
            used_i.add(i)
            used_j.add(j)
            morph = ("small_peak", "stripe_partial", "whole_panel")[int(scores[k][i][1:4].argmax())]
            morph_tally[dom][morph] += 1
        if used_j:
            flips[k] = sorted(used_j)
        tally[dom]["flips"] += len(used_j)
        tally[dom]["unused_eligible"] += (eligible_new - len(used_i))

    sub = copy.deepcopy(base)
    dom_cnt = collections.Counter()
    for k, idxs in flips.items():
        for j in idxs:
            assert sub[k][j]["label"] == "solar_panel"
            sub[k][j]["label"] = "hotspot"
            sub[k][j]["reason"] = reason
            dom_cnt[domains[k]] += 1

    flipped_set = {(k, j) for k, js in flips.items() for j in js}
    return sub, dom_cnt, tally, morph_tally, flipped_set


def nms_panels(objs: List[dict], iou_thr: float = 0.65) -> List[dict]:
    items = [o for o in objs if o["label"] == "solar_panel" and float(o.get("conf", 0.0)) >= 0.35 and float(o.get("fg_frac", 1.0)) >= 0.35]
    items.sort(key=lambda x: -float(x.get("conf", 0.0)))
    kept = []
    for it in items:
        p = points_to_polygon(it["points"])
        if p is None:
            continue
        dup = False
        for k in kept:
            p2 = points_to_polygon(k["points"])
            iou, inter = polygon_iou(p, p2)
            if iou >= iou_thr or (min(p.area, p2.area) > 0 and inter / min(p.area, p2.area) >= 0.80):
                dup = True
                break
        if not dup:
            kept.append(it)
    return kept


def postprocess_panels_only(cracks: List[dict], panels: List[dict], im_raw: np.ndarray, cfg: dict) -> List[dict]:
    fg = solid_foreground_mask(im_raw)
    resc = bool(cfg.get("rescue_panels", True))
    snap_d = int(cfg.get("fg_snap_dilate", 0))
    exp_px = int(cfg.get("expand_px", 3))

    combined_for_rescue = [{"label": c["label"], "points": c["points"]} for c in cracks] + [
        {"label": "solar_panel", "points": p["points"]} for p in panels
    ]
    if resc:
        rescued = rescue_missing_panels(combined_for_rescue, fg, min_area_px=120, rel_med_frac=0.30, min_rect_ratio=0.55)
        panels_work = [{"label": "solar_panel", "points": x["points"]} for x in rescued if x["label"] == "solar_panel"]
    else:
        panels_work = [{"label": "solar_panel", "points": p["points"]} for p in panels]

    if snap_d >= 0:
        panels_work = snap_objs_to_foreground(panels_work, fg, dilate_px=snap_d, expand_px=exp_px)

    return [dict(c) for c in cracks] + panels_work


def apply_eo_pure_swap_1to1(
    eo_keys: List[str],
    base_eo: Dict[str, List[dict]],
    raw_1536: Dict[str, List[dict]],
    eo_imgs: Dict[str, np.ndarray],
    cfg: dict,
    rescue_panels: bool = False,
) -> Tuple[Dict[str, List[dict]], int, int]:
    cfg_use = dict(cfg)
    cfg_use["rescue_panels"] = bool(rescue_panels)
    out = {}
    swapped_cnt = 0
    total_panels = 0
    for k in eo_keys:
        im_raw = eo_imgs[k]
        v2_objs = base_eo[k]
        v2_cracks = [dict(o) for o in v2_objs if o["label"] == "crack"]
        v2_panels = [dict(o) for o in v2_objs if o["label"] == "solar_panel"]
        total_panels += len(v2_panels)

        p1536 = nms_panels(raw_1536.get(k, []), iou_thr=0.65)
        poly_v2 = [points_to_polygon(o["points"]) for o in v2_panels]
        poly_1536 = [points_to_polygon(o["points"]) for o in p1536]
        pairs = []
        for gi, gp in enumerate(poly_v2):
            if gp is None:
                continue
            for pi, pp in enumerate(poly_1536):
                if pp is None:
                    continue
                iou, _ = polygon_iou(gp, pp)
                if iou >= 0.50:
                    pairs.append((-iou, gi, pi))
        pairs.sort()
        ug, up = set(), set()
        swapped_panels = [dict(o) for o in v2_panels]
        for _, gi, pi in pairs:
            if gi not in ug and pi not in up:
                ug.add(gi)
                up.add(pi)
                swapped_panels[gi] = {"label": "solar_panel", "points": p1536[pi]["points"]}
                swapped_cnt += 1
        out[k] = postprocess_panels_only(v2_cracks, swapped_panels, im_raw, cfg_use)
    return out, swapped_cnt, total_panels


def predict_clean3ch_yolo(
    yolo_model,
    imgs_dict: Dict[str, np.ndarray],
    imgsz: int = 960,
    conf: float = 0.05,
    iou: float = 0.65,
    batch_size: int = 4,
    min_fg: float = 0.20,
    device: Optional[object] = None,
) -> Dict[str, List[dict]]:
    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"
    keys = sorted(imgs_dict.keys())
    names = yolo_model.names
    raw_out: Dict[str, List[dict]] = {}
    for st in range(0, len(keys), batch_size):
        ckeys = keys[st : st + batch_size]
        batch_c3 = [ir_to_clean_3ch(imgs_dict[k]) for k in ckeys]
        batch_fg = [nonblack_mask(imgs_dict[k], thr=10) for k in ckeys]
        preds = yolo_model.predict(
            source=batch_c3,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=500,
            retina_masks=True,
            augment=False,
            half=False,
            device=device,
            verbose=False,
        )
        for k, res, fg in zip(ckeys, preds, batch_fg):
            objs = []
            if res.boxes is not None and len(res.boxes) > 0:
                clss = res.boxes.cls.cpu().numpy().astype(int)
                confs = res.boxes.conf.cpu().numpy().astype(float)
                xyxys = res.boxes.xyxy.cpu().numpy().astype(float)
                masks = res.masks.data.cpu().numpy() if res.masks is not None else None
                for i in range(len(clss)):
                    lbl = names[int(clss[i])]
                    sc = float(confs[i])
                    pts = mask_to_polygon(masks[i]) if masks is not None else None
                    if pts is None:
                        x0, y0, x1, y1 = xyxys[i]
                        pts = [[round(float(x0), 1), round(float(y0), 1)], [round(float(x1), 1), round(float(y1), 1)]]
                    fg_f = foreground_fraction(pts, fg)
                    if fg_f < min_fg:
                        continue
                    objs.append({"label": lbl, "points": pts, "conf": round(sc, 5), "fg_frac": round(fg_f, 4)})
            raw_out[k] = merge_same_mod_proposals(objs, "hotspot")
    return raw_out


def filter_sliver_and_dup_objs(
    objs: List[dict],
    min_short: float = 10.0,
    min_area: float = 150.0,
    max_io_min: float = 0.55,
) -> Tuple[List[dict], dict]:
    candidates = []
    n_sliver = 0
    for o in objs:
        arr = np.asarray(o.get("points", []), dtype=np.float32)
        if len(arr) < 3:
            n_sliver += 1
            continue
        area = float(abs(cv2.contourArea(arr)))
        (_, _), (w, h), _ = cv2.minAreaRect(arr)
        short = float(min(w, h))
        if short < min_short or area < min_area:
            n_sliver += 1
            continue
        poly = to_valid_poly(arr)
        if poly is None:
            n_sliver += 1
            continue
        conf = float(o.get("conf", max(float(o.get("conf_anom", 0.0)), float(o.get("conf_panel", 0.0)))))
        candidates.append((conf, area, poly, poly.bounds, o))

    candidates.sort(key=lambda t: (-t[0], -t[1]))

    kept_objs: List[dict] = []
    kept_polys: List[Tuple[Polygon, Tuple[float, float, float, float], float]] = []
    n_dup = 0
    for conf, area, poly, bb, o in candidates:
        is_dup = False
        for kpoly, kbb, karea in kept_polys:
            if bb[2] <= kbb[0] or bb[0] >= kbb[2] or bb[3] <= kbb[1] or bb[1] >= kbb[3]:
                continue
            inter_area = poly.intersection(kpoly).area
            if inter_area / max(min(area, karea), 1e-6) >= max_io_min:
                is_dup = True
                break
        if is_dup:
            n_dup += 1
        else:
            kept_polys.append((poly, bb, area))
            kept_objs.append(o)

    return kept_objs, {"input": len(objs), "slivers_removed": n_sliver, "dups_removed": n_dup, "kept": len(kept_objs)}


def filter_p36_candidates(raw_objs: List[dict], min_fg: float = 0.35, thr_sp: float = 0.35, thr_hs: float = 0.25) -> List[dict]:
    cands = []
    for o in raw_objs:
        if float(o.get("fg_frac", 1.0)) < min_fg:
            continue
        ca = float(o.get("conf_anom", 0.0))
        cp = float(o.get("conf_panel", 0.0))
        if ca < thr_hs and cp < thr_sp:
            continue
        cands.append({
            "label": "hotspot" if ca >= thr_hs else "solar_panel",
            "points": (o.get("anom_points") or o["points"]) if ca >= thr_hs else (o.get("panel_points") or o["points"]),
            "anom_points": o.get("anom_points") or o["points"],
            "panel_points": o.get("panel_points") or o["points"],
            "conf": max(ca, cp),
            "conf_anom": ca,
            "conf_panel": cp,
        })
    kept, _ = filter_sliver_and_dup_objs(cands, min_short=10.0, min_area=150.0, max_io_min=0.55)
    return kept


def _snap_p36_candidates(cand_objs: List[dict], img_bgr: np.ndarray) -> List[dict]:
    if not cand_objs:
        return []
    fg = solid_foreground_mask(img_bgr)
    pp_in = [{"label": "solar_panel", "points": o["panel_points"]} for o in cand_objs]
    ap_in = [{"label": "hotspot", "points": o["anom_points"], "reason": "hs"} for o in cand_objs]
    pp_out = snap_objs_to_foreground(pp_in, fg, dilate_px=0, expand_px=3)
    ap_out = snap_objs_to_foreground(ap_in, fg, dilate_px=0, expand_px=3)
    out = []
    for o, p_s, a_s in zip(cand_objs, pp_out, ap_out):
        o2 = dict(o)
        o2["panel_points"] = p_s["points"]
        o2["anom_points"] = a_s["points"]
        o2["points"] = a_s["points"] if o["label"] == "hotspot" else p_s["points"]
        out.append(o2)
    return out


def apply_h0_plus_policy_image(
    img_key: str,
    img_bgr: np.ndarray,
    parent_objs: List[dict],
    p36_raw_objs: List[dict],
    is_pseudo: bool,
    dense_gray_min_add: int = 5,
    dense_gray_min_ratio: float = 1.15,
    min_match_iou: float = 0.40,
    conflict_iou: float = 0.30,
) -> Tuple[List[dict], dict, List[dict]]:
    parent_hs = [(i, o) for i, o in enumerate(parent_objs) if o["label"] == "hotspot"]
    filt = filter_p36_candidates(p36_raw_objs, min_fg=0.35, thr_sp=0.35, thr_hs=0.25)

    if is_pseudo:
        target_mode = "upgraded_pseudo"
        do_snap = False
    else:
        if (len(filt) - len(parent_objs)) >= dense_gray_min_add and len(filt) >= dense_gray_min_ratio * max(1, len(parent_objs)):
            target_mode = "upgraded_dense_gray"
            do_snap = True
        else:
            out_kept = [copy.deepcopy(o) for o in parent_objs]
            ledger = [
                {"img": img_key, "old_idx": i, "status": "kept_sparse_gray", "matched_iou": 1.0}
                for i, _ in parent_hs
            ]
            meta = {"mode": "kept_sparse_gray", "old_cnt": len(parent_objs), "new_cnt": len(out_kept), "old_hs": len(parent_hs), "new_hs": len(parent_hs), "max_io_min": None}
            return out_kept, meta, ledger

    if is_pseudo and len(filt) < 0.90 * len(parent_objs):
        out_fb = [copy.deepcopy(o) for o in parent_objs]
        ledger = [
            {"img": img_key, "old_idx": i, "status": "fallback_parent_panel_drop", "matched_iou": 1.0}
            for i, _ in parent_hs
        ]
        meta = {"mode": "fallback_parent_panel_drop", "old_cnt": len(parent_objs), "new_cnt": len(out_fb), "cand_cnt": len(filt), "old_hs": len(parent_hs), "new_hs": len(parent_hs), "max_io_min": None}
        return out_fb, meta, ledger

    cands = _snap_p36_candidates(filt, img_bgr) if do_snap else filt
    if len(parent_hs) > 0 and len(cands) == 0:
        out_fb = [copy.deepcopy(o) for o in parent_objs]
        ledger = [
            {"img": img_key, "old_idx": i, "status": "fallback_parent_unmatched_hs", "matched_iou": 0.0}
            for i, _ in parent_hs
        ]
        meta = {"mode": "fallback_parent_unmatched_hs", "old_cnt": len(parent_objs), "new_cnt": len(out_fb), "old_hs": len(parent_hs), "new_hs": len(parent_hs), "max_io_min": None}
        return out_fb, meta, ledger

    cand_map: Dict[int, dict] = {}
    matched_ious: Dict[int, float] = {}

    if parent_hs:
        p_polys = [to_valid_poly(o["points"]) for _, o in parent_hs]
        c_polys = [to_valid_poly(c["panel_points"]) for c in cands]
        M = np.zeros((len(parent_hs), len(cands)), dtype=np.float64)
        for r, pp in enumerate(p_polys):
            for c_idx, cp in enumerate(c_polys):
                M[r, c_idx] = poly_iou_fast(pp, cp)

        if np.any((M >= conflict_iou).sum(axis=0) >= 2):
            out_fb = [copy.deepcopy(o) for o in parent_objs]
            ledger = [
                {"img": img_key, "old_idx": i, "status": "fallback_parent_conflict", "matched_iou": float(M[r].max())}
                for r, (i, _) in enumerate(parent_hs)
            ]
            meta = {"mode": "fallback_parent_conflict", "old_cnt": len(parent_objs), "new_cnt": len(out_fb), "old_hs": len(parent_hs), "new_hs": len(parent_hs), "max_io_min": None}
            return out_fb, meta, ledger

        row_ind, col_ind = linear_sum_assignment(-M)
        if len(row_ind) < len(parent_hs):
            out_fb = [copy.deepcopy(o) for o in parent_objs]
            ledger = [
                {"img": img_key, "old_idx": i, "status": "fallback_parent_unmatched_hs", "matched_iou": 0.0}
                for i, _ in parent_hs
            ]
            meta = {"mode": "fallback_parent_unmatched_hs", "old_cnt": len(parent_objs), "new_cnt": len(out_fb), "old_hs": len(parent_hs), "new_hs": len(parent_hs), "max_io_min": None}
            return out_fb, meta, ledger

        for r, col in zip(row_ind, col_ind):
            iou_val = float(M[r, col])
            if iou_val < min_match_iou:
                out_fb = [copy.deepcopy(o) for o in parent_objs]
                ledger = [
                    {"img": img_key, "old_idx": i, "status": "fallback_parent_unmatched_hs", "matched_iou": float(M[rr].max())}
                    for rr, (i, _) in enumerate(parent_hs)
                ]
                meta = {"mode": "fallback_parent_unmatched_hs", "old_cnt": len(parent_objs), "new_cnt": len(out_fb), "old_hs": len(parent_hs), "new_hs": len(parent_hs), "max_io_min": None}
                return out_fb, meta, ledger
            cand_map[int(col)] = parent_hs[int(r)][1]
            matched_ious[int(r)] = iou_val

    out_objs: List[dict] = []
    out_conf_anoms: List[float] = []
    for j, c in enumerate(cands):
        if j in cand_map:
            old_hs = cand_map[j]
            pts = c["anom_points"] if float(c["conf_anom"]) >= 0.25 else c["panel_points"]
            obj = {"label": "hotspot", "points": pts, "reason": old_hs.get("reason", "hs")}
            out_objs.append(obj)
            out_conf_anoms.append(float(c["conf_anom"]))
        elif float(c["conf_panel"]) >= 0.35:
            out_objs.append({"label": "solar_panel", "points": c["panel_points"]})
            out_conf_anoms.append(float(c["conf_anom"]))

    new_hs_cnt = sum(1 for o in out_objs if o["label"] == "hotspot")
    assert new_hs_cnt == len(parent_hs), f"Hotspot count mismatch on {img_key}: {new_hs_cnt} vs {len(parent_hs)}"

    max_io = max_pairwise_io_min(out_objs)
    status_name = "moved_1to1_pseudo" if is_pseudo else "moved_1to1_dense_gray"
    ledger = [
        {"img": img_key, "old_idx": i, "status": status_name, "matched_iou": round(matched_ious[r], 5)}
        for r, (i, _) in enumerate(parent_hs)
    ]
    meta = {
        "mode": target_mode,
        "old_cnt": len(parent_objs),
        "new_cnt": len(out_objs),
        "old_hs": len(parent_hs),
        "new_hs": new_hs_cnt,
        "max_io_min": round(max_io, 5),
        "out_conf_anoms": out_conf_anoms,
    }
    return out_objs, meta, ledger


def selective_fallback_upgrade_image(
    parent_objs: List[dict],
    p36_raw_objs: List[dict],
    min_match_iou: float = 0.50,
    conflict_guard_iou: float = 0.15,
) -> List[dict]:
    p36_cands = filter_p36_candidates(p36_raw_objs)
    if not p36_cands:
        return [dict(o) for o in parent_objs]

    p_polys = [to_valid_poly(o["points"]) for o in parent_objs]
    c_polys = [to_valid_poly(c["points"]) for c in p36_cands]

    pairs = []
    for pi, pp in enumerate(p_polys):
        if pp is None:
            continue
        for ci, cp in enumerate(c_polys):
            if cp is None:
                continue
            iou = poly_iou_fast(pp, cp)
            if iou >= min_match_iou:
                pairs.append((-iou, pi, ci))

    used_p, used_c = set(), set()
    p_to_c = {}
    for _, pi, ci in sorted(pairs):
        if pi in used_p or ci in used_c:
            continue
        used_p.add(pi)
        used_c.add(ci)
        p_to_c[pi] = ci

    if not p_to_c:
        return [dict(o) for o in parent_objs]

    out = []
    swapped_polys = []
    kept_unmatched_polys = [p_polys[pi] for pi in range(len(parent_objs)) if pi not in used_p and p_polys[pi] is not None]
    for pi, o in enumerate(parent_objs):
        if pi in p_to_c:
            ci = p_to_c[pi]
            cp = c_polys[ci]
            if any(poly_iou_fast(cp, up) > conflict_guard_iou for up in kept_unmatched_polys):
                out.append(dict(o))
                if p_polys[pi] is not None:
                    swapped_polys.append(p_polys[pi])
                continue
            if any(poly_iou_fast(cp, sp) > conflict_guard_iou for sp in swapped_polys):
                out.append(dict(o))
                continue
            new_pts = p36_cands[ci]["anom_points"] if o["label"] == "hotspot" else p36_cands[ci]["panel_points"]
            no = dict(o)
            no["points"] = new_pts
            out.append(no)
            swapped_polys.append(cp)
        else:
            out.append(dict(o))
    return out
