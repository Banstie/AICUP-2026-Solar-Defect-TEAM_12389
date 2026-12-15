"""Portable in-panel thermal residual feature extraction & tail-consensus false-positive filtering."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from src.h0plus_policy import filter_p36_candidates, poly_iou_fast, to_valid_poly
from src.ir_domain import decode_ir_scalar
from src.ir_preprocess import is_pseudocolor_ir
from src.morph_net import score_props_with_morph_net

_U, _V = np.mgrid[0:42, 0:42].astype(np.float32)
_U = (_U - 20.5) / 20.5
_V = (_V - 20.5) / 20.5
_B = np.stack([np.ones_like(_U), _U, _V], axis=-1).reshape(-1, 3)
_Q42, _ = np.linalg.qr(_B)


def _canonical_quad(pts) -> Tuple[np.ndarray, float, float, float, float, float, float]:
    arr = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    rect = cv2.minAreaRect(arr)
    box = cv2.boxPoints(rect)
    s = box.sum(axis=1)
    diff = np.diff(box, axis=1).reshape(-1)
    tl = box[np.argmin(s)]
    br = box[np.argmax(s)]
    tr = box[np.argmin(diff)]
    bl = box[np.argmax(diff)]
    quad = np.array([tl, tr, br, bl], dtype=np.float32)
    pw = float(np.linalg.norm(tr - tl))
    ph = float(np.linalg.norm(bl - tl))
    cx, cy = float(quad[:, 0].mean()), float(quad[:, 1].mean())
    area = float(max(1.0, pw * ph))
    ar = float(pw / max(ph, 1e-3))
    return quad, cx, cy, max(pw, 1.0), max(ph, 1.0), area, ar


def extract_inpanel_residual_features(
    im_bgr: np.ndarray,
    objs: List[dict],
    sz: int = 48,
) -> List[dict]:
    """Extract shift-safe 42x42 interior plane-detrended z-score (`in_z99`) for candidate hotspots."""
    if not objs:
        return []
    t, _ = decode_ir_scalar(im_bgr)
    dst_q = np.array([[0, 0], [sz - 1, 0], [sz - 1, sz - 1], [0, sz - 1]], dtype=np.float32)
    feats = []
    for o in objs:
        quad, _, _, _, _, _, _ = _canonical_quad(o["points"])
        M = cv2.getPerspectiveTransform(quad, dst_q)
        w = cv2.warpPerspective(t, M, (sz, sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        w_in = w[3:-3, 3:-3]
        plane = (_Q42 @ (_Q42.T @ w_in.reshape(-1))).reshape(42, 42)
        res_pl = w_in - plane
        iqr_in = max(float(np.percentile(w_in, 75) - np.percentile(w_in, 25)), 4.0)
        in_p995 = float(np.percentile(res_pl, 99.5))
        in_z99 = in_p995 / iqr_in
        feats.append({"in_z99": float(in_z99), "in_p995": float(in_p995)})
    return feats


def apply_tail_consensus_filter(
    ir_keys: List[str],
    ir_imgs: Dict[str, np.ndarray],
    ir_geom: Dict[str, List[dict]],
    best_scale_1536: Dict[str, List[dict]],
    tail_map: Dict[Tuple[str, int], bool],
    v1_ckpt: str | Path,
    raptor_ckpt: str | Path,
    thr_v1: float = 0.85,
    thr_rap: float = 0.15,
    thr_p36: float = 0.05,
    thr_z99: float = 3.0,
) -> Tuple[Dict[str, List[dict]], int]:
    """Revert low-consensus tail-flip hotspots back to `solar_panel` at identical polygon coordinates."""
    hs_props: Dict[str, List[dict]] = {}
    hs_idxs_by_k: Dict[str, List[int]] = {}
    for k in ir_keys:
        idxs = [i for i, o in enumerate(ir_geom[k]) if o["label"] == "hotspot"]
        hs_idxs_by_k[k] = idxs
        if idxs:
            hs_props[k] = [{"points": ir_geom[k][i]["points"], "fg_frac": 1.0} for i in idxs]

    imgs_hs = {k: ir_imgs[k] for k in hs_props}
    v1_scores = score_props_with_morph_net(v1_ckpt, imgs_hs, hs_props, min_fg=0.0, batch_size=64, use_amp=False)
    rap_scores = score_props_with_morph_net(raptor_ckpt, imgs_hs, hs_props, min_fg=0.0, batch_size=64, use_amp=False)

    drop_set: Set[Tuple[str, int]] = set()
    for k in sorted(hs_props.keys()):
        im = ir_imgs[k]
        hs_idxs = hs_idxs_by_k[k]
        hs_objs = [ir_geom[k][i] for i in hs_idxs]
        b_feats = extract_inpanel_residual_features(im, hs_objs, sz=48)
        p36_cands = filter_p36_candidates(best_scale_1536[k])
        p36_polys = [to_valid_poly(c["points"]) for c in p36_cands]

        for loc_i, orig_idx in enumerate(hs_idxs):
            if not tail_map.get((k, orig_idx), False):
                continue
            v1_new = float(v1_scores[k][loc_i][0])
            rap_new = float(rap_scores[k][loc_i][0])
            in_z99 = float(b_feats[loc_i]["in_z99"])
            if not (v1_new < thr_v1 and rap_new < thr_rap and in_z99 < thr_z99):
                continue

            ap = to_valid_poly(hs_objs[loc_i]["points"])
            max_ca_40: Optional[float] = None
            for cp, co in zip(p36_polys, p36_cands):
                if poly_iou_fast(ap, cp) >= 0.40:
                    ca = float(co.get("conf_anom", 0.0))
                    max_ca_40 = ca if max_ca_40 is None else max(max_ca_40, ca)

            if max_ca_40 is not None and max_ca_40 < thr_p36:
                drop_set.add((k, orig_idx))

    out = copy.deepcopy(ir_geom)
    for k, idx in drop_set:
        if out[k][idx]["label"] == "hotspot":
            out[k][idx] = {"label": "solar_panel", "points": out[k][idx]["points"]}
    return out, len(drop_set)
