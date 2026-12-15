"""Portable Stage-3 meta fusion, domain-invariant tabular classifiers, and blending."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

from src.features import extract_image_module_features
from src.ir_domain import extract_ir_inv_panel_features, shift_normalize_ir_scalar
from src.ir_preprocess import read_image_bgr
from src.mask_rescue import rescue_missing_panels, snap_objs_to_foreground, solid_foreground_mask
from src.metrics import points_to_polygon, polygon_iou
from src.paths import get_configs_dir, get_data_dir, get_weights_dir, load_df_pickle, resolve_data_file
from src.stage2_patch_cnn import predict_stage2_for_raw

TAB_DROP_COLS = {
    "fid", "fold", "group", "label", "is_anom", "reason", "rc_cat",
    "det_conf", "fg_frac", "cx", "cy", "dist_center",
}
RC_DROP_EO = TAB_DROP_COLS | {
    "n_objs", "other_n_objs", "w_norm", "h_norm", "area_norm", "rel_area_med", "vhot_210", "vhot_235",
}
RC_DROP_IR = RC_DROP_EO | {
    "gmean", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "gmax", "r_mean", "g_mean", "b_mean", "sat_mean",
}

IR_INV_ANOM_COLS = [
    "intr_z99", "c_intr_z99", "peak_conc", "c_intr99_n", "intrmax_n",
    "hf_pan2", "hf_pan3", "loc8_p95_n", "loc8_p99_n", "loc8_cp99_n",
    "loc8_c_intr99_n", "loc8_dog", "loc8_th",
]
IR_INV_MONOTONE = [1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0]


def merge_same_mod_proposals(
    objs: List[dict],
    anom_label: str,
    iou_merge: float = 0.55,
    panel_nms_iou: float = 0.65,
) -> List[dict]:
    panels, anoms = [], []
    for o in objs:
        poly = points_to_polygon(o["points"])
        if poly is None:
            continue
        rec = dict(o)
        rec["_poly"] = poly
        if o["label"] == anom_label:
            anoms.append(rec)
        elif o["label"] == "solar_panel":
            panels.append(rec)

    def _nms(items, iou_thr):
        items.sort(key=lambda x: -float(x.get("conf", 1.0)))
        kept = []
        for it in items:
            p = it["_poly"]
            dup = False
            for k in kept:
                p2 = k["_poly"]
                iou, inter = polygon_iou(p, p2)
                if iou >= iou_thr or (min(p.area, p2.area) > 0 and inter / min(p.area, p2.area) >= 0.80):
                    dup = True
                    break
            if not dup:
                kept.append(it)
        return kept

    panels = _nms(panels, panel_nms_iou)
    anoms = _nms(anoms, panel_nms_iou)

    used_anoms = set()
    merged = []
    for p in panels:
        best_ai, best_iou = -1, 0.0
        for ai, a in enumerate(anoms):
            if ai in used_anoms:
                continue
            iou, inter = polygon_iou(p["_poly"], a["_poly"])
            cont = inter / max(1e-6, min(p["_poly"].area, a["_poly"].area))
            score = max(iou, 0.85 * cont if cont >= 0.80 else 0.0)
            if iou >= iou_merge or cont >= 0.80:
                if score > best_iou:
                    best_iou, best_ai = score, ai
        if best_ai >= 0:
            used_anoms.add(best_ai)
            a = anoms[best_ai]
            pts_main = a["points"] if float(a.get("conf", 0.0)) >= 0.35 else p["points"]
            merged.append({
                "label": anom_label if float(a.get("conf", 0.0)) >= 0.25 else "solar_panel",
                "points": pts_main,
                "panel_points": p["points"],
                "anom_points": a["points"],
                "conf_panel": float(p.get("conf", 0.0)),
                "conf_anom": float(a.get("conf", 0.0)),
                "conf": max(float(p.get("conf", 0.0)), float(a.get("conf", 0.0))),
                "fg_frac": max(float(p.get("fg_frac", 1.0)), float(a.get("fg_frac", 1.0))),
            })
        else:
            merged.append({
                "label": "solar_panel",
                "points": p["points"],
                "panel_points": p["points"],
                "anom_points": None,
                "conf_panel": float(p.get("conf", 0.0)),
                "conf_anom": 0.0,
                "conf": float(p.get("conf", 0.0)),
                "fg_frac": float(p.get("fg_frac", 1.0)),
            })

    for ai, a in enumerate(anoms):
        if ai not in used_anoms:
            merged.append({
                "label": anom_label,
                "points": a["points"],
                "panel_points": None,
                "anom_points": a["points"],
                "conf_panel": 0.0,
                "conf_anom": float(a.get("conf", 0.0)),
                "conf": float(a.get("conf", 0.0)),
                "fg_frac": float(a.get("fg_frac", 1.0)),
            })
    return merged


def train_tabular_models(val_fold: int = 1, weights_dir: Optional[str | Path] = None):
    wdir = get_weights_dir(weights_dir)
    df = load_df_pickle(wdir / "gt_module_features.pkl")
    df_ir_inv_path = wdir / "gt_ir_inv_features.pkl"
    df_ir_inv = load_df_pickle(df_ir_inv_path) if df_ir_inv_path.exists() else None

    eo_anom_cols = [c for c in df.columns if c not in TAB_DROP_COLS]
    rc_eo_cols = [c for c in df.columns if c not in RC_DROP_EO]
    rc_ir_cols = [c for c in df.columns if c not in RC_DROP_IR]
    folds_to_train = [val_fold] if val_fold >= 0 else [0, 1, 2, 3]

    models_out = {
        "eo_anom_cols": eo_anom_cols,
        "ir_anom_cols": IR_INV_ANOM_COLS,
        "rc_cols": {0: rc_eo_cols, 1: rc_ir_cols},
        "anom": {0: [], 1: []},
        "rc": {0: [], 1: []},
        "rc_classes": {},
        "use_ir_inv": df_ir_inv is not None,
    }
    for f in folds_to_train:
        sub_eo = df[df["mod"] == 0]
        tr_eo = sub_eo["fold"] != f
        lgb_eo = LGBMClassifier(
            n_estimators=400, learning_rate=0.04, num_leaves=31,
            subsample_for_bin=20000, class_weight="balanced",
            random_state=42 + f, verbose=-1, n_jobs=-1,
        )
        lgb_eo.fit(sub_eo.loc[tr_eo, eo_anom_cols], sub_eo.loc[tr_eo, "is_anom"])
        models_out["anom"][0].append(lgb_eo)

        if df_ir_inv is not None:
            tr_i = df_ir_inv["fold"] != f
            m_mono = LGBMClassifier(
                n_estimators=350, learning_rate=0.035, num_leaves=15, min_child_samples=15,
                monotone_constraints=IR_INV_MONOTONE, colsample_bytree=0.85, subsample=0.8,
                random_state=42 + f, verbose=-1, n_jobs=-1,
            )
            m_mono.fit(df_ir_inv.loc[tr_i, IR_INV_ANOM_COLS], df_ir_inv.loc[tr_i, "y"])
            m_free = LGBMClassifier(
                n_estimators=400, learning_rate=0.035, num_leaves=23, min_child_samples=10,
                colsample_bytree=0.8, subsample=0.8, random_state=142 + f, verbose=-1, n_jobs=-1,
            )
            m_free.fit(df_ir_inv.loc[tr_i, IR_INV_ANOM_COLS], df_ir_inv.loc[tr_i, "y"])
            models_out["anom"][1].append((m_mono, m_free))
        else:
            sub_ir = df[df["mod"] == 1]
            tr_ir = sub_ir["fold"] != f
            lgb_ir = LGBMClassifier(
                n_estimators=400, learning_rate=0.04, num_leaves=31,
                subsample_for_bin=20000, class_weight="balanced",
                random_state=42 + f, verbose=-1, n_jobs=-1,
            )
            lgb_ir.fit(sub_ir.loc[tr_ir, eo_anom_cols], sub_ir.loc[tr_ir, "is_anom"])
            models_out["anom"][1].append(lgb_ir)

        for mod_val in (0, 1):
            sub_rc = df[(df["mod"] == mod_val) & (df["is_anom"] == 1)].copy()
            r_cols = models_out["rc_cols"][mod_val]
            classes = sorted(sub_rc["rc_cat"].unique())
            models_out["rc_classes"][mod_val] = classes
            c2i = {c: i for i, c in enumerate(classes)}
            y_rc = sub_rc["rc_cat"].map(c2i).values
            tr_rc = (sub_rc["fold"] != f).values

            lgb_r = LGBMClassifier(
                n_estimators=250, learning_rate=0.04, num_leaves=15, min_child_samples=3,
                class_weight="balanced", random_state=42 + f, verbose=-1, n_jobs=-1,
            )
            lgb_r.fit(sub_rc.loc[tr_rc, r_cols], y_rc[tr_rc])

            cat_r = CatBoostClassifier(
                iterations=350, learning_rate=0.04, depth=5, auto_class_weights="Balanced",
                random_seed=42 + f, verbose=0, thread_count=-1,
            )
            cat_r.fit(sub_rc.loc[tr_rc, r_cols], y_rc[tr_rc])
            models_out["rc"][mod_val].append((lgb_r, cat_r))
    return models_out


def enrich_predictions(
    raw_preds: Dict[str, List[dict]],
    eo_stage2_ckpt: Optional[str | Path],
    ir_stage2_ckpt: Optional[str | Path],
    val_fold: int = 1,
    pad_frac: Optional[float] = None,
    data_dir: Optional[str | Path] = None,
    weights_dir: Optional[str | Path] = None,
    configs_dir: Optional[str | Path] = None,
) -> Dict[str, List[dict]]:
    ddir = get_data_dir(data_dir)
    cdir = get_configs_dir(configs_dir)
    clusters = json.loads((cdir / "reason_clusters.json").read_text(encoding="utf-8"))
    medoids = {k: v["best_medoid"] for k, v in clusters.items()}
    tab_models = train_tabular_models(val_fold=val_fold, weights_dir=weights_dir)

    merged_by_key: Dict[str, List[dict]] = {}
    for k, objs in raw_preds.items():
        if "/EO/" in k:
            merged_by_key[k] = merge_same_mod_proposals(objs, "crack")
        elif "/IR/" in k:
            merged_by_key[k] = merge_same_mod_proposals(objs, "hotspot")

    eo_cnn = predict_stage2_for_raw(eo_stage2_ckpt, merged_by_key, "EO", pad_frac=pad_frac, data_dir=ddir) if eo_stage2_ckpt else {}
    ir_cnn = predict_stage2_for_raw(ir_stage2_ckpt, merged_by_key, "IR", pad_frac=pad_frac, data_dir=ddir) if ir_stage2_ckpt else {}

    for k, objs in merged_by_key.items():
        cnn_list = eo_cnn.get(k) if "/EO/" in k else ir_cnn.get(k)
        for i, o in enumerate(objs):
            o["p_cnn"] = float(cnn_list[i]) if cnn_list is not None else float(o["conf_anom"])

    raw_im_cache: Dict[str, np.ndarray] = {}
    for k in sorted(merged_by_key.keys()):
        objs = merged_by_key[k]
        if not objs:
            continue
        im_raw = read_image_bgr(str(resolve_data_file(ddir, k)))
        raw_im_cache[k] = im_raw
        if "/IR/" in k and tab_models["use_ir_inv"]:
            inv_feats = extract_ir_inv_panel_features(im_raw, objs)
            X_inv = pd.DataFrame(inv_feats)[tab_models["ir_anom_cols"]]
            p_tab_ir = np.mean(
                [0.5 * m_mo.predict_proba(X_inv)[:, 1] + 0.5 * m_fr.predict_proba(X_inv)[:, 1] for m_mo, m_fr in tab_models["anom"][1]],
                axis=0,
            )
            for i, o in enumerate(objs):
                pt = float(p_tab_ir[i])
                pc = float(o["p_cnn"])
                py = float(o["conf_anom"])
                o["p_tab"] = pt
                boost = (pc * pt) ** 0.5 if (pc >= 0.75 and pt >= 0.35) else 0.0
                o["p_prelim"] = max(0.45 * py + 0.40 * pc + 0.15 * pt, boost)
        else:
            for o in objs:
                o["p_prelim"] = 0.5 * float(o["conf_anom"]) + 0.5 * float(o["p_cnn"])

    for k in sorted(merged_by_key.keys()):
        mod = "EO" if "/EO/" in k else "IR"
        other_k = k.replace("/EO/", "/IR/") if mod == "EO" else k.replace("/IR/", "/EO/")
        objs = merged_by_key[k]
        if not objs:
            continue
        im_raw = raw_im_cache[k]
        im_feat = cv2.cvtColor(shift_normalize_ir_scalar(im_raw), cv2.COLOR_GRAY2BGR) if mod == "IR" else im_raw
        other_objs = merged_by_key.get(other_k, [])
        other_probs = [float(o.get("p_prelim", 0.0)) for o in other_objs]
        if other_k in raw_im_cache:
            oim = raw_im_cache[other_k]
            oshape = (oim.shape[1], oim.shape[0])
        else:
            other_path = resolve_data_file(ddir, other_k)
            if other_path.exists():
                oim = read_image_bgr(str(other_path))
                oshape = (oim.shape[1], oim.shape[0])
            else:
                oshape = (im_raw.shape[1], im_raw.shape[0])

        feats = extract_image_module_features(
            im_feat, objs, mod,
            other_objs=other_objs, other_anom_probs=other_probs, other_shape=oshape,
        )
        mod_val = 0 if mod == "EO" else 1
        df_f = pd.DataFrame(feats)
        if mod_val == 0 or not tab_models["use_ir_inv"]:
            X_anom = df_f[tab_models["eo_anom_cols"]]
            p_tab_a = np.mean([m.predict_proba(X_anom)[:, 1] for m in tab_models["anom"][mod_val]], axis=0)
            for i, o in enumerate(objs):
                o["p_tab"] = float(p_tab_a[i])

        X_rc = df_f[tab_models["rc_cols"][mod_val]]
        rc_probs = np.mean([
            0.5 * lgb.predict_proba(X_rc) + 0.5 * cat.predict_proba(X_rc)
            for lgb, cat in tab_models["rc"][mod_val]
        ], axis=0)
        classes = tab_models["rc_classes"][mod_val]

        for i, o in enumerate(objs):
            probs_i = rc_probs[i].copy()
            has_paired = (feats[i].get("other_anom_cnt", 0.0) >= 1.0 and feats[i].get("other_anom_maxp", 0.0) >= 0.50)
            if has_paired:
                if mod == "IR":
                    allowed = {j for j, cname in enumerate(classes) if cname in ("hs_module_crack", "hs_cell_crack")}
                    if allowed:
                        for j in range(len(probs_i)):
                            if j not in allowed:
                                probs_i[j] = 0.0
                else:
                    if "crack_conductive" in classes:
                        c_idx = classes.index("crack_conductive")
                        for j in range(len(probs_i)):
                            if j != c_idx:
                                probs_i[j] = 0.0
            ci = int(np.argmax(probs_i))
            rc_cat = classes[ci]
            o["rc_cat"] = rc_cat
            o["reason"] = medoids[rc_cat]
    return merged_by_key


def apply_blended_thresholds(
    enriched: Dict[str, List[dict]],
    w_yolo: float = 0.50,
    w_cnn: float = 0.35,
    w_tab: float = 0.15,
    thr_panel: float = 0.25,
    thr_hotspot: float = 0.35,
    thr_crack: float = 0.35,
    min_fg_frac: float = 0.35,
    use_panel_pts_when_avail: bool = False,
    fg_snap_dilate: int = -1,
    rescue_panels: bool = False,
    w_yolo_ir: Optional[float] = None,
    w_cnn_ir: Optional[float] = None,
    w_tab_ir: Optional[float] = None,
    ir_cnn_tab_boost: bool = True,
    expand_px: int = 3,
    data_dir: Optional[str | Path] = None,
) -> Dict[str, List[dict]]:
    ddir = get_data_dir(data_dir)
    out = {}
    wy_i = w_yolo if w_yolo_ir is None else w_yolo_ir
    wc_i = w_cnn if w_cnn_ir is None else w_cnn_ir
    wt_i = w_tab if w_tab_ir is None else w_tab_ir

    for k, objs in enriched.items():
        is_ir = "/IR/" in k
        anom_lbl = "hotspot" if is_ir else "crack"
        thr_a = thr_hotspot if is_ir else thr_crack
        wy, wc, wt = (wy_i, wc_i, wt_i) if is_ir else (w_yolo, w_cnn, w_tab)

        final_objs = []
        for o in objs:
            if o.get("fg_frac", 1.0) < min_fg_frac:
                continue
            py = o.get("conf_anom", 0.0)
            pc = o.get("p_cnn", 0.0)
            pt = o.get("p_tab", 0.0)
            p_anom = wy * py + wc * pc + wt * pt
            if ir_cnn_tab_boost and is_ir and pc >= 0.75 and pt >= 0.35:
                p_anom = max(p_anom, (pc * pt) ** 0.5)
            if p_anom >= thr_a:
                pts = o.get("anom_points") or o["points"]
                if use_panel_pts_when_avail and o.get("panel_points") is not None:
                    pts = o["panel_points"]
                final_objs.append({"label": anom_lbl, "points": pts, "reason": o["reason"]})
            elif o.get("conf_panel", 0.0) >= thr_panel:
                pts = o.get("panel_points") or o["points"]
                final_objs.append({"label": "solar_panel", "points": pts})

        if fg_snap_dilate >= 0 or rescue_panels:
            img_path = resolve_data_file(ddir, k)
            if img_path.exists():
                im_raw = read_image_bgr(str(img_path))
                fg = solid_foreground_mask(im_raw)
                if rescue_panels:
                    final_objs = rescue_missing_panels(
                        final_objs, fg, min_area_px=120, rel_med_frac=0.30, min_rect_ratio=0.55
                    )
                    final_objs = [
                        {"label": x["label"], "points": x["points"], **({"reason": x["reason"]} if "reason" in x else {})}
                        for x in final_objs
                    ]
                if fg_snap_dilate >= 0:
                    final_objs = snap_objs_to_foreground(final_objs, fg, dilate_px=fg_snap_dilate, expand_px=expand_px)
        out[k] = final_objs
    return out
