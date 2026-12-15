"""AI CUP 2026 Solar Panel Defect Detection & Root-Cause Analysis — End-to-End Inference Script.

Team: TEAM_12389
Final System Reproduced:
  1. Stage-1 YOLO11s-seg (EO @1024 + EO @1536, IR @960)
  2. Stage-2 4ch ConvNeXt-Tiny + Stage-3 Domain-Invariant Tabular (LGBM + CatBoost) + V4 consistency + M4 LGBM
  3. DualViewMorphNet V1 (G0 cutoff 0.86625 -> 1399 cutoff 0.55) + c09 Root-Cause Templates
  4. EO1536 Strict 1-to-1 Pure Panel Swap (crack-invariant)
  5. IR Clean-3ch YOLO11m-seg FP32-Polish H0+ (@960 sparse gray / @1536 pseudo + dense gray) + safe_1to1 fallback
  6. Consensus Tail-Only False-Positive Filter (v1 < 0.85, Raptor < 0.15, P36-Polish < 0.05, in_z99 < 3.0)

Runs strictly from raw test images + packaged weights (zero precomputed Test caches).
Supports both Google Colab (Linux NVIDIA CUDA) and Local Windows AMD RX 9070 XT (ROCm).
"""

from __future__ import annotations

import argparse
import collections
import csv
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from ultralytics import YOLO

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT))

from src.device_utils import configure_device
from src.h0plus_policy import (
    apply_eo_pure_swap_1to1,
    apply_h0_plus_policy_image,
    apply_morph_relabel,
    filter_p36_candidates,
    match_1to1_polys,
    poly_iou_fast,
    predict_clean3ch_yolo,
    selective_fallback_upgrade_image,
    to_valid_poly,
)
from src.infer_yolo_seg import predict_images
from src.ir_domain import decode_ir_scalar, extract_ir_inv_panel_features
from src.ir_micro_panel import MICRO_FEAT_COLS, extract_micro_panel_features, ir_to_3ch_bgr_safe
from src.ir_preprocess import is_pseudocolor_ir, read_image_bgr
from src.paths import load_df_pickle
from src.mask_rescue import rescue_missing_panels, snap_objs_to_foreground, solid_foreground_mask
from src.metrics import points_to_polygon, polygon_iou
from src.morph_net import extract_dual_view_6ch, load_morph_net, predict_morph_batch
from src.paths import get_configs_dir, get_data_dir, get_weights_dir, resolve_data_file
from src.stage2_patch_cnn import build_4ch_convnext_tiny, score_stage2_in_memory
from src.stage3_meta import IR_INV_ANOM_COLS, apply_blended_thresholds, enrich_predictions
from src.tail_filter import apply_tail_consensus_filter

C09_EO_CRACK_REASON = "模組面板有局部實體損傷，表面已破損。"
C09_IR_HOTSPOT_REASON = "該處溫度異常偏高，推測與電池片破損、隱裂或電池串異常引發電阻上升有關。"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def format_predictions_for_submission(pred_by_key: Dict[str, List[dict]]) -> Dict[str, List[dict]]:
    out = {}
    for k, objs in pred_by_key.items():
        clean_objs = []
        for o in objs:
            lbl = o["label"]
            pts = [[round(float(x), 1), round(float(y), 1)] for x, y in o["points"]]
            rec = {"label": lbl, "points": pts}
            if lbl in ("hotspot", "crack"):
                r = (o.get("reason") or "").strip()
                if not r:
                    r = C09_IR_HOTSPOT_REASON if lbl == "hotspot" else C09_EO_CRACK_REASON
                rec["reason"] = r[:500]
            clean_objs.append(rec)
        out[k] = clean_objs
    return out


def run_v4_ir_predictions(
    ir_keys: List[str],
    enriched_ir: Dict[str, List[dict]],
    ir_raw_imgs: Dict[str, np.ndarray],
    cfg: dict,
    weights_dir: Path,
) -> Dict[str, List[dict]]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(weights_dir / "stage2_ir_f1_v4.pt"), map_location="cpu", weights_only=False)
    cnn_size = int(ckpt.get("size", 224))
    cnn_pad = float(ckpt.get("pad_frac", 0.20))
    cnn_v4 = build_4ch_convnext_tiny(1, pretrained=False)
    cnn_v4.load_state_dict(ckpt["model"])
    cnn_v4.to(dev).eval()

    df_m = load_df_pickle(weights_dir / "p1_micro_train_feats_seed20261127.pkl")
    old_cols = [f"old_{c}" for c in IR_INV_ANOM_COLS]
    fused_cols = old_cols + MICRO_FEAT_COLS
    tr_m = df_m[(df_m["fold"] != 1) & (df_m["view"].isin(["clean", "ironbow_q85", "downscale_2x2_ironbow_q85"]))]
    m4_clf = LGBMClassifier(
        n_estimators=320,
        learning_rate=0.035,
        num_leaves=15,
        min_child_samples=15,
        colsample_bytree=0.80,
        subsample=0.80,
        subsample_freq=1,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=20261127,
        verbose=-1,
        n_jobs=-1,
    ).fit(tr_m[fused_cols], tr_m["y"].values)

    norm_safe = {k: ir_to_3ch_bgr_safe(ir_raw_imgs[k], keep_black_mask=True) for k in ir_keys}
    ir_props = {k: enriched_ir[k] for k in ir_keys}
    cnn_v4_probs = score_stage2_in_memory(cnn_v4, cnn_size, cnn_pad, norm_safe, ir_props, batch_size=64)
    del cnn_v4
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    wy, wc, wt = float(cfg["w_yolo_ir"]), float(cfg["w_cnn_ir"]), float(cfg["w_tab_ir"])
    boost_flag = bool(cfg.get("ir_cnn_tab_boost", True))
    thr_p, thr_h = float(cfg["thr_panel"]), float(cfg["thr_hotspot"])
    min_fg_frac = float(cfg.get("min_fg_frac", 0.35))
    use_pp = bool(cfg.get("use_panel_pts_when_avail", False))
    resc = bool(cfg.get("rescue_panels", True))
    snap_d, exp_px = int(cfg.get("fg_snap_dilate", 0)), int(cfg.get("expand_px", 3))

    out = {}
    for k in ir_keys:
        objs = ir_props[k]
        im = ir_raw_imgs[k]
        pc4_k = cnn_v4_probs[k]
        if objs:
            inv_f = extract_ir_inv_panel_features(im, objs)
            mic_f = extract_micro_panel_features(im, objs)
            comb = []
            for r_i, r_m in zip(inv_f, mic_f):
                rec = {f"old_{c}": float(r_i[c]) for c in IR_INV_ANOM_COLS}
                rec.update(r_m)
                comb.append(rec)
            pm4_k = m4_clf.predict_proba(pd.DataFrame(comb)[fused_cols])[:, 1].tolist()
        else:
            pm4_k = []

        final_objs = []
        for o, pc, pt in zip(objs, pc4_k, pm4_k):
            if float(o.get("fg_frac", 1.0)) < min_fg_frac:
                continue
            py = float(o.get("conf_anom", 0.0))
            p_anom = wy * py + wc * float(pc) + wt * float(pt)
            if boost_flag and pc >= 0.75 and pt >= 0.35:
                p_anom = max(p_anom, (float(pc) * float(pt)) ** 0.5)
            if p_anom >= thr_h:
                pts = o.get("anom_points") or o["points"]
                if use_pp and o.get("panel_points") is not None:
                    pts = o["panel_points"]
                final_objs.append({"label": "hotspot", "points": pts, "reason": o["reason"]})
            elif float(o.get("conf_panel", 0.0)) >= thr_p:
                pts = o.get("panel_points") or o["points"]
                final_objs.append({"label": "solar_panel", "points": pts})

        fg = solid_foreground_mask(im)
        if resc:
            final_objs = rescue_missing_panels(final_objs, fg, min_area_px=120, rel_med_frac=0.30, min_rect_ratio=0.55)
            final_objs = [{"label": x["label"], "points": x["points"], **({"reason": x["reason"]} if "reason" in x else {})} for x in final_objs]
        if snap_d >= 0:
            final_objs = snap_objs_to_foreground(final_objs, fg, dilate_px=snap_d, expand_px=exp_px)
        out[k] = format_predictions_for_submission({k: final_objs})[k]
    return out


def compare_submissions(repro: dict, ref: dict) -> dict:
    keys = sorted(repro.keys())
    exact_cnt_match = 0
    repro_hs = repro_sp = repro_ck = 0
    ref_hs = ref_sp = ref_ck = 0
    matched_hs_50 = matched_hs_95 = 0
    matched_sp_50 = matched_sp_95 = 0
    matched_ck_50 = 0
    per_img_diffs = []

    for k in keys:
        ro = repro[k]
        fo = ref.get(k, [])
        if len(ro) == len(fo):
            exact_cnt_match += 1
        for lbl in ("hotspot", "solar_panel", "crack"):
            rl = [o for o in ro if o["label"] == lbl]
            fl = [o for o in fo if o["label"] == lbl]
            if lbl == "hotspot":
                repro_hs += len(rl)
                ref_hs += len(fl)
            elif lbl == "solar_panel":
                repro_sp += len(rl)
                ref_sp += len(fl)
            else:
                repro_ck += len(rl)
                ref_ck += len(fl)
            m50, _ = match_1to1_polys(rl, fl, iou_thr=0.50)
            m95, _ = match_1to1_polys(rl, fl, iou_thr=0.95)
            if lbl == "hotspot":
                matched_hs_50 += len(m50)
                matched_hs_95 += len(m95)
                if len(rl) != len(fl) or len(m50) != len(fl):
                    per_img_diffs.append({"key": k, "repro_hs": len(rl), "ref_hs": len(fl), "m50": len(m50)})
            elif lbl == "solar_panel":
                matched_sp_50 += len(m50)
                matched_sp_95 += len(m95)
            else:
                matched_ck_50 += len(m50)

    return {
        "n_images_compared": len(keys),
        "exact_total_obj_count_images": exact_cnt_match,
        "hotspot": {"repro": repro_hs, "ref": ref_hs, "matched_iou50": matched_hs_50, "matched_iou95": matched_hs_95},
        "solar_panel": {"repro": repro_sp, "ref": ref_sp, "matched_iou50": matched_sp_50, "matched_iou95": matched_sp_95},
        "crack": {"repro": repro_ck, "ref": ref_ck, "matched_iou50": matched_ck_50},
        "n_hotspot_diff_images": len(per_img_diffs),
        "hotspot_diff_images_sample": per_img_diffs[:10],
    }


def main():
    ap = argparse.ArgumentParser(description="AI CUP 2026 TEAM_12389 End-to-End Inference")
    ap.add_argument("--data-dir", default=None, help="Directory containing test/{EO,IR}/image/*.jpg (or parent data dir).")
    ap.add_argument("--weights-dir", default=None, help="Directory containing packaged .pt and .pkl weights.")
    ap.add_argument("--configs-dir", default=None, help="Directory containing configs (best_cfg_f1_v2.json, test_images.csv, etc.).")
    ap.add_argument("--out", default="submission.json", help="Output JSON submission path.")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "cpu"], help="Execution backend.")
    ap.add_argument("--smoke-n", type=int, default=0, help="If >0, run quick smoke test on first N EO + N IR images.")
    ap.add_argument("--full", action="store_true", help="Run full 1,392 Test images (default if --smoke-n is 0).")
    ap.add_argument("--compare-against", default=None, help="Optional reference JSON path to verify reproduction parity.")
    ap.add_argument("--report-out", default=None, help="Optional verification report JSON path.")
    ap.add_argument("--no-check", action="store_true", help="Skip author_kit/make_submission.py --check.")
    args = ap.parse_args()

    t0 = time.time()
    resolved_backend, yolo_dev = configure_device(args.backend, try_miopen_conv=False)

    data_dir = get_data_dir(args.data_dir)
    weights_dir = get_weights_dir(args.weights_dir)
    configs_dir = get_configs_dir(args.configs_dir)

    os.environ["AICUP_DATA_DIR"] = str(data_dir)
    os.environ["AICUP_WEIGHTS_DIR"] = str(weights_dir)
    os.environ["AICUP_CONFIGS_DIR"] = str(configs_dir)

    with open(configs_dir / "test_images.csv", encoding="utf-8-sig") as f:
        all_keys = [r["filename"].strip() for r in csv.DictReader(f) if r.get("filename")]
    eo_keys = [k for k in all_keys if "/EO/" in k]
    ir_keys = [k for k in all_keys if "/IR/" in k]
    is_full = (args.smoke_n <= 0)
    if not is_full:
        eo_keys = eo_keys[: args.smoke_n]
        ir_keys = ir_keys[: args.smoke_n]

    print(f"[Infer] backend={resolved_backend} | data_dir={data_dir} | EO={len(eo_keys)} | IR={len(ir_keys)}", flush=True)

    # 1. Stage-1 YOLO11s-seg (EO @1024, EO @1536, IR @960)
    t_s1 = time.time()
    eo_ckpt = weights_dir / "eo_yolo11s_1024_f1.pt"
    ir_ckpt = weights_dir / "ir_yolo11s_960_f1_v2.pt"
    eo_raw = predict_images(eo_ckpt, eo_keys, "EO", imgsz=1024, conf=0.05, augment=False, batch_size=4, data_dir=data_dir, device=yolo_dev)
    eo_raw_1536 = predict_images(eo_ckpt, eo_keys, "EO", imgsz=1536, conf=0.05, augment=False, batch_size=2, data_dir=data_dir, device=yolo_dev)
    ir_raw = predict_images(ir_ckpt, ir_keys, "IR", imgsz=960, conf=0.05, augment=False, batch_size=8, data_dir=data_dir, device=yolo_dev)
    raw_all = {**eo_raw, **ir_raw}
    print(f"[Stage 1] YOLO11s-seg inference finished in {time.time() - t_s1:.1f}s", flush=True)

    # 2. Stage-2 ConvNeXt + Stage-3 Domain-Invariant Tabular -> sub_v2
    t_s2 = time.time()
    cfg = json.loads((configs_dir / "best_cfg_f1_v2.json").read_text(encoding="utf-8"))
    enriched = enrich_predictions(
        raw_all,
        weights_dir / "stage2_eo_f1.pt",
        weights_dir / "stage2_ir_f1_v2.pt",
        val_fold=-1,
        data_dir=data_dir,
        weights_dir=weights_dir,
        configs_dir=configs_dir,
    )
    sub_v2_raw = apply_blended_thresholds(
        enriched,
        w_yolo=cfg["w_yolo"], w_cnn=cfg["w_cnn"], w_tab=cfg["w_tab"],
        w_yolo_ir=cfg["w_yolo_ir"], w_cnn_ir=cfg["w_cnn_ir"], w_tab_ir=cfg["w_tab_ir"],
        ir_cnn_tab_boost=cfg.get("ir_cnn_tab_boost", True),
        thr_panel=cfg["thr_panel"], thr_hotspot=cfg["thr_hotspot"], thr_crack=cfg["thr_crack"],
        use_panel_pts_when_avail=cfg["use_panel_pts_when_avail"],
        fg_snap_dilate=cfg["fg_snap_dilate"], rescue_panels=cfg["rescue_panels"],
        expand_px=cfg.get("expand_px", 3),
        data_dir=data_dir,
    )
    sub_v2 = format_predictions_for_submission(sub_v2_raw)
    print(f"[Stage 2/3] Base EO+IR enrichment & blending finished in {time.time() - t_s2:.1f}s", flush=True)

    # Load raw EO & IR images once for downstream stages
    eo_imgs = {k: read_image_bgr(str(resolve_data_file(data_dir, k))) for k in eo_keys}
    ir_imgs = {k: read_image_bgr(str(resolve_data_file(data_dir, k))) for k in ir_keys}
    pseudo_flags = {k: is_pseudocolor_ir(ir_imgs[k]) for k in ir_keys}

    # 3. Pseudo-24 + V4 consistency + M4 LGBM add-only -> D1_c09
    min_fg = float(cfg.get("min_fg_frac", 0.35))
    wy_i, wc_i, wt_i = float(cfg["w_yolo_ir"]), float(cfg["w_cnn_ir"]), float(cfg["w_tab_ir"])
    boost_flag = bool(cfg.get("ir_cnn_tab_boost", True))

    sub_p24 = {k: [dict(o) for o in sub_v2[k]] for k in sub_v2}
    for k in ir_keys:
        if not pseudo_flags[k]:
            continue
        objs_sub = sub_p24[k]
        sp_idx = [idx for idx, o in enumerate(objs_sub) if o["label"] == "solar_panel"]
        sp_polys = [points_to_polygon(objs_sub[idx]["points"]) for idx in sp_idx]
        for o in enriched[k]:
            if float(o.get("fg_frac", 1.0)) < min_fg:
                continue
            py, pc2, pt2 = float(o.get("conf_anom", 0.0)), float(o.get("p_cnn", 0.0)), float(o.get("p_tab", 0.0))
            p_v2 = wy_i * py + wc_i * pc2 + wt_i * pt2
            if boost_flag and pc2 >= 0.75 and pt2 >= 0.35:
                p_v2 = max(p_v2, (pc2 * pt2) ** 0.5)
            if p_v2 >= float(cfg["thr_hotspot"]):
                continue
            if (0.30 <= p_v2 < 0.35) and (pc2 > max(py, pt2)):
                ep = points_to_polygon(o.get("panel_points") or o["points"])
                if ep is None:
                    continue
                biou, bidx = 0.0, -1
                for pos, spp in enumerate(sp_polys):
                    if spp is not None:
                        iv, _ = polygon_iou(ep, spp)
                        if iv > biou:
                            biou, bidx = iv, sp_idx[pos]
                if bidx >= 0 and biou >= 0.45:
                    objs_sub[bidx] = {"label": "hotspot", "points": objs_sub[bidx]["points"], "reason": o["reason"]}

    sub_v4 = run_v4_ir_predictions(ir_keys, enriched, ir_imgs, cfg, weights_dir)
    sub_d1_c09 = {}
    for k in sorted(sub_v2.keys()):
        if "/EO/" in k:
            sub_d1_c09[k] = [
                {"label": o["label"], "points": o["points"], **({"reason": C09_EO_CRACK_REASON} if o["label"] == "crack" else {})}
                for o in sub_p24[k]
            ]
            continue
        p24_objs = [dict(o) for o in sub_p24[k]]
        p24_hs = [o for o in p24_objs if o["label"] == "hotspot"]
        p24_sp_idx = [i for i, o in enumerate(p24_objs) if o["label"] == "solar_panel"]
        p24_sp = [p24_objs[i] for i in p24_sp_idx]
        v2_hs = [o for o in sub_v2[k] if o["label"] == "hotspot"]
        v4_hs = [o for o in sub_v4[k] if o["label"] == "hotspot"]
        _, m_v4_to_v2 = match_1to1_polys(v2_hs, v4_hs, iou_thr=0.5)
        pure_v4_adds = [v4_hs[j] for j in range(len(v4_hs)) if j not in m_v4_to_v2]
        m_add_to_d0, _ = match_1to1_polys(pure_v4_adds, p24_hs, iou_thr=0.5)
        new_for_d1 = [pure_v4_adds[i] for i in range(len(pure_v4_adds)) if i not in m_add_to_d0]
        if new_for_d1:
            m_sp, _ = match_1to1_polys(new_for_d1, p24_sp, iou_thr=0.5)
            for ci, spi in m_sp.items():
                gi = p24_sp_idx[spi]
                p24_objs[gi] = {"label": "hotspot", "points": p24_objs[gi]["points"], "reason": C09_IR_HOTSPOT_REASON}
            for ci, co in enumerate(new_for_d1):
                if ci not in m_sp:
                    p24_objs.append({"label": "hotspot", "points": co["points"], "reason": C09_IR_HOTSPOT_REASON})
        sub_d1_c09[k] = [
            {"label": o["label"], "points": o["points"], **({"reason": C09_IR_HOTSPOT_REASON} if o["label"] == "hotspot" else {})}
            for o in p24_objs
        ]

    # 4. DualViewMorphNet V1 (G0 0.86625 -> Parent 1399 0.55)
    t_m1 = time.time()
    m_v1 = load_morph_net(weights_dir / "ir_morph_v1_fold1.pt")
    patches, svecs, refs = [], [], []
    for k in ir_keys:
        im = ir_imgs[k]
        fg = im.max(axis=2) > 10
        t_dec, _ = decode_ir_scalar(im)
        g_vals = t_dec[fg] if fg.any() else None
        for i, o in enumerate(enriched[k]):
            if float(o.get("fg_frac", 1.0)) < min_fg:
                continue
            p6, sv = extract_dual_view_6ch(im, o["points"], all_fg_mask=fg, size=128, pad_frac=0.60, global_fg_vals=g_vals)
            patches.append(p6)
            svecs.append(sv)
            refs.append((k, i))
    pr_v1 = predict_morph_batch(m_v1, patches, svecs, batch_size=64, use_amp=True)
    del m_v1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sc_v1 = {k: {} for k in ir_keys}
    for (k, i), pr4 in zip(refs, pr_v1):
        sc_v1[k][i] = pr4.astype(np.float32)

    domains = {k: ("pseudo" if pseudo_flags[k] else "gray") for k in ir_keys}
    props_polys = {k: [points_to_polygon(o["points"]) for o in enriched[k]] for k in ir_keys}
    d1_polys = {k: [points_to_polygon(o["points"]) for o in sub_d1_c09[k]] for k in ir_keys}
    sub_g0, _, _, _, _ = apply_morph_relabel(sub_d1_c09, sc_v1, props_polys, d1_polys, domains, 0.86625, 0.86625, C09_IR_HOTSPOT_REASON)
    g0_polys = {k: [points_to_polygon(o["points"]) for o in sub_g0[k]] for k in ir_keys}
    sub_1399, _, _, _, _ = apply_morph_relabel(sub_g0, sc_v1, props_polys, g0_polys, domains, 0.55, 0.55, C09_IR_HOTSPOT_REASON)
    print(f"[Morph V1] G0->1399 relabeling finished in {time.time() - t_m1:.1f}s", flush=True)

    # 5. EO1536 Pure Swap (preserve cracks byte-for-byte, rescue_panels=False)
    eo_base = {k: sub_1399[k] for k in eo_keys}
    eo_swapped, eo_swap_cnt, eo_panel_tot = apply_eo_pure_swap_1to1(eo_keys, eo_base, eo_raw_1536, eo_imgs, cfg, rescue_panels=False)
    print(f"[EO1536] Pure 1-to-1 swapped {eo_swap_cnt}/{eo_panel_tot} EO solar panels.", flush=True)

    # 6. IR Clean-3ch FP32-Polish H0+ (@960 all IR -> @1536 pseudo + dense-gray candidates) + safe_1to1
    t_pol = time.time()
    polish_yolo = YOLO(str(weights_dir / "ir_yolo11m_p36v2_fp32polish_f1.pt"))
    raw_pol_960 = predict_clean3ch_yolo(polish_yolo, ir_imgs, imgsz=960, conf=0.05, iou=0.65, batch_size=4, device=yolo_dev)
    dense_keys = sorted(
        k for k in ir_keys
        if pseudo_flags[k] or (len(filter_p36_candidates(raw_pol_960[k], min_fg=0.35, thr_sp=0.35, thr_hs=0.25)) - len(sub_1399[k]) >= 3)
    )
    raw_pol_1536 = predict_clean3ch_yolo(
        polish_yolo, {k: ir_imgs[k] for k in dense_keys}, imgsz=1536, conf=0.05, iou=0.65, batch_size=2, device=yolo_dev
    ) if dense_keys else {}
    del polish_yolo
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best_scale_1536 = {k: raw_pol_1536[k] if k in raw_pol_1536 else filter_p36_candidates(raw_pol_960[k]) for k in ir_keys}

    geom_ir: Dict[str, List[dict]] = {}
    tail_map: Dict[tuple[str, int], bool] = {}
    mode_counts = collections.Counter()
    for k in ir_keys:
        im = ir_imgs[k]
        is_ps = pseudo_flags[k]
        ac_objs, meta, _ = apply_h0_plus_policy_image(
            k, im, sub_1399[k], best_scale_1536[k], is_pseudo=is_ps,
            dense_gray_min_add=5, dense_gray_min_ratio=1.15, min_match_iou=0.40, conflict_iou=0.30,
        )
        if is_ps and meta["mode"].startswith("fallback_parent_"):
            ac_objs = selective_fallback_upgrade_image(sub_1399[k], best_scale_1536[k], min_match_iou=0.50, conflict_guard_iou=0.15)
            meta = dict(meta, mode=meta["mode"] + "_safe1to1")
        mode_counts[meta["mode"]] += 1
        geom_ir[k] = ac_objs

        g0_hs = [to_valid_poly(o["points"]) for o in sub_g0[k] if o["label"] == "hotspot"]
        p1399_hs = [
            (to_valid_poly(o["points"]), not any(poly_iou_fast(to_valid_poly(o["points"]), gp) >= 0.50 for gp in g0_hs))
            for o in sub_1399[k] if o["label"] == "hotspot"
        ]
        for idx_ac, o in enumerate(ac_objs):
            if o["label"] != "hotspot":
                continue
            ap = to_valid_poly(o["points"])
            biou, bt = 0.0, True
            for pp, pt in p1399_hs:
                iou = poly_iou_fast(ap, pp)
                if iou > biou:
                    biou, bt = iou, pt
            tail_map[(k, idx_ac)] = bool(bt if biou >= 0.30 else True)

    print(f"[FP32-Polish H0+] dense_keys={len(dense_keys)} modes={dict(mode_counts)} ({time.time() - t_pol:.1f}s)", flush=True)

    # 7. Same-box FP32 Consensus Tail-Only Filter (v1<0.85 & Raptor<0.15 & P36_pol<0.05 & in_z99<3.0)
    t_tf = time.time()
    pruned_ir, n_pruned = apply_tail_consensus_filter(
        ir_keys, ir_imgs, geom_ir, best_scale_1536, tail_map,
        v1_ckpt=weights_dir / "ir_morph_v1_fold1.pt",
        raptor_ckpt=weights_dir / "ir_morph_v3_raptor_fold1.pt",
        thr_v1=0.85, thr_rap=0.15, thr_p36=0.05, thr_z99=3.0,
    )
    print(f"[Tail Consensus Filter] reverted {n_pruned} low-consensus tail FP hotspots ({time.time() - t_tf:.1f}s)", flush=True)

    ordered_keys = all_keys if is_full else (eo_keys + ir_keys)
    merged_raw = {**eo_swapped, **pruned_ir}
    final_sub = format_predictions_for_submission({k: merged_raw.get(k, []) for k in ordered_keys})

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(final_sub, f, ensure_ascii=False, allow_nan=False)

    checker_rc = None
    checker_stdout: List[str] = []
    if is_full and not args.no_check:
        mk_sub = PKG_ROOT / "author_kit" / "make_submission.py"
        chk = subprocess.run(
            [sys.executable, str(mk_sub), "--check", str(out_path), "--test-images", str(configs_dir / "test_images.csv")],
            capture_output=True, text=True,
        )
        checker_rc = chk.returncode
        checker_stdout = [ln for ln in chk.stdout.splitlines() if ln.strip()]
        print(f"[Checker] rc={checker_rc}\n" + "\n".join(checker_stdout), flush=True)
        if checker_rc != 0:
            print(chk.stderr, file=sys.stderr, flush=True)
            sys.exit(checker_rc)

    lbl_counts = collections.Counter(o["label"] for k in final_sub for o in final_sub[k])
    peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    peak_res_mb = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    summary = {
        "mode": "full" if is_full else f"smoke_{len(eo_keys)}eo_{len(ir_keys)}ir",
        "backend": resolved_backend,
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_gpu_allocated_mb": peak_alloc_mb,
        "peak_gpu_reserved_mb": peak_res_mb,
        "out_file": str(out_path),
        "out_sha256": sha256_file(out_path),
        "counts": dict(lbl_counts),
        "dense_keys_count": len(dense_keys),
        "h0plus_modes": dict(mode_counts),
        "tail_pruned": n_pruned,
        "checker_exit": checker_rc,
        "checker_stdout": checker_stdout,
    }
    if args.compare_against:
        ref_path = Path(args.compare_against).resolve()
        ref_sub = json.loads(ref_path.read_text(encoding="utf-8"))
        summary["compare_against"] = str(ref_path)
        summary["compare_against_sha256"] = sha256_file(ref_path)
        summary["parity"] = compare_submissions(final_sub, ref_sub)

    if args.report_out:
        rp = Path(args.report_out).resolve()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
