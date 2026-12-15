"""Portable dataset preparation and model training helpers (Training-only, zero Test access)."""

from __future__ import annotations

import collections
import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.features import _poly_mask_and_box, extract_image_module_features
from src.ir_clean_3ch import ir_to_clean_3ch
from src.ir_domain import augment_ir_domain, decode_ir_scalar, extract_ir_inv_panel_features, get_fwd_ironbow_lut, ir_to_3ch_bgr, is_pseudocolor, shift_normalize_ir_scalar
from src.ir_micro_panel import MICRO_FEAT_COLS, extract_micro_panel_features
from src.ir_preprocess import read_image_bgr
from src.morph_net import DualViewMorphNet, MEAN_6, STD_6, encode_crop_to_6ch_and_size, extract_dual_view_6ch
from src.paths import resolve_data_file, save_df_pickle
from src.stage2_patch_cnn import build_4ch_convnext_tiny, extract_4ch_patch


def classify_root_cause(label: str, reason: str) -> str:
    r = (reason or "").strip()
    if label == "crack":
        if "導電" in r or "電流" in r or "電性" in r or "不僅止於表面" in r or "非單純表層" in r:
            return "crack_conductive"
        if "衝擊" in r or "撞擊" in r or "外物" in r or "外力" in r:
            return "crack_impact"
        return "crack_surface"
    elif label == "hotspot":
        if "旁路二極體" in r or ("電池串" in r and "破裂" not in r):
            return "hs_diode_string"
        if "電池片" in r and ("裂紋" in r or "導電截面" in r or "電流路徑" in r or "局部" in r):
            return "hs_cell_crack"
        if "隱裂" in r or "電性異常" in r or "內部微裂" in r or "接觸電阻" in r or "接觸不良" in r:
            return "hs_hidden_elec"
        return "hs_module_crack"
    return label


def write_png_unicode(path: Path, img_bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError(f"Failed to encode PNG: {path}")
    enc.tofile(str(path))


def write_yolo_seg_label(json_path: Path, out_txt: Path, class_map: dict) -> int:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    w = float(data["imageWidth"])
    h = float(data["imageHeight"])
    lines = []
    anom_cnt = 0
    for sh in data.get("shapes", []):
        lbl = sh.get("label")
        if lbl not in class_map:
            continue
        cid = class_map[lbl]
        if cid == 1:
            anom_cnt += 1
        pts = np.asarray(sh["points"], dtype=np.float32)
        if len(pts) == 2:
            x0, y0 = float(min(pts[0, 0], pts[1, 0])), float(min(pts[0, 1], pts[1, 1]))
            x1, y1 = float(max(pts[0, 0], pts[1, 0])), float(max(pts[0, 1], pts[1, 1]))
            pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
        if len(pts) < 3:
            continue
        xs = np.clip(pts[:, 0] / w, 0.0, 1.0)
        ys = np.clip(pts[:, 1] / h, 0.0, 1.0)
        coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in zip(xs, ys))
        lines.append(f"{cid} {coords}")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return anom_cnt


def sim_dark_3ch(img_bgr: np.ndarray) -> np.ndarray:
    fg = img_bgr.max(axis=2) > 10
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    u = np.where(fg, np.clip(g * 0.80 - 15.0, 10.0, 255.0), 0.0).astype(np.uint8)
    return ir_to_3ch_bgr(cv2.cvtColor(u, cv2.COLOR_GRAY2BGR), keep_black_mask=True)


def sim_pseudo_3ch(img_bgr: np.ndarray, seed: int) -> np.ndarray:
    fg = img_bgr.max(axis=2) > 10
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    rng = np.random.default_rng(seed)
    ang = float(rng.uniform(0, 2 * np.pi))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ramp = 14.0 * (np.cos(ang) * (xx / w - 0.5) + np.sin(ang) * (yy / h - 0.5))
    u = np.where(fg, np.clip((g - 10.0) * 1.08 + 8.0 + ramp, 10.0, 255.0), 0.0).astype(np.uint8)
    fwd = get_fwd_ironbow_lut()
    col = np.where(fg[..., None], fwd[u], 0).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", col, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if ok:
        col = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return ir_to_3ch_bgr(col, keep_black_mask=True)


def prepare_eo_yolo_dataset(data_dir: Path, cv_folds: dict, out_dir: Path, val_fold: int = 1, anom_repeat: int = 3) -> Path:
    ds_root = out_dir / f"yolo_seg_eo_f{val_fold}"
    for sp in ("train", "val"):
        (ds_root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (ds_root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    tr_lines, va_lines = [], []
    cmap = {"solar_panel": 0, "crack": 1}
    for fid, info in sorted(cv_folds.items()):
        sp = "val" if int(info["fold"]) == val_fold else "train"
        src_img = resolve_data_file(data_dir, f"train/EO/image/{fid}.jpg")
        src_lbl = resolve_data_file(data_dir, f"train/EO/label/{fid}.json")
        dst_img = ds_root / "images" / sp / f"{fid}.jpg"
        dst_lbl = ds_root / "labels" / sp / f"{fid}.txt"
        if not dst_img.exists():
            shutil.copy2(src_img, dst_img)
        anom_cnt = write_yolo_seg_label(src_lbl, dst_lbl, cmap)
        if sp == "val":
            va_lines.append(str(dst_img.resolve()))
        else:
            tr_lines.append(str(dst_img.resolve()))
            if anom_cnt > 0:
                tr_lines.extend([str(dst_img.resolve())] * max(0, anom_repeat - 1))

    (ds_root / "train_list.txt").write_text("\n".join(tr_lines) + "\n", encoding="utf-8")
    (ds_root / "val_list.txt").write_text("\n".join(va_lines) + "\n", encoding="utf-8")
    yaml_p = ds_root / "data.yaml"
    yaml_p.write_text(
        f"path: {ds_root.resolve()}\ntrain: train_list.txt\nval: val_list.txt\nnames:\n  0: solar_panel\n  1: crack\n",
        encoding="utf-8",
    )
    print(f"[Prep EO] train_entries={len(tr_lines)}, val={len(va_lines)} -> {yaml_p}", flush=True)
    return yaml_p


def prepare_ir_v2_yolo_dataset(data_dir: Path, cv_folds: dict, out_dir: Path, val_fold: int = 1, anom_repeat: int = 2, seed: int = 2026) -> Path:
    ds_root = out_dir / f"yolo_seg_ir_f{val_fold}_v2"
    for sub in ("images/train", "labels/train", "images/val", "labels/val"):
        (ds_root / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tr_lines, va_lines = [], []
    cmap = {"solar_panel": 0, "hotspot": 1}

    for idx, (fid, info) in enumerate(sorted(cv_folds.items())):
        fold = int(info["fold"])
        src_img = resolve_data_file(data_dir, f"train/IR/image/{fid}.jpg")
        src_lbl = resolve_data_file(data_dir, f"train/IR/label/{fid}.json")
        im_raw = read_image_bgr(str(src_img))
        if fold == val_fold:
            clean_p = ds_root / "images" / "val" / f"{fid}.png"
            lbl_p = ds_root / "labels" / "val" / f"{fid}.txt"
            write_png_unicode(clean_p, ir_to_3ch_bgr(im_raw, keep_black_mask=True))
            write_yolo_seg_label(src_lbl, lbl_p, cmap)
            va_lines.append(str(clean_p.resolve()))
        else:
            clean_p = ds_root / "images" / "train" / f"{fid}.png"
            lbl_p = ds_root / "labels" / "train" / f"{fid}.txt"
            write_png_unicode(clean_p, ir_to_3ch_bgr(im_raw, keep_black_mask=True))
            anom_cnt = write_yolo_seg_label(src_lbl, lbl_p, cmap)
            tr_lines.append(str(clean_p.resolve()))
            n_dom = 2 if anom_cnt > 0 else 1
            for d_i in range(n_dom):
                aug_p = ds_root / "images" / "train" / f"{fid}_dom{d_i}.png"
                aug_lbl = ds_root / "labels" / "train" / f"{fid}_dom{d_i}.txt"
                write_png_unicode(aug_p, augment_ir_domain(im_raw, rng, p_pseudo=0.50))
                shutil.copy2(lbl_p, aug_lbl)
                tr_lines.append(str(aug_p.resolve()))
            if anom_cnt > 0:
                tr_lines.extend([str(clean_p.resolve())] * max(0, anom_repeat - 1))

    (ds_root / "train_list.txt").write_text("\n".join(tr_lines) + "\n", encoding="utf-8")
    (ds_root / "val_list.txt").write_text("\n".join(va_lines) + "\n", encoding="utf-8")
    yaml_p = ds_root / "data.yaml"
    yaml_p.write_text(
        f"path: {ds_root.resolve()}\ntrain: train_list.txt\nval: val_list.txt\nnames:\n  0: solar_panel\n  1: hotspot\n",
        encoding="utf-8",
    )
    print(f"[Prep IR-v2] train_entries={len(tr_lines)}, val={len(va_lines)} -> {yaml_p}", flush=True)
    return yaml_p


def augment_clean3ch_domain(im_raw: np.ndarray, rng: np.random.Generator, fwd_lut: np.ndarray, p_pseudo: float = 0.55) -> np.ndarray:
    """Apply strong +/-15..75 shading ramp + gain/gamma + Ironbow/JPEG BEFORE ir_to_clean_3ch."""
    fg = im_raw.max(axis=2) > 10
    t, _ = decode_ir_scalar(im_raw)
    h, w = t.shape
    gain = float(rng.uniform(0.75, 1.30))
    shift = float(rng.uniform(-35.0, 30.0))
    gamma = float(rng.uniform(0.80, 1.25))
    t_aug = ((np.clip(t, 0.0, 255.0) / 255.0) ** gamma) * 255.0
    t_aug = t_aug * gain + shift
    amp = float(rng.uniform(15.0, 75.0))
    ang = float(rng.choice([0.0, np.pi, rng.uniform(0, 2 * np.pi)]))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t_aug = t_aug + amp * (np.cos(ang) * (xx / max(1, w) - 0.5) + np.sin(ang) * (yy / max(1, h) - 0.5))
    t_u8 = np.where(fg, np.clip(t_aug, 10.0, 255.0), 0.0).astype(np.uint8)
    if rng.random() < p_pseudo:
        sim_bgr = np.where(fg[..., None], fwd_lut[t_u8], 0).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", sim_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(75, 96))])
        if ok:
            sim_bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return ir_to_clean_3ch(sim_bgr)
    return ir_to_clean_3ch(cv2.cvtColor(t_u8, cv2.COLOR_GRAY2BGR))


def prepare_clean3ch_p36_yolo_dataset(
    data_dir: Path, cv_folds: dict, out_dir: Path, val_fold: int = 1, seed: int = 20261203
) -> Path:
    """Prepare P36 Clean-3ch dataset (exact 2,238 train + 268 val entries matching original training)."""
    ds_root = out_dir / f"yolo_seg_ir_p36_f{val_fold}"
    for sub in ("images/train", "labels/train", "images/val", "labels/val"):
        (ds_root / sub).mkdir(parents=True, exist_ok=True)
    fwd_lut = get_fwd_ironbow_lut()
    rng = np.random.default_rng(seed)
    tr_lines, va_lines = [], []
    cmap = {"solar_panel": 0, "hotspot": 1}

    for fid, info in sorted(cv_folds.items()):
        fold = int(info["fold"])
        grp = info["group"]
        src_img = resolve_data_file(data_dir, f"train/IR/image/{fid}.jpg")
        src_lbl = resolve_data_file(data_dir, f"train/IR/label/{fid}.json")
        im_raw = read_image_bgr(str(src_img))
        if fold == val_fold:
            val_p = ds_root / "images" / "val" / f"{fid}.png"
            lbl_p = ds_root / "labels" / "val" / f"{fid}.txt"
            write_png_unicode(val_p, ir_to_clean_3ch(im_raw))
            write_yolo_seg_label(src_lbl, lbl_p, cmap)
            va_lines.append(str(val_p.resolve()))
        else:
            clean_p = ds_root / "images" / "train" / f"{fid}.png"
            lbl_p = ds_root / "labels" / "train" / f"{fid}.txt"
            write_png_unicode(clean_p, ir_to_clean_3ch(im_raw))
            anom_cnt = write_yolo_seg_label(src_lbl, lbl_p, cmap)
            tr_lines.append(str(clean_p.resolve()))
            n_dom = 2 if anom_cnt > 0 else 1
            for d_i in range(n_dom):
                aug_p = ds_root / "images" / "train" / f"{fid}_dom{d_i}.png"
                aug_lbl = ds_root / "labels" / "train" / f"{fid}_dom{d_i}.txt"
                write_png_unicode(aug_p, augment_clean3ch_domain(im_raw, rng, fwd_lut, p_pseudo=0.55))
                shutil.copy2(lbl_p, aug_lbl)
                tr_lines.append(str(aug_p.resolve()))
            if anom_cnt > 0:
                rep = 3 if grp == "G03" else 2
                tr_lines.extend([str(clean_p.resolve())] * (rep - 1))

    (ds_root / "train_list.txt").write_text("\n".join(tr_lines) + "\n", encoding="utf-8")
    (ds_root / "val_list.txt").write_text("\n".join(va_lines) + "\n", encoding="utf-8")
    yaml_p = ds_root / "data.yaml"
    yaml_p.write_text(
        f"path: {ds_root.resolve()}\ntrain: train_list.txt\nval: val_list.txt\nnames:\n  0: solar_panel\n  1: hotspot\n",
        encoding="utf-8",
    )
    print(f"[Prep P36] train_entries={len(tr_lines)}, val={len(va_lines)} -> {yaml_p}", flush=True)
    return yaml_p


def prepare_clean3ch_p36v2_yolo_dataset(
    data_dir: Path, cv_folds: dict, out_dir: Path, val_fold: int = 1, n_tiles: int = 450, n_anom_tiles: int = 340, seed: int = 20261204, use_bundled_2x2: bool = True
) -> Path:
    """Prepare P36-v2 dataset: exact 2,238 P36 entries + 450 2x2 dense tiles (2,688 train total)."""
    p36_root = out_dir / f"yolo_seg_ir_p36_f{val_fold}"
    if not (p36_root / "train_list.txt").exists() or not (p36_root / "val_list.txt").exists():
        prepare_clean3ch_p36_yolo_dataset(data_dir, cv_folds, out_dir, val_fold=val_fold)

    ds_root = out_dir / f"yolo_seg_ir_p36v2_f{val_fold}"
    for sub in ("images/train_2x2", "labels/train_2x2"):
        (ds_root / sub).mkdir(parents=True, exist_ok=True)

    tr_lines = [ln.strip() for ln in (p36_root / "train_list.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    va_lines = [ln.strip() for ln in (p36_root / "val_list.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]

    pkg_root = Path(__file__).resolve().parents[1]
    bundled_img_dir = pkg_root / "synthetic_data_2x2" / "images" / "train_2x2"
    bundled_lbl_dir = pkg_root / "synthetic_data_2x2" / "labels" / "train_2x2"
    if use_bundled_2x2 and n_tiles == 450 and bundled_img_dir.exists() and len(list(bundled_img_dir.glob("*.png"))) == 450:
        for png_p in sorted(bundled_img_dir.glob("*.png")):
            shutil.copy2(png_p, ds_root / "images" / "train_2x2" / png_p.name)
            lbl_src = bundled_lbl_dir / f"{png_p.stem}.txt"
            if lbl_src.exists():
                shutil.copy2(lbl_src, ds_root / "labels" / "train_2x2" / lbl_src.name)
            tr_lines.append(str((ds_root / "images" / "train_2x2" / png_p.name).resolve()))
    else:
        rng = np.random.default_rng(seed)
        cmap = {"solar_panel": 0, "hotspot": 1}
        anom_pool, norm_pool = [], []
        for fid, info in sorted(cv_folds.items()):
            if int(info["fold"]) == val_fold:
                continue
            ldata = json.loads(resolve_data_file(data_dir, f"train/IR/label/{fid}.json").read_text(encoding="utf-8"))
            shorts, has_anom = [], False
            for sh in ldata.get("shapes", []):
                if sh.get("label") not in cmap:
                    continue
                if sh.get("label") == "hotspot":
                    has_anom = True
                pts = np.asarray(sh["points"], dtype=np.float32)
                if len(pts) >= 3:
                    (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
                    shorts.append(float(min(rw, rh)))
            w_sample = 2.0 if (shorts and float(np.median(shorts)) >= 45.0) else 1.0
            (anom_pool if has_anom else norm_pool).append((fid, w_sample))

        anom_fids = [x[0] for x in anom_pool]
        anom_p = np.array([x[1] for x in anom_pool], dtype=np.float64)
        anom_p = anom_p / anom_p.sum()
        norm_fids = [x[0] for x in norm_pool]
        norm_p = np.array([x[1] for x in norm_pool], dtype=np.float64)
        norm_p = norm_p / norm_p.sum()

        def _rand_degrade(im: np.ndarray) -> np.ndarray:
            t, _ = decode_ir_scalar(im)
            fg = im.max(axis=2) > 10
            h, w = t.shape
            t = t * float(rng.uniform(0.75, 1.30)) + float(rng.uniform(-30.0, 25.0))
            if rng.random() < 0.7:
                amp = float(rng.uniform(8.0, 24.0))
                xx = np.linspace(-0.5, 0.5, w, dtype=np.float32)[None, :]
                t = t + amp * float(rng.choice([-1.0, 1.0])) * xx
            u8 = np.where(fg, np.clip(np.round(t), 10.0, 255.0), 0.0).astype(np.uint8)
            if rng.random() < 0.70:
                col = np.where(fg[..., None], get_fwd_ironbow_lut()[u8], 0).astype(np.uint8)
                ok, enc = cv2.imencode(".jpg", col, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(75, 93))])
                return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else col
            return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)

        for ti in range(n_tiles):
            if ti < n_anom_tiles:
                n_a = int(rng.integers(1, 4))
                n_n = 4 - n_a
                picks = list(rng.choice(anom_fids, size=n_a, replace=(len(anom_fids) < n_a), p=anom_p))
                picks.extend(list(rng.choice(norm_fids, size=n_n, replace=(len(norm_fids) < n_n), p=norm_p)))
            else:
                picks = list(rng.choice(norm_fids, size=4, replace=(len(norm_fids) < 4), p=norm_p))
            rng.shuffle(picks)

            im0 = read_image_bgr(str(resolve_data_file(data_dir, f"train/IR/image/{picks[0]}.jpg")))
            h0, w0 = im0.shape[:2]
            tw, th = w0 // 2, h0 // 2
            canvas = np.zeros((h0, w0, 3), dtype=np.uint8)
            offsets = [(0, 0), (tw, 0), (0, th), (tw, th)]
            tile_lines = []
            for qi, qfid in enumerate(picks):
                assert int(cv_folds[qfid]["fold"]) != val_fold
                ox, oy = offsets[qi]
                im_q = _rand_degrade(read_image_bgr(str(resolve_data_file(data_dir, f"train/IR/image/{qfid}.jpg"))))
                sh, sw = im_q.shape[:2]
                canvas[oy : oy + th, ox : ox + tw] = cv2.resize(im_q, (tw, th), interpolation=cv2.INTER_AREA)
                lbl_d = json.loads(resolve_data_file(data_dir, f"train/IR/label/{qfid}.json").read_text(encoding="utf-8"))
                sx, sy = (tw / float(sw)) / float(w0), (th / float(sh)) / float(h0)
                for s in lbl_d.get("shapes", []):
                    if s["label"] not in cmap:
                        continue
                    pts = np.asarray(s["points"], dtype=np.float32)
                    if len(pts) == 2:
                        x0, y0 = float(min(pts[0, 0], pts[1, 0])), float(min(pts[0, 1], pts[1, 1]))
                        x1, y1 = float(max(pts[0, 0], pts[1, 0])), float(max(pts[0, 1], pts[1, 1]))
                        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
                    if len(pts) < 3:
                        continue
                    coords = " ".join(
                        f"{np.clip(x * sx + ox / float(w0), 0.0, 1.0):.6f} {np.clip(y * sy + oy / float(h0), 0.0, 1.0):.6f}"
                        for x, y in pts
                    )
                    tile_lines.append(f"{cmap[s['label']]} {coords}")
            tp = ds_root / "images" / "train_2x2" / f"tile_{ti:04d}.png"
            tlp = ds_root / "labels" / "train_2x2" / f"tile_{ti:04d}.txt"
            write_png_unicode(tp, ir_to_clean_3ch(canvas))
            tlp.write_text("\n".join(tile_lines) + ("\n" if tile_lines else ""), encoding="utf-8")
            tr_lines.append(str(tp.resolve()))

    (ds_root / "train_list.txt").write_text("\n".join(tr_lines) + "\n", encoding="utf-8")
    (ds_root / "val_list.txt").write_text("\n".join(va_lines) + "\n", encoding="utf-8")
    yaml_p = ds_root / "data.yaml"
    yaml_p.write_text(
        f"path: {ds_root.resolve()}\ntrain: train_list.txt\nval: val_list.txt\nnames:\n  0: solar_panel\n  1: hotspot\n",
        encoding="utf-8",
    )
    print(f"[Prep P36-v2] train_entries={len(tr_lines)}, val={len(va_lines)} -> {yaml_p}", flush=True)
    return yaml_p


def install_rocm_seg_loss_patch() -> None:
    """In-process patch preventing ROCm boolean nonzero split mismatch in YOLO seg loss."""
    from ultralytics.utils.loss import v8SegmentationLoss
    from ultralytics.utils.ops import xyxy2xywh

    def safe_calc(self, fg_mask, masks, target_gt_idx, target_bboxes, batch_idx, proto, pred_masks, imgsz):
        _, _, mask_h, mask_w = proto.shape
        loss = 0
        target_bboxes_norm = target_bboxes / imgsz[[1, 0, 1, 0]]
        marea = xyxy2xywh(target_bboxes_norm)[..., 2:].prod(2)
        mxyxy = target_bboxes_norm * torch.tensor([mask_w, mask_h, mask_w, mask_h], device=proto.device)
        fg_cpu = fg_mask.detach().to("cpu")
        split_sizes = [int(x) for x in fg_cpu.sum(1).tolist()]
        fg_idx = fg_cpu.nonzero(as_tuple=True)[1].to(proto.device).split(split_sizes)
        for i, (idx, t_gt, p_m, pr, mx, ma) in enumerate(zip(fg_idx, target_gt_idx, pred_masks, proto, mxyxy, marea)):
            if idx.numel():
                midx = t_gt[idx]
                gt_mask = (masks[i] == (midx + 1).view(-1, 1, 1)).float() if self.overlap else masks[batch_idx.view(-1) == i][midx]
                loss += self.single_mask_loss(gt_mask, p_m[idx], pr, mx[idx], ma[idx])
            else:
                loss += (pr * 0).sum() + (p_m * 0).sum()
        return loss / fg_mask.sum()

    v8SegmentationLoss.calculate_segmentation_loss = safe_calc
    print("[ROCm Patch] Installed CPU-synced calculate_segmentation_loss patch.", flush=True)


def build_tabular_feature_tables(data_dir: Path, cv_folds: dict, out_dir: Path) -> None:
    """Rebuild Training-only tabular feature tables (gt_module_features.pkl & gt_ir_inv_features.pkl)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mod_rows, ir_inv_rows = [], []

    for fid, info in sorted(cv_folds.items()):
        fold = int(info["fold"])
        group = info["group"]
        eo_im = read_image_bgr(str(resolve_data_file(data_dir, f"train/EO/image/{fid}.jpg")))
        ir_im = read_image_bgr(str(resolve_data_file(data_dir, f"train/IR/image/{fid}.jpg")))
        eo_d = json.loads(resolve_data_file(data_dir, f"train/EO/label/{fid}.json").read_text(encoding="utf-8"))
        ir_d = json.loads(resolve_data_file(data_dir, f"train/IR/label/{fid}.json").read_text(encoding="utf-8"))

        eo_objs = [{"label": s["label"], "points": s["points"], "reason": s.get("reason", "")} for s in eo_d["shapes"]]
        ir_objs = [{"label": s["label"], "points": s["points"], "reason": s.get("reason", "")} for s in ir_d["shapes"]]
        eo_probs = [1.0 if o["label"] == "crack" else 0.0 for o in eo_objs]
        ir_probs = [1.0 if o["label"] == "hotspot" else 0.0 for o in ir_objs]

        ir_shift_bgr = cv2.cvtColor(shift_normalize_ir_scalar(ir_im), cv2.COLOR_GRAY2BGR)
        fe_eo = extract_image_module_features(eo_im, eo_objs, "EO", other_objs=ir_objs, other_anom_probs=ir_probs, other_shape=(ir_im.shape[1], ir_im.shape[0]))
        fe_ir = extract_image_module_features(ir_shift_bgr, ir_objs, "IR", other_objs=eo_objs, other_anom_probs=eo_probs, other_shape=(eo_im.shape[1], eo_im.shape[0]))

        for o, f in zip(eo_objs, fe_eo):
            is_a = 1 if o["label"] == "crack" else 0
            f.update({"fid": fid, "fold": fold, "group": group, "label": o["label"], "is_anom": is_a, "reason": o["reason"], "rc_cat": classify_root_cause(o["label"], o["reason"]) if is_a else "normal", "det_conf": 1.0, "fg_frac": 1.0, "cx": 0.0, "cy": 0.0, "dist_center": 0.0})
            mod_rows.append(f)
        for o, f in zip(ir_objs, fe_ir):
            is_a = 1 if o["label"] == "hotspot" else 0
            f.update({"fid": fid, "fold": fold, "group": group, "label": o["label"], "is_anom": is_a, "reason": o["reason"], "rc_cat": classify_root_cause(o["label"], o["reason"]) if is_a else "normal", "det_conf": 1.0, "fg_frac": 1.0, "cx": 0.0, "cy": 0.0, "dist_center": 0.0})
            mod_rows.append(f)

        ir_fg = ir_im.max(axis=2) > 10
        ir_g = cv2.cvtColor(ir_im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        ir_dark_u8 = np.where(ir_fg, np.clip(ir_g * 0.80 - 15.0, 10.0, 255.0), 0.0).astype(np.uint8)
        ir_dark_bgr = cv2.cvtColor(ir_dark_u8, cv2.COLOR_GRAY2BGR)

        fwd_lut = get_fwd_ironbow_lut()
        ih, iw = ir_g.shape
        iyy, ixx = np.mgrid[0:ih, 0:iw].astype(np.float32)
        ir_rng = np.random.default_rng(abs(hash(fid)) % (2 ** 31))
        iang = float(ir_rng.uniform(0, 2 * np.pi))
        iramp = 14.0 * (np.cos(iang) * (ixx / max(1, iw) - 0.5) + np.sin(iang) * (iyy / max(1, ih) - 0.5))
        ir_ps_u8 = np.where(ir_fg, np.clip((ir_g - 10.0) * 1.08 + 8.0 + iramp, 10.0, 255.0), 0.0).astype(np.uint8)
        ir_ps_col = np.where(ir_fg[..., None], fwd_lut[ir_ps_u8], 0).astype(np.uint8)
        ok_ps, enc_ps = cv2.imencode(".jpg", ir_ps_col, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok_ps:
            ir_ps_col = cv2.imdecode(enc_ps, cv2.IMREAD_COLOR)

        for vname, vim in (("clean", ir_im), ("dark", ir_dark_bgr), ("pseudo", ir_ps_col)):
            for o, inv in zip(ir_objs, extract_ir_inv_panel_features(vim, ir_objs)):
                inv.update({"fid": fid, "fold": fold, "group": group, "view": vname, "y": 1 if o["label"] == "hotspot" else 0})
                ir_inv_rows.append(inv)

    save_df_pickle(pd.DataFrame(mod_rows), out_dir / "gt_module_features.pkl")
    df_ir_inv = pd.DataFrame(ir_inv_rows)
    save_df_pickle(df_ir_inv, out_dir / "gt_ir_inv_features.pkl")
    print(f"[Tabular] Saved gt_module_features.pkl ({len(mod_rows)} rows) & gt_ir_inv_features.pkl ({len(ir_inv_rows)} rows)", flush=True)

    # Also build p1_micro_train_feats_seed20261127.pkl (clean + ironbow_q85 + 2x2 mosaic micro-panel features)
    from src.stage3_meta import IR_INV_ANOM_COLS

    fwd = get_fwd_ironbow_lut()
    micro_rows = []
    clean_imgs_ir, clean_shapes_ir = {}, {}
    for fid in sorted(cv_folds.keys()):
        clean_imgs_ir[fid] = read_image_bgr(str(resolve_data_file(data_dir, f"train/IR/image/{fid}.jpg")))
        clean_shapes_ir[fid] = json.loads(resolve_data_file(data_dir, f"train/IR/label/{fid}.json").read_text(encoding="utf-8")).get("shapes", [])

    def _compute_log_mad_z(arr: np.ndarray) -> np.ndarray:
        x = np.log1p(np.maximum(np.asarray(arr, dtype=np.float64), 0.0))
        if len(x) == 0:
            return x
        m = float(np.median(x))
        mad = float(np.median(np.abs(x - m)))
        return (x - m) / (0.10 + 1.4826 * mad)

    def _add_micro(fid_or_key: str, grp: str, fld: int, view: str, im_v: np.ndarray, shapes_v: list, src_fids=None):
        mf_list = extract_micro_panel_features(im_v, shapes_v)
        inv_list = extract_ir_inv_panel_features(im_v, shapes_v)
        z_phys_arr = _compute_log_mad_z(np.array([x["c_intr99_n"] for x in inv_list], dtype=np.float64)) if inv_list else np.array([])
        for i, (sh, mf, inv) in enumerate(zip(shapes_v, mf_list, inv_list)):
            rec = {
                "key": fid_or_key,
                "fid": src_fids[i] if src_fids is not None else fid_or_key,
                "group": grp,
                "fold": fld,
                "view": view,
                "y": 1 if sh["label"] == "hotspot" else 0,
                "phys_z": float(z_phys_arr[i]) if len(z_phys_arr) > i else 0.0,
            }
            rec.update(mf)
            for c in IR_INV_ANOM_COLS:
                rec[f"old_{c}"] = float(inv[c])
            micro_rows.append(rec)

    for fid in sorted(cv_folds.keys()):
        info = cv_folds[fid]
        g, f = info["group"], int(info["fold"])
        im0, sh0 = clean_imgs_ir[fid], clean_shapes_ir[fid]
        _add_micro(fid, g, f, "clean", im0, sh0)
        fg0 = im0.max(axis=2) > 10
        t0_ir, _ = decode_ir_scalar(im0)
        u0_ir = np.clip(np.round(t0_ir), 0, 255).astype(np.uint8)
        col_ib = np.where(fg0[..., None], fwd[u0_ir], 0).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", col_ib, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            col_ib = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        _add_micro(fid, g, f, "ironbow_q85", col_ib, sh0)

        col_inf = np.where(fg0[..., None], cv2.applyColorMap(u0_ir, cv2.COLORMAP_INFERNO), 0).astype(np.uint8)
        ok_i, enc_i = cv2.imencode(".jpg", col_inf, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok_i:
            col_inf = cv2.imdecode(enc_i, cv2.IMREAD_COLOR)
        _add_micro(fid, g, f, "unseen_inferno_q85", col_inf, sh0)

    by_g = collections.defaultdict(list)
    for fid in sorted(cv_folds.keys()):
        by_g[cv_folds[fid]["group"]].append(fid)
    for g in sorted(by_g.keys()):
        for fb in (0, 1):
            sub_fids = [x for x in by_g[g] if (int(cv_folds[x]["fold"]) == 1) == (fb == 1)]
            for ci in range(0, len(sub_fids), 4):
                chunk = sub_fids[ci : ci + 4]
                h0, w0 = clean_imgs_ir[chunk[0]].shape[:2]
                tw, th = w0 // 2, h0 // 2
                canvas = np.zeros((h0, w0, 3), dtype=np.uint8)
                m_shapes, m_fids = [], []
                for qi, fid in enumerate(chunk):
                    ox, oy = [(0, 0), (tw, 0), (0, th), (tw, th)][qi]
                    im_s = clean_imgs_ir[fid]
                    sh_im, sw_im = im_s.shape[:2]
                    canvas[oy : oy + th, ox : ox + tw] = cv2.resize(im_s, (tw, th), interpolation=cv2.INTER_AREA)
                    sx, sy = tw / float(sw_im), th / float(sh_im)
                    for s in clean_shapes_ir[fid]:
                        s2 = dict(s)
                        s2["points"] = [[round(float(x) * sx + ox, 2), round(float(y) * sy + oy, 2)] for x, y in s["points"]]
                        m_shapes.append(s2)
                        m_fids.append(fid)
                fg_c = canvas.max(axis=2) > 10
                t_c, _ = decode_ir_scalar(canvas)
                col_c = np.where(fg_c[..., None], fwd[np.clip(np.round(t_c), 0, 255).astype(np.uint8)], 0).astype(np.uint8)
                ok, enc = cv2.imencode(".jpg", col_c, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    col_c = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                _add_micro(f"{g}_f{fb}_m{ci // 4:03d}", g, fb, "downscale_2x2_ironbow_q85", col_c, m_shapes, src_fids=m_fids)

    save_df_pickle(pd.DataFrame(micro_rows), out_dir / "p1_micro_train_feats_seed20261127.pkl")
    print(f"[Tabular] Saved p1_micro_train_feats_seed20261127.pkl ({len(micro_rows)} rows)", flush=True)
