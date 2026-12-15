"""Portable DualViewMorphNet V1 and V3 (Raptor-12 continual pretraining + fine-tuning) trainers."""

from __future__ import annotations

import collections
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.features import _poly_mask_and_box
from src.ir_domain import decode_ir_scalar, get_fwd_ironbow_lut
from src.ir_preprocess import read_image_bgr
from src.morph_net import DualViewMorphNet, MEAN_6, STD_6, encode_crop_to_6ch_and_size, extract_dual_view_6ch
from src.paths import resolve_data_file
from src.train_helpers import classify_root_cause

PRETRAIN_SEED = 202612029
NON_IRONBOW_CMAPS = [
    cv2.COLORMAP_HOT, cv2.COLORMAP_PLASMA, cv2.COLORMAP_MAGMA,
    cv2.COLORMAP_JET, cv2.COLORMAP_TURBO, cv2.COLORMAP_VIRIDIS, cv2.COLORMAP_CIVIDIS,
]


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _jpeg_roundtrip(img: np.ndarray, q: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    if not ok:
        return img
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return dec if dec is not None else img


def _average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(y_true) == 0 or y_true.sum() == 0:
        return 0.0
    order = np.argsort(-y_score)
    yt = y_true[order]
    tp_cum = np.cumsum(yt)
    ranks = np.arange(1, len(yt) + 1, dtype=np.float32)
    return float((tp_cum / ranks)[yt == 1].sum() / y_true.sum())


def _compute_morphology_target(t_img: np.ndarray, pts, fg_all: np.ndarray, label: str, rc_cat: Optional[str], pad_frac: float = 0.60) -> np.ndarray:
    if label != "hotspot":
        return np.zeros(4, dtype=np.float32)
    h, w = t_img.shape[:2]
    mask, x0, y0, x1, y1 = _poly_mask_and_box(pts, w, h)
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    px, py = int(round(bw * pad_frac)), int(round(bh * pad_frac))
    cx0, cy0, cx1, cy1 = max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)
    tmask_crop = np.zeros((cy1 - cy0, cx1 - cx0), dtype=bool)
    tmask_crop[y0 - cy0 : y1 - cy0, x0 - cx0 : x1 - cx0] = mask
    ctx_fg = fg_all[cy0:cy1, cx0:cx1]
    neigh_fg = ctx_fg & (~tmask_crop)
    t_crop = t_img[cy0:cy1, cx0:cx1]
    ref = t_crop[neigh_fg] if neigh_fg.sum() >= 16 else (t_crop[ctx_fg] if ctx_fg.sum() >= 16 else t_crop.reshape(-1))
    neigh_med = float(np.median(ref))
    p_vals = t_crop[tmask_crop] if tmask_crop.any() else t_crop.reshape(-1)
    hot_ex = p_vals - neigh_med
    max_ex, med_ex = (float(np.max(hot_ex)), float(np.median(hot_ex))) if len(hot_ex) else (0.0, 0.0)
    hot_frac = float(np.mean(hot_ex >= max(10.0, 0.5 * max_ex))) if len(hot_ex) else 0.0
    y_small = 1.0 if (hot_frac < 0.28 or rc_cat == "hs_cell_crack") else 0.0
    y_stripe = 1.0 if (0.28 <= hot_frac < 0.65 or rc_cat == "hs_diode_string") else 0.0
    y_whole = 1.0 if (hot_frac >= 0.65 or (med_ex >= 12.0 and rc_cat == "hs_module_crack")) else 0.0
    return np.array([1.0, y_small, y_stripe, y_whole], dtype=np.float32)


def _primary_morph_name(y4: np.ndarray) -> str:
    if y4[3] >= 0.5:
        return "whole_panel"
    if y4[2] >= 0.5:
        return "stripe_partial"
    return "small_peak"


def _preload_clean_ir(data_dir: Path, cv_folds: dict, size: int = 128) -> dict:
    records_by_fid = {}
    for fid in sorted(cv_folds.keys()):
        info = cv_folds[fid]
        im = read_image_bgr(str(resolve_data_file(data_dir, f"train/IR/image/{fid}.jpg")))
        t_img, _ = decode_ir_scalar(im)
        fg_all = im.max(axis=2) > 10
        h, w = t_img.shape[:2]
        shapes = json.loads(resolve_data_file(data_dir, f"train/IR/label/{fid}.json").read_text(encoding="utf-8")).get("shapes", [])
        tr_pos, tr_neg, val_items = [], [], []
        for sh in shapes:
            lt = sh["label"]
            if lt not in ("hotspot", "solar_panel"):
                continue
            pts = sh["points"]
            rc = classify_root_cause("hotspot", sh.get("reason", "")) if lt == "hotspot" else None
            y4 = _compute_morphology_target(t_img, pts, fg_all, lt, rc, pad_frac=0.60)
            mask, x0, y0, x1, y1 = _poly_mask_and_box(pts, w, h)
            bw, bh = max(1, x1 - x0), max(1, y1 - y0)
            area = float(mask.sum()) if mask.any() else float(bw * bh)
            arr_p = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
            rect = cv2.minAreaRect(arr_p)
            rot_short = max(2.0, min(float(rect[1][0]), float(rect[1][1])))
            px, py = int(round(bw * 0.60)), int(round(bh * 0.60))
            cx0, cy0, cx1, cy1 = max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)
            tmask_crop = np.zeros((cy1 - cy0, cx1 - cx0), dtype=bool)
            tmask_crop[y0 - cy0 : y1 - cy0, x0 - cx0 : x1 - cx0] = mask
            ctx_fg = fg_all[cy0:cy1, cx0:cx1]
            t_crop = np.clip(np.round(t_img[cy0:cy1, cx0:cx1]), 0.0, 255.0).astype(np.uint8)
            nf = ctx_fg & (~tmask_crop)
            n_med = float(np.median(t_crop[nf] if nf.sum() >= 16 else (t_crop[ctx_fg] if ctx_fg.sum() >= 16 else t_crop)))
            ys_m, xs_m = np.where(tmask_crop)
            if len(ys_m) > 0:
                my0, my1, mx0, mx1 = int(ys_m.min()), int(ys_m.max()) + 1, int(xs_m.min()), int(xs_m.max()) + 1
                sub_m = tmask_crop[my0:my1, mx0:mx1]
                d_sub = np.where(sub_m, np.clip(t_crop[my0:my1, mx0:mx1].astype(np.float32) - n_med, 0.0, None), 0.0)
                ex_p95 = float(np.percentile(d_sub[sub_m], 95))
            else:
                d_sub, ex_p95 = np.zeros((4, 4), dtype=np.float32), 0.0
            rec = {
                "t_crop": t_crop, "ctx_fg": ctx_fg, "tmask": tmask_crop, "bw": float(bw), "bh": float(bh), "area": area,
                "rot_short": rot_short, "group": info["group"], "y4": y4,
                "morph": _primary_morph_name(y4) if y4[0] >= 0.5 else "normal",
                "delta_tight": d_sub.astype(np.float32), "excess_p95": ex_p95,
            }
            (tr_pos if lt == "hotspot" else tr_neg).append(rec)
            p6, sv = extract_dual_view_6ch(im, pts, all_fg_mask=fg_all, size=size, pad_frac=0.60)
            val_items.append((p6, sv, y4))
        records_by_fid[fid] = {"fold": int(info["fold"]), "group": info["group"], "tr_pos": tr_pos, "tr_neg": tr_neg, "val_items": val_items}
    return records_by_fid


class _DualViewEvalDs(Dataset):
    def __init__(self, patches, svecs, y4s):
        self.patches, self.svecs, self.y4s = patches, svecs, y4s
    def __len__(self): return len(self.patches)
    def __getitem__(self, idx):
        x = (self.patches[idx].transpose(2, 0, 1).astype(np.float32) / 255.0 - MEAN_6) / STD_6
        return torch.from_numpy(x), torch.from_numpy(self.svecs[idx]), torch.from_numpy(self.y4s[idx])


class _DualViewTrainDs(Dataset):
    def __init__(self, samples, neg_by_group, all_neg_groups, size: int = 128, seed: int = 42, multi_cmap: bool = False):
        self.samples, self.neg_by_group, self.all_neg_groups = samples, neg_by_group, all_neg_groups
        self.size, self.multi_cmap = size, multi_cmap
        self.rng = np.random.default_rng(seed)

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        item, rng = self.samples[idx], self.rng
        y4 = item["y4"].copy()
        did_tr = False
        if y4[0] >= 0.5 and rng.random() < 0.25:
            cgs = [g for g in self.all_neg_groups if g != item["group"] and self.neg_by_group[g]]
            if cgs:
                hg = cgs[int(rng.integers(0, len(cgs)))]
                host = self.neg_by_group[hg][int(rng.integers(0, len(self.neg_by_group[hg])))]
                t_work, ctx_fg, tmask = host["t_crop"].astype(np.float32).copy(), host["ctx_fg"].copy(), host["tmask"].copy()
                ys_h, xs_h = np.where(tmask)
                if len(ys_h) > 0:
                    hy0, hy1, hx0, hx1 = int(ys_h.min()), int(ys_h.max()) + 1, int(xs_h.min()), int(xs_h.max()) + 1
                    d_rs = cv2.resize(item["delta_tight"], (hx1 - hx0, hy1 - hy0), interpolation=cv2.INTER_LINEAR)
                    sm = tmask[hy0:hy1, hx0:hx1]
                    t_work[hy0:hy1, hx0:hx1] = np.where(sm, t_work[hy0:hy1, hx0:hx1] + d_rs, t_work[hy0:hy1, hx0:hx1])
                    bw, bh, area, rot_short = host["bw"], host["bh"], host["area"], host["rot_short"]
                    did_tr = True
        if not did_tr:
            t_work, ctx_fg, tmask = item["t_crop"].astype(np.float32).copy(), item["ctx_fg"].copy(), item["tmask"].copy()
            bw, bh, area, rot_short = item["bw"], item["bh"], item["area"], item["rot_short"]

        max_dim = max(bw, bh)
        if self.multi_cmap:
            u_sc = float(rng.random())
            if u_sc < 0.35:
                sc, is_ps = float(rng.uniform(0.85, 1.15)), bool(rng.random() < 0.50)
            elif u_sc < 0.70:
                sc, is_ps = (float(rng.uniform(24.0, 38.0) / rot_short) if rot_short > 38.0 else float(rng.uniform(0.85, 1.15))), bool(rng.random() < 0.70)
            elif u_sc < 0.85:
                sc, is_ps = (float(rng.uniform(31.0, 36.0) / max_dim) if max_dim > 37.0 else float(rng.uniform(0.85, 1.15))), bool(rng.random() < 0.65)
            else:
                sc, is_ps = (float(rng.uniform(13.0, 19.5) / max_dim) if max_dim > 19.5 else float(rng.uniform(0.85, 1.15))), bool(rng.random() < 0.25)
        else:
            is_ps = (rng.random() < 0.55)
            sc = float(rng.uniform(31.0, 36.0) / max_dim) if (is_ps and max_dim > 37.0) else (float(rng.uniform(13.0, 18.5) / max_dim) if (not is_ps and rng.random() < 0.50 and max_dim > 19.0) else float(rng.uniform(0.85, 1.15)))

        if abs(sc - 1.0) > 0.05:
            ch, cw = t_work.shape[:2]
            nh, nw = max(8, int(round(ch * sc))), max(8, int(round(cw * sc)))
            t_work = cv2.resize(t_work, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
            ctx_fg = cv2.resize(ctx_fg.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
            tmask = cv2.resize(tmask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
            bw, bh, area = max(2.0, bw * sc), max(2.0, bh * sc), max(4.0, area * sc * sc)

        ch, cw = t_work.shape[:2]
        t_work = t_work * float(rng.uniform(0.80, 1.25)) + float(rng.uniform(-25.0, 20.0))
        if rng.random() < 0.55:
            amp, ang = float(rng.uniform(4.0, 14.0)), float(rng.uniform(0.0, 2.0 * np.pi))
            yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
            t_work = t_work + amp * (np.cos(ang) * (xx / max(1, cw) - 0.5) + np.sin(ang) * (yy / max(1, ch) - 0.5))

        u8 = np.where(ctx_fg, np.clip(np.round(t_work), 10.0, 255.0), 0.0).astype(np.uint8)
        if is_ps:
            cmaps = NON_IRONBOW_CMAPS if self.multi_cmap else [cv2.COLORMAP_HOT, cv2.COLORMAP_PLASMA, cv2.COLORMAP_MAGMA]
            if rng.random() < (0.45 if self.multi_cmap else 0.65):
                bgr_sim = np.where(ctx_fg[..., None], get_fwd_ironbow_lut()[u8], 0).astype(np.uint8)
            else:
                bgr_sim = np.where(ctx_fg[..., None], cv2.applyColorMap(u8, int(rng.choice(cmaps))), 0).astype(np.uint8)
            bgr_sim = _jpeg_roundtrip(bgr_sim, int(rng.integers(72, 95)))
        else:
            bgr_sim = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
            if rng.random() < 0.75:
                bgr_sim = _jpeg_roundtrip(bgr_sim, int(rng.integers(78, 96)))

        p6, svec = encode_crop_to_6ch_and_size(bgr_sim, tmask, ctx_fg, bw, bh, area, size=self.size)
        if rng.random() < 0.5: p6 = p6[:, ::-1, :]
        if rng.random() < 0.5: p6 = p6[::-1, :, :]
        rk = int(rng.integers(0, 4))
        if rk:
            p6 = np.rot90(p6, rk, axes=(0, 1))
            if rk % 2 == 1:
                svec[0], svec[1] = svec[1], svec[0]
                bw, bh = bh, bw
                svec[3] = np.clip(bw / max(bh, 1.0), 0.2, 5.0) / 5.0
        p6 = np.ascontiguousarray(p6)
        x = (p6.transpose(2, 0, 1).astype(np.float32) / 255.0 - MEAN_6) / STD_6
        return torch.from_numpy(x), torch.from_numpy(svec), torch.from_numpy(y4)


def train_morph_v1_full(
    data_dir: Path, cv_folds: dict, out_dir: Path, val_fold: int = 1, epochs: int = 12, batch_size: int = 32, lr: float = 2e-4, size: int = 128
) -> Path:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 20261129 + val_fold
    set_deterministic_seed(seed)
    recs = _preload_clean_ir(data_dir, cv_folds, size=size)
    tr_pos, tr_neg_hard, tr_neg_easy = [], [], []
    neg_by_group = collections.defaultdict(list)
    va_p, va_s, va_y = [], [], []

    for fid in sorted(recs.keys()):
        inf = recs[fid]
        if inf["fold"] == val_fold:
            for p6, sv, y4 in inf["val_items"]:
                va_p.append(p6); va_s.append(sv); va_y.append(y4)
        else:
            tr_pos.extend(inf["tr_pos"])
            for j, ni in enumerate(sorted(inf["tr_neg"], key=lambda x: -x["excess_p95"])):
                neg_by_group[ni["group"]].append(ni)
                (tr_neg_hard if (j < 3 or ni["excess_p95"] >= 10.0) else tr_neg_easy).append(ni)

    gm = collections.Counter((x["group"], x["morph"]) for x in tr_pos)
    pos_bal = [x for x in tr_pos for _ in range(max(1, min(12, int(round(60.0 / max(1, gm[(x["group"], x["morph"])]))))))]
    rng = np.random.default_rng(seed)
    e_idx = rng.choice(len(tr_neg_easy), size=min(len(tr_neg_easy), 2200), replace=False) if tr_neg_easy else []
    tr_samples = pos_bal + tr_neg_hard + [tr_neg_easy[int(i)] for i in e_idx]
    all_ngs = sorted(g for g, lst in neg_by_group.items() if lst)

    tr_dl = DataLoader(_DualViewTrainDs(tr_samples, neg_by_group, all_ngs, size=size, seed=seed, multi_cmap=False), batch_size=batch_size, shuffle=True, num_workers=0)
    va_dl = DataLoader(_DualViewEvalDs(va_p, va_s, va_y), batch_size=64, shuffle=False, num_workers=0)

    tr_y_any = np.array([x["y4"][0] for x in tr_samples], dtype=np.float32)
    pw_any = torch.tensor([min(4.0, max(1.0, float((tr_y_any < 0.5).sum()) / max(1.0, float((tr_y_any >= 0.5).sum()))))], device=dev)
    bce_any, bce_m = nn.BCEWithLogitsLoss(pos_weight=pw_any), nn.BCEWithLogitsLoss()
    model = DualViewMorphNet(pretrained=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda") if dev.type == "cuda" else None

    save_dir = out_dir / "ir_morph_v1" / f"fold{val_fold}"
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "best.pt"
    best_ap = -1.0
    va_y_any = (np.stack(va_y)[:, 0] >= 0.5).astype(np.int32)

    for ep in range(1, epochs + 1):
        model.train()
        for xb, sb, yb in tr_dl:
            xb, sb, yb = xb.to(dev, non_blocking=True), sb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg = model(xb, sb)
                    loss = bce_any(lg[:, 0:1], yb[:, 0:1]) + 0.5 * bce_m(lg[:, 1:4], yb[:, 1:4])
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                lg = model(xb, sb)
                loss = bce_any(lg[:, 0:1], yb[:, 0:1]) + 0.5 * bce_m(lg[:, 1:4], yb[:, 1:4])
                loss.backward(); opt.step()
        sched.step()
        model.eval()
        vps = []
        with torch.no_grad():
            for xb, sb, _ in va_dl:
                xb, sb = xb.to(dev, non_blocking=True), sb.to(dev, non_blocking=True)
                l1, l2 = model(xb, sb), model(torch.flip(xb, dims=[3]), sb)
                vps.append(torch.sigmoid(0.5 * (l1 + l2)).float().cpu().numpy()[:, 0])
        ap = _average_precision(va_y_any, np.concatenate(vps))
        if ap > best_ap:
            best_ap = ap
            torch.save({"model": model.state_dict(), "mode": f"fold{val_fold}", "pretrained": True, "size": size, "best_ap": ap, "best_ep": ep}, best_path)
        print(f"[Morph-V1 Full] ep {ep:02d}/{epochs} val_ap={ap:.4f} (best={best_ap:.4f})", flush=True)
    return best_path


def _resolve_raptor_crop_path(rel_path: str, external_data_dir: Path) -> Path:
    p1 = external_data_dir.parent / rel_path
    if p1.exists():
        return p1
    p2 = external_data_dir / Path(rel_path).relative_to("external_data")
    if p2.exists():
        return p2
    # Fallback: search by image filename inside external_data_dir
    fname = Path(rel_path).name
    p3 = external_data_dir / "InfraredSolarModules" / "InfraredSolarModules" / "images" / fname
    return p3 if p3.exists() else p1


def run_raptor_pretrain_and_finetune(
    data_dir: Path, cv_folds: dict, configs_dir: Path, external_data_dir: Path, out_dir: Path, val_fold: int = 1, pretrain_epochs: int = 8, finetune_epochs: int = 12
) -> Path:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp = json.loads((configs_dir / "p15_raptor_split.json").read_text(encoding="utf-8"))
    classes = sp["classes"]
    c2i = {c: i for i, c in enumerate(classes)}
    no_cls = c2i["No-Anomaly"]

    tr_crops, tr_lbls, va_crops, va_lbls, no_tr = [], [], [], [], []
    for rec in sp["records"]:
        img_p = _resolve_raptor_crop_path(rec["rel_path"], external_data_dir)
        im = cv2.imdecode(np.fromfile(str(img_p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(f"Missing InfraredSolarModules image: {img_p}")
        y = c2i[rec["anomaly_class"]]
        if rec["split"] == "train":
            tr_crops.append(im); tr_lbls.append(y)
            if y == no_cls: no_tr.append(im)
        else:
            va_crops.append(im); va_lbls.append(y)

    class _RaptorDs(Dataset):
        def __init__(self, crops, lbls, no_tr_crops, no_cls_idx: int, train: bool, seed: int):
            self.crops, self.lbls, self.no_tr_crops, self.no_cls, self.train = crops, lbls, no_tr_crops, int(no_cls_idx), train
            self.rng = np.random.default_rng(seed)
        def __len__(self): return len(self.crops)
        def __getitem__(self, idx):
            rng = self.rng if self.train else np.random.default_rng(PRETRAIN_SEED + idx)
            crop, y_c = self.crops[idx], int(self.lbls[idx])
            is_a = (y_c != self.no_cls)
            h, w = crop.shape[:2]; seam = 2; gh, gw = 3 * h + 2 * seam, 3 * w + 2 * seam
            grid = np.zeros((gh, gw), dtype=np.float32)
            ctx_fg = np.zeros((gh, gw), dtype=bool); tmask = np.zeros((gh, gw), dtype=bool)
            anchor = float(np.percentile(crop, 30)) if is_a else float(np.median(crop))
            for rr in range(3):
                for cc in range(3):
                    y0, x0 = rr * (h + seam), cc * (w + seam)
                    ctx_fg[y0 : y0 + h, x0 : x0 + w] = True
                    if rr == 1 and cc == 1:
                        grid[y0 : y0 + h, x0 : x0 + w] = crop.astype(np.float32); tmask[y0 : y0 + h, x0 : x0 + w] = True
                    else:
                        nb = self.no_tr_crops[int(rng.integers(0, len(self.no_tr_crops)))].astype(np.float32)
                        grid[y0 : y0 + h, x0 : x0 + w] = np.clip(nb + (anchor - float(np.median(nb))) * float(rng.uniform(0.60, 0.95)), 10.0, 255.0)
            bw, bh, area = float(w), float(h), float(w * h)
            u8 = np.where(ctx_fg, np.clip(np.round(grid), 10.0, 255.0), 0.0).astype(np.uint8)
            if self.train and rng.random() < 0.55:
                if rng.random() < 0.45:
                    bgr = np.where(ctx_fg[..., None], get_fwd_ironbow_lut()[u8], 0).astype(np.uint8)
                else:
                    bgr = np.where(ctx_fg[..., None], cv2.applyColorMap(u8, int(rng.choice(NON_IRONBOW_CMAPS))), 0).astype(np.uint8)
                bgr = _jpeg_roundtrip(bgr, int(rng.integers(72, 95)))
            else:
                bgr = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
            p6, svec = encode_crop_to_6ch_and_size(bgr, tmask, ctx_fg, bw, bh, area, size=128)
            x = (np.ascontiguousarray(p6).transpose(2, 0, 1).astype(np.float32) / 255.0 - MEAN_6) / STD_6
            return torch.from_numpy(x), torch.from_numpy(svec), np.int64(y_c), torch.tensor([1.0 if is_a else 0.0], dtype=torch.float32)

    save_dir = out_dir / "ir_morph_v3_raptor_pretrain"
    save_dir.mkdir(parents=True, exist_ok=True)
    backbone_path = save_dir / "raptor_6ch_backbone.pt"

    set_deterministic_seed(PRETRAIN_SEED)
    tr_dl = DataLoader(_RaptorDs(tr_crops, tr_lbls, no_tr, no_cls, True, PRETRAIN_SEED + 1), batch_size=64, shuffle=True, num_workers=0)
    va_dl = DataLoader(_RaptorDs(va_crops, va_lbls, no_tr, no_cls, False, PRETRAIN_SEED + 2), batch_size=64, shuffle=False, num_workers=0)

    base_net = DualViewMorphNet(pretrained=True).to(dev)
    in_f = base_net.head.in_features
    h12, hbin = nn.Linear(in_f, len(classes)).to(dev), nn.Linear(in_f, 1).to(dev)
    cls_cnt = np.bincount(np.asarray(tr_lbls, dtype=np.int64), minlength=len(classes)).astype(np.float32)
    cw = (cls_cnt.max() / np.maximum(cls_cnt, 1.0)) ** 0.5
    ce_l = nn.CrossEntropyLoss(weight=torch.from_numpy(cw / cw.mean()).to(dev))
    bce_b = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(list(base_net.backbone.parameters()) + list(base_net.norm.parameters()) + list(base_net.size_mlp.parameters()) + list(h12.parameters()) + list(hbin.parameters()), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pretrain_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda") if dev.type == "cuda" else None

    best_score = -1.0
    for ep in range(1, pretrain_epochs + 1):
        base_net.train(); h12.train(); hbin.train()
        for xb, sb, yc, yb in tr_dl:
            xb, sb, yc, yb = xb.to(dev), sb.to(dev), yc.to(dev), yb.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(scaler is not None)):
                f = base_net.norm(base_net.avgpool(base_net.backbone.features(xb)).flatten(1))
                j = torch.cat([f, base_net.size_mlp(sb)], dim=1)
                loss = ce_l(h12(j), yc) + 0.5 * bce_b(hbin(j), yb)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
        sched.step()
        base_net.eval(); hbin.eval()
        ps, gs = [], []
        with torch.no_grad():
            for xb, sb, _, yb in va_dl:
                f = base_net.norm(base_net.avgpool(base_net.backbone.features(xb.to(dev))).flatten(1))
                ps.append(torch.sigmoid(hbin(torch.cat([f, base_net.size_mlp(sb.to(dev))], dim=1))).squeeze(1).cpu().numpy())
                gs.append(yb.squeeze(1).numpy())
        ap = _average_precision(np.concatenate(gs).astype(np.int32), np.concatenate(ps))
        if ap > best_score:
            best_score = ap
            torch.save({"backbone": base_net.backbone.state_dict(), "norm": base_net.norm.state_dict(), "size_mlp": base_net.size_mlp.state_dict(), "val_anom_ap": ap}, backbone_path)
        print(f"[Raptor Pretrain] ep {ep:02d}/{pretrain_epochs} val_anom_ap={ap:.4f}", flush=True)

    # Fine-tune cleanly on Fold-1 with discriminative LR
    ft_seed = 202612021
    set_deterministic_seed(ft_seed)
    recs = _preload_clean_ir(data_dir, cv_folds, size=128)
    tr_pos, tr_neg_hard, tr_neg_easy = [], [], []
    neg_by_group = collections.defaultdict(list)
    va_p, va_s, va_y = [], [], []
    for fid in sorted(recs.keys()):
        inf = recs[fid]
        if inf["fold"] == val_fold:
            for p6, sv, y4 in inf["val_items"]:
                va_p.append(p6); va_s.append(sv); va_y.append(y4)
        else:
            tr_pos.extend(inf["tr_pos"])
            for j, ni in enumerate(sorted(inf["tr_neg"], key=lambda x: -x["excess_p95"])):
                neg_by_group[ni["group"]].append(ni)
                (tr_neg_hard if (j < 3 or ni["excess_p95"] >= 10.0) else tr_neg_easy).append(ni)
    gm = collections.Counter((x["group"], x["morph"]) for x in tr_pos)
    pos_bal = [x for x in tr_pos for _ in range(max(1, min(12, int(round(60.0 / max(1, gm[(x["group"], x["morph"])]))))))]
    rng = np.random.default_rng(ft_seed)
    e_idx = rng.choice(len(tr_neg_easy), size=min(len(tr_neg_easy), 2200), replace=False) if tr_neg_easy else []
    tr_samples = pos_bal + tr_neg_hard + [tr_neg_easy[int(i)] for i in e_idx]
    all_ngs = sorted(g for g, lst in neg_by_group.items() if lst)
    ft_tr_dl = DataLoader(_DualViewTrainDs(tr_samples, neg_by_group, all_ngs, size=128, seed=ft_seed + 1, multi_cmap=True), batch_size=32, shuffle=True, num_workers=0)
    ft_va_dl = DataLoader(_DualViewEvalDs(va_p, va_s, va_y), batch_size=64, shuffle=False, num_workers=0)

    pre = torch.load(str(backbone_path), map_location="cpu", weights_only=False)
    model = DualViewMorphNet(pretrained=False)
    model.backbone.load_state_dict(pre["backbone"]); model.norm.load_state_dict(pre["norm"]); model.size_mlp.load_state_dict(pre["size_mlp"])
    model = model.to(dev)

    tr_y_any = np.array([x["y4"][0] for x in tr_samples], dtype=np.float32)
    pw_any = torch.tensor([min(4.0, max(1.0, float((tr_y_any < 0.5).sum()) / max(1.0, float((tr_y_any >= 0.5).sum()))))], device=dev)
    bce_any, bce_m = nn.BCEWithLogitsLoss(pos_weight=pw_any), nn.BCEWithLogitsLoss()
    ft_opt = torch.optim.AdamW([
        {"params": list(model.backbone.parameters()) + list(model.norm.parameters()), "lr": 1e-4},
        {"params": list(model.size_mlp.parameters()) + list(model.head.parameters()), "lr": 2e-4},
    ], weight_decay=1e-4)
    ft_sched = torch.optim.lr_scheduler.CosineAnnealingLR(ft_opt, T_max=finetune_epochs, eta_min=1e-6)

    ft_dir = save_dir / f"fold{val_fold}"
    ft_dir.mkdir(parents=True, exist_ok=True)
    ft_best = ft_dir / "best.pt"
    best_ap, best_bce = -1.0, float("inf")
    va_y_any = (np.stack(va_y)[:, 0] >= 0.5).astype(np.int32)
    va_y_f = va_y_any.astype(np.float64)

    for ep in range(1, finetune_epochs + 1):
        model.train()
        for xb, sb, yb in ft_tr_dl:
            xb, sb, yb = xb.to(dev, non_blocking=True), sb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            ft_opt.zero_grad(set_to_none=True)
            lg = model(xb, sb)
            loss = bce_any(lg[:, 0:1], yb[:, 0:1]) + 0.5 * bce_m(lg[:, 1:4], yb[:, 1:4])
            loss.backward(); ft_opt.step()
        ft_sched.step()
        model.eval()
        vps = []
        with torch.no_grad():
            for xb, sb, _ in ft_va_dl:
                xb, sb = xb.to(dev, non_blocking=True), sb.to(dev, non_blocking=True)
                l1, l2 = model(xb, sb), model(torch.flip(xb, dims=[3]), sb)
                vps.append(torch.sigmoid(0.5 * (l1 + l2)).float().cpu().numpy()[:, 0])
        vp = np.concatenate(vps)
        ap = _average_precision(va_y_any, vp)
        vp_c = np.clip(vp.astype(np.float64), 1e-6, 1.0 - 1e-6)
        vbce = float(-(va_y_f * np.log(vp_c) + (1.0 - va_y_f) * np.log(1.0 - vp_c)).mean())
        if (ap > best_ap + 1e-6) or (abs(ap - best_ap) <= 1e-6 and vbce < best_bce):
            best_ap, best_bce = ap, vbce
            torch.save({"model": model.state_dict(), "mode": f"fold{val_fold}", "seed": ft_seed, "size": 128, "best_ap": ap, "best_val_bce": vbce, "best_ep": ep}, ft_best)
        print(f"[Raptor Finetune] ep {ep:02d}/{finetune_epochs} val_ap={ap:.6f} val_bce={vbce:.5f}", flush=True)
    return ft_best
