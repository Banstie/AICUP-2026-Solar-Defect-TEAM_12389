"""Portable Stage-2 IR v2 (multi-domain) and v4 (paired clean+degraded consistency) trainers."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.ir_domain import augment_ir_domain, decode_ir_scalar, get_fwd_ironbow_lut, ir_to_3ch_bgr
from src.ir_micro_panel import ir_to_3ch_bgr_safe
from src.ir_preprocess import read_image_bgr
from src.paths import resolve_data_file
from src.stage2_patch_cnn import build_4ch_convnext_tiny, extract_4ch_patch
from src.train_helpers import sim_dark_3ch, sim_pseudo_3ch

MEAN_4 = np.array([0.485, 0.456, 0.406, 0.5], dtype=np.float32).reshape(4, 1, 1)
STD_4 = np.array([0.229, 0.224, 0.225, 0.5], dtype=np.float32).reshape(4, 1, 1)


def _jpeg_roundtrip(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        return img
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return dec if dec is not None else img


def _best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> Tuple[float, float, float, float]:
    best_f1, best_th, best_p, best_r = 0.0, 0.5, 0.0, 0.0
    for th in np.linspace(0.20, 0.95, 31):
        pred = probs >= th
        tp = float((pred & (y_true == 1)).sum())
        fp = float((pred & (y_true == 0)).sum())
        fn = float((~pred & (y_true == 1)).sum())
        p = tp / max(1.0, tp + fp)
        r = tp / max(1.0, tp + fn)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_th, best_p, best_r = f1, float(th), p, r
    return best_f1, best_th, best_p, best_r


class _PatchMemDataset(Dataset):
    def __init__(self, patches: List[np.ndarray], labels: List[int], train: bool = False, seed: int = 42):
        self.patches = patches
        self.labels = np.asarray(labels, dtype=np.float32)
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, idx: int):
        p = self.patches[idx].copy()
        if self.train:
            if self.rng.random() < 0.5:
                p = p[:, ::-1, :]
            if self.rng.random() < 0.5:
                p = p[::-1, :, :]
            k = int(self.rng.integers(0, 4))
            if k:
                p = np.rot90(p, k, axes=(0, 1)).copy()
            rgb = p[:, :, :3].astype(np.float32)
            if self.rng.random() < 0.65:
                rgb = rgb * float(self.rng.uniform(0.90, 1.12)) + float(self.rng.uniform(-12.0, 12.0))
            if self.rng.random() < 0.50:
                h, w = rgb.shape[:2]
                amp = float(self.rng.uniform(4.0, 16.0))
                ang = float(self.rng.uniform(0, 2 * np.pi))
                yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                rgb = rgb + (amp * (np.cos(ang) * (xx / w - 0.5) + np.sin(ang) * (yy / h - 0.5)))[:, :, None]
            p[:, :, :3] = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
        x = (p.transpose(2, 0, 1).astype(np.float32) / 255.0 - MEAN_4) / STD_4
        return torch.from_numpy(x), torch.tensor(float(self.labels[idx]), dtype=torch.float32)


class _ValOnFlyDataset(Dataset):
    def __init__(self, imgs: List[np.ndarray], meta: List[Tuple[int, list, int]], size: int = 224, pad_frac: float = 0.20):
        self.imgs, self.meta, self.size, self.pad_frac = imgs, meta, size, pad_frac

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, idx: int):
        im_idx, pts, y = self.meta[idx]
        p = extract_4ch_patch(self.imgs[im_idx], pts, size=self.size, pad_frac=self.pad_frac)
        x = (p.transpose(2, 0, 1).astype(np.float32) / 255.0 - MEAN_4) / STD_4
        return torch.from_numpy(x), torch.tensor(float(y), dtype=torch.float32)


class _PairedPatchDataset(Dataset):
    def __init__(self, clean_patches: List[np.ndarray], deg_patches: List[np.ndarray], labels: List[int], seed: int = 42):
        self.clean, self.deg = clean_patches, deg_patches
        self.labels = np.asarray(labels, dtype=np.float32)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.clean)

    def __getitem__(self, idx: int):
        pc, pd_im = self.clean[idx].copy(), self.deg[idx].copy()
        if self.rng.random() < 0.5:
            pc, pd_im = pc[:, ::-1, :], pd_im[:, ::-1, :]
        if self.rng.random() < 0.5:
            pc, pd_im = pc[::-1, :, :], pd_im[::-1, :, :]
        k = int(self.rng.integers(0, 4))
        if k:
            pc = np.rot90(pc, k, axes=(0, 1)).copy()
            pd_im = np.rot90(pd_im, k, axes=(0, 1)).copy()
        xc = (pc.transpose(2, 0, 1).astype(np.float32) / 255.0 - MEAN_4) / STD_4
        xd = (pd_im.transpose(2, 0, 1).astype(np.float32) / 255.0 - MEAN_4) / STD_4
        return torch.from_numpy(xc), torch.from_numpy(xd), torch.tensor(float(self.labels[idx]), dtype=torch.float32)


def _eval_loader(model: nn.Module, loader: DataLoader, dev: torch.device) -> Tuple[float, float, float, float]:
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(dev, non_blocking=True)
            if dev.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    l1 = model(xb).squeeze(1)
                    l2 = model(torch.flip(xb, dims=[3])).squeeze(1)
            else:
                l1 = model(xb).squeeze(1)
                l2 = model(torch.flip(xb, dims=[3])).squeeze(1)
            ps.append(torch.sigmoid(0.5 * (l1 + l2)).float().cpu().numpy())
            ys.append(yb.numpy())
    return _best_f1_threshold(np.concatenate(ys), np.concatenate(ps))


def _eval_g11_fp(model: nn.Module, loader: DataLoader, dev: torch.device, th: float = 0.50) -> int:
    model.eval()
    fp = 0
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(dev, non_blocking=True)
            if dev.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    l1 = model(xb).squeeze(1)
                    l2 = model(torch.flip(xb, dims=[3])).squeeze(1)
            else:
                l1 = model(xb).squeeze(1)
                l2 = model(torch.flip(xb, dims=[3])).squeeze(1)
            fp += int((torch.sigmoid(0.5 * (l1 + l2)).float() >= th).sum().item())
    return fp


def _make_degraded_raw_ir(img_bgr: np.ndarray, rng: np.random.Generator, mode: int) -> np.ndarray:
    fg = img_bgr.max(axis=2) > 10
    t, _ = decode_ir_scalar(img_bgr)
    h, w = t.shape
    t_aug = t * float(rng.uniform(0.80, 1.25)) + float(rng.uniform(-25.0, 20.0))
    if rng.random() < 0.55:
        amp = float(rng.uniform(4.0, 14.0))
        ang = float(rng.uniform(0, 2 * np.pi))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        t_aug = t_aug + amp * (np.cos(ang) * (xx / max(1, w) - 0.5) + np.sin(ang) * (yy / max(1, h) - 0.5))
    u8 = np.where(fg, np.clip(np.round(t_aug), 10.0, 255.0), 0.0).astype(np.uint8)
    raw_g = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
    if mode == 0:
        col = np.where(fg[..., None], get_fwd_ironbow_lut()[u8], 0).astype(np.uint8)
        return _jpeg_roundtrip(col, int(rng.integers(72, 95)))
    elif mode == 1:
        col = np.where(fg[..., None], get_fwd_ironbow_lut()[u8], 0).astype(np.uint8)
        small = _jpeg_roundtrip(cv2.resize(col, (max(16, w // 2), max(16, h // 2)), interpolation=cv2.INTER_AREA), int(rng.integers(75, 92)))
        return np.where(fg[..., None], cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), 0).astype(np.uint8)
    elif mode == 2:
        cmap = int(rng.choice([cv2.COLORMAP_HOT, cv2.COLORMAP_PLASMA, cv2.COLORMAP_MAGMA]))
        col = np.where(fg[..., None], cv2.applyColorMap(u8, cmap), 0).astype(np.uint8)
        return _jpeg_roundtrip(col, int(rng.integers(75, 93)))
    return _jpeg_roundtrip(raw_g, int(rng.integers(78, 95)))


def train_stage2_ir_v2(
    data_dir: Path, cv_folds: dict, out_dir: Path, val_fold: int = 1, epochs: int = 22, batch_size: int = 32, size: int = 224, pad_frac: float = 0.20, lr: float = 2e-4
) -> Path:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(2026 + val_fold)
    val_imgs_clean, val_imgs_dark, val_imgs_pseudo, val_meta = [], [], [], []
    tr_pos, tr_neg_hard, tr_neg_easy = [], [], []

    for idx, fid in enumerate(sorted(cv_folds.keys())):
        fold = int(cv_folds[fid]["fold"])
        raw_im = read_image_bgr(str(resolve_data_file(data_dir, f"train/IR/image/{fid}.jpg")))
        shapes = json.loads(resolve_data_file(data_dir, f"train/IR/label/{fid}.json").read_text(encoding="utf-8")).get("shapes", [])
        if fold == val_fold:
            v_idx = len(val_imgs_clean)
            val_imgs_clean.append(ir_to_3ch_bgr(raw_im, keep_black_mask=True))
            val_imgs_dark.append(sim_dark_3ch(raw_im))
            val_imgs_pseudo.append(sim_pseudo_3ch(raw_im, seed=2026 + idx))
            for sh in shapes:
                if sh.get("label") in ("solar_panel", "hotspot"):
                    val_meta.append((v_idx, sh["points"], 1 if sh["label"] == "hotspot" else 0))
        else:
            t_raw, _ = decode_ir_scalar(raw_im)
            fg = raw_im.max(axis=2) > 10
            views = [
                ir_to_3ch_bgr(raw_im, keep_black_mask=True),
                augment_ir_domain(raw_im, rng, p_pseudo=0.0),
                augment_ir_domain(raw_im, rng, p_pseudo=1.0),
                augment_ir_domain(raw_im, rng, p_pseudo=0.5),
            ]
            for sh in shapes:
                lbl = sh.get("label")
                if lbl not in ("solar_panel", "hotspot"):
                    continue
                pts = sh["points"]
                if lbl == "hotspot":
                    for v in views:
                        tr_pos.append(extract_4ch_patch(v, pts, size=size, pad_frac=pad_frac))
                else:
                    arr = np.asarray(pts, dtype=np.int32).reshape(-1, 2)
                    x0, y0 = np.maximum(arr.min(axis=0), 0)
                    x1, y1 = np.minimum(arr.max(axis=0), [t_raw.shape[1] - 1, t_raw.shape[0] - 1])
                    vals = t_raw[y0 : y1 + 1, x0 : x1 + 1][fg[y0 : y1 + 1, x0 : x1 + 1]]
                    is_hard = (float(np.percentile(vals, 99) - np.median(vals)) if len(vals) >= 10 else 0.0) >= 26.0
                    if is_hard and len(tr_neg_hard) < 5500:
                        tr_neg_hard.append(extract_4ch_patch(views[0], pts, size=size, pad_frac=pad_frac))
                        tr_neg_hard.append(extract_4ch_patch(views[int(rng.integers(1, 4))], pts, size=size, pad_frac=pad_frac))
                    elif (not is_hard) and rng.random() < 0.14 and len(tr_neg_easy) < 6000:
                        tr_neg_easy.append(extract_4ch_patch(views[int(rng.integers(0, 4))], pts, size=size, pad_frac=pad_frac))

    va_c = DataLoader(_ValOnFlyDataset(val_imgs_clean, val_meta, size, pad_frac), batch_size=96, shuffle=False, num_workers=0)
    va_d = DataLoader(_ValOnFlyDataset(val_imgs_dark, val_meta, size, pad_frac), batch_size=96, shuffle=False, num_workers=0)
    va_p = DataLoader(_ValOnFlyDataset(val_imgs_pseudo, val_meta, size, pad_frac), batch_size=96, shuffle=False, num_workers=0)

    model = build_4ch_convnext_tiny(1, pretrained=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda") if dev.type == "cuda" else None
    criterion = nn.BCEWithLogitsLoss()

    save_dir = out_dir / f"stage2_ir_f{val_fold}_v2"
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "best.pt"
    best_score = -1.0

    for ep in range(1, epochs + 1):
        nh, ne = min(len(tr_neg_hard), 1600), min(len(tr_neg_easy), 2000)
        hi = rng.choice(len(tr_neg_hard), size=nh, replace=False) if nh else []
        ei = rng.choice(len(tr_neg_easy), size=ne, replace=False) if ne else []
        ep_patches = list(tr_pos) + [tr_neg_hard[i] for i in hi] + [tr_neg_easy[i] for i in ei]
        ep_labels = [1] * len(tr_pos) + [0] * (nh + ne)
        tr_ld = DataLoader(_PatchMemDataset(ep_patches, ep_labels, True, seed=1000 + ep), batch_size=batch_size, shuffle=True, num_workers=0)

        model.train()
        for xb, yb in tr_ld:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = criterion(model(xb).squeeze(1), yb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss = criterion(model(xb).squeeze(1), yb)
                loss.backward()
                opt.step()
        sched.step()

        f1_c, _, _, _ = _eval_loader(model, va_c, dev)
        f1_d, _, _, _ = _eval_loader(model, va_d, dev)
        f1_p, _, _, _ = _eval_loader(model, va_p, dev)
        mean_f1 = 0.4 * f1_c + 0.3 * f1_d + 0.3 * f1_p
        if mean_f1 > best_score:
            best_score = mean_f1
            torch.save({"model": model.state_dict(), "size": size, "pad_frac": pad_frac, "val_score": mean_f1}, best_path)
        print(f"[Stage2-IR v2] ep {ep:02d}/{epochs} score={mean_f1:.4f} (best={best_score:.4f})", flush=True)
    return best_path


def train_stage2_ir_v4(
    data_dir: Path, cv_folds: dict, out_dir: Path, init_ckpt: Path, val_fold: int = 1, epochs: int = 14, batch_size: int = 32, size: int = 224, pad_frac: float = 0.20, lr: float = 1e-4, lambda_cons: float = 0.35
) -> Path:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(20261127 + val_fold)
    val_clean, val_iron, val_ds, val_meta, g11_meta = [], [], [], [], []
    tr_pos_pairs, tr_hard_pairs, tr_easy_pairs = [], [], []
    fwd = get_fwd_ironbow_lut()

    for fid in sorted(cv_folds.keys()):
        info = cv_folds[fid]
        fold, group = int(info["fold"]), info["group"]
        raw_im = read_image_bgr(str(resolve_data_file(data_dir, f"train/IR/image/{fid}.jpg")))
        shapes = json.loads(resolve_data_file(data_dir, f"train/IR/label/{fid}.json").read_text(encoding="utf-8")).get("shapes", [])
        if fold == val_fold:
            v_idx = len(val_clean)
            t_raw, _ = decode_ir_scalar(raw_im)
            fg = raw_im.max(axis=2) > 10
            u8 = np.where(fg, np.clip(np.round(t_raw), 0, 255), 0).astype(np.uint8)
            col_ib = _jpeg_roundtrip(np.where(fg[..., None], fwd[u8], 0).astype(np.uint8), 85)
            h, w = col_ib.shape[:2]
            col_ds = _jpeg_roundtrip(cv2.resize(col_ib, (max(16, w // 2), max(16, h // 2)), interpolation=cv2.INTER_AREA), 85)
            col_ds = np.where(fg[..., None], cv2.resize(col_ds, (w, h), interpolation=cv2.INTER_LINEAR), 0).astype(np.uint8)
            val_clean.append(ir_to_3ch_bgr_safe(raw_im, keep_black_mask=True))
            val_iron.append(ir_to_3ch_bgr_safe(col_ib, keep_black_mask=True))
            val_ds.append(ir_to_3ch_bgr_safe(col_ds, keep_black_mask=True))
            for sh in shapes:
                if sh.get("label") not in ("solar_panel", "hotspot"):
                    continue
                y = 1 if sh["label"] == "hotspot" else 0
                val_meta.append((v_idx, sh["points"], y))
                if group == "G11" and y == 0:
                    g11_meta.append((v_idx, sh["points"], 0))
        else:
            t_raw, _ = decode_ir_scalar(raw_im)
            fg = raw_im.max(axis=2) > 10
            im_cl = ir_to_3ch_bgr_safe(raw_im, keep_black_mask=True)
            dvs = [
                ir_to_3ch_bgr_safe(_make_degraded_raw_ir(raw_im, rng, 0), keep_black_mask=True),
                ir_to_3ch_bgr_safe(_make_degraded_raw_ir(raw_im, rng, 1), keep_black_mask=True),
                ir_to_3ch_bgr_safe(_make_degraded_raw_ir(raw_im, rng, 2 if rng.random() < 0.70 else 3), keep_black_mask=True),
            ]
            for sh in shapes:
                if sh.get("label") not in ("solar_panel", "hotspot"):
                    continue
                pts = sh["points"]
                p_cl = extract_4ch_patch(im_cl, pts, size=size, pad_frac=pad_frac)
                if sh["label"] == "hotspot":
                    for dv in dvs:
                        tr_pos_pairs.append((p_cl, extract_4ch_patch(dv, pts, size=size, pad_frac=pad_frac)))
                else:
                    arr = np.asarray(pts, dtype=np.int32).reshape(-1, 2)
                    x0, y0 = np.maximum(arr.min(axis=0), 0)
                    x1, y1 = np.minimum(arr.max(axis=0), [t_raw.shape[1] - 1, t_raw.shape[0] - 1])
                    vals = t_raw[y0 : y1 + 1, x0 : x1 + 1][fg[y0 : y1 + 1, x0 : x1 + 1]]
                    is_hard = (float(np.percentile(vals, 99) - np.median(vals)) if len(vals) >= 10 else 0.0) >= 26.0
                    if is_hard and len(tr_hard_pairs) < 4200:
                        dv = dvs[int(rng.integers(0, 3))]
                        tr_hard_pairs.append((p_cl, extract_4ch_patch(dv, pts, size=size, pad_frac=pad_frac)))
                    elif (not is_hard) and rng.random() < 0.14 and len(tr_easy_pairs) < 4800:
                        dv = dvs[int(rng.integers(0, 3))]
                        tr_easy_pairs.append((p_cl, extract_4ch_patch(dv, pts, size=size, pad_frac=pad_frac)))

    va_cl = DataLoader(_ValOnFlyDataset(val_clean, val_meta, size, pad_frac), batch_size=96, shuffle=False, num_workers=0)
    va_ib = DataLoader(_ValOnFlyDataset(val_iron, val_meta, size, pad_frac), batch_size=96, shuffle=False, num_workers=0)
    va_ds = DataLoader(_ValOnFlyDataset(val_ds, val_meta, size, pad_frac), batch_size=96, shuffle=False, num_workers=0)
    g11_cl = DataLoader(_ValOnFlyDataset(val_clean, g11_meta, size, pad_frac), batch_size=96, shuffle=False, num_workers=0)
    g11_ib = DataLoader(_ValOnFlyDataset(val_iron, g11_meta, size, pad_frac), batch_size=96, shuffle=False, num_workers=0)
    g11_ds = DataLoader(_ValOnFlyDataset(val_ds, g11_meta, size, pad_frac), batch_size=96, shuffle=False, num_workers=0)

    model = build_4ch_convnext_tiny(1, pretrained=not init_ckpt.exists()).to(dev)
    if init_ckpt.exists():
        model.load_state_dict(torch.load(str(init_ckpt), map_location="cpu", weights_only=False)["model"])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda") if dev.type == "cuda" else None
    bce = nn.BCEWithLogitsLoss()

    save_dir = out_dir / f"stage2_ir_f{val_fold}_v4"
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "best.pt"
    best_score = -1e9

    for ep in range(1, epochs + 1):
        nh, ne = min(len(tr_hard_pairs), 1600), min(len(tr_easy_pairs), 2000)
        hi = rng.choice(len(tr_hard_pairs), size=nh, replace=False) if nh else []
        ei = rng.choice(len(tr_easy_pairs), size=ne, replace=False) if ne else []
        pairs = list(tr_pos_pairs) + [tr_hard_pairs[i] for i in hi] + [tr_easy_pairs[i] for i in ei]
        labels = [1] * len(tr_pos_pairs) + [0] * (nh + ne)
        tr_ld = DataLoader(_PairedPatchDataset([p[0] for p in pairs], [p[1] for p in pairs], labels, seed=2000 + ep), batch_size=batch_size, shuffle=True, num_workers=0)

        model.train()
        for xc, xd, yb in tr_ld:
            xc, xd, yb = xc.to(dev, non_blocking=True), xd.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lc_f = model(xc).squeeze(1).float()
                    ld_f = model(xd).squeeze(1).float()
            else:
                lc_f = model(xc).squeeze(1).float()
                ld_f = model(xd).squeeze(1).float()
            l_sup = 0.5 * bce(lc_f, yb) + 0.5 * bce(ld_f, yb)
            l_cons = torch.mean((torch.sigmoid(ld_f) - torch.sigmoid(lc_f).detach()) ** 2)
            loss = l_sup + lambda_cons * l_cons
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
        sched.step()

        f1_c, _, _, _ = _eval_loader(model, va_cl, dev)
        f1_i, _, _, _ = _eval_loader(model, va_ib, dev)
        f1_d, _, _, _ = _eval_loader(model, va_ds, dev)
        g11_fp = _eval_g11_fp(model, g11_cl, dev) + _eval_g11_fp(model, g11_ib, dev) + _eval_g11_fp(model, g11_ds, dev)
        mean_f1 = 0.4 * f1_c + 0.3 * f1_i + 0.3 * f1_d
        sel_score = mean_f1 - 0.002 * g11_fp
        if sel_score > best_score:
            best_score = sel_score
            torch.save({"model": model.state_dict(), "size": size, "pad_frac": pad_frac, "val_score": float(mean_f1), "g11_fp_sum3": int(g11_fp)}, best_path)
        print(f"[Stage2-IR v4] ep {ep:02d}/{epochs} meanF1={mean_f1:.4f} G11_FP={g11_fp} (best={best_score:.4f})", flush=True)
    return best_path
