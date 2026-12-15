"""Portable Stage-2 4-channel ConvNeXt-Tiny patch classifier."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models

from src.features import _poly_mask_and_box
from src.ir_preprocess import normalize_ir_to_bgr, read_image_bgr
from src.paths import get_data_dir, resolve_data_file


def extract_4ch_patch(img_bgr: np.ndarray, pts, size: int = 224, pad_frac: float = 0.12) -> np.ndarray:
    """Crop padded module patch + 4th channel binary module mask, resized to (size, size, 4)."""
    h, w = img_bgr.shape[:2]
    mask, x0, y0, x1, y1 = _poly_mask_and_box(pts, w, h)
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    px = int(round(bw * pad_frac))
    py = int(round(bh * pad_frac))
    cx0, cy0 = max(0, x0 - px), max(0, y0 - py)
    cx1, cy1 = min(w, x1 + px), min(h, y1 + py)

    rgb = cv2.cvtColor(img_bgr[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2RGB)
    full_mask = np.zeros((cy1 - cy0, cx1 - cx0), dtype=np.uint8)
    full_mask[y0 - cy0 : y1 - cy0, x0 - cx0 : x1 - cx0] = mask.astype(np.uint8) * 255

    rgb_rs = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    msk_rs = cv2.resize(full_mask, (size, size), interpolation=cv2.INTER_NEAREST)[..., None]
    return np.concatenate([rgb_rs, msk_rs], axis=2)


def build_4ch_convnext_tiny(num_classes: int = 1, pretrained: bool = False) -> nn.Module:
    weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    m = models.convnext_tiny(weights=weights)
    old_conv = m.features[0][0]
    new_conv = nn.Conv2d(
        4,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=(old_conv.bias is not None),
    )
    with torch.no_grad():
        if pretrained:
            new_conv.weight[:, :3] = old_conv.weight
            new_conv.weight[:, 3:4] = old_conv.weight.mean(dim=1, keepdim=True)
            if old_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
    m.features[0][0] = new_conv
    in_f = m.classifier[2].in_features
    m.classifier[2] = nn.Linear(in_f, num_classes)
    return m


def predict_stage2_for_raw(
    model_path: str | Path,
    raw_preds: Dict[str, List[dict]],
    mod: str,
    batch_size: int = 96,
    pad_frac: Optional[float] = None,
    data_dir: Optional[str | Path] = None,
) -> Dict[str, List[float]]:
    """Score every detected object in raw_preds[k] (for modality mod) using Stage-2 4ch ConvNeXt."""
    ddir = get_data_dir(data_dir)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)
    size = int(ckpt.get("size", 224))
    if pad_frac is None:
        pad_frac = float(ckpt.get("pad_frac", 0.20))
    model = build_4ch_convnext_tiny(1, pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(dev).eval()

    mean = torch.tensor([0.485, 0.456, 0.406, 0.5], device=dev).view(1, 4, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225, 0.5], device=dev).view(1, 4, 1, 1)

    mod_tag = f"/{mod}/"
    keys = sorted(k for k in raw_preds.keys() if mod_tag in k)
    probs_out: Dict[str, List[float]] = {}
    batch_patches = []
    batch_refs = []

    def _flush():
        if not batch_patches:
            return
        arr = np.stack(batch_patches)
        x = torch.from_numpy(arr.transpose(0, 3, 1, 2)).float().to(dev) / 255.0
        x = (x - mean) / std
        with torch.no_grad():
            if dev.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(x).squeeze(1)
                    logits_flip = model(torch.flip(x, dims=[3])).squeeze(1)
            else:
                logits = model(x).squeeze(1)
                logits_flip = model(torch.flip(x, dims=[3])).squeeze(1)
            p = torch.sigmoid(0.5 * (logits + logits_flip)).float().cpu().numpy()
        for (kk, ii), pv in zip(batch_refs, p.tolist()):
            probs_out[kk][ii] = float(pv)
        batch_patches.clear()
        batch_refs.clear()

    for k in keys:
        objs = raw_preds[k]
        probs_out[k] = [0.0] * len(objs)
        if not objs:
            continue
        im = read_image_bgr(str(resolve_data_file(ddir, k)))
        if mod == "IR":
            im = normalize_ir_to_bgr(im)
        for i, o in enumerate(objs):
            batch_patches.append(extract_4ch_patch(im, o["points"], size=size, pad_frac=pad_frac))
            batch_refs.append((k, i))
            if len(batch_patches) >= batch_size:
                _flush()
    _flush()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return probs_out


def score_stage2_in_memory(
    model: nn.Module,
    size: int,
    pad_frac: float,
    norm_imgs: Dict[str, np.ndarray],
    props_by_k: Dict[str, List[dict]],
    batch_size: int = 64,
) -> Dict[str, List[float]]:
    dev = next(model.parameters()).device
    mean = torch.tensor([0.485, 0.456, 0.406, 0.5], device=dev).view(1, 4, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225, 0.5], device=dev).view(1, 4, 1, 1)
    out = {k: [0.0] * len(props_by_k[k]) for k in props_by_k}
    bp, br = [], []

    def _flush():
        if not bp:
            return
        arr = np.stack(bp)
        x = torch.from_numpy(arr.transpose(0, 3, 1, 2)).float().to(dev) / 255.0
        x = (x - mean) / std
        with torch.no_grad():
            if dev.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    l1 = model(x).squeeze(1)
                    l2 = model(torch.flip(x, dims=[3])).squeeze(1)
            else:
                l1 = model(x).squeeze(1)
                l2 = model(torch.flip(x, dims=[3])).squeeze(1)
            pr = torch.sigmoid(0.5 * (l1 + l2)).float().cpu().numpy()
        for (kk, ii), p in zip(br, pr.tolist()):
            out[kk][ii] = float(p)
        bp.clear()
        br.clear()

    for k in sorted(props_by_k.keys()):
        im = norm_imgs[k]
        for i, o in enumerate(props_by_k[k]):
            bp.append(extract_4ch_patch(im, o["points"], size=size, pad_frac=pad_frac))
            br.append((k, i))
            if len(bp) >= batch_size:
                _flush()
    _flush()
    return out
