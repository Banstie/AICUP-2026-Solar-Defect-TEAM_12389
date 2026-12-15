"""Portable DualViewMorphNet (6-channel context crops + physical size MLP) and verified FP32/FP16 inference."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models

from src.features import _poly_mask_and_box
from src.ir_domain import decode_ir_scalar

MEAN_6 = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5], dtype=np.float32).reshape(6, 1, 1)
STD_6 = np.array([0.229, 0.224, 0.225, 0.5, 0.5, 0.5], dtype=np.float32).reshape(6, 1, 1)


def compute_size_vec(bw: float, bh: float, area: float, is_pseudo: bool) -> np.ndarray:
    return np.array(
        [
            np.log1p(max(0.0, bw)) / 6.0,
            np.log1p(max(0.0, bh)) / 6.0,
            np.log1p(max(0.0, area)) / 12.0,
            np.clip(bw / max(bh, 1.0), 0.2, 5.0) / 5.0,
            1.0 if is_pseudo else 0.0,
        ],
        dtype=np.float32,
    )


def encode_crop_to_6ch_and_size(
    bgr_crop: np.ndarray,
    tmask_crop: np.ndarray,
    ctx_fg: np.ndarray,
    bw: float,
    bh: float,
    area: float,
    size: int = 128,
    global_fg_vals: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    t_crop, is_p = decode_ir_scalar(bgr_crop)
    neigh_fg = ctx_fg & (~tmask_crop)
    if neigh_fg.sum() >= 16:
        ref = t_crop[neigh_fg]
    elif ctx_fg.sum() >= 16:
        ref = t_crop[ctx_fg]
    elif global_fg_vals is not None and len(global_fg_vals) >= 16:
        ref = global_fg_vals
    else:
        ref = t_crop.reshape(-1)

    neigh_med = float(np.median(ref))
    q75, q25 = np.percentile(ref, [75, 25])
    neigh_iqr = max(float(q75 - q25), 8.0)
    rel = 0.5 + 0.5 * np.tanh((t_crop - neigh_med) / (3.0 * neigh_iqr))
    rel_u8 = np.where(ctx_fg, np.clip(rel * 255.0, 0.0, 255.0), 0.0).astype(np.uint8)

    rgb_crop = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    rgb_rs = cv2.resize(rgb_crop, (size, size), interpolation=cv2.INTER_LINEAR)
    rel_rs = cv2.resize(rel_u8, (size, size), interpolation=cv2.INTER_LINEAR)[..., None]
    tm_rs = cv2.resize(tmask_crop.astype(np.uint8) * 255, (size, size), interpolation=cv2.INTER_NEAREST)[..., None]
    nf_rs = cv2.resize(neigh_fg.astype(np.uint8) * 255, (size, size), interpolation=cv2.INTER_NEAREST)[..., None]
    patch_6ch = np.concatenate([rgb_rs, rel_rs, tm_rs, nf_rs], axis=2)
    svec = compute_size_vec(bw, bh, area, is_p)
    return patch_6ch, svec


def extract_dual_view_6ch(
    img_bgr: np.ndarray,
    pts,
    all_fg_mask: Optional[np.ndarray] = None,
    size: int = 128,
    pad_frac: float = 0.60,
    global_fg_vals: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = img_bgr.shape[:2]
    fg_all = all_fg_mask if all_fg_mask is not None else (img_bgr.max(axis=2) > 10)
    mask, x0, y0, x1, y1 = _poly_mask_and_box(pts, w, h)
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    area = float(mask.sum()) if mask.any() else float(bw * bh)

    px, py = int(round(bw * pad_frac)), int(round(bh * pad_frac))
    cx0, cy0 = max(0, x0 - px), max(0, y0 - py)
    cx1, cy1 = min(w, x1 + px), min(h, y1 + py)

    tmask_crop = np.zeros((cy1 - cy0, cx1 - cx0), dtype=bool)
    tmask_crop[y0 - cy0 : y1 - cy0, x0 - cx0 : x1 - cx0] = mask
    ctx_fg = fg_all[cy0:cy1, cx0:cx1]
    bgr_crop = img_bgr[cy0:cy1, cx0:cx1]
    return encode_crop_to_6ch_and_size(
        bgr_crop, tmask_crop, ctx_fg, float(bw), float(bh), area, size=size, global_fg_vals=global_fg_vals
    )


class DualViewMorphNet(nn.Module):
    def __init__(self, pretrained: bool = False):
        super().__init__()
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        backbone = models.convnext_tiny(weights=weights)
        old_conv = backbone.features[0][0]
        new_conv = nn.Conv2d(
            6,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=(old_conv.bias is not None),
        )
        with torch.no_grad():
            if pretrained:
                new_conv.weight[:, :3] = old_conv.weight
                rgb_mean = old_conv.weight.mean(dim=1, keepdim=True)
                new_conv.weight[:, 3:4] = rgb_mean
                new_conv.weight[:, 4:6] = 0.5 * rgb_mean
                if old_conv.bias is not None:
                    new_conv.bias.copy_(old_conv.bias)
            else:
                nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
                if new_conv.bias is not None:
                    nn.init.zeros_(new_conv.bias)
        backbone.features[0][0] = new_conv
        in_f = backbone.classifier[2].in_features
        backbone.classifier = nn.Identity()
        self.backbone = backbone
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.norm = nn.LayerNorm(in_f, eps=1e-6)
        self.size_mlp = nn.Sequential(nn.Linear(5, 32), nn.GELU())
        self.head = nn.Linear(in_f + 32, 4)

    def forward(self, x_img: torch.Tensor, x_size: torch.Tensor) -> torch.Tensor:
        feat = self.backbone.features(x_img)
        feat = self.avgpool(feat).flatten(1)
        feat = self.norm(feat)
        sfeat = self.size_mlp(x_size)
        return self.head(torch.cat([feat, sfeat], dim=1))


def load_morph_net(ckpt_path: str | Path, device: Optional[torch.device] = None) -> DualViewMorphNet:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    m = DualViewMorphNet(pretrained=False)
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def predict_morph_batch(
    model: nn.Module,
    patches: List[np.ndarray],
    svecs: List[np.ndarray],
    batch_size: int = 64,
    use_amp: bool = True,
) -> np.ndarray:
    if not patches:
        return np.zeros((0, 4), dtype=np.float32)
    dev = next(model.parameters()).device
    model.eval()
    n = len(patches)
    out = np.empty((n, 4), dtype=np.float32)
    mean_t = torch.from_numpy(MEAN_6).to(dev).unsqueeze(0)
    std_t = torch.from_numpy(STD_6).to(dev).unsqueeze(0)

    with torch.inference_mode():
        for st in range(0, n, batch_size):
            en = min(n, st + batch_size)
            arr = np.stack(patches[st:en])
            sv = np.stack(svecs[st:en])
            xb = (torch.from_numpy(arr.transpose(0, 3, 1, 2)).float().to(dev) / 255.0 - mean_t) / std_t
            sb = torch.from_numpy(sv).float().to(dev)
            if use_amp and dev.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    l1 = model(xb, sb)
                    l2 = model(torch.flip(xb, dims=[3]), sb)
                    pr_t = torch.sigmoid(0.5 * (l1 + l2)).float()
            else:
                l1 = model(xb, sb)
                l2 = model(torch.flip(xb, dims=[3]), sb)
                pr_t = torch.sigmoid(0.5 * (l1 + l2)).float()
            out[st:en] = pr_t.cpu().numpy().astype(np.float32, copy=True)
    return out


def score_props_with_morph_net(
    ckpt_path: str | Path,
    imgs_by_key: Dict[str, np.ndarray],
    props_by_key: Dict[str, List[dict]],
    min_fg: float = 0.0,
    batch_size: int = 64,
    use_amp: bool = False,
) -> Dict[str, Dict[int, np.ndarray]]:
    model = load_morph_net(ckpt_path)
    patches, svecs, refs = [], [], []
    for k in sorted(imgs_by_key.keys()):
        im = imgs_by_key[k]
        fg = im.max(axis=2) > 10
        t_dec, _ = decode_ir_scalar(im)
        g_vals = t_dec[fg] if fg.any() else None
        for i, o in enumerate(props_by_key.get(k, [])):
            if float(o.get("fg_frac", 1.0)) < min_fg:
                continue
            p6, sv = extract_dual_view_6ch(im, o["points"], all_fg_mask=fg, size=128, pad_frac=0.60, global_fg_vals=g_vals)
            patches.append(p6)
            svecs.append(sv)
            refs.append((k, i))

    arr = predict_morph_batch(model, patches, svecs, batch_size=batch_size, use_amp=use_amp)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out = {k: {} for k in imgs_by_key.keys()}
    for pos, (k, i) in enumerate(refs):
        out[k][i] = arr[pos].astype(np.float32, copy=True)
    return out
