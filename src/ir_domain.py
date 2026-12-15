"""Domain-invariant thermal decoding & 3-channel normalization (portable)."""

from __future__ import annotations

import os
from typing import Tuple
import cv2
import numpy as np

from src.paths import get_configs_dir

_IRONBOW_KP_X = np.array([0, 20, 60, 100, 140, 180, 220, 245, 255], dtype=np.float32)
_IRONBOW_KP_BGR = np.array(
    [
        [0, 0, 0],
        [41, 21, 115],
        [127, 3, 121],
        [133, 32, 194],
        [50, 95, 242],
        [6, 188, 252],
        [160, 248, 250],
        [227, 253, 246],
        [255, 255, 255],
    ],
    dtype=np.float32,
)

_INV_LUT = None
_FWD_LUT = None
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
_KER15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))


def get_fwd_ironbow_lut() -> np.ndarray:
    global _FWD_LUT
    if _FWD_LUT is None:
        fwd = np.zeros((256, 3), dtype=np.uint8)
        xs = np.arange(256, dtype=np.float32)
        for c in range(3):
            fwd[:, c] = np.clip(np.interp(xs, _IRONBOW_KP_X, _IRONBOW_KP_BGR[:, c]), 0, 255).astype(np.uint8)
        _FWD_LUT = fwd
    return _FWD_LUT


def get_inv_ironbow_lut() -> np.ndarray:
    global _INV_LUT
    if _INV_LUT is None:
        lut_path = get_configs_dir() / "inv_ironbow_32.npy"
        if lut_path.exists():
            _INV_LUT = np.load(str(lut_path))
        else:
            fwd = get_fwd_ironbow_lut().astype(np.float32)
            grid = np.mgrid[0:32, 0:32, 0:32].reshape(3, -1).T.astype(np.float32) * 8.0 + 4.0
            d2 = ((grid[:, None, :] - fwd[None, :, :]) ** 2).sum(axis=2)
            _INV_LUT = d2.argmin(axis=1).astype(np.uint8).reshape(32, 32, 32)
    return _INV_LUT


def is_pseudocolor(img_bgr: np.ndarray, tol: float = 2.0) -> bool:
    px = img_bgr.astype(np.int16)
    return float((px.max(axis=2) - px.min(axis=2)).mean()) > tol


def decode_ir_scalar(img_bgr: np.ndarray, tol: float = 2.0) -> Tuple[np.ndarray, bool]:
    if img_bgr.ndim == 2:
        return img_bgr.astype(np.float32), False
    if is_pseudocolor(img_bgr, tol=tol):
        inv = get_inv_ironbow_lut()
        q = img_bgr // 8
        return inv[q[:, :, 0], q[:, :, 1], q[:, :, 2]].astype(np.float32), True
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), False


def shift_normalize_ir_scalar(img_bgr: np.ndarray, target_med: float = 168.0, tol: float = 2.0) -> np.ndarray:
    t, _ = decode_ir_scalar(img_bgr, tol=tol)
    fg = (img_bgr.max(axis=2) > 10) if img_bgr.ndim == 3 else (img_bgr > 10)
    if fg.sum() < 50:
        return np.where(fg, np.clip(t, 0, 255), 0).astype(np.uint8)
    p50 = float(np.median(t[fg]))
    return np.where(fg, np.clip(target_med + (t - p50), 10.0, 255.0), 0.0).astype(np.uint8)


def ir_to_3ch_bgr(img_bgr: np.ndarray, tol: float = 2.0, keep_black_mask: bool = True) -> np.ndarray:
    t, _ = decode_ir_scalar(img_bgr, tol=tol)
    fg = img_bgr.max(axis=2) > 10
    if fg.sum() < 50:
        u = np.where(fg, np.clip(t, 0, 255), 0).astype(np.uint8) if keep_black_mask else np.clip(t, 0, 255).astype(np.uint8)
        return cv2.cvtColor(u, cv2.COLOR_GRAY2BGR)

    p50 = float(np.median(t[fg]))
    ch2 = np.clip(168.0 + (t - p50), 10.0, 255.0)
    ch1 = np.clip(128.0 + 1.25 * (t - p50), 0.0, 255.0)

    t_fill = np.where(fg, t, p50)
    blur_bg = cv2.GaussianBlur(t_fill, (0, 0), sigmaX=24.0)
    hp = np.clip(128.0 + 1.8 * (t - blur_bg), 0.0, 255.0)
    u_shift = np.where(fg, ch2, 0).astype(np.uint8)
    cl = _CLAHE.apply(u_shift).astype(np.float32)
    ch0 = np.clip(0.5 * cl + 0.5 * hp, 0.0, 255.0)

    out = np.stack([ch0, ch1, ch2], axis=2)
    if keep_black_mask:
        out = np.where(fg[..., None], out, 0.0)
    return out.astype(np.uint8)


def augment_ir_domain(
    img_bgr: np.ndarray,
    rng: np.random.Generator,
    p_pseudo: float = 0.45,
) -> np.ndarray:
    fg = img_bgr.max(axis=2) > 10
    t, _ = decode_ir_scalar(img_bgr)
    h, w = t.shape

    gain = float(rng.uniform(0.70, 1.35))
    shift = float(rng.uniform(-40.0, 30.0))
    gamma = float(rng.uniform(0.80, 1.30))
    t_aug = np.clip(t, 0.0, 255.0) / 255.0
    t_aug = (t_aug ** gamma) * 255.0
    t_aug = t_aug * gain + shift

    if rng.random() < 0.7:
        amp = float(rng.uniform(6.0, 18.0))
        ang = float(rng.uniform(0, 2 * np.pi))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xx = (xx / max(1, w) - 0.5)
        yy = (yy / max(1, h) - 0.5)
        ramp = amp * (np.cos(ang) * xx + np.sin(ang) * yy)
        t_aug = t_aug + ramp

    t_u8 = np.where(fg, np.clip(t_aug, 10.0, 255.0), 0.0).astype(np.uint8)
    if rng.random() < p_pseudo:
        fwd = get_fwd_ironbow_lut()
        sim_bgr = fwd[t_u8]
        sim_bgr = np.where(fg[..., None], sim_bgr, 0).astype(np.uint8)
        q = int(rng.integers(75, 96))
        ok, enc = cv2.imencode(".jpg", sim_bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            sim_bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return ir_to_3ch_bgr(sim_bgr, keep_black_mask=True)

    sim_gray_bgr = cv2.cvtColor(t_u8, cv2.COLOR_GRAY2BGR)
    return ir_to_3ch_bgr(sim_gray_bgr, keep_black_mask=True)


def extract_ir_inv_panel_features(img_bgr: np.ndarray, objs: list) -> list:
    t, is_p = decode_ir_scalar(img_bgr)
    fg = (img_bgr.max(axis=2) > 10) if img_bgr.ndim == 3 else (img_bgr > 10)
    h, w = t.shape
    if not objs:
        return []

    fg_vals = t[fg]
    im_p50 = float(np.median(fg_vals)) if len(fg_vals) > 20 else 150.0
    t_fill = np.where(fg, t, im_p50).astype(np.float32)
    dog = cv2.GaussianBlur(t_fill, (3, 3), 0.8) - cv2.GaussianBlur(t_fill, (31, 31), 8.0)
    th = cv2.morphologyEx(t_fill, cv2.MORPH_TOPHAT, _KER15)

    rows = []
    panel_iqrs = []
    for o in objs:
        pts = np.asarray(o["points"], dtype=np.float32).reshape(-1, 2)
        if len(pts) == 2:
            x0, y0 = int(round(min(pts[0, 0], pts[1, 0]))), int(round(min(pts[0, 1], pts[1, 1])))
            x1, y1 = int(round(max(pts[0, 0], pts[1, 0]))), int(round(max(pts[0, 1], pts[1, 1])))
            ipts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.int32)
        else:
            ipts = np.round(pts).astype(np.int32)
        cx, cy = float(ipts[:, 0].mean()), float(ipts[:, 1].mean())
        x0, y0 = np.maximum(ipts.min(axis=0), 0)
        x1, y1 = np.minimum(ipts.max(axis=0), [w - 1, h - 1])
        bw, bh = int(x1 - x0 + 1), int(y1 - y0 + 1)
        if bw < 3 or bh < 3:
            rows.append(None)
            continue
        m = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillPoly(m, [ipts - np.array([x0, y0])], 1)
        mb = (m > 0) & fg[y0 : y1 + 1, x0 : x1 + 1]
        if int(mb.sum()) < 8:
            rows.append(None)
            continue
        eb = max(1, min(3, int(min(bw, bh) * 0.08)))
        mc = (cv2.erode(m, np.ones((2 * eb + 1, 2 * eb + 1), np.uint8)) > 0) & mb
        if int(mc.sum()) < 6:
            mc = mb

        vals = t_fill[y0 : y1 + 1, x0 : x1 + 1][mb]
        cvals = t_fill[y0 : y1 + 1, x0 : x1 + 1][mc]
        dvals = dog[y0 : y1 + 1, x0 : x1 + 1][mc]
        thvals = th[y0 : y1 + 1, x0 : x1 + 1][mc]

        p25, p50, p75, p90, p95, p99, vmax = np.percentile(vals, [25, 50, 75, 90, 95, 99, 100])
        cp50, cp95, cp99 = np.percentile(cvals, [50, 95, 99])
        iqr_m = max(3.0, float(p75 - p25))
        panel_iqrs.append(float(p75 - p25))
        rows.append(
            {
                "cx": cx,
                "cy": cy,
                "p50": float(p50),
                "p95": float(p95),
                "p99": float(p99),
                "cp99": float(cp99),
                "iqr_m": iqr_m,
                "intr95": float(p95 - p50),
                "intr99": float(p99 - p50),
                "c_intr99": float(cp99 - cp50),
                "intrmax": float(vmax - p50),
                "intr_z99": float((p99 - p50) / iqr_m),
                "c_intr_z99": float((cp99 - cp50) / iqr_m),
                "peak_conc": float((p99 - p90) / max(1.0, p99 - p50)),
                "dog98": float(np.percentile(dvals, 98)),
                "th98": float(np.percentile(thvals, 98)),
                "vals": vals,
            }
        )

    valid = [r for r in rows if r is not None]
    pan_scale = max(8.0, float(np.median(panel_iqrs))) if panel_iqrs else 16.0
    if valid:
        p95a = np.array([r["p95"] for r in valid])
        p99a = np.array([r["p99"] for r in valid])
        cp99a = np.array([r["cp99"] for r in valid])
        p50a = np.array([r["p50"] for r in valid])
        in99a = np.array([r["intr99"] for r in valid])
        cin99a = np.array([r["c_intr99"] for r in valid])
        dog_a = np.array([r["dog98"] / pan_scale for r in valid])
        th_a = np.array([r["th98"] / pan_scale for r in valid])

        sc_med95, sc_iqr95 = float(np.median(p95a)), max(4.0, float(np.percentile(p95a, 75) - np.percentile(p95a, 25)))
        sc_med99, sc_iqr99 = float(np.median(p99a)), max(4.0, float(np.percentile(p99a, 75) - np.percentile(p99a, 25)))
        sc_med_c99 = float(np.median(cp99a))
        sc_med_in99, sc_iqr_in99 = float(np.median(in99a)), max(3.0, float(np.percentile(in99a, 75) - np.percentile(in99a, 25)))

        coords = np.array([[r["cx"], r["cy"]] for r in valid])
        dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2) if len(valid) > 1 else np.zeros((1, 1))
        for i, r in enumerate(valid):
            vals = r.pop("vals")
            r["intr95_n"] = r["intr95"] / pan_scale
            r["intr99_n"] = r["intr99"] / pan_scale
            r["c_intr99_n"] = r["c_intr99"] / pan_scale
            r["intrmax_n"] = r["intrmax"] / pan_scale
            r["rel50_n"] = (r["p50"] - im_p50) / pan_scale
            r["rel99_n"] = (r["p99"] - im_p50) / pan_scale
            r["hf_pan2"] = float((vals > r["p50"] + 2.0 * pan_scale).mean())
            r["hf_pan3"] = float((vals > r["p50"] + 3.0 * pan_scale).mean())
            r["dog98_n"] = r["dog98"] / pan_scale
            r["th98_n"] = r["th98"] / pan_scale
            r["sc_z95"] = (r["p95"] - sc_med95) / sc_iqr95
            r["sc_z99"] = (r["p99"] - sc_med99) / sc_iqr99
            r["sc_z_intr99"] = (r["intr99"] - sc_med_in99) / sc_iqr_in99
            r["sc_d99_n"] = (r["p99"] - sc_med99) / pan_scale
            r["sc_dc99_n"] = (r["cp99"] - sc_med_c99) / pan_scale
            if len(valid) > 1:
                nn = np.argsort(dmat[i])[1 : min(9, len(valid))]
                r["loc8_p50_n"] = (r["p50"] - float(np.median(p50a[nn]))) / pan_scale
                r["loc8_p95_n"] = (r["p95"] - float(np.median(p95a[nn]))) / pan_scale
                r["loc8_p99_n"] = (r["p99"] - float(np.median(p99a[nn]))) / pan_scale
                r["loc8_cp99_n"] = (r["cp99"] - float(np.median(cp99a[nn]))) / pan_scale
                r["loc8_intr99_n"] = (r["intr99"] - float(np.median(in99a[nn]))) / pan_scale
                r["loc8_c_intr99_n"] = (r["c_intr99"] - float(np.median(cin99a[nn]))) / pan_scale
                r["loc8_dog"] = r["dog98_n"] - float(np.median(dog_a[nn]))
                r["loc8_th"] = r["th98_n"] - float(np.median(th_a[nn]))
            else:
                for k in (
                    "loc8_p50_n", "loc8_p95_n", "loc8_p99_n", "loc8_cp99_n",
                    "loc8_intr99_n", "loc8_c_intr99_n", "loc8_dog", "loc8_th",
                ):
                    r[k] = 0.0

    zero_template = {
        k: 0.0
        for k in (
            "intr_z99", "c_intr_z99", "peak_conc", "intr95_n", "intr99_n", "c_intr99_n",
            "intrmax_n", "rel50_n", "rel99_n", "hf_pan2", "hf_pan3", "dog98_n", "th98_n",
            "sc_z95", "sc_z99", "sc_z_intr99", "sc_d99_n", "sc_dc99_n",
            "loc8_p50_n", "loc8_p95_n", "loc8_p99_n", "loc8_cp99_n",
            "loc8_intr99_n", "loc8_c_intr99_n", "loc8_dog", "loc8_th",
        )
    }
    feat_keys = list(zero_template.keys())
    out = []
    for r in rows:
        if r is None:
            out.append(dict(zero_template))
        else:
            out.append({k: float(r[k]) for k in feat_keys})
    return out
