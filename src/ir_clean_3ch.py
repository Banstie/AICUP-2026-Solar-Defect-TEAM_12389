"""Clean Non-Saturating 3-Channel Thermal Representation for Full-Image Detection (P36)."""

from __future__ import annotations

import cv2
import numpy as np

from src.ir_domain import decode_ir_scalar


def ir_to_clean_3ch(img_bgr: np.ndarray, tol: float = 2.0) -> np.ndarray:
    """Convert raw grayscale or Ironbow IR into domain-invariant, non-saturating 3ch uint8 BGR.

    Channels:
      Ch0 (B): Global robust linear stretch mapping foreground [p5, p98] -> [35, 225] (keeps upper headroom!)
      Ch1 (G): Medium-scale detrending (sigma=18) canceling +/-75 column shading ramps while preserving stripes
      Ch2 (R): Sharp local high-pass (sigma=4) enhancing compact pinpoint hotspots across all columns
    """
    t, _ = decode_ir_scalar(img_bgr, tol=tol)
    fg = (img_bgr.max(axis=2) > 10) if img_bgr.ndim == 3 else (img_bgr > 10)
    if int(fg.sum()) < 50:
        u = np.where(fg, np.clip(t, 0.0, 255.0), 0.0).astype(np.uint8)
        return np.stack([u, u, u], axis=2)

    fg_vals = t[fg]
    p5, p50, p98 = np.percentile(fg_vals, [5.0, 50.0, 98.0])
    span = max(float(p98 - p5), 12.0)
    ch0 = np.clip(35.0 + (t - float(p5)) * (190.0 / span), 10.0, 255.0)

    t_fill = np.where(fg, t, float(p50)).astype(np.float32)
    bg_med = cv2.GaussianBlur(t_fill, (0, 0), sigmaX=18.0)
    ch1 = np.clip(128.0 + 2.5 * (t - bg_med), 0.0, 255.0)

    bg_sharp = cv2.GaussianBlur(t_fill, (0, 0), sigmaX=4.0)
    ch2 = np.clip(128.0 + 3.5 * (t - bg_sharp), 0.0, 255.0)

    out = np.stack([ch0, ch1, ch2], axis=2)
    out = np.where(fg[..., None], out, 0.0)
    return np.clip(np.round(out), 0.0, 255.0).astype(np.uint8)
