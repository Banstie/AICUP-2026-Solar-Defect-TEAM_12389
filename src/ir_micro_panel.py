"""Rectified micro-panel IR thermal feature extractor & decode diagnostics.

Designed for cross-scene and low-resolution stability without absolute-brightness leakage:
1. Decodes IR scalar with Ironbow round-trip residual diagnostic & perceptual luminance fallback.
2. Perspective-rectifies each panel via minAreaRect into canonical 32x16 (long x short axis).
3. Computes scale-invariant core relative heat, 3x6 cell peaks, 3-strip long/short profiles,
   per-image Log-MAD z-scores, k=8 local neighbor & cross-row deltas, and decode discrepancy.
"""

from typing import List, Tuple
import cv2
import numpy as np

from src.ir_domain import decode_ir_scalar, get_fwd_ironbow_lut

_CLAHE_SAFE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

MICRO_FEAT_COLS = [
    # Core relative thermal excess (invariant to global brightness/gain)
    "core_p99_m_p50_n",
    "core_p95_m_p50_n",
    "core_max_m_p75_n",
    "core_z99",
    "peak_conc",
    # Signal A: 3x6 sub-cell spot features inside core [2:14, 3:29]
    "cell_max_m_med_n",
    "cell_max_z",
    "cell_top2_gap_n",
    "cell_top3_m_med_n",
    # Signal B: long/short axis 3-strip & 1D profile contrast (bypass diode & cracks)
    "short3_span_n",
    "short3_max_m_med_n",
    "long3_span_n",
    "long3_max_m_med_n",
    "strip_max_n",
    "strip_asym",
    "prof_long_std_n",
    "prof_short_std_n",
    "prof_long_peak_n",
    "prof_short_peak_n",
    # Signal C: per-image Log-MAD & local neighbor / cross-row deltas
    "z_img_core_p99",
    "z_img_cell_max",
    "z_img_strip_max",
    "z_img_p50_mad",
    "has_neighbors",
    "loc8_dp50_n",
    "loc8_dp95_n",
    "loc8_dp99_n",
    "loc8_d_core_intr99_n",
    "loc8_d_cell_max_n",
    "loc8_d_strip_n",
    "row_dp50_n",
    # Signal D: decode diagnostics, rectification & luminance cross-check
    "is_pseudo",
    "decode_resid_norm",
    "rect_ok",
    "luma_core_p99_m_p50_n",
    "luma_z_img_core_p99",
    "iron_luma_diff",
]


def _poly_pts(pts) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if len(arr) == 2:
        x0, y0 = min(arr[0, 0], arr[1, 0]), min(arr[0, 1], arr[1, 1])
        x1, y1 = max(arr[0, 0], arr[1, 0]), max(arr[0, 1], arr[1, 1])
        arr = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    return arr


def decode_ir_with_diagnostics(img_bgr: np.ndarray, tol: float = 2.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, float, np.ndarray]:
    """Decode IR image into (t_safe, t_iron, t_luma, fg, is_pseudo, decode_resid_norm).

    When pseudocolor fails to match Ironbow (decode_resid_norm > 0.08, e.g. Inferno),
    t_safe falls back to smooth perceptual luminance t_luma.
    """
    t_iron, is_p = decode_ir_scalar(img_bgr, tol=tol)
    if img_bgr.ndim == 2:
        fg = img_bgr > 10
        t_luma = img_bgr.astype(np.float32)
        return t_iron, t_luma, fg, False, 0.0, t_iron

    fg = img_bgr.max(axis=2) > 10
    b = img_bgr[:, :, 0].astype(np.float32)
    g = img_bgr[:, :, 1].astype(np.float32)
    r = img_bgr[:, :, 2].astype(np.float32)
    t_luma = 0.114 * b + 0.587 * g + 0.299 * r

    decode_resid_norm = 0.0
    if is_p and int(fg.sum()) >= 20:
        fwd = get_fwd_ironbow_lut()
        u8 = np.clip(np.round(t_iron), 0, 255).astype(np.uint8)
        recon = fwd[u8]
        diff = img_bgr[fg].astype(np.float32) - recon[fg].astype(np.float32)
        l2 = np.sqrt((diff * diff).sum(axis=1))
        decode_resid_norm = float(np.median(l2) / 255.0)

    t_safe = t_luma if (is_p and decode_resid_norm > 0.08) else t_iron
    return t_safe.astype(np.float32), t_luma.astype(np.float32), fg, bool(is_p), float(decode_resid_norm), t_iron.astype(np.float32)


def _canonical_long_box(pts: np.ndarray) -> Tuple[np.ndarray, float, float, float, float, np.ndarray, float]:
    """Order minAreaRect 4 vertices so edge 0->1 is the long axis in canonical orientation."""
    area = float(cv2.contourArea(pts)) if len(pts) >= 3 else 0.0
    rect = cv2.minAreaRect(pts)
    box = cv2.boxPoints(rect).astype(np.float32)
    d01 = float(np.linalg.norm(box[1] - box[0]))
    d12 = float(np.linalg.norm(box[2] - box[1]))
    if d01 >= d12:
        ordered = np.array([box[0], box[1], box[2], box[3]], dtype=np.float32)
        long_len, short_len = d01, d12
    else:
        ordered = np.array([box[1], box[2], box[3], box[0]], dtype=np.float32)
        long_len, short_len = d12, d01

    # Ensure deterministic orientation along long axis (no 180-deg ambiguity)
    v_long = ordered[1] - ordered[0]
    if (v_long[0] < -1e-4) or (abs(v_long[0]) <= 1e-4 and v_long[1] < 0):
        ordered = np.array([ordered[2], ordered[3], ordered[0], ordered[1]], dtype=np.float32)
        v_long = ordered[1] - ordered[0]

    # Ensure positive cross product (p1-p0) x (p3-p0) > 0 so vertical axis isn't mirrored
    v_short = ordered[3] - ordered[0]
    cross = float(v_long[0] * v_short[1] - v_long[1] * v_short[0])
    if cross < 0:
        ordered = np.array([ordered[3], ordered[2], ordered[1], ordered[0]], dtype=np.float32)
        v_long = ordered[1] - ordered[0]

    u_long = v_long / max(1e-6, float(np.linalg.norm(v_long)))
    cx, cy = float(ordered[:, 0].mean()), float(ordered[:, 1].mean())
    rect_ok = 1.0 if (area >= 20.0 and short_len >= 2.0 and long_len >= 2.0) else 0.0
    return ordered, cx, cy, long_len, short_len, u_long, rect_ok


def rectify_panel_patch(
    stack_4ch: np.ndarray,
    pts,
    out_w: int = 32,
    out_h: int = 16,
) -> Tuple[np.ndarray, float, float, np.ndarray, float]:
    """Warp 4ch image stack (t_safe, t_iron, t_luma, fg) into canonical (out_h, out_w, 4)."""
    h, w = stack_4ch.shape[:2]
    arr = _poly_pts(pts)
    ordered, cx, cy, long_len, short_len, u_long, rect_ok = _canonical_long_box(arr)
    if rect_ok > 0.5:
        dst = np.array(
            [[0.0, 0.0], [out_w - 1.0, 0.0], [out_w - 1.0, out_h - 1.0], [0.0, out_h - 1.0]],
            dtype=np.float32,
        )
        mat = cv2.getPerspectiveTransform(ordered, dst)
        warped = cv2.warpPerspective(
            stack_4ch, mat, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
    else:
        x0 = max(0, int(np.floor(arr[:, 0].min())))
        y0 = max(0, int(np.floor(arr[:, 1].min())))
        x1 = min(w, int(np.ceil(arr[:, 0].max())))
        y1 = min(h, int(np.ceil(arr[:, 1].max())))
        if x1 <= x0 or y1 <= y0:
            return np.zeros((out_h, out_w, 4), dtype=np.float32), cx, cy, u_long, 0.0
        crop = stack_4ch[y0:y1, x0:x1]
        warped = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return warped, cx, cy, u_long, rect_ok


def _log_mad_z(arr: np.ndarray) -> np.ndarray:
    x = np.log1p(np.maximum(arr, 0.0))
    if len(x) == 0:
        return x
    m = float(np.median(x))
    mad = float(np.median(np.abs(x - m)))
    return (x - m) / (0.10 + 1.4826 * mad)


def extract_micro_panel_features(img_bgr: np.ndarray, objs: list) -> List[dict]:
    """Extract rectified micro-panel features for every proposal/object in one IR image."""
    if not objs:
        return []

    t_safe, t_luma, fg, is_pseudo, decode_resid_norm, t_iron = decode_ir_with_diagnostics(img_bgr)
    fg_vals = t_safe[fg]
    im_p50_safe = float(np.median(fg_vals)) if len(fg_vals) > 20 else 150.0
    im_p50_iron = float(np.median(t_iron[fg])) if int(fg.sum()) > 20 else 150.0
    im_p50_luma = float(np.median(t_luma[fg])) if int(fg.sum()) > 20 else 150.0

    fill_safe = np.where(fg, t_safe, im_p50_safe).astype(np.float32)
    fill_iron = np.where(fg, t_iron, im_p50_iron).astype(np.float32)
    fill_luma = np.where(fg, t_luma, im_p50_luma).astype(np.float32)
    stack_4ch = np.stack([fill_safe, fill_iron, fill_luma, fg.astype(np.float32)], axis=2)

    raw_recs = []
    panel_iqrs = []
    luma_iqrs = []
    iron_iqrs = []

    for o in objs:
        warped, cx, cy, u_long, rect_ok = rectify_panel_patch(stack_4ch, o["points"], out_w=32, out_h=16)
        core = warped[2:14, 3:29, :]  # (12, 26, 4) interior excluding border bleed
        fg_core = core[:, :, 3] > 0.35
        if int(fg_core.sum()) < 16:
            fg_core = np.ones((12, 26), dtype=bool)

        vals_s = core[:, :, 0][fg_core]
        vals_i = core[:, :, 1][fg_core]
        vals_l = core[:, :, 2][fg_core]

        p25, p50, p75, p90, p95, p99, vmax = np.percentile(vals_s, [25, 50, 75, 90, 95, 99, 100])
        iqr_m = float(p75 - p25)
        panel_iqrs.append(iqr_m)

        ip25, ip50, ip75, ip99 = np.percentile(vals_i, [25, 50, 75, 99])
        iron_iqrs.append(float(ip75 - ip25))

        lp25, lp50, lp75, lp99 = np.percentile(vals_l, [25, 50, 75, 99])
        luma_iqrs.append(float(lp75 - lp25))

        # Build canonical 3x6 cells over (12x26) core (each row=4px, cols partitioned cleanly)
        c_safe = np.where(fg_core, core[:, :, 0], float(p50))
        col_edges = [0, 4, 9, 13, 17, 22, 26]
        cell_p90s = []
        for rr in range(3):
            r0, r1 = rr * 4, (rr + 1) * 4
            for cc in range(6):
                c0, c1 = col_edges[cc], col_edges[cc + 1]
                cell_p90s.append(float(np.percentile(c_safe[r0:r1, c0:c1], 90)))
        cell_arr = np.sort(np.asarray(cell_p90s, dtype=np.float32))
        cell_med = float(np.median(cell_arr))
        cell_iqr = max(2.5, float(np.percentile(cell_arr, 75) - np.percentile(cell_arr, 25)))
        cell_max_m_med = float(cell_arr[-1] - cell_med)
        cell_top2_gap = float(cell_arr[-1] - cell_arr[-2])
        cell_top3_m_med = float(np.mean(cell_arr[-3:]) - cell_med)

        # Short-axis (vertical, 3 bands of 4px) & long-axis (horizontal, 3 bands of ~9px) strips
        s3 = np.array([float(np.percentile(c_safe[r * 4 : (r + 1) * 4, :], 85)) for r in range(3)], dtype=np.float32)
        l_edges = [0, 9, 17, 26]
        l3 = np.array([float(np.percentile(c_safe[:, l_edges[k] : l_edges[k + 1]], 85)) for k in range(3)], dtype=np.float32)
        s3_sort = np.sort(s3)
        l3_sort = np.sort(l3)
        short3_span = float(s3_sort[-1] - s3_sort[0])
        short3_max_med = float(s3_sort[-1] - s3_sort[1])
        long3_span = float(l3_sort[-1] - l3_sort[0])
        long3_max_med = float(l3_sort[-1] - l3_sort[1])
        strip_max = max(short3_max_med, long3_max_med)
        strip_asym = float((strip_max + 1.0) / (min(short3_max_med, long3_max_med) + 1.0))

        # 1D thermal profiles along long axis (len 26) and short axis (len 12)
        prof_long = np.percentile(c_safe, 85, axis=0)
        prof_short = np.percentile(c_safe, 85, axis=1)

        raw_recs.append({
            "cx": cx,
            "cy": cy,
            "u_long": u_long,
            "rect_ok": rect_ok,
            "p50": float(p50),
            "p95": float(p95),
            "p99": float(p99),
            "iqr_safe": max(3.0, iqr_m),
            "core_p99_m_p50": float(p99 - p50),
            "core_p95_m_p50": float(p95 - p50),
            "core_max_m_p75": float(vmax - p75),
            "peak_conc": float((p99 - p90) / max(1.0, p99 - p50)),
            "cell_max_p90": float(cell_arr[-1]),
            "cell_max_m_med": cell_max_m_med,
            "cell_iqr": cell_iqr,
            "cell_top2_gap": cell_top2_gap,
            "cell_top3_m_med": cell_top3_m_med,
            "short3_span": short3_span,
            "short3_max_med": short3_max_med,
            "long3_span": long3_span,
            "long3_max_med": long3_max_med,
            "strip_max": strip_max,
            "strip_asym": strip_asym,
            "prof_long_std": float(np.std(prof_long)),
            "prof_short_std": float(np.std(prof_short)),
            "prof_long_peak": float(np.max(prof_long) - np.median(prof_long)),
            "prof_short_peak": float(np.max(prof_short) - np.median(prof_short)),
            "iron_intr99": float(ip99 - ip50),
            "luma_intr99": float(lp99 - lp50),
        })

    pan_scale = max(6.0, float(np.median(panel_iqrs))) if panel_iqrs else 14.0
    iron_scale = max(6.0, float(np.median(iron_iqrs))) if iron_iqrs else 14.0
    luma_scale = max(6.0, float(np.median(luma_iqrs))) if luma_iqrs else 14.0

    n = len(raw_recs)
    p50_arr = np.array([r["p50"] for r in raw_recs], dtype=np.float64)
    p95_arr = np.array([r["p95"] for r in raw_recs], dtype=np.float64)
    p99_arr = np.array([r["p99"] for r in raw_recs], dtype=np.float64)
    core_intr99_n = np.array([r["core_p99_m_p50"] / pan_scale for r in raw_recs], dtype=np.float64)
    cell_max_n = np.array([r["cell_max_m_med"] / pan_scale for r in raw_recs], dtype=np.float64)
    strip_max_n = np.array([r["strip_max"] / pan_scale for r in raw_recs], dtype=np.float64)
    luma_intr99_n = np.array([r["luma_intr99"] / luma_scale for r in raw_recs], dtype=np.float64)
    iron_intr99_n = np.array([r["iron_intr99"] / iron_scale for r in raw_recs], dtype=np.float64)

    z_core_p99 = _log_mad_z(core_intr99_n)
    z_cell_max = _log_mad_z(cell_max_n)
    z_strip_max = _log_mad_z(strip_max_n)
    z_luma_p99 = _log_mad_z(luma_intr99_n)

    p50_med = float(np.median(p50_arr))
    p50_mad = max(0.25, float(np.median(np.abs(p50_arr - p50_med))) * 1.4826 / pan_scale)
    z_p50_mad = (p50_arr - p50_med) / (pan_scale * p50_mad)

    has_nb = 1.0 if n >= 4 else 0.0
    if has_nb > 0.5:
        coords = np.array([[r["cx"], r["cy"]] for r in raw_recs], dtype=np.float32)
        diff_mat = coords[None, :, :] - coords[:, None, :]  # (n, n, 2): vec from i to j
        dmat = np.linalg.norm(diff_mat, axis=2)

    out: List[dict] = []
    for i, r in enumerate(raw_recs):
        if has_nb > 0.5:
            order = np.argsort(dmat[i])[1 : min(9, n)]
            loc8_dp50_n = (r["p50"] - float(np.median(p50_arr[order]))) / pan_scale
            loc8_dp95_n = (r["p95"] - float(np.median(p95_arr[order]))) / pan_scale
            loc8_dp99_n = (r["p99"] - float(np.median(p99_arr[order]))) / pan_scale
            loc8_d_core_intr99_n = float(core_intr99_n[i] - np.median(core_intr99_n[order]))
            loc8_d_cell_max_n = float(cell_max_n[i] - np.median(cell_max_n[order]))
            loc8_d_strip_n = float(strip_max_n[i] - np.median(strip_max_n[order]))

            # Cross-row comparison: neighbors offset perpendicular to panel's long axis
            nb12 = np.argsort(dmat[i])[1 : min(13, n)]
            u = r["u_long"]
            v_perp = np.array([-u[1], u[0]], dtype=np.float32)
            vecs = diff_mat[i, nb12]
            dists = np.maximum(1e-3, dmat[i, nb12])
            perp_cos = np.abs(vecs @ v_perp) / dists
            cross_idx = nb12[perp_cos > 0.70]
            if len(cross_idx) >= 2:
                row_dp50_n = (r["p50"] - float(np.median(p50_arr[cross_idx[:4]]))) / pan_scale
            else:
                row_dp50_n = loc8_dp50_n
        else:
            loc8_dp50_n = 0.0
            loc8_dp95_n = 0.0
            loc8_dp99_n = 0.0
            loc8_d_core_intr99_n = 0.0
            loc8_d_cell_max_n = 0.0
            loc8_d_strip_n = 0.0
            row_dp50_n = 0.0

        rec = {
            "core_p99_m_p50_n": float(core_intr99_n[i]),
            "core_p95_m_p50_n": float(r["core_p95_m_p50"] / pan_scale),
            "core_max_m_p75_n": float(r["core_max_m_p75"] / pan_scale),
            "core_z99": float(r["core_p99_m_p50"] / r["iqr_safe"]),
            "peak_conc": float(r["peak_conc"]),
            "cell_max_m_med_n": float(cell_max_n[i]),
            "cell_max_z": float(r["cell_max_m_med"] / r["cell_iqr"]),
            "cell_top2_gap_n": float(r["cell_top2_gap"] / pan_scale),
            "cell_top3_m_med_n": float(r["cell_top3_m_med"] / pan_scale),
            "short3_span_n": float(r["short3_span"] / pan_scale),
            "short3_max_m_med_n": float(r["short3_max_med"] / pan_scale),
            "long3_span_n": float(r["long3_span"] / pan_scale),
            "long3_max_m_med_n": float(r["long3_max_med"] / pan_scale),
            "strip_max_n": float(strip_max_n[i]),
            "strip_asym": float(r["strip_asym"]),
            "prof_long_std_n": float(r["prof_long_std"] / pan_scale),
            "prof_short_std_n": float(r["prof_short_std"] / pan_scale),
            "prof_long_peak_n": float(r["prof_long_peak"] / pan_scale),
            "prof_short_peak_n": float(r["prof_short_peak"] / pan_scale),
            "z_img_core_p99": float(z_core_p99[i]),
            "z_img_cell_max": float(z_cell_max[i]),
            "z_img_strip_max": float(z_strip_max[i]),
            "z_img_p50_mad": float(z_p50_mad[i]),
            "has_neighbors": float(has_nb),
            "loc8_dp50_n": float(loc8_dp50_n),
            "loc8_dp95_n": float(loc8_dp95_n),
            "loc8_dp99_n": float(loc8_dp99_n),
            "loc8_d_core_intr99_n": float(loc8_d_core_intr99_n),
            "loc8_d_cell_max_n": float(loc8_d_cell_max_n),
            "loc8_d_strip_n": float(loc8_d_strip_n),
            "row_dp50_n": float(row_dp50_n),
            "is_pseudo": 1.0 if is_pseudo else 0.0,
            "decode_resid_norm": float(decode_resid_norm),
            "rect_ok": float(r["rect_ok"]),
            "luma_core_p99_m_p50_n": float(luma_intr99_n[i]),
            "luma_z_img_core_p99": float(z_luma_p99[i]),
            "iron_luma_diff": float(abs(iron_intr99_n[i] - luma_intr99_n[i])),
        }
        out.append(rec)
    return out


def ir_to_3ch_bgr_safe(img_bgr: np.ndarray, tol: float = 2.0, keep_black_mask: bool = True) -> np.ndarray:
    """Identical to ir_domain.ir_to_3ch_bgr on clean/Ironbow, but falls back to t_luma
    when decode_ir_with_diagnostics detects an unseen non-Ironbow pseudocolor palette.
    """
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    t_safe, _, fg, _, _, _ = decode_ir_with_diagnostics(img_bgr, tol=tol)
    if int(fg.sum()) < 50:
        u = np.where(fg, np.clip(t_safe, 0, 255), 0).astype(np.uint8) if keep_black_mask else np.clip(t_safe, 0, 255).astype(np.uint8)
        return cv2.cvtColor(u, cv2.COLOR_GRAY2BGR)

    p50 = float(np.median(t_safe[fg]))
    ch2 = np.clip(168.0 + (t_safe - p50), 10.0, 255.0)
    ch1 = np.clip(128.0 + 1.25 * (t_safe - p50), 0.0, 255.0)

    t_fill = np.where(fg, t_safe, p50)
    blur_bg = cv2.GaussianBlur(t_fill, (0, 0), sigmaX=24.0)
    hp = np.clip(128.0 + 1.8 * (t_safe - blur_bg), 0.0, 255.0)
    u_shift = np.where(fg, ch2, 0).astype(np.uint8)
    cl = _CLAHE_SAFE.apply(u_shift).astype(np.float32)
    ch0 = np.clip(0.5 * cl + 0.5 * hp, 0.0, 255.0)

    out = np.stack([ch0, ch1, ch2], axis=2)
    if keep_black_mask:
        out = np.where(fg[..., None], out, 0.0)
    return out.astype(np.uint8)
