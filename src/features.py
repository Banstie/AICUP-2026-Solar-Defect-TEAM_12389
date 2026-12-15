import collections
from typing import Dict, List, Tuple
import cv2
import numpy as np

from src.ir_preprocess import normalize_ir_to_bgr, read_image_bgr


def _poly_mask_and_box(pts, w: int, h: int) -> Tuple[np.ndarray, int, int, int, int]:
    arr = np.asarray(pts, dtype=np.float32)
    if len(arr) == 2:
        x0, y0 = min(arr[0, 0], arr[1, 0]), min(arr[0, 1], arr[1, 1])
        x1, y1 = max(arr[0, 0], arr[1, 0]), max(arr[0, 1], arr[1, 1])
        arr = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    ix0 = max(0, int(np.floor(arr[:, 0].min())))
    iy0 = max(0, int(np.floor(arr[:, 1].min())))
    ix1 = min(w, int(np.ceil(arr[:, 0].max())))
    iy1 = min(h, int(np.ceil(arr[:, 1].max())))
    if ix1 <= ix0 or iy1 <= iy0:
        return np.zeros((1, 1), dtype=bool), 0, 0, 1, 1
    mask = np.zeros((iy1 - iy0, ix1 - ix0), dtype=bool)
    poly_i = np.round(arr - np.array([[ix0, iy0]], dtype=np.float32)).astype(np.int32)
    tmp = np.zeros((iy1 - iy0, ix1 - ix0), dtype=np.uint8)
    cv2.fillPoly(tmp, [poly_i], 1)
    mask = tmp > 0
    return mask, ix0, iy0, ix1, iy1


def extract_image_module_features(
    img_bgr: np.ndarray,
    objs: List[dict],
    mod: str,
    other_objs: List[dict] = None,
    other_anom_probs: List[float] = None,
    other_shape: Tuple[int, int] = (640, 512),
) -> List[dict]:
    """Extract per-module visual + scene-relative + cross-modal features."""
    if mod == "IR":
        img_bgr = normalize_ir_to_bgr(img_bgr)
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)

    # First pass: collect raw stats per module
    raw_list = []
    for o in objs:
        pts = o["points"]
        mask, x0, y0, x1, y1 = _poly_mask_and_box(pts, w, h)
        bw = max(1, x1 - x0)
        bh = max(1, y1 - y0)
        cx = 0.5 * (x0 + x1) / w
        cy = 0.5 * (y0 + y1) / h
        area = float(mask.sum()) if mask.any() else float(bw * bh)

        patch_g = gray[y0:y1, x0:x1]
        patch_bgr = img_bgr[y0:y1, x0:x1]
        patch_lap = lap[y0:y1, x0:x1]
        patch_grad = grad[y0:y1, x0:x1]

        vals = patch_g[mask] if mask.any() else patch_g.reshape(-1)
        fg_vals = vals[vals > 10]
        if fg_vals.size == 0:
            fg_vals = vals

        p10, p25, p50, p75, p90, p95, p99 = np.percentile(fg_vals, [10, 25, 50, 75, 90, 95, 99])
        gmean = float(fg_vals.mean())
        gstd = float(fg_vals.std())
        gmax = float(fg_vals.max())

        # Color stats (EO)
        if mask.any():
            bgr_px = patch_bgr[mask]
        else:
            bgr_px = patch_bgr.reshape(-1, 3)
        b_m, g_m, r_m = float(bgr_px[:, 0].mean()), float(bgr_px[:, 1].mean()), float(bgr_px[:, 2].mean())
        sat_mean = float((bgr_px.max(axis=1).astype(np.float32) - bgr_px.min(axis=1).astype(np.float32)).mean())

        # Edge / texture
        l_vals = patch_lap[mask] if mask.any() else patch_lap.reshape(-1)
        gr_vals = patch_grad[mask] if mask.any() else patch_grad.reshape(-1)
        lap_mean = float(l_vals.mean())
        lap_p95 = float(np.percentile(l_vals, 95))
        grad_p90 = float(np.percentile(gr_vals, 90))
        grad_p99 = float(np.percentile(gr_vals, 99))

        # 3x1 vertical & horizontal strip contrast (detects bypass diode string heating!)
        col_means = []
        for s in range(3):
            c0, c1 = int(bw * s / 3), int(bw * (s + 1) / 3)
            if c1 > c0:
                sub = patch_g[:, c0:c1]
                sm = mask[:, c0:c1]
                sv = sub[sm] if sm.any() else sub.reshape(-1)
                col_means.append(float(sv.mean()))
        row_means = []
        for s in range(3):
            r0, r1 = int(bh * s / 3), int(bh * (s + 1) / 3)
            if r1 > r0:
                sub = patch_g[r0:r1, :]
                sm = mask[r0:r1, :]
                sv = sub[sm] if sm.any() else sub.reshape(-1)
                row_means.append(float(sv.mean()))
        col_span = (max(col_means) - min(col_means)) if len(col_means) >= 2 else 0.0
        row_span = (max(row_means) - min(row_means)) if len(row_means) >= 2 else 0.0
        strip_max_span = max(col_span, row_span)

        # 3x3 grid max-vs-median cell contrast (detects single-cell hotspot vs whole module!)
        grid_p90 = []
        for r in range(3):
            for c in range(3):
                r0, r1 = int(bh * r / 3), int(bh * (r + 1) / 3)
                c0, c1 = int(bw * c / 3), int(bw * (c + 1) / 3)
                if r1 > r0 and c1 > c0:
                    sub = patch_g[r0:r1, c0:c1]
                    sm = mask[r0:r1, c0:c1]
                    sv = sub[sm] if sm.any() else sub.reshape(-1)
                    if sv.size:
                        grid_p90.append(float(np.percentile(sv, 90)))
        cell_peak_gap = (max(grid_p90) - float(np.median(grid_p90))) if len(grid_p90) >= 3 else 0.0

        raw_list.append({
            "mod": 0 if mod == "EO" else 1,
            "n_objs": len(objs),
            "w_norm": bw / w,
            "h_norm": bh / h,
            "area_norm": area / (w * h),
            "aspect": max(bw, bh) / max(1.0, min(bw, bh)),
            "bw_bh": bw / max(1.0, bh),
            "cx": cx,
            "cy": cy,
            "dist_center": float(np.hypot(cx - 0.5, cy - 0.5)),
            "gmean": gmean,
            "gstd": gstd,
            "p10": float(p10),
            "p25": float(p25),
            "p50": float(p50),
            "p75": float(p75),
            "p90": float(p90),
            "p95": float(p95),
            "p99": float(p99),
            "gmax": gmax,
            "p95_m_p50": float(p95 - p50),
            "p99_m_p50": float(p99 - p50),
            "hot_frac_mod25": float((fg_vals > p50 + 25).mean()),
            "hot_frac_mod40": float((fg_vals > p50 + 40).mean()),
            "vhot_210": float((fg_vals > 210).mean()),
            "vhot_235": float((fg_vals > 235).mean()),
            "r_mean": r_m,
            "g_mean": g_m,
            "b_mean": b_m,
            "sat_mean": sat_mean,
            "lap_mean": lap_mean,
            "lap_p95": lap_p95,
            "grad_p90": grad_p90,
            "grad_p99": grad_p99,
            "col_span": col_span,
            "row_span": row_span,
            "strip_max_span": strip_max_span,
            "cell_peak_gap": cell_peak_gap,
            "det_conf": float(o.get("conf", 1.0)),
            "fg_frac": float(o.get("fg_frac", 1.0)),
        })

    if not raw_list:
        return []

    # Second pass: scene-relative features + cross-modal features
    med_area = float(np.median([x["area_norm"] for x in raw_list]))
    sc_mean_med = float(np.median([x["gmean"] for x in raw_list]))
    sc_p50_med = float(np.median([x["p50"] for x in raw_list]))
    sc_p95_med = float(np.median([x["p95"] for x in raw_list]))
    sc_p95_iqr = float(np.percentile([x["p95"] for x in raw_list], 75) - np.percentile([x["p95"] for x in raw_list], 25))
    sc_max_med = float(np.median([x["gmax"] for x in raw_list]))
    sc_lap_med = float(np.median([x["lap_p95"] for x in raw_list]))
    p95_arr = np.array([x["p95"] for x in raw_list])
    p99_arr = np.array([x["p99"] for x in raw_list])

    # Cross-modal context
    ow, oh = other_shape
    other_n = len(other_objs) if other_objs else 0
    other_anom_pts = []
    other_anom_p = []
    if other_objs:
        for idx, oo in enumerate(other_objs):
            p_anom = other_anom_probs[idx] if other_anom_probs is not None else (1.0 if oo.get("label") in ("crack", "hotspot") else 0.0)
            if p_anom > 0.25 or oo.get("label") in ("crack", "hotspot"):
                pts = np.asarray(oo["points"], dtype=np.float32)
                ocx = float(0.5 * (pts[:, 0].min() + pts[:, 0].max()) / ow)
                ocy = float(0.5 * (pts[:, 1].min() + pts[:, 1].max()) / oh)
                other_anom_pts.append((ocx, ocy, p_anom))
                other_anom_p.append(p_anom)
    other_anom_cnt = sum(1 for p in other_anom_p if p >= 0.5)
    other_anom_maxp = max(other_anom_p) if other_anom_p else 0.0
    other_anom_sump = float(sum(other_anom_p))

    for i, feat in enumerate(raw_list):
        feat["rel_area_med"] = feat["area_norm"] / max(1e-6, med_area)
        feat["diff_mean_scene"] = feat["gmean"] - sc_mean_med
        feat["diff_p50_scene"] = feat["p50"] - sc_p50_med
        feat["diff_p95_scene"] = feat["p95"] - sc_p95_med
        feat["diff_max_scene"] = feat["gmax"] - sc_max_med
        feat["z_p95_scene"] = feat["diff_p95_scene"] / (sc_p95_iqr + 5.0)
        feat["z_lap_scene"] = feat["lap_p95"] / (sc_lap_med + 1.0)
        feat["rank_p95"] = float((p95_arr <= feat["p95"]).mean())
        feat["rank_p99"] = float((p99_arr <= feat["p99"]).mean())
        feat["is_top1_p95"] = 1.0 if feat["p95"] >= p95_arr.max() - 1e-6 else 0.0
        feat["other_n_objs"] = other_n
        feat["other_anom_cnt"] = other_anom_cnt
        feat["other_anom_maxp"] = other_anom_maxp
        feat["other_anom_sump"] = other_anom_sump
        if other_anom_pts:
            dists = [np.hypot(feat["cx"] - ocx, feat["cy"] - ocy) for ocx, ocy, _ in other_anom_pts]
            feat["nearest_other_anom_dist"] = float(min(dists))
        else:
            feat["nearest_other_anom_dist"] = 2.0
    return raw_list
