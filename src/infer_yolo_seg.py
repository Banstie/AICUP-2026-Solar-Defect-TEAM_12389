"""Portable Stage-1 YOLO11-seg inference helper."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.ir_preprocess import nonblack_mask, normalize_ir_to_bgr, read_image_bgr
from src.mask_utils import foreground_fraction, mask_to_polygon
from src.paths import get_data_dir, resolve_data_file


def predict_images(
    model_path: str | Path,
    image_keys: list,
    mod: str,
    imgsz: int = 960,
    conf: float = 0.05,
    iou: float = 0.65,
    augment: bool = False,
    batch_size: int = 8,
    min_fg_frac: float = 0.20,
    data_dir: Optional[str | Path] = None,
    device: Optional[object] = None,
) -> dict:
    from ultralytics import YOLO

    ddir = get_data_dir(data_dir)
    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"

    model = YOLO(str(model_path))
    names = model.names
    results_out = {}

    for start in range(0, len(image_keys), batch_size):
        chunk_keys = image_keys[start : start + batch_size]
        imgs = []
        fg_masks = []
        for k in chunk_keys:
            abs_p = resolve_data_file(ddir, k)
            im = read_image_bgr(str(abs_p))
            if mod == "IR":
                im = normalize_ir_to_bgr(im)
            imgs.append(im)
            fg_masks.append(nonblack_mask(im, thr=10))

        preds = model.predict(
            source=imgs,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=500,
            retina_masks=True,
            augment=augment,
            device=device,
            verbose=False,
        )

        for k, res, fg in zip(chunk_keys, preds, fg_masks):
            objs = []
            if res.boxes is not None and len(res.boxes) > 0:
                clss = res.boxes.cls.cpu().numpy().astype(int)
                confs = res.boxes.conf.cpu().numpy().astype(float)
                xyxys = res.boxes.xyxy.cpu().numpy().astype(float)
                masks = res.masks.data.cpu().numpy() if res.masks is not None else None

                for i in range(len(clss)):
                    lbl = names[int(clss[i])]
                    sc = float(confs[i])
                    pts = None
                    if masks is not None:
                        pts = mask_to_polygon(masks[i])
                    if pts is None:
                        x0, y0, x1, y1 = xyxys[i]
                        pts = [[round(float(x0), 1), round(float(y0), 1)], [round(float(x1), 1), round(float(y1), 1)]]
                    fg_f = foreground_fraction(pts, fg)
                    if fg_f < min_fg_frac:
                        continue
                    objs.append({
                        "label": lbl,
                        "points": pts,
                        "conf": round(sc, 5),
                        "fg_frac": round(fg_f, 4),
                    })
            results_out[k] = objs
    return results_out
