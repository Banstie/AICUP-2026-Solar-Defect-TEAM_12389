"""AI CUP 2026 Solar Panel Defect Detection — Modular Training Reproducibility Entrypoint.

Team: TEAM_12389
Supports both Google Colab (Linux NVIDIA CUDA) and Local Windows AMD RX 9070 XT (ROCm).
All training & CV folds strictly use labeled Training data (`cv_folds.json`); zero Test access.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT))

from src.device_utils import configure_device
from src.ir_domain import decode_ir_scalar
from src.ir_preprocess import read_image_bgr
from src.morph_net import DualViewMorphNet, MEAN_6, STD_6, encode_crop_to_6ch_and_size, extract_dual_view_6ch
from src.paths import get_configs_dir, get_data_dir, resolve_data_file
from src.stage2_patch_cnn import build_4ch_convnext_tiny, extract_4ch_patch
from src.train_helpers import (
    build_tabular_feature_tables,
    classify_root_cause,
    install_rocm_seg_loss_patch,
    prepare_clean3ch_p36_yolo_dataset,
    prepare_clean3ch_p36v2_yolo_dataset,
    prepare_eo_yolo_dataset,
    prepare_ir_v2_yolo_dataset,
)
from src.train_morph_raptor import run_raptor_pretrain_and_finetune, train_morph_v1_full
from src.train_stage2_ir import train_stage2_ir_v2, train_stage2_ir_v4


def _yolo_base_weights(name: str, out_dir: Path) -> str:
    for cand in (PKG_ROOT / "weights" / name, PKG_ROOT.parent / name, out_dir / name):
        if cand.exists():
            return str(cand)
    return name


def train_yolo_stages(stage: str, data_dir: Path, cv_folds: dict, out_dir: Path, backend: str, dev_arg, val_fold: int = 1):
    from ultralytics import YOLO

    proj = str((out_dir / "runs").resolve())
    if stage in ("yolo_eo", "all"):
        eo_yaml = prepare_eo_yolo_dataset(data_dir, cv_folds, out_dir, val_fold=val_fold, anom_repeat=3)
        ym = YOLO(_yolo_base_weights("yolo11s-seg.pt", out_dir))
        ym.train(
            data=str(eo_yaml), epochs=30, imgsz=1024, batch=6, optimizer="AdamW", lr0=0.001, lrf=0.01,
            seed=0, workers=0, amp=True, cache=False, device=dev_arg, project=proj, name="eo_s_1024_f1",
            exist_ok=True, copy_paste=0.25, mosaic=0.8, close_mosaic=10, degrees=10.0,
            flipud=0.5, fliplr=0.5, hsv_v=0.4, patience=10, overlap_mask=True,
        )

    if stage in ("yolo_ir", "all"):
        ir_yaml = prepare_ir_v2_yolo_dataset(data_dir, cv_folds, out_dir, val_fold=val_fold, anom_repeat=2)
        ym = YOLO(_yolo_base_weights("yolo11s-seg.pt", out_dir))
        ym.train(
            data=str(ir_yaml), epochs=28, imgsz=960, batch=8, optimizer="AdamW", lr0=0.001, lrf=0.01,
            seed=0, workers=0, amp=True, cache=False, device=dev_arg, project=proj, name="ir_s_960_f1_v2",
            exist_ok=True, copy_paste=0.15, mosaic=0.75, close_mosaic=8, degrees=10.0, scale=0.65,
            flipud=0.35, fliplr=0.5, hsv_h=0.0, hsv_s=0.0, hsv_v=0.12, patience=10,
            cls=0.5, box=7.5, dfl=1.5, overlap_mask=True,
        )

    if stage in ("yolo_polish", "all"):
        if backend == "rocm":
            install_rocm_seg_loss_patch()
        # Stage 1: Clean-3ch Base (ir_m_960_p36_f1, exact 2,238 train + 268 val)
        p36_yaml = prepare_clean3ch_p36_yolo_dataset(data_dir, cv_folds, out_dir, val_fold=val_fold)
        ym_p36 = YOLO(_yolo_base_weights("yolo11m-seg.pt", out_dir))
        ym_p36.train(
            data=str(p36_yaml), epochs=26, imgsz=960, batch=4, optimizer="AdamW", lr0=0.0008, lrf=0.01,
            cos_lr=True, seed=0, workers=0, amp=(backend != "rocm"), cache=False, device=dev_arg,
            project=proj, name="ir_m_960_p36_f1", exist_ok=True, patience=12,
            cls=1.5, box=7.5, dfl=1.5, overlap_mask=True, max_det=300,
            hsv_h=0.0, hsv_s=0.0, hsv_v=0.10, erasing=0.0, degrees=10.0, flipud=0.4, fliplr=0.5, scale=0.65,
            mosaic=0.80, close_mosaic=6, copy_paste=0.15,
        )
        p36_best = Path(proj) / "ir_m_960_p36_f1" / "weights" / "best.pt"

        # Stage 2: Clean-3ch + 450 2x2 Dense Tiled Resume (ir_m_960_p36v2_f1)
        p36v2_yaml = prepare_clean3ch_p36v2_yolo_dataset(data_dir, cv_folds, out_dir, val_fold=val_fold)
        ym_v2 = YOLO(str(p36_best))
        ym_v2.train(
            data=str(p36v2_yaml), epochs=12, imgsz=960, batch=2, optimizer="AdamW", lr0=0.00035, lrf=0.05,
            cos_lr=True, warmup_epochs=1.0, seed=0, workers=0, amp=(backend != "rocm"), cache=False, device=dev_arg,
            project=proj, name="ir_m_960_p36v2_f1", exist_ok=True, patience=12,
            cls=1.8, box=7.5, dfl=1.5, overlap_mask=True, max_det=300,
            hsv_h=0.0, hsv_s=0.0, hsv_v=0.10, erasing=0.0, degrees=10.0, flipud=0.4, fliplr=0.5, scale=0.50,
            mosaic=0.60, close_mosaic=4, copy_paste=0.10,
        )
        p36v2_best = Path(proj) / "ir_m_960_p36v2_f1" / "weights" / "best.pt"

        # Stage 3: Pure FP32 Polish (`amp=False`, `close_mosaic=4`)
        ym_pol = YOLO(str(p36v2_best))
        ym_pol.train(
            data=str(p36v2_yaml), epochs=6, close_mosaic=4, imgsz=960, batch=2, optimizer="AdamW",
            lr0=0.00018, lrf=0.05, cos_lr=True, warmup_epochs=0.5, seed=0, cls=1.8, box=7.5, dfl=1.5,
            overlap_mask=True, max_det=300, hsv_h=0.0, hsv_s=0.0, hsv_v=0.10, erasing=0.0,
            degrees=10.0, flipud=0.4, fliplr=0.5, scale=0.50, mosaic=0.50, copy_paste=0.10,
            workers=0, amp=False, cache=False, device=dev_arg, project=proj,
            name="ir_m_960_p36v2_fp32polish_f1", exist_ok=True,
        )


def train_stage2_eo(data_dir: Path, cv_folds: dict, out_dir: Path, val_fold: int = 1, epochs: int = 12, batch_size: int = 48):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.RandomState(42)
    tr_pos, tr_neg, va_x, va_y = [], [], [], []
    for fid, info in sorted(cv_folds.items()):
        d = json.loads(resolve_data_file(data_dir, f"train/EO/label/{fid}.json").read_text(encoding="utf-8"))
        im = read_image_bgr(str(resolve_data_file(data_dir, f"train/EO/image/{fid}.jpg")))
        is_val = int(info["fold"]) == val_fold
        for sh in d["shapes"]:
            y = 1 if sh["label"] == "crack" else 0
            if is_val:
                va_x.append(extract_4ch_patch(im, sh["points"], size=224, pad_frac=0.20))
                va_y.append(y)
            elif y == 1:
                tr_pos.append(extract_4ch_patch(im, sh["points"], size=224, pad_frac=0.20))
            else:
                tr_neg.append((fid, sh["points"]))

    n_neg = min(len(tr_neg), max(2000, len(tr_pos) * 10))
    sel = rng.choice(len(tr_neg), size=n_neg, replace=False)
    by_fid = collections.defaultdict(list)
    for i in sel:
        by_fid[tr_neg[i][0]].append(tr_neg[i][1])
    neg_patches = []
    for fid, pts_list in by_fid.items():
        im = read_image_bgr(str(resolve_data_file(data_dir, f"train/EO/image/{fid}.jpg")))
        for pts in pts_list:
            neg_patches.append(extract_4ch_patch(im, pts, size=224, pad_frac=0.20))

    tr_x = np.stack(tr_pos + neg_patches)
    tr_y = np.array([1] * len(tr_pos) + [0] * len(neg_patches), dtype=np.float32)
    va_x_arr = np.stack(va_x)
    va_y_arr = np.array(va_y, dtype=np.int64)

    class _Ds(Dataset):
        def __init__(self, xs, ys, train):
            self.xs, self.ys, self.train = xs, ys, train
        def __len__(self): return len(self.xs)
        def __getitem__(self, i):
            a = self.xs[i].copy()
            if self.train:
                if np.random.rand() < 0.5: a = a[:, ::-1]
                if np.random.rand() < 0.5: a = a[::-1, :]
                k = np.random.randint(0, 4)
                if k: a = np.rot90(a, k).copy()
            x = torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).float() / 255.0
            mean = torch.tensor([0.485, 0.456, 0.406, 0.5]).view(4, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225, 0.5]).view(4, 1, 1)
            return (x - mean) / std, torch.tensor(float(self.ys[i]), dtype=torch.float32)

    tr_dl = DataLoader(_Ds(tr_x, tr_y, True), batch_size=batch_size, shuffle=True, num_workers=0)
    va_dl = DataLoader(_Ds(va_x_arr, va_y_arr, False), batch_size=batch_size * 2, shuffle=False, num_workers=0)

    model = build_4ch_convnext_tiny(1, pretrained=True).to(dev)
    pw = torch.tensor([min(8.0, float((tr_y == 0).sum()) / max(1, (tr_y == 1).sum()))], device=dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    save_dir = out_dir / f"stage2_eo_f{val_fold}"
    save_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb).squeeze(1), yb)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        ps = []
        with torch.no_grad():
            for xb, _ in va_dl:
                ps.append(torch.sigmoid(model(xb.to(dev)).squeeze(1)).cpu().numpy())
        probs = np.concatenate(ps)
        f1_best = max(
            (2 * ((probs >= t) & (va_y_arr == 1)).sum() / max(1, 2 * ((probs >= t) & (va_y_arr == 1)).sum() + ((probs >= t) & (va_y_arr == 0)).sum() + ((probs < t) & (va_y_arr == 1)).sum()))
            for t in np.linspace(0.2, 0.9, 36)
        )
        if f1_best > best_f1:
            best_f1 = float(f1_best)
            torch.save({"model": model.state_dict(), "best_f1": best_f1, "size": 224, "pad_frac": 0.20}, save_dir / "best.pt")
        print(f"[Stage2-EO] ep {ep:02d}/{epochs} val_F1={f1_best:.4f} (best={best_f1:.4f})", flush=True)


def export_retrained_weights(out_dir: Path, val_fold: int = 1) -> Path:
    """Copy retrained checkpoints into `out_dir/exported_weights` using `infer.py` filenames."""
    import shutil

    exp = out_dir / "exported_weights"
    exp.mkdir(parents=True, exist_ok=True)
    mapping = {
        out_dir / "runs" / "eo_s_1024_f1" / "weights" / "best.pt": "eo_yolo11s_1024_f1.pt",
        out_dir / "runs" / "ir_s_960_f1_v2" / "weights" / "best.pt": "ir_yolo11s_960_f1_v2.pt",
        out_dir / "runs" / "ir_m_960_p36v2_fp32polish_f1" / "weights" / "best.pt": "ir_yolo11m_p36v2_fp32polish_f1.pt",
        out_dir / f"stage2_eo_f{val_fold}" / "best.pt": "stage2_eo_f1.pt",
        out_dir / f"stage2_ir_f{val_fold}_v2" / "best.pt": "stage2_ir_f1_v2.pt",
        out_dir / f"stage2_ir_f{val_fold}_v4" / "best.pt": "stage2_ir_f1_v4.pt",
        out_dir / f"ir_morph_v1_f{val_fold}" / "best.pt": "ir_morph_v1_fold1.pt",
        out_dir / f"ir_morph_v3_raptor_f{val_fold}" / "best.pt": "ir_morph_v3_raptor_fold1.pt",
        out_dir / "gt_module_features.pkl": "gt_module_features.pkl",
        out_dir / "gt_ir_inv_features.pkl": "gt_ir_inv_features.pkl",
        out_dir / "p1_micro_train_feats_seed20261127.pkl": "p1_micro_train_feats_seed20261127.pkl",
    }
    copied = []
    for src_p, dst_name in mapping.items():
        if src_p.exists():
            shutil.copy2(src_p, exp / dst_name)
            copied.append(dst_name)
    if copied:
        print(f"[Export] Copied {len(copied)} artifacts to {exp}: {copied}", flush=True)
    return exp


def main():
    ap = argparse.ArgumentParser(description="AI CUP 2026 TEAM_12389 Training Reproducibility")
    ap.add_argument("--data-dir", default=None, help="Training dataset directory (containing train/{EO,IR}/...).")
    ap.add_argument("--external-data-dir", default=None, help="Optional InfraredSolarModules directory for Raptor pretraining.")
    ap.add_argument("--configs-dir", default=None, help="Configs directory (default: ./configs).")
    ap.add_argument("--out-dir", default="repro_train_outputs", help="Output directory for trained checkpoints.")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "cpu"])
    ap.add_argument(
        "--stage",
        default="all",
        choices=["all", "prep", "yolo_eo", "yolo_ir", "yolo_polish", "stage2", "morph_v1", "raptor", "tabular"],
    )
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true", help="Verify paths, imports, configs, and stage plan without training.")
    args = ap.parse_args()

    t0 = time.time()
    resolved_backend, yolo_dev = configure_device(args.backend, try_miopen_conv=False)
    data_dir = get_data_dir(args.data_dir)
    configs_dir = get_configs_dir(args.configs_dir)
    out_dir = Path(args.out_dir).resolve()
    ext_dir = Path(args.external_data_dir).resolve() if args.external_data_dir else (PKG_ROOT.parent / "external_data")

    cv_folds = json.loads((configs_dir / "cv_folds.json").read_text(encoding="utf-8"))
    print(
        f"[Train] stage={args.stage} backend={resolved_backend} fold={args.fold} "
        f"train_frames={len(cv_folds)} data_dir={data_dir} ext_dir={ext_dir} out_dir={out_dir}",
        flush=True,
    )

    if args.dry_run:
        sample_fid = sorted(cv_folds.keys())[0]
        eo_ok = resolve_data_file(data_dir, f"train/EO/image/{sample_fid}.jpg").exists()
        ir_ok = resolve_data_file(data_dir, f"train/IR/image/{sample_fid}.jpg").exists()
        raptor_cfg = (configs_dir / "p15_raptor_split.json").exists()
        ok = eo_ok and ir_ok and (raptor_cfg if args.stage in ("raptor", "all") else True)
        status = "READY" if ok else "MISSING REQUIRED FILES"
        print(f"[Dry-Run] sample={sample_fid} eo_exists={eo_ok} ir_exists={ir_ok} raptor_split={raptor_cfg} -> {status}", flush=True)
        if not ok:
            sys.exit(1)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "prep":
        prepare_eo_yolo_dataset(data_dir, cv_folds, out_dir, val_fold=args.fold)
        prepare_ir_v2_yolo_dataset(data_dir, cv_folds, out_dir, val_fold=args.fold)
        prepare_clean3ch_p36_yolo_dataset(data_dir, cv_folds, out_dir, val_fold=args.fold)
        prepare_clean3ch_p36v2_yolo_dataset(data_dir, cv_folds, out_dir, val_fold=args.fold)

    if args.stage in ("yolo_eo", "yolo_ir", "yolo_polish", "all"):
        train_yolo_stages(args.stage, data_dir, cv_folds, out_dir, resolved_backend, yolo_dev, val_fold=args.fold)

    if args.stage in ("stage2", "all"):
        train_stage2_eo(data_dir, cv_folds, out_dir, val_fold=args.fold)
        ir_v2_ckpt = train_stage2_ir_v2(data_dir, cv_folds, out_dir, val_fold=args.fold)
        train_stage2_ir_v4(data_dir, cv_folds, out_dir, init_ckpt=ir_v2_ckpt, val_fold=args.fold)

    if args.stage in ("morph_v1", "all"):
        train_morph_v1_full(data_dir, cv_folds, out_dir, val_fold=args.fold)

    if args.stage in ("raptor", "all"):
        if not (configs_dir / "p15_raptor_split.json").exists():
            raise FileNotFoundError("Missing configs/p15_raptor_split.json for Raptor-12 continual pretraining.")
        run_raptor_pretrain_and_finetune(data_dir, cv_folds, configs_dir, ext_dir, out_dir, val_fold=args.fold)

    if args.stage in ("tabular", "all"):
        build_tabular_feature_tables(data_dir, cv_folds, out_dir)

    exp_dir = export_retrained_weights(out_dir, val_fold=args.fold)
    print(f"[Train] Stage '{args.stage}' completed in {time.time() - t0:.1f}s.", flush=True)
    print(f"[Next] Run inference with retrained weights:\n  python infer.py --full --backend {resolved_backend} --data-dir {data_dir} --weights-dir {exp_dir} --out submission_retrained.json", flush=True)


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except SystemExit as exc:
        rc = int(exc.code) if isinstance(exc.code, int) else 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
