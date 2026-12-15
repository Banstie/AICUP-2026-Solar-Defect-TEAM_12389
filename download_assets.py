"""Download and verify GitHub Release v1.0.0 assets (weights and 2x2 synthetic data).

Uses only the Python standard library so reviewers can restore the full
`weights/` (11 files, ~786 MB) and `synthetic_data_2x2/` (900 files, ~152 MB)
directories after cloning the GitHub repository.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
import urllib.request
import zipfile

DEFAULT_BASE_URL = (
    "https://github.com/Banstie/AICUP-2026-Solar-Defect-TEAM_12389/releases/download/v1.0.0"
)

EXPECTED_WEIGHT_FILES = (
    "eo_yolo11s_1024_f1.pt",
    "gt_ir_inv_features.pkl",
    "gt_module_features.pkl",
    "ir_morph_v1_fold1.pt",
    "ir_morph_v3_raptor_fold1.pt",
    "ir_yolo11m_p36v2_fp32polish_f1.pt",
    "ir_yolo11s_960_f1_v2.pt",
    "p1_micro_train_feats_seed20261127.pkl",
    "stage2_eo_f1.pt",
    "stage2_ir_f1_v2.pt",
    "stage2_ir_f1_v4.pt",
)


def check_weights(pkg_root: Path) -> tuple[int, list[str]]:
    """Return present count and missing filenames under `weights/`."""
    weights_dir = pkg_root / "weights"
    missing: list[str] = []
    present = 0
    for name in EXPECTED_WEIGHT_FILES:
        p = weights_dir / name
        if p.is_file() and p.stat().st_size > 0:
            present += 1
        else:
            missing.append(name)
    return present, missing


def check_synthetic_2x2(pkg_root: Path) -> tuple[int, int]:
    """Return (png_count, txt_count) under `synthetic_data_2x2/`."""
    img_dir = pkg_root / "synthetic_data_2x2" / "images" / "train_2x2"
    lbl_dir = pkg_root / "synthetic_data_2x2" / "labels" / "train_2x2"
    n_png = sum(1 for p in img_dir.glob("*.png") if p.stat().st_size > 0) if img_dir.is_dir() else 0
    n_txt = sum(1 for p in lbl_dir.glob("*.txt") if p.stat().st_size > 0) if lbl_dir.is_dir() else 0
    return n_png, n_txt


def download_and_extract(url: str, pkg_root: Path, label: str) -> None:
    """Download a zip asset to a temporary file, extract into `pkg_root`, then remove the zip."""
    print(f"[download_assets] Downloading {label} from {url} ...")
    with tempfile.NamedTemporaryFile(prefix="aicup_asset_", suffix=".zip", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "TEAM_12389-asset-downloader"})
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as dst:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            last_pct = -10
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = int(downloaded * 100 / total)
                    if pct >= last_pct + 10:
                        last_pct = pct
                        print(
                            f"  {label}: {pct:3d}% ({downloaded / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB)",
                            flush=True,
                        )
        print(f"[download_assets] Extracting {label} into {pkg_root} ...")
        with zipfile.ZipFile(tmp_path, "r") as zf:
            zf.extractall(pkg_root)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify TEAM_12389 GitHub Release v1.0.0 assets.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="GitHub Release download base URL")
    parser.add_argument("--weights-only", action="store_true", help="Only download/check weights.zip (skip 2x2 synthetic data)")
    parser.add_argument("--skip-existing", dest="skip_existing", action="store_true", default=True, help="Skip download if expected files exist (default)")
    parser.add_argument("--force", action="store_true", help="Re-download and re-extract even if files already exist")
    parser.add_argument("--check-only", action="store_true", help="Verify local asset presence without downloading")
    args = parser.parse_args(argv)

    pkg_root = Path(__file__).resolve().parent
    base_url = args.base_url.rstrip("/")

    w_present, w_missing = check_weights(pkg_root)
    n_png, n_txt = check_synthetic_2x2(pkg_root)

    if args.check_only:
        print(f"[check-only] weights: {w_present}/{len(EXPECTED_WEIGHT_FILES)} present")
        if w_missing:
            print(f"[check-only] missing weights: {w_missing}")
        if not args.weights_only:
            print(f"[check-only] synthetic_data_2x2: png={n_png}/450, txt={n_txt}/450 ({n_png + n_txt}/900 total)")
        ok_w = w_present == len(EXPECTED_WEIGHT_FILES)
        ok_s = args.weights_only or (n_png == 450 and n_txt == 450)
        return 0 if (ok_w and ok_s) else 1

    if args.force or not args.skip_existing or w_missing:
        download_and_extract(f"{base_url}/weights.zip", pkg_root, "weights.zip")
    else:
        print(f"[download_assets] weights already complete ({w_present}/{len(EXPECTED_WEIGHT_FILES)}), skipping.")

    if not args.weights_only:
        if args.force or not args.skip_existing or n_png != 450 or n_txt != 450:
            download_and_extract(f"{base_url}/synthetic_data_2x2.zip", pkg_root, "synthetic_data_2x2.zip")
        else:
            print(f"[download_assets] synthetic_data_2x2 already complete ({n_png + n_txt}/900), skipping.")

    w_present, w_missing = check_weights(pkg_root)
    n_png, n_txt = check_synthetic_2x2(pkg_root)
    print(f"[verified] weights: {w_present}/{len(EXPECTED_WEIGHT_FILES)} files present")
    if not args.weights_only:
        print(f"[verified] synthetic_data_2x2: png={n_png}/450, txt={n_txt}/450 ({n_png + n_txt}/900 total)")

    ok_w = w_present == len(EXPECTED_WEIGHT_FILES)
    ok_s = args.weights_only or (n_png == 450 and n_txt == 450)
    if not (ok_w and ok_s):
        if w_missing:
            print(f"[error] missing weights after extraction: {w_missing}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
