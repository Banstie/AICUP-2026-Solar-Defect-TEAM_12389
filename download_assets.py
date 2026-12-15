"""Download and verify GitHub Release v1.0.0 assets (weights and 2x2 synthetic data).

Uses only the Python standard library so reviewers can restore the full
`weights/` (11 files, ~786 MB) and `synthetic_data_2x2/` (900 files, ~152 MB)
directories after cloning the GitHub repository.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import http.client
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile

DEFAULT_BASE_URL = (
    "https://github.com/Banstie/AICUP-2026-Solar-Defect-TEAM_12389/releases/download/v1.0.0"
)
USER_AGENT = "TEAM_12389-asset-downloader"

EXPECTED_SHA256 = {
    "weights.zip": "6e32d201c9078f500ac7c94fec74c5416cf92bef31b77a61edd757efef315bee",
    "synthetic_data_2x2.zip": "6f2fdcbc6fb2d4c6b63b8888baa07c63f8cf2abe7206f94c00b192c86435c6c3",
}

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


def _compute_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest().lower()


def probe_remote(url: str, timeout: int, retries: int = 3) -> tuple[int, bool]:
    """Probe remote asset size and HTTP Range support via `Range: bytes=0-0` GET."""
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                content_range = resp.headers.get("Content-Range") or ""
                m = re.match(r"bytes\s+0-0/(\d+)", content_range, re.IGNORECASE)
                if resp.status == 206 and m:
                    resp.read(1)
                    return int(m.group(1)), True
                total = int(resp.headers.get("Content-Length") or 0)
                return total, False
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                # Empty file edge case
                return 0, False
            last_exc = exc
            if exc.code == 404 or attempt >= retries:
                raise
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            last_exc = exc
            if attempt >= retries:
                raise
        time.sleep(min(2**attempt, 15))
    assert last_exc is not None
    raise last_exc


def _download_range_chunk(
    url: str,
    part_path: Path,
    start: int,
    end: int,
    retries: int,
    timeout: int,
    progress_cb,
) -> None:
    """Download one HTTP byte range chunk `[start, end]` atomically with retries."""
    expected_len = end - start + 1
    if part_path.is_file() and part_path.stat().st_size == expected_len:
        progress_cb(expected_len)
        return

    tmp_part = part_path.with_suffix(".bin.tmp")
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"},
        )
        try:
            written = 0
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_part.open("wb") as dst:
                if resp.status != 206:
                    raise IOError(f"Expected HTTP 206 for bytes={start}-{end}, got HTTP {resp.status}")
                while True:
                    block = resp.read(1024 * 1024)
                    if not block:
                        break
                    dst.write(block)
                    written += len(block)
            if written != expected_len:
                raise IOError(f"Short read for bytes={start}-{end}: {written} != {expected_len}")
            os.replace(tmp_part, part_path)
            progress_cb(expected_len)
            return
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if tmp_part.exists():
                tmp_part.unlink()
            if exc.code == 404 or attempt >= retries:
                raise
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            last_exc = exc
            if tmp_part.exists():
                tmp_part.unlink()
            if attempt >= retries:
                raise
        time.sleep(min(2**attempt, 15))
    assert last_exc is not None
    raise last_exc


def _download_sequential(
    url: str,
    zip_path: Path,
    supports_range: bool,
    total: int,
    retries: int,
    timeout: int,
    label: str,
) -> str:
    """Fallback sequential downloader with HTTP Range resume when parallel chunks are skipped."""
    part_seq = zip_path.with_suffix(".zip.part")
    offset = part_seq.stat().st_size if part_seq.is_file() else 0
    if total > 0 and offset > total:
        part_seq.unlink()
        offset = 0

    last_pct = -10
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        if total > 0 and offset == total:
            break
        headers = {"User-Agent": USER_AGENT}
        if offset > 0 and supports_range:
            headers["Range"] = f"bytes={offset}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 206 and offset > 0:
                    mode = "ab"
                else:
                    mode = "wb"
                    offset = 0
                    if total == 0:
                        total = int(resp.headers.get("Content-Length") or 0)
                with part_seq.open(mode) as dst:
                    while True:
                        block = resp.read(1024 * 1024)
                        if not block:
                            break
                        dst.write(block)
                        offset += len(block)
                        if total > 0:
                            pct = int(offset * 100 / total)
                            if pct >= last_pct + 10:
                                last_pct = pct
                                print(
                                    f"  {label}: {pct:3d}% ({offset / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB)",
                                    flush=True,
                                )
            if total > 0 and offset != total:
                raise IOError(f"Incomplete stream for {label}: {offset} / {total} bytes")
            break
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code == 404 or attempt >= retries:
                raise
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            last_exc = exc
            if attempt >= retries:
                raise
            offset = part_seq.stat().st_size if part_seq.is_file() else 0
        time.sleep(min(2**attempt, 15))
    else:
        if last_exc is not None:
            raise last_exc

    os.replace(part_seq, zip_path)
    return _compute_sha256(zip_path)


def download_and_extract(
    url: str,
    pkg_root: Path,
    label: str,
    expected_sha256: str | None = None,
    workers: int = 4,
    retries: int = 6,
    timeout: int = 45,
    chunk_mb: int = 16,
) -> None:
    """Download a zip asset (resumable parallel HTTP Range chunks), verify SHA-256, and extract."""
    cache_root = pkg_root / ".download_cache"
    cache_dir = cache_root / f"{label}.parts"
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / label

    actual_sha256: str | None = None
    if zip_path.is_file():
        existing_sha = _compute_sha256(zip_path)
        if expected_sha256 and existing_sha == expected_sha256.lower():
            print(f"[download_assets] Reusing cached {label} (SHA-256 verified).")
            actual_sha256 = existing_sha
        else:
            zip_path.unlink()

    if actual_sha256 is None:
        chunk_size = max(1, chunk_mb) * 1024 * 1024
        total, supports_range = probe_remote(url, timeout=timeout, retries=min(3, max(1, retries)))
        mode_desc = (
            f"parallel {min(workers, max(1, (total + chunk_size - 1) // chunk_size))}w x {chunk_mb}MB"
            if (supports_range and total > chunk_size and workers > 1)
            else ("sequential Range" if supports_range else "sequential")
        )
        size_mb = f"{total / (1024 * 1024):.1f} MB" if total > 0 else "unknown size"
        print(f"[download_assets] Downloading {label} ({size_mb}, {mode_desc}) from {url} ...", flush=True)

        if supports_range and total > chunk_size and workers > 1:
            ranges = [
                (idx, start, min(start + chunk_size - 1, total - 1))
                for idx, start in enumerate(range(0, total, chunk_size))
            ]
            lock = threading.Lock()
            state = {"done": 0, "last_pct": -10}

            def _on_chunk_done(nbytes: int) -> None:
                with lock:
                    state["done"] += nbytes
                    pct = int(state["done"] * 100 / total)
                    if pct >= state["last_pct"] + 10 or state["done"] == total:
                        state["last_pct"] = pct
                        print(
                            f"  {label}: {pct:3d}% ({state['done'] / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB)",
                            flush=True,
                        )

            max_w = min(workers, len(ranges))
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                futures = [
                    pool.submit(
                        _download_range_chunk,
                        url,
                        cache_dir / f"part_{idx:05d}.bin",
                        start,
                        end,
                        retries,
                        timeout,
                        _on_chunk_done,
                    )
                    for idx, start, end in ranges
                ]
                for fut in as_completed(futures):
                    fut.result()

            zip_tmp = cache_dir / f"{label}.tmp"
            hasher = hashlib.sha256()
            with zip_tmp.open("wb") as dst:
                for idx, _, _ in ranges:
                    part_path = cache_dir / f"part_{idx:05d}.bin"
                    with part_path.open("rb") as src:
                        while True:
                            block = src.read(1024 * 1024)
                            if not block:
                                break
                            hasher.update(block)
                            dst.write(block)
                    part_path.unlink()
            os.replace(zip_tmp, zip_path)
            actual_sha256 = hasher.hexdigest().lower()
        else:
            actual_sha256 = _download_sequential(
                url,
                zip_path,
                supports_range,
                total,
                retries,
                timeout,
                label,
            )

    if expected_sha256:
        if actual_sha256 != expected_sha256.lower():
            shutil.rmtree(cache_dir, ignore_errors=True)
            raise RuntimeError(
                f"SHA-256 mismatch for {label}: expected {expected_sha256.lower()}, got {actual_sha256}"
            )
        print(f"[download_assets] SHA-256 verified for {label}: {actual_sha256}")
    else:
        print(f"[download_assets] SHA-256 for {label}: {actual_sha256}")

    print(f"[download_assets] Extracting {label} into {pkg_root} ...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(pkg_root)

    shutil.rmtree(cache_dir, ignore_errors=True)
    if cache_root.is_dir() and not any(cache_root.iterdir()):
        cache_root.rmdir()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify TEAM_12389 GitHub Release v1.0.0 assets.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="GitHub Release download base URL")
    parser.add_argument("--weights-only", action="store_true", help="Only download/check weights.zip (skip 2x2 synthetic data)")
    parser.add_argument("--skip-existing", dest="skip_existing", action="store_true", default=True, help="Skip download if expected files exist (default)")
    parser.add_argument("--force", action="store_true", help="Re-download and re-extract even if files already exist")
    parser.add_argument("--check-only", action="store_true", help="Verify local asset presence without downloading")
    parser.add_argument("--workers", type=int, default=4, help="Parallel HTTP Range download workers (default: 4)")
    parser.add_argument("--retries", type=int, default=6, help="Retries per chunk or stream on transient error (default: 6)")
    parser.add_argument("--timeout", type=int, default=45, help="Per-request/socket timeout in seconds (default: 45)")
    parser.add_argument("--chunk-mb", type=int, default=16, help="HTTP Range chunk size in MB (default: 16)")
    args = parser.parse_args(argv)

    pkg_root = Path(__file__).resolve().parent
    base_url = args.base_url.rstrip("/")
    use_expected_sha256 = base_url == DEFAULT_BASE_URL.rstrip("/")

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
        download_and_extract(
            f"{base_url}/weights.zip",
            pkg_root,
            "weights.zip",
            expected_sha256=EXPECTED_SHA256["weights.zip"] if use_expected_sha256 else None,
            workers=args.workers,
            retries=args.retries,
            timeout=args.timeout,
            chunk_mb=args.chunk_mb,
        )
    else:
        print(f"[download_assets] weights already complete ({w_present}/{len(EXPECTED_WEIGHT_FILES)}), skipping.")

    if not args.weights_only:
        if args.force or not args.skip_existing or n_png != 450 or n_txt != 450:
            download_and_extract(
                f"{base_url}/synthetic_data_2x2.zip",
                pkg_root,
                "synthetic_data_2x2.zip",
                expected_sha256=EXPECTED_SHA256["synthetic_data_2x2.zip"] if use_expected_sha256 else None,
                workers=args.workers,
                retries=args.retries,
                timeout=args.timeout,
                chunk_mb=args.chunk_mb,
            )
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
