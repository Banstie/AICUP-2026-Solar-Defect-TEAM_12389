"""Cross-platform path helpers for Google Colab (Linux CUDA) and local Windows environments."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

PKG_ROOT = Path(__file__).resolve().parents[1]


def get_configs_dir(configs_dir: Optional[str | Path] = None) -> Path:
    if configs_dir is not None:
        return Path(configs_dir).resolve()
    env = os.environ.get("AICUP_CONFIGS_DIR")
    return Path(env).resolve() if env else (PKG_ROOT / "configs")


def get_weights_dir(weights_dir: Optional[str | Path] = None) -> Path:
    if weights_dir is not None:
        return Path(weights_dir).resolve()
    env = os.environ.get("AICUP_WEIGHTS_DIR")
    return Path(env).resolve() if env else (PKG_ROOT / "weights")


def get_data_dir(data_dir: Optional[str | Path] = None) -> Path:
    if data_dir is not None:
        return Path(data_dir).resolve()
    env = os.environ.get("AICUP_DATA_DIR")
    if env:
        return Path(env).resolve()
    default_parent = PKG_ROOT.parent / "data"
    if default_parent.exists():
        return default_parent.resolve()
    return (PKG_ROOT / "data").resolve()


def resolve_data_file(data_dir: Path, rel_key: str) -> Path:
    """Resolve `test/EO/image/x.jpg` or `train/IR/image/x.jpg` under standard or direct dataset folders."""
    norm = rel_key.replace("\\", "/").lstrip("/")
    p1 = data_dir / norm
    if p1.exists():
        return p1
    for prefix in ("test/", "train/"):
        if norm.startswith(prefix):
            p2 = data_dir / norm[len(prefix):]
            if p2.exists():
                return p2
    # Also support data_dir pointing to parent containing 9_30_test_set or 9_16_train_set
    if norm.startswith("test/"):
        p3 = data_dir / "9_30_test_set" / norm[len("test/"):]
        if p3.exists():
            return p3
    if norm.startswith("train/"):
        p3 = data_dir / "9_16_train_set" / norm[len("train/"):]
        if p3.exists():
            return p3
    return p1


def save_df_pickle(df, path: str | Path) -> None:
    """Save a DataFrame as a plain-Python dict pickle (cross-version Pandas/NumPy safe)."""
    import pickle

    payload = {
        "__plain_df__": True,
        "columns": list(df.columns),
        "data": {col: df[col].tolist() for col in df.columns},
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=4)


def load_df_pickle(path: str | Path):
    """Load a plain-Python dict pickle or standard Pandas DataFrame pickle."""
    import pickle
    import pandas as pd

    with open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict) and obj.get("__plain_df__"):
        return pd.DataFrame(obj["data"])[obj["columns"]]
    return obj if isinstance(obj, pd.DataFrame) else pd.read_pickle(path)
