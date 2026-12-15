import cv2
import numpy as np


def read_image_bgr(path: str) -> np.ndarray:
    """Read image safely even when Windows path contains non-ASCII characters."""
    buf = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return img


def is_pseudocolor_ir(img_bgr: np.ndarray, tol: float = 2.0) -> bool:
    """Detect whether a BGR/RGB image has pseudo-color thermal encoding."""
    if img_bgr.ndim < 3:
        return False
    px = img_bgr.astype(np.int16)
    return float((px.max(axis=2) - px.min(axis=2)).mean()) > tol


def normalize_ir_to_bgr(img_bgr: np.ndarray, tol: float = 2.0, keep_black_mask: bool = True) -> np.ndarray:
    """Convert grayscale or pseudo-color IR image to domain-normalized 3-channel thermal representation."""
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    from src.ir_domain import ir_to_3ch_bgr
    return ir_to_3ch_bgr(img_bgr, tol=tol, keep_black_mask=keep_black_mask)


def nonblack_mask(img: np.ndarray, thr: int = 10) -> np.ndarray:
    """Return boolean mask of foreground (non-deidentified) pixels."""
    if img.ndim == 3:
        return img.max(axis=2) > thr
    return img > thr
