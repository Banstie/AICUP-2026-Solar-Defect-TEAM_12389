"""Unified device & backend configuration supporting Google Colab (CUDA), Local AMD RX 9070 XT (ROCm), and CPU."""

from __future__ import annotations

import os
import cv2
import torch
import torch.nn.functional as F


def detect_backend(requested: str = "auto") -> str:
    req = (requested or "auto").lower()
    if req in ("cuda", "rocm", "cpu"):
        if req == "cpu":
            return "cpu"
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested backend '{req}', but torch.cuda.is_available() is False.")
        return req
    if not torch.cuda.is_available():
        return "cpu"
    if getattr(torch.version, "hip", None):
        return "rocm"
    return "cuda"


def configure_device(backend: str = "auto", try_miopen_conv: bool = False) -> tuple[str, object]:
    """Configure PyTorch/OpenCV safely for CUDA, AMD ROCm (RX 9070 XT), or CPU.

    Returns (resolved_backend, ultralytics_device_arg).
    """
    resolved = detect_backend(backend)
    if resolved == "rocm":
        cv2.setNumThreads(2)
        torch.set_num_threads(4)
        if try_miopen_conv:
            os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
            orig_bn = F.batch_norm

            def _aten_bn(input, running_mean, running_var, weight=None, bias=None,
                         training=False, momentum=0.1, eps=1e-5):
                with torch.backends.cudnn.flags(enabled=False):
                    return orig_bn(input, running_mean, running_var, weight, bias, training, momentum, eps)

            F.batch_norm = _aten_bn
            try:
                torch.backends.cudnn.enabled = True
                torch.backends.cudnn.benchmark = False
                m = torch.nn.Sequential(
                    torch.nn.Conv2d(3, 16, 3, padding=1),
                    torch.nn.BatchNorm2d(16),
                    torch.nn.SiLU(),
                ).cuda()
                x = torch.randn(2, 3, 128, 128, device="cuda")
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    m(x).sum().backward()
                torch.cuda.synchronize()
                del m, x
                torch.cuda.empty_cache()
                print(f"[Device: ROCm] MIOpen Conv2d + ATen BatchNorm active on {torch.cuda.get_device_name(0)}.", flush=True)
                return "rocm", 0
            except Exception as e:
                print(f"[Device: ROCm] MIOpen fallback to cudnn=False ({e})", flush=True)
        torch.backends.cudnn.enabled = False
        dev_name = torch.cuda.get_device_name(0)
        print(f"[Device: ROCm] Native HIP kernels (cudnn=False) active on {dev_name}.", flush=True)
        return "rocm", 0

    if resolved == "cuda":
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
        dev_name = torch.cuda.get_device_name(0)
        print(f"[Device: CUDA] cuDNN active on {dev_name}.", flush=True)
        return "cuda", 0

    print("[Device: CPU] CUDA/ROCm not detected; running on CPU.", flush=True)
    return "cpu", "cpu"


def configure_rocm_backend(try_miopen_conv: bool = False) -> bool:
    resolved, _ = configure_device("auto", try_miopen_conv=try_miopen_conv)
    return resolved == "cuda"
