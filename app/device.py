"""Where the models run: an NVIDIA GPU (CUDA), an Apple Silicon GPU (MPS) or the CPU.

* CUDA  (Windows / Linux + NVIDIA): Gemma and Qwen load in 4-bit NF4 (bitsandbytes), ~8 GB each.
* MPS   (Mac with Apple Silicon): bitsandbytes 4-bit is CUDA-only, so the models load in
        bfloat16: Gemma ~24 GB, Qwen ~18 GB of unified memory. Inkling needs CUDA.
* CPU   fallback (very slow), also bfloat16.

Set NEURON_DEVICE=cuda|mps|cpu to override the automatic choice.
"""

from __future__ import annotations

import os

import torch


def _pick() -> str:
    want = os.environ.get("NEURON_DEVICE", "").strip().lower()
    if want in ("cuda", "mps", "cpu"):
        return want
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = _pick()
QUANT_4BIT = DEVICE == "cuda"  # bitsandbytes NF4 only works on NVIDIA GPUs
NAME = {"cuda": "GPU", "mps": "GPU (Apple)", "cpu": "CPU"}[DEVICE]


def device_map():
    return {"": 0} if DEVICE == "cuda" else {"": DEVICE}


def empty_cache():
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE == "mps":
        torch.mps.empty_cache()


def synchronize():
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elif DEVICE == "mps":
        torch.mps.synchronize()


def allocated_gb() -> float:
    if DEVICE == "cuda":
        return torch.cuda.memory_allocated() / 1e9
    if DEVICE == "mps":
        return torch.mps.current_allocated_memory() / 1e9
    return 0.0


def quant_text() -> str:
    return "4-bit NF4 (bitsandbytes)" if QUANT_4BIT else "bfloat16 (no quantisation)"
