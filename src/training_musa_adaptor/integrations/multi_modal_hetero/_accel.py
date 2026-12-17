"""Accelerator backend helper supporting native MUSA (torch.musa) and CUDA (torch.cuda)."""

from __future__ import annotations

from typing import Any

import torch


def acc() -> Any:
    """Return ``torch.musa`` when available, otherwise ``torch.cuda``."""
    musa = getattr(torch, "musa", None)
    if musa is not None and musa.is_available():
        return musa
    return torch.cuda


def device_type() -> str:
    """Return ``"musa"`` when MUSA is available, ``"cuda"`` when CUDA is available, else ``"cpu"``."""
    musa = getattr(torch, "musa", None)
    if musa is not None and musa.is_available():
        return "musa"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def current_device() -> torch.device:
    """Return the active accelerator ``torch.device`` (or CPU if none is available)."""
    dtype = device_type()
    if dtype == "cpu":
        return torch.device("cpu")
    return torch.device(dtype, acc().current_device())


def synchronize() -> None:
    """Synchronize the active accelerator, if any."""
    if device_type() != "cpu":
        acc().synchronize()
