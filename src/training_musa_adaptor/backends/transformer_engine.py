"""Shared MUSA TE layout and dtype lookups."""

from __future__ import annotations

from typing import Any


def has_legacy_musa_layout() -> bool:
    """Is the installed TransformerEngine the MUSA fork that imports musa_patch?"""
    import importlib.metadata as md
    from pathlib import Path

    try:
        distribution = md.distribution("transformer_engine")
        musa_dir = Path(str(distribution.locate_file("transformer_engine/musa")))
    except Exception:  # noqa: BLE001 - distribution metadata is best effort
        return False
    return musa_dir.exists()


def torch_dtype(otype: Any) -> Any:
    """The torch dtype of a TE output dtype, or None outside fp32/fp16/bf16."""
    import torch
    from transformer_engine.pytorch.constants import TE_DType

    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        if TE_DType[dtype] == otype:
            return dtype
    return None
