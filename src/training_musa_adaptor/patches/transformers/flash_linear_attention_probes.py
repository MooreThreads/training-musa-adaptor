"""Native-MUSA availability for transformers' flash-linear-attention probe.

``is_flash_linear_attention_available()`` accepts CUDA, XPU and MLU, but not
MUSA. Models that consult it (Qwen3.5 GDN, GLM-5.3-Flash KDA, tests via
``require_flash_linear_attention``) therefore skip the installed ``fla``
package on Moore Threads. This patch only extends the device check; it does
not import or execute FLA kernels.

``transformers.utils`` re-exports the probe by value, so a second AttrPatch
covers that alias when utils was imported before adaptor install.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch

__all__ = ["PATCHES"]

_FLA_MIN_VERSION = "0.2.2"


def replace_musa_fla_availability(original: Any) -> Any:
    """Accept MUSA on the FLA package probe without changing CUDA/XPU/MLU."""
    if getattr(original, "_tma_native_musa_fla", False) is True:
        return original

    import importlib

    from packaging.version import InvalidVersion, Version

    probes = importlib.import_module("transformers.utils.import_utils")

    @functools.lru_cache
    @functools.wraps(original)
    def is_flash_linear_attention_available() -> bool:
        if (
            probes.is_torch_musa_available()
            and not probes.is_torch_cuda_available()
            and not probes.is_torch_xpu_available()
            and not probes.is_torch_mlu_available()
        ):
            available, installed_version = probes._is_package_available(
                "fla", return_version=True
            )
            if not available:
                return False
            try:
                return Version(installed_version) >= Version(_FLA_MIN_VERSION)
            except InvalidVersion:
                return False
        return original()

    is_flash_linear_attention_available.__dict__["_dynamo_marked_constant"] = True
    is_flash_linear_attention_available.__dict__["_tma_native_musa_fla"] = True
    return is_flash_linear_attention_available


PATCHES = tuple(
    AttrPatch(
        id=patch_id,
        target=f"{module}:is_flash_linear_attention_available",
        replace=replace_musa_fla_availability,
        version_gates=("transformers >=5.16",),
        rationale=(
            "The FLA package probe accepts CUDA, XPU and MLU but not MUSA, so "
            "an installed fla>=0.2.2 is treated as unavailable on Moore Threads."
        ),
        strategy=(
            "On MUSA-only hosts, report available when fla>=0.2.2 is installed. "
            "Delegate CUDA/XPU/MLU, missing packages, invalid versions and "
            "non-MUSA hosts to the captured original. Do not import fla or "
            "claim kernel numerical coverage."
        ),
        upstream=(
            "huggingface/transformers src/transformers/utils/"
            "import_utils.py:is_flash_linear_attention_available and "
            "utils/__init__.py by-value export; v5.16.0-v5.21 omit MUSA "
            "(CUDA+XPU+MLU). https://github.com/huggingface/transformers/issues/50072"
        ),
        remove_when=(
            "Remove when the minimum supported Transformers release includes "
            "is_torch_musa_available() in this probe (see #50072); re-run the "
            "package-contract tests with this patch disabled."
        ),
    )
    for patch_id, module in (
        (
            "transformers.flash-linear-attn.probe.native-musa",
            "transformers.utils.import_utils",
        ),
        (
            "transformers.flash-linear-attn.probe.native-musa-public",
            "transformers.utils",
        ),
    )
)
