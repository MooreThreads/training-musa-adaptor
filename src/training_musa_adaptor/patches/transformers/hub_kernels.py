"""Normalize an absent optional kernels User-Agent before Hub header building.

With HF_HUB_DISABLE_TELEMETRY=1, kernels 0.16.2 passes an empty string to
HfApi. The installed Hub appends a separator and emits an illegal trailing
space. No credential, trust flag, repository or backend policy is modified.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def replace_api_factory(original: Any) -> Any:
    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None

    @functools.wraps(original)
    def create(*args, **kwargs):
        api = original(*args, **kwargs)
        if api.user_agent == "":
            api.user_agent = None
        return api

    return create


PATCHES = (
    AttrPatch(
        id="transformers.hub-kernels.empty-user-agent",
        target="kernels.utils:_get_hf_api",
        replace=replace_api_factory,
        version_gates=(
            "kernels ==0.16.2",
            "huggingface_hub ==1.31.0",
            "torch_musa ==2.7.1",
        ),
        rationale="With telemetry disabled, the installed kernels/Hub pair creates a User-Agent with trailing whitespace and fails HTTP validation before publisher or build lookup.",
        strategy="Normalize only the empty optional user_agent on the returned HfApi to None on MUSA; preserve object identity, arguments, credentials, nonempty metadata, trust checks and all exceptions. Deployment is pinned to the reproduced dependency pair.",
        upstream="huggingface/kernels v0.15.2-v0.16.2 kernels/src/kernels/utils.py:_get_hf_api; huggingface_hub 1.31.0 utils/_headers.py:_http_user_agent; round report source audit",
        remove_when="Remove when telemetry-disabled kernel metadata lookup builds a legal header without this normalization on the supported dependency pair.",
    ),
)
