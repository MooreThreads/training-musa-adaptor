"""Select the native MUSA fused AdamW at the Trainer optimizer boundary."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def replace_optimizer_selection(original: Any) -> Any:
    import torch

    descriptor = isinstance(original, staticmethod)
    function = original.__func__ if descriptor else original
    adamw = torch.optim.AdamW
    if adamw.__module__ != "torch.optim.adamw":
        return None

    @functools.wraps(function)
    def get_optimizer_cls_and_kwargs(args, model=None):
        result = function(args, model=model)
        optimizer, kwargs = result
        if (
            optimizer is not adamw
            or getattr(args, "optim", None) != "adamw_torch_fused"
            or kwargs.get("fused") is not True
            or getattr(args.device, "type", None) != "musa"
        ):
            return result
        # Offload owns CPU optimizer selection. Do not infer its destination
        # from model parameters: Trainer may not have moved them yet.
        ds = getattr(args, "deepspeed", None)
        config = getattr(getattr(args, "hf_deepspeed_config", None), "config", ds)
        if ds is not None and not isinstance(config, dict):
            return result
        if isinstance(config, dict):
            zero = config.get("zero_optimization", {})
            if not isinstance(zero, dict):
                return result
            offload = zero.get("offload_optimizer")
            if offload is not None:
                if not isinstance(offload, dict) or offload.get("device") in (
                    "cpu",
                    "nvme",
                ):
                    return result
        # The audited vendor implementation uses CPU step counters, so it
        # does not establish capture/differentiable optimizer semantics.
        if kwargs.get("capturable", False) or kwargs.get("differentiable", False):
            return result
        supported = {
            "lr",
            "betas",
            "eps",
            "weight_decay",
            "amsgrad",
            "maximize",
            "capturable",
            "differentiable",
            "fused",
        }
        if any(key not in supported for key in kwargs):
            return result
        # The vendor custom op declares float betas; unlike Torch AdamW it
        # does not establish Tensor-beta semantics. Never scalarize here.
        betas = kwargs.get("betas", (0.9, 0.999))
        if (
            type(betas) not in (tuple, list)
            or len(betas) != 2
            or any(type(beta) not in (float, int) for beta in betas)
        ):
            return result
        from torch_musa.optim import FusedAdamW

        selected = dict(kwargs)
        del selected["fused"]
        return FusedAdamW, selected

    return (
        staticmethod(get_optimizer_cls_and_kwargs)
        if descriptor
        else get_optimizer_cls_and_kwargs
    )


PATCHES = (
    AttrPatch(
        id="transformers.trainer.fused-adamw.musa",
        target="transformers.trainer:Trainer.get_optimizer_cls_and_kwargs",
        replace=replace_optimizer_selection,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch >=2.9.0,<2.9.1",
            "torch_musa >=2.9.0,<2.9.1",
        ),
        rationale="Torch/MUSA 2.9 rejects native torch.optim.AdamW(fused=True); the vendor exports a separate FusedAdamW optimizer with CPU step counters.",
        strategy="After ordinary Trainer selection, route only native AdamW/fused=True requested for MUSA to torch_musa.optim.FusedAdamW, copying kwargs and removing only the redundant fused flag. Preserve CPU/offload/custom optimizers and unknown options; do not promise capture or differentiable steps.",
        upstream="Trainer.get_optimizer_cls_and_kwargs is AST-identical in HF v5.15.1 through v5.19.0; vendor torch_musa 08d66e7 optim/fused_adamw.py constructor, step and load_state_dict audited. This adapter targets the Trainer method, not an already-bound optimizer-handler registry entry.",
        remove_when="Remove when native Torch fused AdamW works on MUSA with equivalent AMP, parameter groups, optimizer/scheduler state and fresh-process checkpoint continuation; retain CPU/offload selection contracts.",
    ),
)
