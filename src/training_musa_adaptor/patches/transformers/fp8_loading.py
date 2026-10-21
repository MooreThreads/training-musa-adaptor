"""Preserve native MUSA FP8 loading and valid quantized parallel plans."""

from __future__ import annotations

import functools
import inspect
from typing import Any

from ..._engine import AttrPatch

# HF targets/callers match v5.16.1; public Torch operations and unchanged
# DeepSpeed partitioner re-audited on the 2.9.0.post1 image. <2.9.1 remains
# a conservative review boundary; see IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


def replace_validate_environment(original: Any) -> Any:
    import torch

    namespace = inspect.unwrap(original).__globals__

    @functools.wraps(original)
    def validate(self, *args, **kwargs):
        device_map = kwargs.get("device_map")
        musa = getattr(torch, "musa", None)
        if (
            musa is None
            or not musa.is_available()
            or self.quantization_config.dequantize
        ):
            return original(self, *args, **kwargs)
        targets = (
            tuple(device_map.values())
            if isinstance(device_map, dict)
            else (device_map,)
        )
        kinds: list[str | None] = []
        for value in targets:
            if isinstance(value, torch.device):
                kinds.append(value.type)
            elif isinstance(value, str):
                kinds.append(value.partition(":")[0])
            elif type(value) is int and value >= 0:
                kinds.append("index")
            else:
                kinds.append(None)
        automatic = isinstance(device_map, str) and device_map in (
            "auto",
            "balanced",
            "balanced_low_0",
            "sequential",
        )
        explicit_musa = "musa" in kinds
        inferred_musa = False
        if automatic or "index" in kinds or "cuda" in kinds:
            accelerator = torch.accelerator.current_accelerator()
            inferred_musa = (
                accelerator is not None
                and accelerator.type == "musa"
                and torch.version.cuda is None
            )
            # A CUDA spelling is accepted only for the actual MUSA alias;
            # never use MUSA availability alone to reinterpret real CUDA.
            if "cuda" in kinds and (
                not inferred_musa or torch.cuda.is_available is not musa.is_available
            ):
                return original(self, *args, **kwargs)
        if not explicit_musa and not inferred_musa:
            return original(self, *args, **kwargs)
        if not namespace["is_accelerate_available"]():
            raise ImportError(
                "Loading an FP8 quantized model requires accelerate (`pip install accelerate`)"
            )
        if (
            isinstance(device_map, dict)
            and not self.pre_quantized
            and len(device_map) > 1
            and ("cpu" in device_map.values() or "disk" in device_map.values())
        ):
            raise ValueError(
                "You are attempting to load an FP8 model with a device_map that contains a cpu/disk device."
                "This is not supported when the model is quantized on the fly. "
                "Please use a quantized checkpoint or remove the cpu/disk device from the device_map."
            )
        # MUSA architecture numbers are not NVIDIA SM versions. This validates
        # the requested device; it does not promise an optional compute kernel.
        return None

    return validate


def replace_update_tp_plan(original: Any) -> Any:
    @functools.wraps(original)
    def update(self, config):
        from transformers.integrations.finegrained_fp8 import FP8Experts

        implementation: Any = getattr(config, "_experts_implementation", None)
        overrides = FP8Experts._impl_tp_layer_overrides.get(implementation)
        # Plain registered overrides need the same idempotent scale handling
        # as an absent override. Preserve custom mapping implementations.
        if overrides is not None and type(overrides) is not dict:
            return original(self, config)
        if getattr(config, "model_type", None) == "qwen3":
            projections = {
                "self_attn.q_proj": "colwise",
                "self_attn.k_proj": "colwise",
                "self_attn.v_proj": "colwise",
                "self_attn.o_proj": "rowwise",
                "mlp.gate_proj": "colwise",
                "mlp.up_proj": "colwise",
                "mlp.down_proj": "rowwise",
            }
            config.base_model_tp_plan = {
                f"layers.*.{projection}.{parameter}": style
                for projection, style in projections.items()
                for parameter in ("weight", "weight_scale_inv")
            }
        for attr in ("base_model_tp_plan", "base_model_ep_plan"):
            base = getattr(config, attr, None) or {}
            effective = {} if overrides is None else overrides
            plan = {key: effective.get(style, style) for key, style in base.items()}
            for key, style in list(plan.items()):
                if style == "grouped_gemm" and not key.endswith("_scale_inv"):
                    plan.setdefault(f"{key}_scale_inv", style)
            if plan != base:
                setattr(config, attr, plan)
        return config

    return update


PATCHES = (
    AttrPatch(
        id="transformers.fp8.explicit-musa-environment",
        target="transformers.quantizers.quantizer_finegrained_fp8:FineGrainedFP8HfQuantizer.validate_environment",
        replace=replace_validate_environment,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch >=2.7.1,<2.9.1,!=2.8.*",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="The CUDA alias exposes the real MUSA architecture 3.1, which the FP8 quantizer mistakes for a pre-SM89 NVIDIA GPU and silently dequantizes an explicit MUSA request.",
        strategy="For explicit MUSA maps, or automatic/index maps on a native MUSA build (CUDA spellings require the real alias identity), retain accelerate and on-the-fly mixed-offload checks without applying NVIDIA SM thresholds or mutating dequantize. Other targets and explicit dequantization delegate. No capability spoofing or provider probing.",
        upstream="FineGrainedFP8HfQuantizer.validate_environment audited unchanged at HF5.15.1/5.16.1/5.17.0/5.18.0/5.19.0; exact MUSA2.7.1 stack and local checkpoint evidence.",
        remove_when="Remove when upstream recognizes MUSA independently of CUDA SM numbers and explicit MUSA FP8 loading preserves the requested quantization mode.",
    ),
    AttrPatch(
        id="transformers.fp8.parallel-plan-defaults",
        target="transformers.quantizers.quantizer_finegrained_fp8:FineGrainedFP8HfQuantizer.update_tp_plan",
        replace=replace_update_tp_plan,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="Missing optional expert overrides cause None.get during loading; the Qwen3 substring check also replaces MoE parallel plans with dense-only keys.",
        strategy="Treat absent overrides as identity, preserve grouped expert scale entries and caller plan ownership, and apply dense Qwen3 projection rules only to model_type=qwen3. Retain existing overrides and native errors without temporary global-map changes.",
        upstream="FineGrainedFP8HfQuantizer.update_tp_plan and FP8Experts._impl_tp_layer_overrides audited at HF5.15.1/5.16.1/5.17.0/5.18.0/5.19.0; 5.17.0 defaults the override lookup with .get(impl, {}), which the replacement already treats as identity; _impl_tp_layer_overrides is unchanged; Qwen3/Qwen3Moe plan distinction verified against model configs.",
        remove_when="Remove when optional overrides default safely and Qwen3 MoE plans retain their expert keys; validate checkpoint loading and plan equality without the repair.",
    ),
)
