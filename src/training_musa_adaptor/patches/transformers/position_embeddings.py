"""Generate configuration-only sinusoidal constants with upstream CPU fp64.

The shared module-level contract first exists in Transformers 5.9 (5.8.1
still has model-specific methods). Every stable release through 5.17 was
checked, including the 5.16 MPS compute_dtype change. 5.18 is an unverified
upper bound. Vendor support is pinned to the measured torch_musa 2.7.1 build;
this does not claim general float64 arithmetic support on MUSA.
Per-ID source-audit conclusions live in docs/PATCH_LEDGER.md.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any

from ..._engine import AttrPatch

# Only the explicitly extended targets below were re-audited for the 2.9 image.
# Kernel-specific holdbacks and evidence: IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


def replace_position_embedding(original: Any) -> Any:
    import torch

    signature = inspect.signature(original)

    @functools.wraps(original)
    def build(
        height,
        width,
        embed_dim=256,
        temperature=10000.0,
        cls_token=False,
        device=None,
        dtype=torch.float32,
    ):
        bound = signature.bind(
            height, width, embed_dim, temperature, cls_token, device, dtype
        )
        device = bound.arguments.get("device")
        # An empty allocation follows the actual default-device context, unlike
        # the vendor TE override of get_default_device(). It consumes no RNG
        # and transfers no data; cached model callers pay it only on a miss.
        target = torch.empty(0).device if device is None else torch.device(device)
        if target.type != "musa":
            return original(
                height, width, embed_dim, temperature, cls_token, device, dtype
            )
        bound.apply_defaults()
        if (
            any(
                type(bound.arguments[name]) is not int
                for name in ("height", "width", "embed_dim")
            )
            or type(bound.arguments["temperature"]) not in (int, float)
            or type(bound.arguments["cls_token"]) is not bool
        ):
            # Tensor/symbolic configuration may carry graph or gradient state.
            return original(
                height, width, embed_dim, temperature, cls_token, device, dtype
            )
        musa = getattr(torch, "musa", None)
        if musa is not None and musa.is_current_stream_capturing():
            raise RuntimeError(
                "CPU fp64 position constants must be prepared before MUSA graph capture"
            )
        bound.arguments["device"] = torch.device("cpu")
        with torch.device("cpu"):
            result = original(*bound.args, **bound.kwargs)
        return result.to(device=target)

    return build


PATCHES = tuple(
    AttrPatch(
        id=f"transformers.{model}.position-embedding.cpu-fp64",
        target=f"transformers.models.{model}.modeling_{model}:build_2d_sinusoidal_position_embedding",
        replace=replace_position_embedding,
        version_gates=("transformers >=5.9,<5.20",),
        rationale="MUSA 2.7.1 rejects float64 arithmetic in configuration-only sinusoidal position constants.",
        strategy="For plain scalar configuration and a MUSA destination, call the original algorithm on CPU with its fp64 intermediates and final dtype, then transfer the result. Reuse upstream bounded caches; other devices and tensor configuration delegate unchanged. Capture must preload constants.",
        upstream=f"huggingface/transformers models/{model}/modeling_{model}.py; uniform contract introduced by c9de1097ee, target body audited identical v5.8.1 through v5.19.0",
        remove_when="Remove after the same rectangular-grid, CLS, dtype and device cases pass on MUSA with this patch disabled.",
    )
    for model in (
        "deimv2",
        "d_fine",
        "pp_doclayout_v2",
        "pp_doclayout_v3",
        "rt_detr",
        "rt_detr_v2",
        "vit_mae",
    )
)


def replace_relation_initialization(original: Any) -> Any:
    """Keep the existing MUSA destination when HF regenerates a RoPE buffer."""
    position_type = inspect.unwrap(original).__globals__[
        "PPDocLayoutV2PositionRelationEmbedding"
    ]

    @functools.wraps(original)
    def initialize(self, module):
        target = module.inv_freq.device if isinstance(module, position_type) else None
        result = original(self, module)
        if (
            target is not None
            and target.type == "musa"
            and module.inv_freq.device != target
        ):
            module.register_buffer(
                "inv_freq", module.inv_freq.to(device=target), persistent=False
            )
        return result

    return initialize


PATCHES += (
    AttrPatch(
        id="transformers.pp_doclayout_v2.relation-buffer.device",
        target="transformers.models.pp_doclayout_v2.modeling_pp_doclayout_v2:PPDocLayoutV2PreTrainedModel._init_weights",
        replace=replace_relation_initialization,
        version_gates=("transformers >=5.16.1,<5.17",),
        rationale="Meta-to-MUSA initialization regenerates the registered inv_freq buffer on CPU, causing the next position-relation multiplication to mix devices.",
        strategy="Capture this relation module's existing buffer device, call upstream initialization unchanged, and move only the regenerated constant back to the original MUSA destination. Keep its dtype and nonpersistent buffer registration.",
        upstream="transformers/models/pp_doclayout_v2/modeling_pp_doclayout_v2.py:PPDocLayoutV2PreTrainedModel._init_weights; 5.16.1 re-registered the inv_freq buffer (new CPU tensor), while 5.17.0/5.18.0/5.19.0 copy into the existing buffer with initialization.copy_, so the device cannot change and the patch is excluded from >=5.17; original failing all_tensors_are_parameter_or_buffer node; round source audit",
        remove_when="Remove when upstream regenerates inv_freq on the existing destination; verify meta-to-empty initialization and model forward without this patch.",
    ),
)


def replace_diffusion_linear_rope_init(original: Any) -> Any:
    """Align only materialized linear buffers with DiffusionGemma's CPU defaults."""
    import torch
    from transformers.modeling_rope_utils import _compute_linear_scaling_rope_parameters

    namespace = inspect.unwrap(original).__globals__
    owner = namespace.get("DiffusionGemmaTextRotaryEmbedding")
    registry = namespace.get("ROPE_INIT_FUNCTIONS")
    if owner is None or not isinstance(registry, dict):
        return None

    @functools.wraps(original)
    def initialize(self, config, device=None):
        params = getattr(config, "rope_parameters", None)
        # Annotate as Any: with an Optional left operand, mypy narrows the
        # identity-compared callable to Optional[Any] and then rejects the call.
        registry_linear: Any = registry.get("linear")
        if (
            type(self) is not owner
            or registry_linear is not _compute_linear_scaling_rope_parameters
            or not isinstance(params, dict)
        ):
            return original(self, config, device)
        layers = [
            name
            for name, value in params.items()
            if isinstance(value, dict) and value.get("rope_type") == "linear"
        ]
        if not layers:
            return original(self, config, device)
        for layer in layers:
            value = params[layer]
            layer_config = config.per_layer_config[layer]
            if (
                any(
                    type(value[key]) not in (int, float)
                    for key in ("rope_theta", "factor", "partial_rotary_factor")
                    if key in value
                )
                or any(
                    type(getattr(layer_config, field, None)) is not int
                    for field in ("hidden_size", "num_attention_heads")
                )
                or type(getattr(layer_config, "head_dim", None))
                not in (int, type(None))
            ):
                return original(self, config, device)
        if type(device) is int:
            if torch.version.cuda is not None:
                return original(self, config, device)
            target = torch.device("musa", device)
        else:
            target = torch.empty(0).device if device is None else torch.device(device)
        if target.type != "musa":
            return original(self, config, device)
        musa = getattr(torch, "musa", None)
        if musa is not None and musa.is_current_stream_capturing():
            raise RuntimeError(
                "DiffusionGemma linear RoPE constants must be initialized before graph capture"
            )
        result = original(self, config, device)
        for layer in layers:
            buffers = (
                getattr(self, f"{layer}_inv_freq"),
                getattr(self, f"{layer}_original_inv_freq"),
            )
            if any(
                type(t) is not torch.Tensor
                or t.device.type != "musa"
                or t.requires_grad
                for t in buffers
            ):
                continue
            with torch.device("cpu"):
                frequency, _ = _compute_linear_scaling_rope_parameters(
                    config.per_layer_config[layer],
                    device=torch.device("cpu"),
                    layer_type=layer,
                )
            frequency = frequency.to(device=buffers[0].device)
            with torch.no_grad():
                for buffer in buffers:
                    buffer.copy_(frequency)
        return result

    return initialize


PATCHES += (
    AttrPatch(
        id="transformers.diffusion-gemma.rope.linear-constants",
        target="transformers.models.diffusion_gemma.modeling_diffusion_gemma:DiffusionGemmaTextRotaryEmbedding.__init__",
        replace=replace_diffusion_linear_rope_init,
        version_gates=("transformers >=5.16.1,<5.20",),
        rationale="DiffusionGemma's default frequencies are built on CPU but its generic linear frequencies are built on MUSA; small constant differences exceed the original long-position cosine tolerance.",
        strategy="After the audited exact rotary constructor succeeds on MUSA, recompute only ordinary numeric linear-frequency constants with its canonical CPU generator and copy them into the existing inv_freq/original_inv_freq buffers. Preserve FP32 dtype, buffer identity, config and all other RoPE types/providers; decline custom linear entries, meta/trainable buffers and capture. No global registry mutation or activation transfer.",
        upstream="DiffusionGemmaTextRotaryEmbedding constructor/default generator and generic linear RoPE audited in HF v5.15.1/v5.16.0/v5.16.1/v5.17.0/v5.18.0/v5.19.0; the captured constructor and compute_default_rope_parameters bodies are unchanged while the 5.19.0 forward rewrite only removes the K=1 matmul.",
        remove_when="Remove when MUSA linear frequency construction passes CPU frequency parity and original DiffusionGemma scaling tests without host initialization.",
    ),
)


def replace_diffusion_rope_outer_product(original: Any) -> Any:
    """A K=1 RoPE outer product needs no reduced-precision GEMM."""
    import torch
    from torch.overrides import TorchFunctionMode

    operations = (torch.matmul, torch.Tensor.matmul, torch.Tensor.__matmul__)

    class OuterProduct(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if (
                any(func is operation for operation in operations)
                and len(args) == 2
                and not kwargs
                and all(type(t) is torch.Tensor for t in args)
                and args[0].device.type == "musa"
                and args[0].device == args[1].device
                and args[0].dtype == args[1].dtype == torch.float32
                and args[0].ndim == args[1].ndim == 3
                and args[0].shape[0] == args[1].shape[0]
                and args[0].shape[-1] == args[1].shape[-2] == 1
            ):
                return args[0] * args[1]
            return func(*args, **(kwargs or {}))

    @functools.wraps(original)
    def forward(self, x, position_ids, layer_type):
        with OuterProduct():
            return original(self, x, position_ids, layer_type)

    return forward


PATCHES += (
    AttrPatch(
        id="transformers.diffusion-gemma.rope.fp32-outer-product",
        target="transformers.models.diffusion_gemma.modeling_diffusion_gemma:DiffusionGemmaTextRotaryEmbedding.forward",
        replace=replace_diffusion_rope_outer_product,
        version_gates=("transformers >=5.16.1,<5.19",),
        rationale="With TF32 enabled, MUSA's short-position RoPE GEMM reduces precision despite the model explicitly requesting FP32; independent cos error reaches 0.007.",
        strategy="Only inside the original DiffusionGemma rotary forward, replace plain same-device FP32 MUSA rank-3 matmul with matching batch and reduction width one by its exact broadcast product. Preserve dtype, shape, dynamic RoPE update, trig/scaling and outside precision settings; delegate every other operation unchanged.",
        upstream="DiffusionGemmaTextRotaryEmbedding.forward and its K=1 frequency/position contract audited across HF v5.15.1/v5.16.0/v5.16.1/v5.17.0/v5.18.0/v5.19.0; 5.19.0 replaces the FP32 matmul with position_ids[..., None].float() * inv_freq.to(float), an elementwise MUSA multiply that autocast does not reduce, so the patch is excluded from 5.19.0.",
        remove_when="Remove when native MUSA RoPE GEMM preserves FP32 precision under caller TF32 settings for short and long position shapes, with CPU numerical parity and original scaling tests passing.",
    ),
)
