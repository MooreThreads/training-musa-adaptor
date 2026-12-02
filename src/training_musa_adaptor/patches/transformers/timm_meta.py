"""Keep EVA scalar drop-path planning usable during meta construction."""

from __future__ import annotations

import functools
import inspect
import sys
from types import FrameType
from typing import Any

from ..._engine import AttrPatch


def replace_eva_drop_path_plan(original: Any) -> Any:
    import torch
    from torch.overrides import TorchFunctionMode

    if not inspect.isfunction(original):
        return None
    constructor_code = original.__code__
    linspace = inspect.unwrap(torch.linspace)
    factory_wrapper_codes = set()
    factory: Any = torch.linspace
    while factory is not linspace:
        code = getattr(factory, "__code__", None)
        if code is not None:
            factory_wrapper_codes.add(code)
        factory = factory.__wrapped__
    norm_layer_default = inspect.signature(original).parameters["norm_layer"].default

    class CpuScalarPlan(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            # The exact caller excludes linspace inside user-supplied layers.
            # Do not retain a frame: it would hold constructor parameters alive.
            planning = False
            if func is linspace:
                frame: FrameType | None = sys._getframe(1)
                while frame is not None and frame.f_code in factory_wrapper_codes:
                    frame = frame.f_back
                planning = frame is not None and frame.f_code is constructor_code
                del frame
            result = func(*args, **(kwargs or {}))
            if (
                planning
                and type(result) is torch.Tensor
                and result.device.type == "meta"
            ):
                options = dict(kwargs or {})
                options["device"] = "cpu"
                return func(*args, **options)
            return result

    @functools.wraps(original)
    def initialize(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        num_classes=1000,
        global_pool="avg",
        embed_dim=768,
        depth=12,
        num_heads=12,
        qkv_bias=True,
        qkv_fused=True,
        mlp_ratio=4.0,
        swiglu_mlp=False,
        scale_mlp=False,
        scale_attn_inner=False,
        attn_type="eva",
        drop_rate=0.0,
        pos_drop_rate=0.0,
        patch_drop_rate=0.0,
        proj_drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=norm_layer_default,
        init_values=None,
        class_token=True,
        num_reg_tokens=0,
        use_abs_pos_emb=True,
        use_rot_pos_emb=False,
        rope_grid_offset=0.0,
        rope_grid_indexing="ij",
        use_post_norm=False,
        use_pre_transformer_norm=False,
        use_post_transformer_norm=None,
        use_fc_norm=None,
        attn_pool_num_heads=None,
        attn_pool_mlp_ratio=None,
        dynamic_img_size=False,
        dynamic_img_pad=False,
        ref_feat_shape=None,
        head_init_scale=0.001,
    ):
        with CpuScalarPlan():
            return original(
                self,
                img_size,
                patch_size,
                in_chans,
                num_classes,
                global_pool,
                embed_dim,
                depth,
                num_heads,
                qkv_bias,
                qkv_fused,
                mlp_ratio,
                swiglu_mlp,
                scale_mlp,
                scale_attn_inner,
                attn_type,
                drop_rate,
                pos_drop_rate,
                patch_drop_rate,
                proj_drop_rate,
                attn_drop_rate,
                drop_path_rate,
                norm_layer,
                init_values,
                class_token,
                num_reg_tokens,
                use_abs_pos_emb,
                use_rot_pos_emb,
                rope_grid_offset,
                rope_grid_indexing,
                use_post_norm,
                use_pre_transformer_norm,
                use_post_transformer_norm,
                use_fc_norm,
                attn_pool_num_heads,
                attn_pool_mlp_ratio,
                dynamic_img_size,
                dynamic_img_pad,
                ref_feat_shape,
                head_init_scale,
            )

    return initialize


PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="timm.eva.drop-path.cpu-plan",
        target="timm.models.eva:Eva.__init__",
        replace=replace_eva_drop_path_plan,
        version_gates=("timm >=1.0.16,<1.0.17",),
        rationale="EVA converts its scalar linspace drop-path schedule to Python floats; an enclosing meta context otherwise makes item() fail.",
        strategy="Within the original constructor, recognize only its direct linspace call by code identity. If its native result is meta, regenerate only that scalar schedule on CPU. Preserve constructor signature, native errors, non-meta behavior, user layers, and all parameter/buffer allocation contexts.",
        upstream="EVA constructor audited across timm v1.0.15-v1.0.31 tag sources: the 39-parameter pass-through matches only v1.0.16 - v1.0.17 adds no_embed_class/rope_mixed_mode/rope_temperature (54 parameters by 1.0.31), a confirmed exclusion boundary, not an unaudited one. From v1.0.21 the constructor delegates drop-path planning to calculate_drop_path_rates (timm.layers.drop, device='cpu'), natively fixing the meta item() failure, so remove_when is met on newer stacks. No copying of model construction or parameter initialization.",
        remove_when="Native EVA meta construction preserves parameter/buffer placement and matches the CPU drop-path schedule; all original four-model meta/init nodes pass without this patch.",
    ),
)


def replace_timm_rotary_buffer_init(original: Any) -> Any:
    import torch
    from timm.layers.pos_embed_sincos import RotaryEmbeddingCat, build_rotary_pos_embed

    @functools.wraps(original)
    @torch.no_grad()
    def initialize(self, module):
        result = original(self, module)
        if (
            type(module) is not RotaryEmbeddingCat
            or hasattr(module, "init_non_persistent_buffers")
            or hasattr(module, "_get_pos_embed_values")
            or module.in_pixels
            or module.feat_shape is None
            or module.bands is not None
            or "pos_embed" not in module._non_persistent_buffers_set
        ):
            return result
        buffer = module._buffers.get("pos_embed")
        if type(buffer) is not torch.Tensor or buffer.device.type == "meta":
            return result
        # Match the 1.0.16 fixed-grid constructor: it does not forward its
        # temperature argument. Generate FP32 before the existing buffer's
        # dtype conversion, as construction followed by model.to(dtype) does.
        embeds = build_rotary_pos_embed(
            feat_shape=module.feat_shape,
            dim=module.dim,
            max_res=module.max_res,
            in_pixels=False,
            ref_feat_shape=module.ref_feat_shape,
            grid_offset=module.grid_offset,
            grid_indexing=module.grid_indexing,
            device=buffer.device,
        )
        buffer.copy_(torch.cat(embeds, -1).to(dtype=buffer.dtype))
        return result

    return initialize


PATCHES += (
    AttrPatch(
        id="transformers.timm.rotary-cat.nonpersistent-init",
        target="transformers.models.timm_wrapper.modeling_timm_wrapper:TimmWrapperPreTrainedModel._init_weights",
        replace=replace_timm_rotary_buffer_init,
        version_gates=(
            "transformers>=5.16.1,<5.20",
            "timm >=1.0.16,<1.0.18",
        ),
        rationale="After EVA meta construction, to_empty leaves RotaryEmbeddingCat.pos_embed uninitialized; HF only recognizes reconstruction APIs absent in timm 1.0.16.",
        strategy="After native initialization, reconstruct only the exact old fixed-grid non-pixel rotary class's nonpersistent pos_embed with its native constructor formula. Copy into the existing buffer on its actual device and dtype; preserve original return, persistence, aliases, custom classes and newer native initialization APIs.",
        upstream="HF TimmWrapperPreTrainedModel._init_weights identical in v5.15.1/v5.16.1/v5.17.0/v5.19.0; 5.17 dispatches init_non_persistent_buffers/_get_pos_embed_values natively. RotaryEmbeddingCat audited across timm v1.0.15-v1.0.29 tag sources: the 1.0.17 constructor and pos_embed buffer formula stay identical (only get_embed gains temperature forwarding); 1.0.18 adds _get_pos_embed_values so the patch is no longer applicable there (designed self-disable plus native HF dispatch) - <1.0.18 is the applicability boundary, not a proven failure; 1.0.31 rebuilds the class on _RotaryEmbeddingBase with native init_non_persistent_buffers.",
        remove_when="Native HF/timm initialization restores fixed-grid nonpersistent rotary buffers after meta/to_empty and original buffer initialization/offload regressions pass without this patch.",
    ),
)
