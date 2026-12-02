"""Configuration planning, window shapes and bounded indexing repairs.

Original planners/projectors and ViTMAE masking were audited across
5.15.1-5.17.0; GLM5 Next first appears in 5.16.1 and matches 5.17.0.
Deployment stays pinned to the device-tested 5.16.1 vendor combination.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any

from ..._engine import AttrPatch

# Only the explicitly extended targets below were re-audited for the 2.9 image.
# Kernel-specific holdbacks and evidence: IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


def replace_scale_plan(original: Any) -> Any:
    import torch

    @functools.wraps(original)
    def plan(temporal_patch_size, patch_size, n_layers, n_channels, device="cpu"):
        musa = getattr(torch, "musa", None)
        if (
            musa is None
            or not musa.is_available()
            or device is None
            or torch.device(device).type != "cpu"
        ):
            return original(
                temporal_patch_size, patch_size, n_layers, n_channels, device
            )
        # The function plans integer module widths on CPU. An enclosing meta
        # context must not redirect its otherwise implicit scalar factories.
        with torch.device("cpu"):
            return original(
                temporal_patch_size, patch_size, n_layers, n_channels, device
            )

    return plan


def project_windows(self: Any, hidden_states: Any) -> Any:
    import torch.nn.functional as F

    batch, length, width = hidden_states.shape
    blocks = (length + self.window_size - 1) // self.window_size
    padded = F.pad(
        hidden_states, (0, 0, 0, blocks * self.window_size - length), "constant", 0
    )
    windows = padded.view(batch * blocks, self.window_size, width)
    query = self.query.expand(batch * blocks, -1, -1)
    output = self.qformer(
        query_embeds=query,
        encoder_hidden_states=windows,
        encoder_attention_mask=None,
        return_dict=True,
    )
    # Each block emits its own fixed number of queries; flooring after the
    # multiplication incorrectly adds tokens for non-divisible window/rate.
    tokens = output.last_hidden_state.reshape(batch, blocks * self.query.shape[1], -1)
    return self.linear(tokens)


def replace_projector(original: Any) -> Any:
    import torch

    @functools.wraps(original)
    def forward(self, hidden_states):
        if (
            type(hidden_states) is not torch.Tensor
            or hidden_states.device.type != "musa"
            or hidden_states.ndim != 3
            or hidden_states.shape[0] == 0
            or hidden_states.shape[1] == 0
        ):
            return original(self, hidden_states)
        return project_windows(self, hidden_states)

    return forward


_GATES = ("transformers >=5.16.1,<5.20", "torch_musa >=2.7.1,<2.7.2")
PATCHES = (
    AttrPatch(
        id="transformers.inkling.scale-plan.cpu-context",
        target="transformers.models.inkling.modeling_inkling:plan_out_scales",
        replace=replace_scale_plan,
        version_gates=("transformers >=5.16.1,<5.20",),
        rationale="Inkling plans layer widths with CPU tensors while an outer meta context redirects implicit factories, causing CPU/meta stack failures before parameters are created.",
        strategy="For the original CPU planning destination in a MUSA process, execute only the captured scalar-configuration planner under an explicit CPU context. Do not materialize model parameters or change explicitly requested other devices.",
        upstream="transformers/models/inkling/modeling_inkling.py:plan_out_scales and InklingVisionModel.__init__; unchanged v5.15.1-v5.17.0 source audit",
        remove_when="Remove when meta/from_pretrained planning produces the same CPU integer layout without this context; verify original Inkling load and forward nodes.",
    ),
) + tuple(
    AttrPatch(
        id=f"transformers.{model}.projector.window-batch",
        target=f"transformers.models.{model}.modeling_{model}:{cls}.forward",
        replace=replace_projector,
        version_gates=("transformers >=5.16.1,<5.20",),
        rationale="The speech projector supplies one query batch to multiple audio windows and computes the output token count by flooring after multiplying the window count.",
        strategy="On plain nonempty MUSA input expand the shared queries to batch times windows, run the original QFormer/linear modules, and reshape by windows times queries per window. Preserve padding, dtype, gradients and non-MUSA behavior.",
        upstream=f"transformers/models/{model}/modeling_{model}.py:{cls}.forward; original reshape failure and independent per-window reference",
        remove_when="Remove when upstream expands window queries and uses the per-window query count; verify batches, partial windows, gradients and original model tests without this patch.",
    )
    for model, cls in [
        ("granite_speech", "GraniteSpeechEncoderProjector"),
        ("granite_speech_plus", "GraniteSpeechPlusEncoderProjector"),
    ]
)


def replace_mae_noise_sort(original: Any) -> Any:
    import torch

    @functools.wraps(original)
    def random_masking(self, sequence, noise=None):
        if (
            type(sequence) is torch.Tensor
            and sequence.device.type == "musa"
            and type(noise) is torch.Tensor
            and noise.device.type == "musa"
            and noise.dtype == torch.float64
            and noise.ndim == 2
        ):
            musa = getattr(torch, "musa", None)
            if musa is not None and musa.is_current_stream_capturing():
                raise RuntimeError("ViTMAE fp64 noise sorting requires eager execution")
            # The original already transfers the resulting integer indices to
            # sequence.device. Preserve fp64 order (including near ties) and
            # leave feature tensors, implicit rand(), and gather gradients alone.
            noise = noise.cpu()
        return original(self, sequence, noise)

    return random_masking


PATCHES += (
    AttrPatch(
        id="transformers.vit-mae.masking.fp64-noise-sort",
        target="transformers.models.vit_mae.modeling_vit_mae:ViTMAEEmbeddings.random_masking",
        replace=replace_mae_noise_sort,
        version_gates=("transformers >=5.16.1,<5.20",),
        rationale="Explicit fp64 masking noise reaches an unsupported MUSA argsort kernel; downcasting can change token selection for near-tied values.",
        strategy="Only for explicit plain MUSA fp64 noise, transfer that ranking input to CPU and delegate the entire original masking function; upstream moves integer indices back to the feature device. Preserve feature dtype, RNG and gather gradients; reject capture.",
        upstream="ViTMAEEmbeddings.random_masking and forward are identical across v5.15.1/v5.16.0/v5.16.1/v5.17.0; gate remains the device-tested 5.16.1/musa2.7.1 combination, source hashes in the local-kernel audit.",
        remove_when="Remove when MUSA fp64 argsort preserves exact double ordering; validate near ties, mask and restore indices, feature gradients and original ViTMAE nodes without the patch.",
    ),
)


def replace_topk_mask_indices(original: Any) -> Any:
    import torch

    @functools.wraps(original)
    def build_mask(self, topk_indices, query_states, kv_length):
        if (
            type(topk_indices) is torch.Tensor
            and topk_indices.device.type in ("musa", "cpu")
            and topk_indices.dtype == torch.int32
        ):
            topk_indices = topk_indices.to(dtype=torch.int64)
        return original(self, topk_indices, query_states, kv_length)

    return build_mask


PATCHES += (
    AttrPatch(
        id="transformers.glm5-next.topk-mask.int64-indices",
        target="transformers.models.glm5_next.modeling_glm5_next:Glm5NextTextAttention.build_attention_mask_from_topk",
        replace=replace_topk_mask_indices,
        version_gates=_GATES,
        rationale="After eager KDA JIT succeeds, GLM5 Next's int32 indexer output reaches a scatter_add_ implementation that requires int64 indices on both CPU and MUSA in this vendor stack.",
        strategy="Promote only the plain CPU/MUSA int32 top-k index tensor before delegating the original mask builder; preserve invalid sentinel filtering, duplicate counts, eager versus SDPA masks and query dtype/device. No global scatter_add_ replacement.",
        upstream="GLM5 Next absent in v5.15.1/v5.16.0; build_attention_mask_from_topk and its forward caller identical in v5.16.1/v5.17.0, source audit recorded in local-kernel assessment.",
        remove_when="Remove when the original mask builder accepts its indexer output on MUSA; verify invalid/duplicate indices, eager/additive and SDPA/bool masks, and original GLM5 Next nodes without this patch.",
    ),
)


def replace_zaya_qk_norm(original: Any) -> Any:
    """Contiguous norm operands avoid MUSA NormBackward1 mask layout errors."""
    import torch
    from torch.overrides import TorchFunctionMode

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    tensor_norm = torch.Tensor.norm

    class ContiguousNormInput(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            value: Any = args[0] if args else None
            if (
                func is tensor_norm
                and type(value) is torch.Tensor
                and value.device.type == "musa"
                and value.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and value.ndim == 4
                and not value.is_contiguous()
                and len(args) == 1
                and kwargs.get("p") == 2
                and kwargs.get("dim") == -1
                and kwargs.get("keepdim") is True
            ):
                # Only the norm operand is copied. The original q/k tensors
                # still feed the normalization multiply, preserving layout,
                # clamp/zero behavior, learned key temperature and autograd.
                args = (value.contiguous(),)
            return func(*args, **kwargs)

    @functools.wraps(original)
    def forward(self, query_states, key_states):
        with ContiguousNormInput():
            return original(self, query_states, key_states)

    return forward


PATCHES += (
    AttrPatch(
        id="transformers.zaya.qk-norm.contiguous-operand",
        target="transformers.models.zaya.modeling_zaya:ZayaQKNorm.forward",
        replace=replace_zaya_qk_norm,
        version_gates=_GATES,
        rationale="Zaya CCA emits noncontiguous BLHD q/k; MUSA NormBackward1 applies an incompatible broadcast mask for this layout and fails with FillOp RunMask (ref 16, src 2). Contiguous norm operands use the native supported backward.",
        strategy="Only within captured ZayaQKNorm.forward, copy noncontiguous plain 4D MUSA fp32/fp16/bf16 Tensor.norm(p=2, dim=-1, keepdim=True) operands to contiguous device storage. Keep original norm kernel, dtype, epsilon/clamp, q/k multiply layout, learned temperature and gradients. No host copies, new reduction formula or global norm patch; extra q/k-sized temporary storage.",
        upstream="ZayaQKNorm.__init__/forward and ZayaAttention.forward identical v5.15.1/v5.16.0/v5.16.1/v5.17.0; anomaly and noncontiguous norm diagnostics identify NormBackward1 rather than router where/masked_fill.",
        remove_when="Remove when MUSA norm backward accepts the original CCA strides; verify zero/small norms, per-head temperature gradients and all six original training/checkpoint nodes without the patch.",
    ),
)


def replace_qwen4_cpu_scatter(original: Any) -> Any:
    """QSA's int32 token table must use int64 at its CPU scatter boundary."""
    import torch
    from torch.overrides import TorchFunctionMode

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    # TorchFunctionMode receives the current public method, including the
    # existing MUSA scatter wrapper, rather than its unwrapped descriptor.
    scatter = torch.Tensor.scatter

    class CpuScatterIndices(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if (
                func is scatter
                and len(args) >= 3
                and type(args[0]) is torch.Tensor
                and args[0].device.type == "cpu"
                and type(args[2]) is torch.Tensor
                and args[2].device.type == "cpu"
                and args[2].dtype == torch.int32
            ):
                args = (*args[:2], args[2].to(torch.int64), *args[3:])
            return func(*args, **kwargs)

    @functools.wraps(original)
    def forward(
        self, hidden_states, position_embeddings, attention_mask, past_key_values
    ):
        if (
            type(hidden_states) is not torch.Tensor
            or hidden_states.device.type != "cpu"
        ):
            return original(
                self,
                hidden_states,
                position_embeddings,
                attention_mask,
                past_key_values,
            )
        with CpuScatterIndices():
            return original(
                self,
                hidden_states,
                position_embeddings,
                attention_mask,
                past_key_values,
            )

    return forward


PATCHES += (
    AttrPatch(
        id="transformers.qwen4-exp.qsa.cpu-scatter-indices",
        target="transformers.models.qwen4_exp.modeling_qwen4_exp:Qwen4ExpTextQSAIndexer.forward",
        replace=replace_qwen4_cpu_scatter,
        version_gates=_GATES,
        rationale="Qwen4 QSA stores selected token indices as int32; after CPU GDN routing is repaired, checkpoint/CPU training reaches Tensor.scatter, whose torch 2.7.1 CPU kernel requires int64 indices too.",
        strategy="Within the captured QSA indexer only, convert plain CPU int32 scatter indices to int64 at the native operator boundary. Preserve values, sentinel-column dropping, masks, original CPU tables and all other operators; existing MUSA scatter adaptation remains independent.",
        upstream="Qwen4ExpTextQSAIndexer.forward and its caller Qwen4ExpTextAttention.forward audited across locally available HF release tags; current verified 5.16.1/MUSA2.7.1 stack only, see the baseline audit evidence.",
        remove_when="Remove when upstream emits CPU-compatible scatter indices; rerun CPU training/composite and sharded checkpoint nodes without the patch.",
    ),
)


def replace_qwen4_eager_masked_rows(original: Any) -> Any:
    """Give mask-blocked QSA rows zero softmax weights and finite gradients."""
    import torch
    from torch.overrides import TorchFunctionMode

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    softmax = torch.nn.functional.softmax
    supported = (torch.float16, torch.bfloat16, torch.float32)

    @functools.wraps(original)
    def forward(
        module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs
    ):
        if not (
            type(query) is torch.Tensor
            and query.device.type == "musa"
            and query.dtype in supported
            and query.ndim == 4
            and type(attention_mask) is torch.Tensor
            and attention_mask.device == query.device
            and attention_mask.dtype in supported
            and attention_mask.ndim == 4
        ):
            return original(
                module,
                query,
                key,
                value,
                attention_mask,
                scaling,
                dropout=dropout,
                **kwargs,
            )
        # Derive the exclusion from the mask, not from computed logits: an
        # unmasked numerical overflow/NaN must not be silently sanitized.
        blocked_rows = torch.isneginf(attention_mask).all(dim=-1, keepdim=True)

        class MaskedRowSoftmax(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if func is softmax:
                    logits = args[0] if args else kwargs["input"]
                    safe_logits = torch.where(blocked_rows, 0.0, logits)
                    if args:
                        args = (safe_logits, *args[1:])
                    else:
                        kwargs = {**kwargs, "input": safe_logits}
                    probabilities = func(*args, **kwargs)
                    return torch.where(blocked_rows, 0.0, probabilities)
                return func(*args, **kwargs)

        # Keep the original scaling, dtype conversion, dropout/RNG, value
        # product and auxiliary weights, including their original layouts.
        with MaskedRowSoftmax():
            return original(
                module,
                query,
                key,
                value,
                attention_mask,
                scaling,
                dropout=dropout,
                **kwargs,
            )

    return forward


PATCHES += (
    AttrPatch(
        id="transformers.qwen4-exp.eager.masked-rows",
        target="transformers.models.qwen4_exp.modeling_qwen4_exp:eager_attention_forward",
        replace=replace_qwen4_eager_masked_rows,
        version_gates=("transformers >=5.16.1,<5.20",),
        rationale="QSA adds causal and selected-token masks; fully blocked padded query rows can become all -inf. Native eager softmax then returns NaNs even for finite Q/K/V, contaminating later linear-attention states.",
        strategy="Within captured Qwen4 eager attention on MUSA fp32/fp16/bf16, derive blocked rows from an all-negative-infinity additive mask, use zero logits only for those rows before softmax and zero their resulting probabilities. Preserve nonblocked logits, dtype, gradients, scaling, original dropout/RNG and returned weights; CPU/subclass/other masks delegate. No host synchronization or global softmax patch.",
        upstream="Qwen4ExpTextAttention.forward, Qwen4ExpTextQSAIndexer.forward and eager_attention_forward in the 5.16.1 source; first-failure capture records finite Q/K/V with two fully blocked rows. See the Qwen mask audit evidence.",
        remove_when="Remove when upstream produces safe zero weights for fully blocked QSA queries; verify left-padding models, GQA, gradients, dropout RNG and ordinary/invalid unmasked inputs with this patch disabled.",
    ),
)


def replace_patchtst_batchnorm_layout(original: Any) -> Any:
    """Use the contiguous layout required by native MUSA BatchNorm backward."""
    import torch
    from torch.overrides import TorchFunctionMode

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    batch_norm = torch.nn.functional.batch_norm

    class ContiguousBatchNormInput(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            value = args[0] if args else kwargs.get("input")
            if (
                func is batch_norm
                and type(value) is torch.Tensor
                and value.device.type == "musa"
                and value.ndim == 3
                and value.dtype == torch.float32
                and not value.is_contiguous()
            ):
                if args:
                    args = (value.contiguous(), *args[1:])
                else:
                    kwargs = {**kwargs, "input": value.contiguous()}
            return func(*args, **kwargs)

    @functools.wraps(original)
    def forward(self, inputs):
        if type(inputs) is not torch.Tensor or inputs.device.type != "musa":
            return original(self, inputs)
        with ContiguousBatchNormInput():
            return original(self, inputs)

    return forward


PATCHES += (
    AttrPatch(
        id="transformers.patchtst.batchnorm.contiguous-input",
        target="transformers.models.patchtst.modeling_patchtst:PatchTSTBatchNorm.forward",
        replace=replace_patchtst_batchnorm_layout,
        version_gates=_GATES,
        rationale="PatchTST transposes BLD inputs to noncontiguous BDL before BatchNorm1d; the MUSA 2.7.1 native backward explicitly rejects noncontiguous tensors.",
        strategy="Only inside captured PatchTSTBatchNorm.forward, materialize noncontiguous plain 3D MUSA fp32 functional batch_norm inputs on the same device. Preserve the original BN module, hooks, affine parameters, running statistics, momentum/epsilon, mode and autograd. CPU/subclass paths delegate; adds one input-sized device copy.",
        upstream="PatchTSTBatchNorm class identical across v5.15.1/v5.16.0/v5.16.1/v5.17.0; actual vendor error says BatchNormRunBwd only support contiguous tensor. See the PatchTST BN audit evidence.",
        remove_when="Remove when native MUSA BatchNorm backward accepts the original transposed layout; compare output, input/affine gradients, train/eval statistics and original training nodes without the patch.",
    ),
    AttrPatch(
        id="transformers.patchtst.batchnorm.contiguous-input.torch29",
        target="transformers.models.patchtst.modeling_patchtst:PatchTSTBatchNorm.forward",
        replace=replace_patchtst_batchnorm_layout,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch_musa >=2.9.0,<2.14",
        ),
        rationale="The 2.9.0.post1 muDNN BatchNorm backward still fails on PatchTST's transposed BDL input; the independent CPU statistics/gradient reference passes with a contiguous operand.",
        strategy="Use the same bounded FP32 BatchNorm operand repair on the audited 2.9 line. Keep the original 2.7 gate; preserve running statistics, module hooks and affine/input gradients.",
        upstream="PatchTSTBatchNorm is AST-identical in HF v5.15.1 through v5.19.0; the EncoderLayer caller is identical v5.16.0 through v5.19.0. MUSA 08d66e7 BatchNorm.cpp NativeBatchNormBwd and native/fixed device probes recorded in HF29_PATCH_IMPLEMENTATION_2026-10-19.md. torch-musa 2.13.0.post1 (ea6d1ac, MTT S5000) reproduces NativeBatchNormBwd 'only support contiguous tensor' on the transposed BDL backward while the contiguous repair passes, so the audited range covers the verified 2.13 line; 2.14 is an unaudited conservative bound, not a known break.",
        remove_when="Remove this variant after native Torch/MUSA 2.9 BatchNorm passes the recorded transposed forward/backward/statistics and original PatchTST retain-grad nodes without materialization.",
    ),
)


def replace_deepseek_router_topk(original: Any) -> Any:
    """Keep masked experts' top-k indices valid on the bounded MUSA router."""
    import torch
    from torch.overrides import TorchFunctionMode

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    topk = torch.topk
    sort = torch.sort

    class RouterTopk(TorchFunctionMode):
        def __init__(self, top_k, num_experts):
            super().__init__()
            self.top_k = top_k
            self.num_experts = num_experts

        def __torch_function__(mode, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if (
                func is topk
                and len(args) == 1
                and kwargs == {"k": mode.top_k, "dim": -1, "sorted": False}
                and type(args[0]) is torch.Tensor
                and args[0].device.type == "musa"
                and args[0].dtype == torch.float32
                and args[0].ndim == 2
                and args[0].shape[-1] == mode.num_experts
                and 0 < mode.top_k <= mode.num_experts
            ):
                # Native small-row topk uses 255 as the index for -inf
                # selections. Sort retains real indices, including ties.
                values, indices = sort(args[0], dim=-1, descending=True)
                return torch.return_types.topk(
                    (
                        values[:, : mode.top_k].contiguous(),
                        indices[:, : mode.top_k].contiguous(),
                    )
                )
            return func(*args, **kwargs)

    @functools.wraps(original)
    def forward(self, hidden_states):
        if (
            type(hidden_states) is not torch.Tensor
            or hidden_states.device.type != "musa"
            or not 0 < self.num_experts <= 256
        ):
            return original(self, hidden_states)

        with RouterTopk(self.top_k, self.num_experts):
            return original(self, hidden_states)

    return forward


PATCHES += (
    AttrPatch(
        id="transformers.deepseek-v3.router.valid-topk-indices",
        target="transformers.models.deepseek_v3.modeling_deepseek_v3:DeepseekV3TopkRouter.forward",
        replace=replace_deepseek_router_topk,
        version_gates=_GATES,
        rationale="MUSA small-row topk returns index 255 for selected -inf entries in group-masked expert scores; subsequent gather reads invalid weights, causing unstable DeepSeek/Kimi continuation logits.",
        strategy="Within the captured router only, replace its final plain MUSA fp32 topk over up to 256 experts by descending device sort and contiguous slicing. Keep original logits, group mask, gather, normalization and scaling; preserve CPU/subclass/other calls and do not retry errors.",
        upstream="DeepseekV3TopkRouter and MoE caller audited at v5.15.1/v5.16.0/v5.16.1/v5.17.0; runtime pins tested 5.16.1. See TRANSFORMERS_MUSA_ROUTER_TOPK_2026-10-08.md for the primitive reproducer and source boundary.",
        remove_when="Remove when native MUSA topk yields in-range unique indices for partially/all masked rows; rerun independent router gradient and original DeepSeek/Kimi generation checks without this patch.",
    ),
)


PATCHES += (
    AttrPatch(
        id="transformers.deepseek-v3.router.valid-topk-indices.torch29",
        target="transformers.models.deepseek_v3.modeling_deepseek_v3:DeepseekV3TopkRouter.forward",
        replace=replace_deepseek_router_topk,
        version_gates=("transformers>=5.16.1,<5.20", "torch_musa>=2.9.0,<2.14"),
        rationale="MUSA 2.9 still returns repeated sentinel index 255 for selected negative-infinity entries in small group-masked router rows, corrupting expert gathers.",
        strategy="Reuse the independently validated bounded router-only descending sort/slice repair. Keep the old 2.7 gate, original scores/group selection/normalization/scaling and autograd, and preserve CPU/subclass/large-expert/other calls.",
        upstream="DeepseekV3TopkRouter and DeepseekV3MoE match in HF v5.15.1/v5.16.1/v5.19.0 after ignoring argument annotations. Native 2.9.0.post1 probes reproduce invalid/duplicate indices for 8 and 64 experts; fixed 8/64/256 expert FP32/FP16/BF16 weights and gradients pass. torch-musa 2.13.0.post1 (ea6d1ac, MTT S5000) probes reproduce the duplicate sentinel-row index across n=8/64/256 x fp32/fp16/bf16 with finite=k-2 while gathers, finite ordering and index range stay valid and torch.return_types.topk exists; the audited range covers the verified 2.13 line, 2.14 is an unaudited conservative bound, not a known break.",
        remove_when="Native masked topk returns valid unique indices and corresponding values, and DeepSeek/Kimi determinism, continuation, save/load and gradients pass without the 2.9 variant.",
    ),
)


def replace_kimi_position_embedding_bag(original: Any) -> Any:
    """Compute Kimi's fixed-size half-precision interpolation bags on device."""
    import torch
    import torch.nn.functional as F
    from torch.overrides import TorchFunctionMode

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    embedding_bag = F.embedding_bag

    class InterpolationBags(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if (
                func is embedding_bag
                and len(args) == 2
                # F.embedding_bag supplies its normalized defaults to the mode.
                and {k: v for k, v in kwargs.items() if k != "per_sample_weights"}
                == {
                    "offsets": None,
                    "max_norm": None,
                    "norm_type": 2,
                    "scale_grad_by_freq": False,
                    "mode": "sum",
                    "sparse": False,
                    "include_last_offset": False,
                    "padding_idx": None,
                }
            ):
                indices, table = args
                weights = kwargs.get("per_sample_weights")
                if (
                    all(type(t) is torch.Tensor for t in (indices, table, weights))
                    and table.device.type == "musa"
                    and indices.device == weights.device == table.device
                    and table.dtype in (torch.float16, torch.bfloat16)
                    and weights.dtype == table.dtype
                    and indices.dtype == torch.int64
                    and indices.ndim == table.ndim == 2
                    and weights.shape == indices.shape
                    and indices.shape[1] in (4, 16)
                ):
                    # Preserve the quantized interpolation weights supplied by
                    # upstream. Accumulate products/duplicate-index gradients
                    # in fp32, rounding once back to the table dtype.
                    values = (
                        table.float()
                        .index_select(0, indices.reshape(-1))
                        .reshape(*indices.shape, table.shape[1])
                    )
                    return (
                        (values * weights.float().unsqueeze(-1)).sum(1).to(table.dtype)
                    )
            return func(*args, **kwargs)

    @functools.wraps(original)
    def forward(self, hidden_states, grid_thw, **kwargs):
        if (
            type(hidden_states) is not torch.Tensor
            or hidden_states.device.type != "musa"
        ):
            return original(self, hidden_states, grid_thw, **kwargs)
        with InterpolationBags():
            return original(self, hidden_states, grid_thw, **kwargs)

    return forward


PATCHES += (
    AttrPatch(
        id="transformers.kimi-k25.position.weighted-bags",
        target="transformers.models.kimi_k25.modeling_kimi_k25:Kimi_K25VisionPositionEmbeddings.forward",
        replace=replace_kimi_position_embedding_bag,
        version_gates=_GATES,
        rationale="Kimi vision bicubic positional interpolation calls weighted embedding_bag, whose half-precision output is unsupported by torch_musa 2.7.1.",
        strategy="Only inside the captured vision position forward, replace plain MUSA fp16/bf16 two-dimensional 4/16-neighbor weighted sum bags with device gather and fp32 accumulation cast back to the table dtype. Keep upstream interpolation indices/quantized coefficients, temporal embedding, parameters, gradients and all other calls.",
        upstream="Kimi_K25VisionPositionEmbeddings class identical at v5.15.1/v5.16.0/v5.16.1/v5.17.0; runtime pins tested vendor stack. See TRANSFORMERS_MUSA_KIMI_POSITION_2026-10-08.md.",
        remove_when="Remove once native half embedding_bag supports weighted fixed-size bags with independent output/table/coefficient gradient equivalence and Kimi static-cache generation passes without the patch.",
    ),
)


def replace_eomt_sdpa_mask_dtype(original: Any) -> Any:
    """Match EOMT's FP32 additive mask without changing finite mask values."""
    import torch
    import torch.nn.functional as F
    from torch.overrides import TorchFunctionMode

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    native_sdpa = inspect.unwrap(F.scaled_dot_product_attention)

    class MaskDtype(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            names = ("query", "key", "value", "attn_mask", "dropout_p", "is_causal")
            if (
                func is native_sdpa
                and len(args) <= 6
                and not set(kwargs) - set(names) - {"scale", "enable_gqa"}
                and not set(names[: len(args)]) & set(kwargs)
                and torch.backends.cuda.math_sdp_enabled()
            ):
                values = {**dict(zip(names, args, strict=False)), **kwargs}
                q: Any = values.get("query")
                k: Any = values.get("key")
                v: Any = values.get("value")
                mask: Any = values.get("attn_mask")
                if (
                    all(type(t) is torch.Tensor for t in (q, k, v, mask))
                    and q.device.type == "musa"
                    and q.device == k.device == v.device == mask.device
                    and q.dtype == k.dtype == v.dtype
                    and q.dtype in (torch.float16, torch.bfloat16)
                    and mask.dtype == torch.float32
                    and not mask.requires_grad
                    and q.ndim == k.ndim == v.ndim == mask.ndim == 4
                    and q.shape == k.shape == v.shape
                    and mask.shape == (*q.shape[:3], k.shape[-2])
                    and values.get("dropout_p", 0.0) == 0.0
                    and values.get("is_causal", False) is False
                    and values.get("enable_gqa", False) is False
                ):
                    # Math SDPA already uses FP32 intermediates for half inputs.
                    # Retain the exact FP32 finite bias instead of overflowing
                    # -1e9 to half -inf, or changing it into a boolean mask.
                    with torch.autocast("musa", enabled=False):
                        values.update(query=q.float(), key=k.float(), value=v.float())
                        return func(**values).to(q.dtype)
            return func(*args, **kwargs)

    @functools.wraps(original)
    def forward(self, hidden_states, attention_mask=None, **kwargs):
        if (
            type(hidden_states) is not torch.Tensor
            or hidden_states.device.type != "musa"
        ):
            return original(
                self, hidden_states, attention_mask=attention_mask, **kwargs
            )
        with MaskDtype():
            return original(
                self, hidden_states, attention_mask=attention_mask, **kwargs
            )

    return forward


PATCHES += (
    AttrPatch(
        id="transformers.eomt.sdpa.fp32-additive-mask",
        target="transformers.models.eomt.modeling_eomt:EomtAttention.forward",
        replace=replace_eomt_sdpa_mask_dtype,
        version_gates=_GATES,
        rationale="EOMT creates a finite FP32 additive mask (1/-1e9), but MUSA math SDPA rejects that mask alongside fp16/bf16 Q/K/V.",
        strategy="Only inside EomtAttention, promote matching half self-attention Q/K/V to FP32 when math SDPA is enabled and the no-dropout noncausal FP32 mask contract matches, then restore output dtype. Preserve mask values, scale, gradients, layout and explicit Flash-only requests; no execution retry or global backend changes.",
        upstream="EomtAttention and finite additive-mask producer audited across v5.15.1/v5.16.0/v5.16.1/v5.17.0; runtime pins tested vendor stack. See TRANSFORMERS_MUSA_EOMT_MASK_2026-10-08.md.",
        remove_when="Remove when native half math SDPA supports EOMT's original FP32 mask with independent value/gradient equivalence; rerun original fp16/bf16 math inference nodes without the patch.",
    ),
)


PATCHES += (
    AttrPatch(
        id="transformers.eomt.sdpa.fp32-additive-mask.torch29",
        target="transformers.models.eomt.modeling_eomt:EomtAttention.forward",
        replace=replace_eomt_sdpa_mask_dtype,
        version_gates=("transformers>=5.16.1,<5.20", "torch_musa>=2.9.0,<2.14"),
        rationale="MUSA 2.9 math SDPA still rejects HALF/BFLOAT16 scores plus EOMT's finite FP32 mask; autocast can instead overflow the mask to half infinity.",
        strategy="Use the existing bounded EomtAttention FP32 opmath repair only when Math is enabled and the exact self-attention/mask contract matches. Disable autocast around the promoted operation, preserve the FP32 mask and restore the output dtype. Keep Flash-only and unsupported requests unchanged.",
        upstream="EomtAttention.forward and the mask-producing EomtForUniversalSegmentation.forward are AST-identical in HF v5.15.1/v5.16.1/v5.19.0; native 2.9.0.post1 probes reproduce unsupported ADD of HALF/BFLOAT16 and FLOAT. torch-musa 2.13.0.post1 (ea6d1ac, MTT S5000) reproduces RunFlash 'Validate mask type' for the FP32 additive mask with half/bf16 QKV; the FP32-promote repair passes an FP32 CPU reference (maxdiff 4.8e-04) and gradients, and the math_sdp_enabled/unwrap/return_types factory contracts hold; the audited range covers the verified 2.13 line, 2.14 is an unaudited conservative bound, not a known break.",
        remove_when="Native half SDPA preserves the finite FP32 mask under eager/autocast with correct values and gradients, and all original EOMT half inference nodes pass without this variant.",
    ),
)


def replace_bark_flash_cache_layout(original: Any) -> Any:
    """Adapt Bark's BSHD flash states to the standard BHSD cache contract."""
    import inspect

    import torch
    from transformers.cache_utils import Cache

    signature = inspect.signature(original)

    class CacheView:
        def __init__(self, cache):
            self.cache = cache

        # Cache subclasses own layer_idx/cache_kwargs and update validation;
        # this transparent view only transposes their first two operands.
        def update(self, key, value, *args, **kwargs):
            key, value = self.cache.update(
                key.transpose(1, 2), value.transpose(1, 2), *args, **kwargs
            )
            return key.transpose(1, 2), value.transpose(1, 2)

    @functools.wraps(original)
    def forward(
        self,
        hidden_states,
        attention_mask=None,
        past_key_values=None,
        use_cache=False,
        output_attentions=False,
        **kwargs,
    ):
        bound = signature.bind(
            self,
            hidden_states,
            attention_mask,
            past_key_values,
            use_cache,
            output_attentions,
            **kwargs,
        )
        hidden: Any = bound.arguments.get("hidden_states")
        cache = bound.arguments.get("past_key_values")
        if (
            type(hidden) is not torch.Tensor
            or hidden.device.type != "musa"
            or not isinstance(cache, Cache)
        ):
            return original(
                self,
                hidden_states,
                attention_mask,
                past_key_values,
                use_cache,
                output_attentions,
                **kwargs,
            )
        bound.arguments["past_key_values"] = CacheView(cache)
        return original(*bound.args, **bound.kwargs)

    return forward


PATCHES += (
    AttrPatch(
        id="transformers.bark.flash.cache-head-layout",
        target="transformers.models.bark.modeling_bark:BarkSelfFlashAttention2.forward",
        replace=replace_bark_flash_cache_layout,
        version_gates=("transformers >=5.16.1,<5.20",),
        rationale="Bark FlashAttention passes BSHD K/V to the standard BHSD cache, so continuation concatenates heads and fails when prompt and decode lengths differ.",
        strategy="For plain MUSA hidden states and a real Cache, pass a call-local cache view to the captured Bark flash forward. Transpose K/V into BHSD before the original cache update and back to BSHD after it. Preserve the external cache object, update arguments, state mutation, gradients and attention implementation; do not patch global cache behavior.",
        upstream="BarkSelfFlashAttention2.forward and DynamicLayer.update audited in HF v5.15.1/v5.16.0/v5.16.1/v5.17.0; scope remains the verified HF5.16.1/MUSA2.7.1 stack.",
        remove_when="Remove when Bark flash uses standard BHSD cache storage and original continuation plus independent cache-state/gradient checks pass without the view.",
    ),
)


def replace_moshi_eager_missing_mask(original: Any) -> Any:
    """Build the missing causal/packed mask before Moshi creates its cache."""
    import inspect

    import torch

    create_mask = getattr(inspect.unwrap(original), "__globals__", {}).get(
        "create_causal_mask"
    )
    if not callable(create_mask):
        return None
    signature = inspect.signature(original)

    @functools.wraps(original)
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        **kwargs,
    ):
        bound = signature.bind(
            self,
            input_ids,
            attention_mask,
            position_ids,
            past_key_values,
            inputs_embeds,
            use_cache,
            output_attentions,
            output_hidden_states,
            return_dict,
            **kwargs,
        )
        values = bound.arguments
        model = values["self"]
        embeds: Any = values.get("inputs_embeds")
        source: Any = embeds if embeds is not None else values.get("input_ids")
        if (
            values.get("attention_mask") is not None
            or model.config._attn_implementation != "eager"
            or type(source) is not torch.Tensor
            or source.device.type != "musa"
        ):
            return original(
                self,
                input_ids,
                attention_mask,
                position_ids,
                past_key_values,
                inputs_embeds,
                use_cache,
                output_attentions,
                output_hidden_states,
                return_dict,
                **kwargs,
            )
        if embeds is None:
            embeds = model.embed_tokens(source)
        mask = create_mask(
            config=model.config,
            inputs_embeds=embeds,
            attention_mask=None,
            past_key_values=values.get("past_key_values"),
            position_ids=values.get("position_ids"),
        )
        # Supplying a 2D all-ones mask disables packed-sequence detection.
        # A prepared 4D mask is returned unchanged by the original builder.
        bound.arguments["inputs_embeds"] = embeds
        bound.arguments["attention_mask"] = mask
        return original(*bound.args, **bound.kwargs)

    return forward


PATCHES += (
    AttrPatch(
        id="transformers.moshi.eager.missing-causal-mask",
        target="transformers.models.moshi.modeling_moshi:MoshiModel.forward",
        replace=replace_moshi_eager_missing_mask,
        version_gates=("transformers >=5.16.1,<5.18",),
        rationale="Moshi skips mask creation when attention_mask is None; eager attention then attends across future tokens and packed sequence boundaries despite position_ids resets.",
        strategy="For plain MUSA inputs on Moshi's eager path with no supplied mask, compute embeddings once and call the original causal mask builder with the original optional position IDs/cache and a None mask. Pass the resulting 4D mask and embeddings into the captured forward before its cache creation. Preserve explicit masks, other backends/devices, gradients and model outputs; never substitute an all-ones mask or another attention backend.",
        upstream="MoshiModel.forward and causal-mask preprocessing audited in HF v5.15.1/v5.16.0/v5.16.1/v5.17.0/v5.18.0/v5.19.0; 5.18.0 removes the attention_mask-is-not-None guard and calls create_causal_mask unconditionally (which accepts a None mask), so the patch is excluded from >=5.18.",
        remove_when="Remove when Moshi's eager forward builds a causal/packed mask without an explicit attention mask; verify original packed parity, future-token isolation, cached decoding and independent gradients without this wrapper.",
    ),
)


def replace_gemma4_ple_scalar_opmath(original: Any) -> Any:
    """Keep PLE scalar coefficients in FP32 opmath instead of rounding to BF16."""
    import torch
    from torch.overrides import TorchFunctionMode

    multiply = (torch.mul, torch.Tensor.mul, torch.Tensor.__mul__)

    @functools.wraps(original)
    def project(self, inputs_embeds, per_layer_inputs=None):
        if (
            type(inputs_embeds) is not torch.Tensor
            or inputs_embeds.device.type != "musa"
            or inputs_embeds.dtype != torch.bfloat16
            or not self.hidden_size_per_layer_input
        ):
            return original(self, inputs_embeds, per_layer_inputs)
        scales = (self.per_layer_model_projection_scale, self.per_layer_input_scale)

        class ScalarOpmath(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if (
                    any(func is operation for operation in multiply)
                    and len(args) == 2
                    and not kwargs
                    and type(args[0]) is torch.Tensor
                    and args[0].device.type == "musa"
                    and args[0].dtype == torch.bfloat16
                    and type(args[1]) is float
                    and args[1] in scales
                ):
                    with torch.autocast(device_type="musa", enabled=False):
                        return (args[0].float() * args[1]).to(dtype=torch.bfloat16)
                return func(*args, **(kwargs or {}))

        with ScalarOpmath():
            return original(self, inputs_embeds, per_layer_inputs)

    return project


PATCHES += (
    AttrPatch(
        id="transformers.gemma4.ple.scalar-opmath",
        target="transformers.models.gemma4.modeling_gemma4:Gemma4TextModel.project_per_layer_inputs",
        replace=replace_gemma4_ple_scalar_opmath,
        version_gates=("transformers >=5.16.1,<5.20",),
        rationale="MUSA BF16 PLE scaling can round the Python coefficient to BF16 before multiplication. A saved Gemma4 padded/packed counterexample differs by this exact rounding fingerprint and is observation-sensitive; CPU agrees bitwise.",
        strategy="Only within Gemma4 PLE projection, multiply plain MUSA BF16 tensors by the two model scalar coefficients in local FP32 opmath, then restore BF16. Preserve original linear/norm/addition, weights, scale values, gradients and non-MUSA/other-dtype calls. No global precision flag, retained-tensor cache or synchronization workaround.",
        upstream="Gemma4TextModel.project_per_layer_inputs audited unchanged in HF v5.15.1/v5.16.0/v5.16.1/v5.17.0; vendor BinaryNew MulImpl and UnaryAlphaCall audited across three local releases. Runtime pins HF5.16.1/MUSA2.7.1.",
        remove_when="Remove when native BF16 scalar multiplication matches CPU opmath independent of temporary lifetime/layout and the saved counterexample plus original packed parity and gradient checks pass without promotion.",
    ),
)


def replace_keypoint_matching_max_layout(original: Any) -> Any:
    """Materialize only the sliced singleton-batch score reductions."""
    import torch
    from torch.overrides import TorchFunctionMode

    signature = inspect.signature(original)
    # LightGlue's free function and SuperGlue's bound method have different
    # signatures. This shared operation scope validates either before entry.
    input_name = "keypoints" if "self" in signature.parameters else "scores"
    tensor_max = torch.Tensor.max

    class MatchingMaxLayout(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = {} if kwargs is None else kwargs
            tensor: Any = args[0] if args else None
            dim = args[1] if len(args) > 1 else kwargs.get("dim")
            if (
                func is tensor_max
                and type(tensor) is torch.Tensor
                and tensor.device.type == "musa"
                and tensor.dtype in (torch.float32, torch.float16, torch.bfloat16)
                and tensor.ndim == 3
                and tensor.shape[0] == 1
                and type(dim) is int
                and dim in (1, 2, -1, -2)
                and tensor.stride(-1) == 1
                and tensor.stride(-2) > tensor.shape[-1]
                and not tensor.is_contiguous()
                and "out" not in kwargs
            ):
                # Keep the native reduction, first-index tie rule and autograd.
                # Only remove holes in the dustbin-trimmed assignment matrix.
                return func(tensor.contiguous(), *args[1:], **kwargs)
            return func(*args, **kwargs)

    @functools.wraps(original)
    def matching(*args, **kwargs):
        tensor: Any = signature.bind(*args, **kwargs).arguments.get(input_name)
        if type(tensor) is not torch.Tensor or tensor.device.type != "musa":
            return original(*args, **kwargs)
        with MatchingMaxLayout():
            return original(*args, **kwargs)

    return matching


# The matching functions are identical in HF 5.15.1/5.16.0/5.16.1/5.17.0.
# Device acceptance remains pinned to 5.16.1 with the audited MUSA 2.7.1 stack.
PATCHES += tuple(
    AttrPatch(
        id=f"transformers.{model}.matching.max-layout",
        target=target,
        replace=replace_keypoint_matching_max_layout,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch_musa >=2.7.1,<2.7.2",
        ),
        rationale="MUSA max(dim) reads incorrect values and indices from dustbin-trimmed singleton-batch assignment matrices, breaking single versus batched keypoint matching.",
        strategy="Scope a TorchFunctionMode to the original matching function. Materialize plain MUSA fp32/fp16/bf16 rank-three singleton-batch row-gapped inputs only for Tensor.max on the matching dimensions; delegate all other operations and keep native autograd and return types.",
        upstream="HF LightGlue get_matches_from_scores and SuperGlue _match_image_pair are source-identical across 5.15.1-5.17.0; vendor MaxDim/ReduceIndicesCall receives the strided slice. See the keypoint audit evidence.",
        remove_when="Remove when native max values, first indices and gradients match CPU for singleton-batch sliced matrices, and both original model batching tests pass without the patch.",
    )
    for model, target in (
        (
            "lightglue",
            "transformers.models.lightglue.modeling_lightglue:get_matches_from_scores",
        ),
        (
            "superglue",
            "transformers.models.superglue.modeling_superglue:SuperGlueForKeypointMatching._match_image_pair",
        ),
    )
)


PATCHES += tuple(
    AttrPatch(
        id=f"transformers.{model}.matching.max-layout.torch29",
        target=target,
        replace=replace_keypoint_matching_max_layout,
        version_gates=(
            "transformers>=5.16.1,<5.20",
            "torch_musa>=2.9.0,<2.14",
        ),
        rationale="MUSA 2.9 still returns wrong max values/indices for singleton-batch row-gapped matching score slices, affecting matching and batching parity.",
        strategy="Reuse the bounded matching-local contiguous operand repair for max reductions. Preserve original values/first-index tie semantics, autograd, return types and nonmatching paths; keep the old 2.7 declarations independent.",
        upstream="LightGlue get_matches_from_scores and SuperGlue _match_image_pair are AST-identical in HF v5.15.1/v5.16.1/v5.19.0. Native 2.9.0.post1 failure and 36 fixed dtype/layout/gradient checks recorded in the HF29 implementation report. torch-musa 2.13.0.post1 (ea6d1ac, MTT S5000) probes reproduce wrong max values/indices for sliced views vs contiguous across 6 seeds and dims -1/-2; the audited range covers the verified 2.13 line, 2.14 is an unaudited conservative bound, not a known break.",
        remove_when="Native singleton sliced max matches CPU values, first indices and gradients, and both original model/pipeline nodes pass with this variant disabled.",
    )
    for model, target in (
        (
            "lightglue",
            "transformers.models.lightglue.modeling_lightglue:get_matches_from_scores",
        ),
        (
            "superglue",
            "transformers.models.superglue.modeling_superglue:SuperGlueForKeypointMatching._match_image_pair",
        ),
    )
)
