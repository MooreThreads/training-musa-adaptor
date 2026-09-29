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


def replace_scale_plan(original: Any) -> Any:
    import torch

    signature = inspect.signature(original)

    @functools.wraps(original)
    def plan(*args, **kwargs):
        musa = getattr(torch, "musa", None)
        device = signature.bind(*args, **kwargs).arguments.get("device", "cpu")
        if (
            musa is None
            or not musa.is_available()
            or device is None
            or torch.device(device).type != "cpu"
        ):
            return original(*args, **kwargs)
        # The function plans integer module widths on CPU. An enclosing meta
        # context must not redirect its otherwise implicit scalar factories.
        with torch.device("cpu"):
            return original(*args, **kwargs)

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
    def forward(self, hidden_states, *args, **kwargs):
        if (
            args
            or kwargs
            or type(hidden_states) is not torch.Tensor
            or hidden_states.device.type != "musa"
            or hidden_states.ndim != 3
            or hidden_states.shape[0] == 0
            or hidden_states.shape[1] == 0
        ):
            return original(self, hidden_states, *args, **kwargs)
        return project_windows(self, hidden_states)

    return forward


_GATES = ("transformers ==5.16.1", "torch_musa ==2.7.1")
PATCHES = (
    AttrPatch(
        id="transformers.inkling.scale-plan.cpu-context",
        target="transformers.models.inkling.modeling_inkling:plan_out_scales",
        replace=replace_scale_plan,
        version_gates=_GATES,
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
        version_gates=_GATES,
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
        version_gates=_GATES,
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
            and topk_indices.device.type == "musa"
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
        rationale="After eager KDA JIT succeeds, GLM5 Next's int32 indexer output reaches a scatter_add_ implementation that requires int64 indices on this MUSA build.",
        strategy="Promote only the plain MUSA int32 top-k index tensor before delegating the original mask builder; preserve invalid sentinel filtering, duplicate counts, eager versus SDPA masks and query dtype/device. No global scatter_add_ replacement.",
        upstream="GLM5 Next absent in v5.15.1/v5.16.0; build_attention_mask_from_topk and its forward caller identical in v5.16.1/v5.17.0, source audit recorded in local-kernel assessment.",
        remove_when="Remove when the original mask builder accepts its indexer output on MUSA; verify invalid/duplicate indices, eager/additive and SDPA/bool masks, and original GLM5 Next nodes without this patch.",
    ),
)
