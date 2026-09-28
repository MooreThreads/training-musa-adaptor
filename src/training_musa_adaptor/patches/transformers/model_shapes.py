"""Configuration-only planning and window-batch shape contracts on MUSA.

Adjacent Transformers 5.15.1/5.16.0/5.16.1/5.17.0 sources carry identical
implementations. Deployment stays pinned to the reproduced 5.16.1 release;
this is not a claim that adjacent releases were tested on devices.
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
