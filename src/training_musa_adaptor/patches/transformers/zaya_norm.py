"""Preserve Zaya L2 normalization and gradients on the audited MUSA 2.9 stack."""

from __future__ import annotations

import functools
from types import FunctionType
from typing import Any

from ..._engine import AttrPatch, compat


def _last_dim_l2_pair(fn):
    # The fused backend hardcodes these norm options. Check both operands,
    # independently of comments, surrounding statements and keyword order.
    import ast
    import inspect
    import textwrap

    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    except (OSError, TypeError, SyntaxError):
        return False
    operands = []
    for node in ast.walk(tree):
        if (
            not isinstance(node, ast.Call)
            or not isinstance(node.func, ast.Attribute)
            or node.func.attr != "norm"
        ):
            continue
        if not isinstance(node.func.value, ast.Name) or len(node.args) > 3:
            return False
        options = dict(zip(("p", "dim", "keepdim"), node.args, strict=False))
        for kw in node.keywords:
            if kw.arg is None or kw.arg in options:
                return False
            options[kw.arg] = kw.value
        if {k: ast.unparse(v) for k, v in options.items()} != {
            "p": "2",
            "dim": "-1",
            "keepdim": "True",
        }:
            return False
        operands.append(node.func.value.id)
    return sorted(operands) == ["key_states", "query_states"]


def replace_norm(original: Any) -> Any:
    if (
        type(original) is not FunctionType
        or original.__closure__
        or getattr(original, "__module__", None)
        != "transformers.models.zaya.modeling_zaya"
        or getattr(original, "__qualname__", None) != "ZayaQKNorm.forward"
    ):
        return None
    if not compat.has_positional_signature(
        original, ("self", "query_states", "key_states")
    ):
        return None
    # The specialized implementation consumes the learned per-head temperature
    # and the dtype epsilon from the original L2 normalization contract.
    if not {"norm", "clamp_min", "finfo", "eps", "temp", "head_dim_scale"}.issubset(
        original.__code__.co_names
    ):
        return None
    if not _last_dim_l2_pair(original):
        return None
    import torch

    if (
        not hasattr(torch, "musa")
        or torch.version.cuda is not None
        or getattr(torch.version, "hip", None) is not None
    ):
        return None
    if compat.find_spec_without_watchers("triton") is None:
        return None
    # The non-importing probe cannot discover children of an unloaded package.
    # Resolve its backend registry only at this post-gate factory boundary.
    from triton.backends import backends

    if "mtgpu" not in backends:
        return None
    if any(
        getattr(torch, name) is not getattr(torch._C._VariableFunctions, name)
        for name in ("_foreach_mul", "_foreach_div")
    ):
        return None
    from ...backends.zaya_norm import forward as normalize

    owner = original.__globals__.get("ZayaQKNorm")
    plain = (torch.Tensor, torch.nn.Parameter)
    supported = (torch.float32, torch.float16, torch.bfloat16)

    @functools.wraps(original)
    def forward(self, query_states, key_states):
        if (
            type(self) is not owner
            or any(
                type(t) not in plain
                or t.layout != torch.strided
                or t.is_nested
                or t.ndim != 4
                for t in (query_states, key_states)
            )
            or query_states.device.type != "musa"
            or key_states.device != query_states.device
            or query_states.dtype not in supported
            or key_states.dtype != query_states.dtype
            or type(self.temp) not in plain
            or self.temp.device != query_states.device
            or self.temp.dtype not in supported
            or self.temp.ndim != 1
            or self.temp.shape[0] != key_states.shape[-2]
            or type(self.head_dim_scale) not in (int, float)
            or any(
                t.numel() == 0
                or t.shape[-1] > 256
                or t.shape[0] * t.shape[1] * t.shape[2] >= 2**31
                for t in (query_states, key_states)
            )
        ):
            return original(self, query_states, key_states)
        return normalize(query_states, key_states, self.temp, self.head_dim_scale)

    return forward


PATCHES = (
    AttrPatch(
        id="transformers.zaya.qk-norm.precise-musa.torch29",
        target="transformers.models.zaya.modeling_zaya:ZayaQKNorm.forward",
        replace=replace_norm,
        version_gates=(
            "transformers >=5.16.1,<5.20",
            "torch_musa >=2.9.0,<2.10.0",
            "triton_musa >=3.2,<3.3",
        ),
        rationale="The original strided norm backward fails in muDNN; a layout-only repair still exceeds the independent reference for small-norm FP32 gradients.",
        strategy="For plain four-dimensional MUSA inputs, use device FP64 accumulation with original epsilon, scale, output dtype/layout and learned temperature. Fused eager first-order kernels avoid activation host copies; GPU differentiable rules retain higher derivatives, forward AD and vmap. Compiler tracing exposes an ATen expression validated under Inductor. Preserve original CPU, subclass, unsupported shape/provider and invalid-call behavior; never retry after execution failure.",
        upstream="ZayaQKNorm and its attention caller are unchanged in audited HF v5.15.1-v5.19.0. Native MUSA 08d66e7 BinarycommonDtype copies FP64 Tensor mul/div to CPU; device foreach routes and MTGPU Triton3.2 were probed separately. Runtime gates retain the old 2.7 variant and restrict this implementation to the current 2.9.0 stack.",
        remove_when="Remove when native MUSA norm forward/backward accepts CCA strides and passes zero/small-norm values, input/temperature gradients and functional-transform checks without this precision/layout repair; revalidate compile, graph replay and original training nodes.",
    ),
)
