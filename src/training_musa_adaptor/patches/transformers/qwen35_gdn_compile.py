"""Compile Qwen3.5's pure tensor regions while retaining its kernel calls."""

from __future__ import annotations

import ast
import functools
import inspect
import textwrap
from contextvars import ContextVar
from types import FunctionType
from typing import Any, cast

from ..._engine import AttrPatch
from ..._engine.compat import distribution_version
from ...ops.qwen35_gdn_compile import make_helpers, native_compile

_ACTIVE: ContextVar[tuple | None] = ContextVar("qwen35_gdn_compile", default=None)
_MAX_SIGNATURES = 8
_MODELS = (
    ("qwen3_5", "Qwen3_5", "qwen35"),
    ("qwen3_5_moe", "Qwen3_5Moe", "qwen35-moe"),
)


def _eligible(model, hidden, cache, mask, kwargs):
    import torch

    if (
        type(hidden) is not torch.Tensor
        or hidden.device.type != "musa"
        or hidden.dtype != torch.bfloat16
        or hidden.ndim != 3
        or not hidden.is_contiguous()
        or not all(hidden.shape)
        or not model.training
        or not torch.is_grad_enabled()
        or cache is not None
        or mask is not None
        or kwargs.get("cu_seq_lens_q") is not None
        or kwargs.get("padding_free", False)
        or set(kwargs) - {"use_cache", "cu_seq_lens_q", "padding_free"}
        or torch.compiler.is_compiling()
        or torch.jit.is_tracing()
    ):
        return False
    musa = cast(Any, torch).musa
    with musa.device(hidden.device):
        if musa.is_current_stream_capturing():
            return False
    if (
        model.head_k_dim not in (64, 128)
        or model.head_v_dim not in (64, 128)
        or model.num_k_heads <= 0
        or model.num_v_heads % model.num_k_heads
        or model.norm.activation != "silu"
        or model.key_dim != model.head_k_dim * model.num_k_heads
        or model.value_dim != model.head_v_dim * model.num_v_heads
        or hidden.shape[-1] != model.hidden_size
        or tuple(model.A_log.shape) != (model.num_v_heads,)
        or tuple(model.dt_bias.shape) != (model.num_v_heads,)
        or tuple(model.norm.weight.shape) != (model.head_v_dim,)
    ):
        return False
    return all(
        type(p) is torch.nn.Parameter
        and p.device == hidden.device
        and p.dtype in (torch.float32, torch.bfloat16)
        for p in (model.A_log, model.dt_bias, model.norm.weight)
    )


def _rebind_hook(wrapper, before, after):
    if (
        wrapper.__globals__.get("__name__") != "transformers.integrations.accelerate"
        or not wrapper.__closure__
    ):
        return None
    cells = wrapper.__closure__
    if sum(cell.cell_contents is before for cell in cells) != 1:
        return None
    replacement_cells = (lambda: after).__closure__
    assert replacement_cells is not None
    replacement_cell = replacement_cells[0]
    result = FunctionType(
        wrapper.__code__,
        wrapper.__globals__,
        wrapper.__name__,
        wrapper.__defaults__,
        tuple(replacement_cell if c.cell_contents is before else c for c in cells),
    )
    result.__kwdefaults__ = wrapper.__kwdefaults__
    functools.update_wrapper(result, wrapper)
    cast(Any, result).__wrapped__ = after
    return result


def _rewrite(original, prepare_decay):
    raw = inspect.unwrap(original)
    if type(raw) is not FunctionType or raw.__closure__:
        return None
    try:
        lines, start = inspect.getsourcelines(raw)
    except (OSError, TypeError):
        return None
    tree = ast.parse(textwrap.dedent("".join(lines)))
    definition = tree.body[0]
    if not isinstance(definition, ast.FunctionDef):
        return None
    expected = ast.parse(
        """
query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)
beta = b.sigmoid()
g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
if self.num_v_heads // self.num_k_heads > 1:
    query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
    key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
"""
    ).body
    count = len(expected)
    matches = [
        i
        for i in range(len(definition.body) - count + 1)
        if all(
            ast.dump(a) == ast.dump(b)
            for a, b in zip(definition.body[i : i + count], expected, strict=True)
        )
    ]
    if len(matches) != 1:
        return None
    index = matches[0]
    new = ast.parse(
        """
query, key, value, g, beta = _tma_prepare_decay_gdn(mixed_qkv, self.A_log, self.dt_bias, a, b)
"""
    ).body
    for n in new:
        ast.copy_location(n, definition.body[index])
    definition.body[index : index + count] = new
    definition.decorator_list = []
    ast.increment_lineno(tree, start - 1)
    outer = ast.parse("def bind(_tma_prepare_decay_gdn):\n    pass").body[0]
    assert isinstance(outer, ast.FunctionDef)
    outer.body = [
        definition,
        ast.Return(value=ast.Name(id=definition.name, ctx=ast.Load())),
    ]
    tree.body = [outer]
    ast.fix_missing_locations(tree)
    namespace: dict[str, Any] = {}
    exec(
        compile(tree, raw.__code__.co_filename, "exec", dont_inherit=True),
        raw.__globals__,
        namespace,
    )
    replacement = namespace["bind"](prepare_decay)
    if inspect.signature(replacement, follow_wrapped=False) != inspect.signature(
        raw, follow_wrapped=False
    ):
        return None
    functools.update_wrapper(replacement, raw)
    del replacement.__wrapped__
    if original is raw:
        return None  # audited HF target has force_accelerate_hooks
    if getattr(original, "__wrapped__", None) is not raw:
        return None
    return _rebind_hook(original, raw, replacement)


def replace_gdn(original: Any) -> Any:
    if getattr(original, "__module__", None) not in {
        f"transformers.models.{m}.modeling_{m}" for m, _, _ in _MODELS
    }:
        return None
    if any(
        distribution_version(name) is None
        for name in ("transformers", "torch", "torch-musa")
    ):
        return None
    compiler = native_compile()
    if compiler is None:
        return None
    parameters = tuple(
        inspect.signature(original, follow_wrapped=False).parameters.values()
    )
    if [(p.name, p.kind) for p in parameters] != [
        ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("args", inspect.Parameter.VAR_POSITIONAL),
        ("kwargs", inspect.Parameter.VAR_KEYWORD),
    ]:
        return None
    bundles: dict[tuple, Any] = {}

    def prepare_decay(mixed, a_log, dt_bias, alpha, beta):
        active = _ACTIVE.get()
        assert active is not None
        return active[1][0](mixed, a_log, dt_bias, alpha, beta)

    modified = _rewrite(original, prepare_decay)
    if modified is None:
        return None

    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        if (
            len(args) > 3
            or (args and "hidden_states" in kwargs)
            or (len(args) > 1 and "cache_params" in kwargs)
            or (len(args) > 2 and "attention_mask" in kwargs)
        ):
            return original(self, *args, **kwargs)
        hidden: Any = args[0] if args else kwargs.get("hidden_states")
        cache = args[1] if len(args) > 1 else kwargs.get("cache_params")
        mask = args[2] if len(args) > 2 else kwargs.get("attention_mask")
        extras = {
            k: v
            for k, v in kwargs.items()
            if k not in ("hidden_states", "cache_params", "attention_mask")
        }
        if not _eligible(self, hidden, cache, mask, extras):
            return original(self, *args, **kwargs)
        import torch

        key = (
            tuple(hidden.shape),
            tuple(hidden.stride()),
            hidden.device,
            hidden.dtype,
            self.key_dim,
            self.value_dim,
            self.head_k_dim,
            self.head_v_dim,
            self.norm.variance_epsilon,
            tuple(
                (p.dtype, p.requires_grad)
                for p in (self.A_log, self.dt_bias, self.norm.weight)
            ),
            hidden.requires_grad,
            torch.is_autocast_enabled("musa"),
            torch.get_autocast_dtype("musa"),
        )
        bundle = bundles.get(key)
        if bundle is None:
            if len(bundles) >= _MAX_SIGNATURES:
                return original(self, *args, **kwargs)
            bundle = make_helpers(
                compiler,
                self.key_dim,
                self.value_dim,
                self.head_k_dim,
                self.head_v_dim,
                self.norm.variance_epsilon,
            )
            bundles[key] = bundle
        norm_shape = (
            hidden.shape[0] * hidden.shape[1] * self.num_v_heads,
            self.head_v_dim,
        )
        token = _ACTIVE.set(
            (self.norm, bundle, norm_shape, hidden.device, self.norm.variance_epsilon)
        )
        try:
            return modified(self, *args, **kwargs)
        finally:
            _ACTIVE.reset(token)

    return forward


def replace_norm(original: Any) -> Any:
    if getattr(original, "__module__", None) not in {
        f"transformers.models.{m}.modeling_{m}" for m, _, _ in _MODELS
    }:
        return None
    parameters = tuple(
        inspect.signature(original, follow_wrapped=False).parameters.values()
    )
    if len(parameters) != 3 or tuple(p.name for p in parameters) != (
        "self",
        "hidden_states",
        "gate",
    ):
        return None
    if any(p.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD for p in parameters):
        return None
    try:
        source = ast.parse(textwrap.dedent(inspect.getsource(original)))
    except (OSError, TypeError):
        return None
    expected = ast.parse(
        """
input_dtype = hidden_states.dtype
hidden_states = hidden_states.to(torch.float32)
variance = hidden_states.pow(2).mean(-1, keepdim=True)
hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
hidden_states = self.weight * hidden_states.to(input_dtype)
hidden_states = hidden_states * ACT2FN[self.activation](gate.to(torch.float32))
return hidden_states.to(input_dtype)
"""
    ).body
    definition = source.body[0]
    if not isinstance(definition, ast.FunctionDef):
        return None
    body = definition.body
    if len(body) != len(expected) or any(
        ast.dump(a) != ast.dump(b) for a, b in zip(body, expected, strict=True)
    ):
        return None

    def run_norm(self, hidden_states, gate):
        active = _ACTIVE.get()
        if active is None or active[0] is not self:
            return original(self, hidden_states, gate)
        # Module.__call__ remains native: pre/post/backward hooks and weight
        # materialization still execute. Unknown hook-modified layouts delegate
        # before compilation rather than expanding its signature cache.
        import torch

        if (
            any(
                type(t) not in (torch.Tensor, torch.nn.Parameter)
                for t in (hidden_states, gate, self.weight)
            )
            or hidden_states.shape != gate.shape
            or tuple(hidden_states.shape) != active[2]
            or hidden_states.device != active[3]
            or gate.device != active[3]
            or self.weight.device != active[3]
            or hidden_states.dtype != torch.bfloat16
            or gate.dtype != torch.bfloat16
            or self.variance_epsilon != active[4]
            or self.activation != "silu"
        ):
            return original(self, hidden_states, gate)
        return active[1][1](hidden_states, gate, self.weight)

    if parameters[2].default is inspect.Parameter.empty:

        @functools.wraps(original)
        def forward(self, hidden_states, gate):
            return run_norm(self, hidden_states, gate)

    else:

        @functools.wraps(original)
        def forward(self, hidden_states, gate=None):
            return run_norm(self, hidden_states, gate)

    if inspect.signature(forward, follow_wrapped=False) != inspect.signature(
        original, follow_wrapped=False
    ):
        return None
    return forward


PATCHES = tuple(
    p
    for model, cls, name in _MODELS
    for p in (
        AttrPatch(
            id=f"transformers.{name}.gdn.compile-norm",
            target=f"transformers.models.{model}.modeling_{model}:{cls}RMSNormGated.forward",
            replace=replace_norm,
            version_gates=(
                "transformers >=5.16,<5.18",
                "torch >=2.9,<2.10",
                "torch_musa >=2.9.0,<2.9.1",
            ),
            rationale="GDN's gated RMSNorm launches separate normalization/gate operations; compiling its tensor region can reduce launches.",
            strategy="Use a call-local GDN helper context inside the native norm module invocation; preserve module hooks and standalone/decode/non-MUSA original calls. No model or training tensor cache.",
            upstream="HF Qwen3.5/Qwen3.5-MoE RMSNormGated.forward 5.15.1/5.16.0/5.16.1/5.17.0 inspected; 5.17 changes signature. See QWEN35_GDN_COMPILE_2026-10-30.md.",
            remove_when="Remove with selective GDN compilation or after upstream provides an equivalent verified fused norm.",
        ),
        AttrPatch(
            id=f"transformers.{name}.gdn.compile-helpers",
            target=f"transformers.models.{model}.modeling_{model}:{cls}GatedDeltaNet.forward",
            replace=replace_gdn,
            requires=(f"transformers.{name}.gdn.compile-norm",),
            version_gates=(
                "transformers >=5.16,<5.18",
                "torch >=2.9,<2.10",
                "torch_musa >=2.9.0,<2.9.1",
            ),
            rationale="Compile independent QKV reshaping/GQA, g/beta and gated-norm tensor regions without compiling the FLA/TileLang recurrent attention kernel.",
            strategy="Rewrite one audited region and retain force_accelerate_hooks; compile at most eight dense MUSA BF16 shape/architecture signatures, keep kernel QK normalization and all recurrent state/cache/packed branches upstream. Compiler/kernel errors propagate; no retry or graph capture.",
            upstream="HF Qwen3.5/Qwen3.5-MoE GatedDeltaNet.forward in 5.15.1/5.16.0/5.16.1/5.17.0; initial integration window 5.16, not a universal earlier-version incompatibility. See QWEN35_GDN_COMPILE_2026-10-30.md.",
            remove_when="Remove when upstream compiles these regions with equivalent numerics, gradients, state and training performance.",
        ),
    )
)
