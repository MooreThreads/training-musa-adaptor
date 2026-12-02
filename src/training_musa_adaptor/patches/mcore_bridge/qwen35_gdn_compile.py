"""Selective Qwen mcore GDN compilation; native gated norm stays intact.

Registered by default; version and execution guards restrict applicability.
The current Core already compiles _apply_gated_norm through jit_fuser.
"""

from __future__ import annotations

import ast
import functools
import inspect
import textwrap
from threading import Lock
from types import FunctionType
from typing import Any, cast

from ..._engine import AttrPatch
from ..._engine.compat import distribution_version
from ...ops.qwen35_gdn_compile import make_helpers, make_musa_sigmoid, native_compile

_OWNER = "mcore_bridge.model.modules.gated_delta_net"
_MAX_SIGNATURES = 8
_NATIVE_LOCK = Lock()
_NATIVE_REGIONS = None
_NATIVE_HANDLES = None
_NATIVE_LIBRARY = None
_NATIVE_CLEANUP_FAILURE = None


def _native_handles(native_l2):
    """Capture the FLA dispatchers; backend selection stays with native FLA."""
    if type(native_l2) is not FunctionType:
        return None
    handles = tuple(
        native_l2.__globals__.get(name) for name in ("l2norm_fwd", "l2norm_bwd")
    )
    for handle, names in zip(
        handles, (("x", "eps", "output_dtype"), ("y", "rstd", "dy", "eps")), strict=True
    ):
        if (
            not callable(handle)
            or getattr(handle, "__module__", None) != "fla.modules.l2norm"
            or tuple(inspect.signature(handle).parameters) != names
        ):
            return None
    return handles


def _native_regions(handles):
    """Lazily register process-lifetime, tensor-free native operator boundaries.

    Inductor's L2 reductions/softplus decomposition change rounding on this
    stack enough to fail multi-step Adam state checks. These four operators
    preserve the native forward/backward and FLA backend dispatch. They are
    local to this bridge patch, not a framework-wide decomposition override.
    Uninstall restores the model method; operators remain for cached graphs.
    """
    global _NATIVE_REGIONS, _NATIVE_HANDLES, _NATIVE_LIBRARY, _NATIVE_CLEANUP_FAILURE
    with _NATIVE_LOCK:
        if _NATIVE_CLEANUP_FAILURE is not None:
            raise RuntimeError(
                "GDN native operator registration cleanup failed: "
                + _NATIVE_CLEANUP_FAILURE
            )
        if _NATIVE_REGIONS is not None:
            if handles != _NATIVE_HANDLES:
                raise RuntimeError(
                    "GDN native L2 dispatchers changed after registration"
                )
            return _NATIVE_REGIONS

        import torch
        import torch.nn.functional as F

        l2_forward, l2_backward = handles
        softplus = F.softplus
        softplus_backward = torch.ops.aten.softplus_backward.default
        library = torch.library.Library("training_musa_adaptor", "FRAGMENT")
        try:
            library.define("qwen35_gdn_l2_fwd(Tensor x) -> (Tensor, Tensor)")
            library.define(
                "qwen35_gdn_l2_bwd(Tensor y, Tensor rstd, Tensor dy) -> Tensor"
            )
            library.define("qwen35_gdn_softplus(Tensor x) -> Tensor")
            library.define("qwen35_gdn_softplus_bwd(Tensor dy, Tensor x) -> Tensor")

            def l2_fwd(x):
                return l2_forward(x, 1e-6, None)

            def l2_bwd(y, rstd, dy):
                return l2_backward(y, rstd, dy.contiguous(), 1e-6)

            def softplus_bwd(dy, x):
                return softplus_backward(dy, x, 1, 20)

            def l2_meta(x):
                return torch.empty_like(x), torch.empty(
                    x.shape[:-1], device=x.device, dtype=torch.float32
                )

            implementations = (
                ("qwen35_gdn_l2_fwd", l2_fwd, l2_meta),
                ("qwen35_gdn_l2_bwd", l2_bwd, lambda y, rstd, dy: torch.empty_like(y)),
                ("qwen35_gdn_softplus", softplus, lambda x: torch.empty_like(x)),
                (
                    "qwen35_gdn_softplus_bwd",
                    softplus_bwd,
                    lambda dy, x: torch.empty_like(x),
                ),
            )
            for name, implementation, meta in implementations:
                library.impl(name, implementation, "PrivateUse1")
                library.impl(name, meta, "Meta")
            namespace = torch.ops.training_musa_adaptor
            l2_op = namespace.qwen35_gdn_l2_fwd.default
            l2_backward_op = namespace.qwen35_gdn_l2_bwd.default
            softplus_op = namespace.qwen35_gdn_softplus.default
            softplus_backward_op = namespace.qwen35_gdn_softplus_bwd.default

            def setup_l2(ctx, inputs, output):
                ctx.save_for_backward(*output)
                ctx.mark_non_differentiable(output[1])

            def backward_l2(ctx, dy, drstd):
                y, rstd = ctx.saved_tensors
                return l2_backward_op(y, rstd, dy)

            def setup_softplus(ctx, inputs, output):
                ctx.save_for_backward(inputs[0])

            def backward_softplus(ctx, dy):
                return softplus_backward_op(dy, ctx.saved_tensors[0])

            torch.library.register_autograd(
                l2_op, backward_l2, setup_context=setup_l2, lib=library
            )
            torch.library.register_autograd(
                softplus_op,
                backward_softplus,
                setup_context=setup_softplus,
                lib=library,
            )
        except BaseException:
            # Library owns all schemas, implementations and autograd handles.
            # Preserve a failed cleanup and forbid retry over partial ownership.
            try:
                library._destroy()
            except BaseException as cleanup_error:
                _NATIVE_LIBRARY = library
                # A cached traceback could retain the caller's training tensors.
                # The current call still propagates the original cleanup error.
                _NATIVE_CLEANUP_FAILURE = (
                    f"{type(cleanup_error).__name__}: {cleanup_error}"
                )[:2048]
                raise
            raise

        def normalize(x):
            return l2_op(x)[0]

        def decay(a_log, dt_bias, alpha, beta, promote_a_log, sigmoid=None):
            a = a_log.float() if promote_a_log else a_log
            return -a.exp() * softplus_op(alpha.float() + dt_bias), (
                beta.sigmoid() if sigmoid is None else sigmoid(beta)
            )

        _NATIVE_LIBRARY = library
        _NATIVE_HANDLES = handles
        _NATIVE_REGIONS = (normalize, decay)
        return _NATIVE_REGIONS


def _eligible(
    self,
    hidden,
    attention_mask,
    key_value_states,
    inference_context,
    attention_bias,
    packed_seq_params,
    sequence_len_offset,
    inference_params,
    kwargs,
):
    import torch

    if (
        type(hidden) is not torch.Tensor
        or hidden.device.type != "musa"
        or hidden.dtype != torch.bfloat16
        or hidden.ndim != 3
        or not all(hidden.shape)
        or not self.training
        or not torch.is_grad_enabled()
        or any(
            x is not None
            for x in (
                attention_mask,
                key_value_states,
                inference_context,
                attention_bias,
                packed_seq_params,
                sequence_len_offset,
                inference_params,
            )
        )
        # TransformerLayer passes these shared attention arguments to GDN as
        # well; the audited bridge forward never reads them. Preserve them
        # through the call but do not mistake them for packed/state metadata.
        or set(kwargs)
        - {"rotary_pos_emb", "rotary_pos_cos", "rotary_pos_sin", "rotary_pos_cos_sin"}
        or torch.compiler.is_compiling()
        or torch.jit.is_tracing()
    ):
        return False
    cfg = self.config
    if (
        cfg.context_parallel_size != 1
        # GDN's local shape/layout does not depend on expert sharding, but the
        # existing EP multi-step state audit has not passed. Keep EP/PP out of
        # the default compile path; disabling this patch leaves upstream intact.
        or getattr(cfg, "pipeline_model_parallel_size", 1) not in (None, 1)
        or getattr(cfg, "expert_model_parallel_size", 1) not in (None, 1)
        or cfg.fp8
        or cfg.fp8_param
        or self.key_head_dim not in (64, 128)
        or self.value_head_dim not in (64, 128)
        or self.num_key_heads <= 0
        or self.num_value_heads % self.num_key_heads
        or self.tp_size <= 0
        or self.num_key_heads % self.tp_size
        or self.activation not in ("silu", "swish")
        or hidden.shape[-1] != self.hidden_size
    ):
        return False
    musa = cast(Any, torch).musa
    with musa.device(hidden.device):
        if musa.is_current_stream_capturing():
            return False
    return all(
        type(t) is torch.nn.Parameter
        and t.device == hidden.device
        and t.dtype in (torch.float32, torch.bfloat16)
        for t in (self.A_log, self.dt_bias)
    )


def _rewrite(original, helper):
    try:
        lines, start = inspect.getsourcelines(original)
    except (OSError, TypeError):
        return None
    tree = ast.parse(textwrap.dedent("".join(lines)))
    definition = tree.body[0]
    if not isinstance(definition, ast.FunctionDef) or definition.decorator_list:
        return None
    prepare = ast.parse("""
qkv = qkv.view(qkv.shape[:-1] + (num_key_heads_per_device, qkv.shape[-1] // num_key_heads_per_device))
query, key, value = torch.split(qkv, [self.qk_dim // self.num_key_heads, self.qk_dim // self.num_key_heads, self.v_dim // self.num_key_heads], dim=-1)
query = query.reshape(batch, seq_len, -1, self.key_head_dim)
key = key.reshape(batch, seq_len, -1, self.key_head_dim)
value = value.reshape(batch, seq_len, -1, self.value_head_dim)
if self.use_qk_l2norm:
    query = l2norm(query.contiguous())
    key = l2norm(key.contiguous())
if self.num_value_heads // self.num_key_heads > 1:
    query = query.repeat_interleave(self.num_value_heads // self.num_key_heads, dim=2)
    key = key.repeat_interleave(self.num_value_heads // self.num_key_heads, dim=2)
query = query.contiguous()
key = key.contiguous()
value = value.contiguous()
gate = gate.contiguous()
beta = beta.contiguous()
alpha = alpha.contiguous()
""").body
    decay = ast.parse("""
g = -A_log_local_cp.exp() * F.softplus(alpha.float() + dt_bias_local_cp)
beta = beta.sigmoid()
""").body
    prepared = ast.parse("gate = gate.contiguous()").body
    combined = ast.parse(
        "query, key, value, g, beta = _tma_prepare_decay(qkv, A_log_local_cp, dt_bias_local_cp, alpha, beta)"
    ).body
    counts = [0, 0]

    class Rewrite(ast.NodeTransformer):
        def visit_Try(self, node):
            self.generic_visit(node)
            result = []
            i = 0
            while i < len(node.body):
                matched = False
                for index, (pattern, replacement) in enumerate(
                    ((prepare, prepared), (decay, combined))
                ):
                    chunk = node.body[i : i + len(pattern)]
                    if len(chunk) == len(pattern) and all(
                        ast.dump(a) == ast.dump(b)
                        for a, b in zip(chunk, pattern, strict=True)
                    ):
                        for n in replacement:
                            ast.copy_location(n, chunk[0])
                        result.extend(replacement)
                        i += len(pattern)
                        counts[index] += 1
                        matched = True
                        break
                if not matched:
                    result.append(node.body[i])
                    i += 1
            node.body = result
            return node

    definition = Rewrite().visit(definition)
    if counts != [1, 1]:
        return None
    ast.increment_lineno(tree, start - 1)
    outer = ast.parse("def bind(_tma_prepare_decay):\n    pass").body[0]
    assert isinstance(outer, ast.FunctionDef)
    outer.body = [
        definition,
        ast.Return(value=ast.Name(id=definition.name, ctx=ast.Load())),
    ]
    tree.body = [outer]
    ast.fix_missing_locations(tree)
    namespace: dict[str, Any] = {}
    exec(
        compile(tree, original.__code__.co_filename, "exec", dont_inherit=True),
        original.__globals__,
        namespace,
    )
    result = namespace["bind"](helper)
    if inspect.signature(result, follow_wrapped=False) != inspect.signature(
        original, follow_wrapped=False
    ):
        return None
    return functools.update_wrapper(result, original)


def replace_gdn(original: Any) -> Any:
    if (
        type(original) is not FunctionType
        or original.__module__ != _OWNER
        or original.__closure__
        or any(
            distribution_version(name) is None
            for name in ("torch", "torch-musa", "mcore-bridge", "fla-core")
        )
    ):
        return None
    compiler = native_compile()
    if compiler is None:
        return None
    native_l2 = original.__globals__.get("l2norm")
    if getattr(native_l2, "__module__", None) != "fla.modules.l2norm":
        return None
    handles = _native_handles(native_l2)
    if handles is None:
        return None
    from contextvars import ContextVar

    active: ContextVar[Any] = ContextVar("mcore_qwen35_gdn_helpers", default=None)
    bundles: dict[tuple, Any] = {}
    sigmoid = make_musa_sigmoid()

    def helper(qkv, a_log, dt_bias, alpha, beta):
        return active.get()(qkv, a_log, dt_bias, alpha, beta)

    modified = _rewrite(original, helper)
    if modified is None:
        return None

    @functools.wraps(original)
    def forward(
        self,
        hidden_states,
        attention_mask,
        key_value_states=None,
        inference_context=None,
        attention_bias=None,
        packed_seq_params=None,
        sequence_len_offset=None,
        *,
        inference_params=None,
        **kwargs,
    ):
        arguments = (
            self,
            hidden_states,
            attention_mask,
            key_value_states,
            inference_context,
            attention_bias,
            packed_seq_params,
            sequence_len_offset,
        )
        if not _eligible(
            self,
            hidden_states,
            attention_mask,
            key_value_states,
            inference_context,
            attention_bias,
            packed_seq_params,
            sequence_len_offset,
            inference_params,
            kwargs,
        ):
            return original(*arguments, inference_params=inference_params, **kwargs)
        import torch

        key = (
            tuple(hidden_states.shape),
            tuple(hidden_states.stride()),
            hidden_states.device,
            hidden_states.requires_grad,
            self.qk_dim,
            self.v_dim,
            self.key_head_dim,
            self.value_head_dim,
            self.tp_size,
            self.config.sequence_parallel,
            self.use_qk_l2norm,
            tuple((t.dtype, t.requires_grad) for t in (self.A_log, self.dt_bias)),
            torch.is_autocast_enabled("musa"),
            torch.get_autocast_dtype("musa"),
        )
        bundle = bundles.get(key)
        if bundle is None:
            if len(bundles) >= _MAX_SIGNATURES:
                return original(*arguments, inference_params=inference_params, **kwargs)
            l2, decay = _native_regions(handles)
            bundle = make_helpers(
                compiler,
                self.qk_dim // self.tp_size,
                self.v_dim // self.tp_size,
                self.key_head_dim,
                self.value_head_dim,
                self.config.layernorm_epsilon,
                layout="mcore",
                promote_a_log=False,
                normalize=l2 if self.use_qk_l2norm else None,
                include_norm=False,
                emulate_precision_casts=True,
                sigmoid=sigmoid,
                decay_function=decay,
                pair_l2=True,
            )[0]
            bundles[key] = bundle
        token = active.set(bundle)
        try:
            return modified(*arguments, inference_params=inference_params, **kwargs)
        finally:
            active.reset(token)

    if inspect.signature(forward, follow_wrapped=False) != inspect.signature(
        original, follow_wrapped=False
    ):
        return None
    return forward


PATCHES = (
    AttrPatch(
        id="mcore_bridge.qwen35.gdn.compile-helpers",
        target=f"{_OWNER}:GatedDeltaNet.forward",
        replace=replace_gdn,
        # GatedDeltaNet.forward's try-wrapped QKV/GQA/decay regions -- the
        # structure this AST rewrite needs -- exist exactly on v1.6.2..v1.6.5
        # (ast.Try count 1 vs 0 on v1.6.0/v1.6.1/v1.7.0/v1.7.1), so both
        # mcore-bridge bounds sit on verified structure lines: 1.6.2 = first
        # line with the try shape, <1.7 = its removal; a 1.7.x variant is a
        # known unimplemented gap. torch_musa <2.10.0: the 2.13 stack is not
        # re-verified for this compile path; fla-core audited at 0.5.2.
        version_gates=(
            "mcore-bridge >=1.6.2,<1.7",
            "megatron-core >=0.19,<0.20",
            "torch_musa >=2.9.0,<2.10.0",
            "fla-core >=0.5,<0.6",
        ),
        rationale="The bridge implements its own interleaved QKV, separate FLA L2/GQA and decay regions; compiling these can reduce launches while keeping its external GDN kernel and native compiled output norm. The audited scope is dense CP=1, PP=1, EP=1 training.",
        strategy="Compile the audited QKV/GQA/decay blocks together for dense MUSA BF16 CP=1, PP=1, EP=1 training. Preserve native FLA L2 and MUSA softplus forward/backward through lazy process-lifetime operator boundaries, including FLA backend dispatch and BF16 gradient boundaries. Keep native SP gather/scatter, linear-state cleanup, projections, packed/inference branches, GDN kernel, native compiled norm/hooks and return structure. Operator registrations contain no training tensors and survive uninstall for compiled-cache ownership; errors propagate without retry.",
        upstream="mcore-bridge model/modules/gated_delta_net.py forward; FLA 0.5.2 modules/l2norm.py; Core _GDNBase._apply_gated_norm jit_fuser. See QWEN35_GDN_COMPILE_2026-10-30.md for audit and development acceptance.",
        remove_when="Remove when native bridge fuses these regions or measured full-training performance does not justify this development path.",
    ),
)
