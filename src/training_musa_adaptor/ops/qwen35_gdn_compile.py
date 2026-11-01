"""Tensor-only regions shared by the audited Qwen3.5 GDN integrations.

Architecture constants are closed over by make_helpers. No model, training
input or output is retained by our cache; kernel/compile errors propagate.
"""

from __future__ import annotations

import functools
from types import FunctionType


def compute_g_and_beta(a_log, dt_bias, alpha, beta, promote_a_log, sigmoid=None):
    import torch.nn.functional as F

    decay = a_log.float() if promote_a_log else a_log
    return -decay.exp() * F.softplus(alpha.float() + dt_bias), (
        beta.sigmoid() if sigmoid is None else sigmoid(beta)
    )


def make_musa_sigmoid():
    """Match audited MUSA sigmoid backward's intermediate dtype rounding."""
    import torch

    class Sigmoid(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            output = value.sigmoid()
            ctx.save_for_backward(output)
            return output

        @staticmethod
        def backward(ctx, grad):
            (output,) = ctx.saved_tensors
            # MUSA eager matches grad * y * (1-y), rounding each low-precision
            # intermediate; ATen's generic fp32 decomposition differs here.
            return (grad * output) * (1 - output)

    return Sigmoid.apply


def prepare_qkv_for_gdn(
    mixed, key_dim, value_dim, head_k, head_v, layout, normalize=None, pair_l2=False
):
    import torch

    batch, length = mixed.shape[:2]
    if layout == "hf":
        query, key, value = torch.split(mixed, [key_dim, key_dim, value_dim], dim=-1)
    else:
        heads_k = key_dim // head_k
        grouped = mixed.reshape(batch, length, heads_k, -1)
        query, key, value = torch.split(
            grouped, [head_k, head_k, value_dim // heads_k], dim=-1
        )
    query = query.reshape(batch, length, -1, head_k)
    key = key.reshape(batch, length, -1, head_k)
    value = value.reshape(batch, length, -1, head_v)
    if normalize is not None:
        if pair_l2:
            # Native FLA normalizes each row independently. Batch Q/K together
            # to retain its arithmetic with one dispatcher/kernel invocation.
            query, key = normalize(torch.cat((query, key), dim=0)).chunk(2, dim=0)
        else:
            query = normalize(query.contiguous())
            key = normalize(key.contiguous())
    ratio = (value_dim // head_v) // (key_dim // head_k)
    if ratio > 1:
        query = query.repeat_interleave(ratio, dim=2)
        key = key.repeat_interleave(ratio, dim=2)
    if layout == "mcore":
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    return query, key, value


def apply_gated_rmsnorm(x, gate, weight, epsilon, flavor):
    import torch
    import torch.nn.functional as F

    dtype = x.dtype
    xf = x.float()
    normalized = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + epsilon)
    if flavor == "hf":
        normalized = weight * normalized.to(dtype)
    else:
        normalized = (normalized * weight.float()).to(dtype)
    return (normalized * F.silu(gate.float())).to(dtype)


def native_compile():
    import torch

    candidate = torch.compile
    if (
        type(candidate) is not FunctionType
        or candidate.__module__ != "torch"
        or candidate.__name__ != "compile"
        or candidate.__code__.co_filename != torch.__file__
    ):
        return None
    return candidate


def make_helpers(
    compile_function,
    key_dim,
    value_dim,
    head_k,
    head_v,
    epsilon,
    layout="hf",
    promote_a_log=True,
    norm_flavor="hf",
    normalize=None,
    include_norm=True,
    emulate_precision_casts=False,
    sigmoid=None,
    pair_l2=False,
    decay_function=None,
):
    decay_function = compute_g_and_beta if decay_function is None else decay_function

    def prepare_decay(mixed, a_log, dt_bias, alpha, beta):
        query, key, value = prepare_qkv_for_gdn(
            mixed, key_dim, value_dim, head_k, head_v, layout, normalize, pair_l2
        )
        g, beta = decay_function(a_log, dt_bias, alpha, beta, promote_a_log, sigmoid)
        return query, key, value, g, beta

    def norm(x, gate, weight):
        return apply_gated_rmsnorm(x, gate, weight, epsilon, norm_flavor)

    # Distinct bounded bundles need independent Dynamo code caches. Reusing
    # the closure's code object across architectures hits the global recompile
    # limit even though each bundle intentionally supports one signature.
    def compile_one(function):
        local = FunctionType(
            function.__code__.replace(),
            function.__globals__,
            function.__name__,
            function.__defaults__,
            function.__closure__,
        )
        functools.update_wrapper(local, function)
        options = {"triton.cudagraphs": False}
        if emulate_precision_casts:
            options["emulate_precision_casts"] = True
        compiled = compile_function(
            local, fullgraph=True, dynamic=False, options=options
        )
        signature = None

        def run(*args):
            nonlocal signature
            current = tuple(
                (
                    type(t),
                    tuple(t.shape),
                    tuple(t.stride()),
                    t.dtype,
                    t.device,
                    t.requires_grad,
                )
                for t in args
            )
            if signature is None:
                signature = current
            elif current != signature:
                # A hook changed a region's tensor signature: use its eager
                # implementation before compilation, not as an error retry.
                return function(*args)
            return compiled(*args)

        return run

    functions = (prepare_decay, norm) if include_norm else (prepare_decay,)
    return tuple(compile_one(function) for function in functions)
