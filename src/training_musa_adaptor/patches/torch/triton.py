"""Eager Triton constexpr compatibility and scoped FLA fp32 dot precision."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def replace_sglang_next_power(original: Any) -> Any:
    import torch

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available() or torch.version.cuda is not None:
        return None
    from triton.language import constexpr

    @functools.wraps(original)
    def next_power_of_2(n):
        # SGLang's ordinary Python helper uses int.bit_length. The Triton
        # frontend passes a constexpr wrapper here, not a runtime tensor.
        return original(n.value if isinstance(n, constexpr) else n)

    return next_power_of_2


PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="triton.sglang.next-power-of-two.constexpr",
        target="sglang.srt.utils.common:next_power_of_2",
        replace=replace_sglang_next_power,
        rebind_prefixes=("triton",),
        version_gates=(
            "sglang ==0.5.6.post2",
            "triton ==3.2.0",
            "torch_musa >=2.7.1,<2.10",
        ),
        rationale="SGLang overwrites triton.next_power_of_2 with an int.bit_length helper that rejects tl.constexpr, breaking eager FLA KDA JIT compilation.",
        strategy="Unwrap only actual Triton constexpr arguments and call the captured host helper; preserve ordinary integer/error behavior and repair the proven triton module alias by identity. No source rewriting, global compiler bypass or kernel retry.",
        upstream="sglang/srt/utils/common.py helper and setattr(triton, next_power_of_2) identical in official v0.5.5/v0.5.6.post2/v0.5.7; local dff165e and Triton 3.2.0 runtime verified. Narrow gates retain the tested vendor stack.",
        remove_when="Remove when the installed SGLang helper accepts constexpr or stops overwriting Triton's helper; verify host edge cases, independent JIT, FLA KDA forward/backward and alias ownership on uninstall without this patch.",
    ),
)


_FLA_FP32_DOT_KERNELS = frozenset(
    (module, name)
    for module, names in (
        (
            "fla.ops.gated_delta_rule.wy_fast",
            ("recompute_w_u_fwd_kernel", "prepare_wy_repr_bwd_kernel"),
        ),
        (
            "fla.ops.common.chunk_o",
            (
                "chunk_fwd_kernel_o",
                "chunk_bwd_kernel_dqkwg",
                "chunk_bwd_kernel_dv",
                "chunk_bwd_kernel_dv_local",
            ),
        ),
        (
            "fla.ops.kda.wy_fast",
            ("recompute_w_u_fwd_kda_kernel",),
        ),
        (
            "fla.ops.kda.chunk_bwd",
            (
                "chunk_kda_bwd_kernel_dAv",
                "chunk_kda_bwd_kernel_wy_dqkg_fused",
            ),
        ),
        ("fla.ops.gla.chunk", ("chunk_gla_fwd_kernel_o",)),
        (
            "fla.ops.kda.chunk_intra",
            ("chunk_kda_fwd_kernel_inter_solve_fused", "chunk_kda_bwd_kernel_intra"),
        ),
        (
            "fla.ops.common.chunk_delta_h",
            (
                "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
                "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64",
            ),
        ),
    )
    for name in names
)


def replace_fla_fp32_dot_launch(original: Any) -> Any:
    """Respect disabled MUSA TF32 in the audited FLA fp32 chunk kernels."""
    import os

    import torch

    from ..._engine.compat import distribution_version, module_source_contains

    if any(
        distribution_version(name) is None
        for name in ("triton", "fla-core", "torch-musa")
    ):
        return None
    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    # An explicit Triton precision choice owns the policy. Freeze the decision
    # at installation rather than polling configuration on every kernel call.
    if os.environ.get("TRITON_F32_DEFAULT") is not None:
        return None
    if (
        module_source_contains(
            "triton.backends.mtgpu.compiler",
            "allowed_dot_input_precisions",
            "default_dot_input_precision",
        )
        is not True
    ):
        return None

    @functools.wraps(original)
    def run(self, *args, grid, warmup, **kwargs):
        kwargs = dict(kwargs, grid=grid, warmup=warmup)
        function = self.fn
        if (function.__module__, function.__name__) not in _FLA_FP32_DOT_KERNELS:
            return original(self, *args, **kwargs)
        if (
            "allowed_dot_input_precisions" in kwargs
            or "default_dot_input_precision" in kwargs
        ):
            return original(self, *args, **kwargs)
        mudnn = getattr(torch.backends, "mudnn", None)
        if mudnn is None or mudnn.allow_tf32:
            return original(self, *args, **kwargs)
        values = dict(zip(self.arg_names, args, strict=False))
        values.update(kwargs)
        if values.get("BT") != 64:
            return original(self, *args, **kwargs)
        operand = values.get("q")
        # KDA W/U recomputation omits q when it need not store gated queries.
        if operand is None:
            operand = values.get("k")
        if (
            type(operand) is not torch.Tensor
            or operand.device.type != "musa"
            or operand.dtype != torch.float32
        ):
            return original(self, *args, **kwargs)
        # tl.dot in this Triton frontend chooses TF32 from the allowed set
        # before consulting the backend default. Set both compile options.
        # They are excess launch kwargs and therefore part of the JIT cache
        # key; IEEE and native TF32 executions cannot reuse one specialization.
        kwargs = {
            **kwargs,
            "allowed_dot_input_precisions": ("ieee",),
            "default_dot_input_precision": "ieee",
        }
        return original(self, *args, **kwargs)

    return run


PATCHES += (
    AttrPatch(
        id="triton.fla.fp32-chunk-ieee",
        target="triton.runtime.jit:JITFunction.run",
        replace=replace_fla_fp32_dot_launch,
        version_gates=(
            "triton ==3.2.0",
            "fla-core ==0.5.2",
            "torch_musa >=2.7.1,<2.10",
        ),
        rationale="With MUSA TF32 disabled, the Triton 3.2 frontend still selects TF32 for default tl.dot in FLA's fp32 chunk W/state/output kernels. Qwen4 and GLM5 Next cached/full differ from independent recurrent reference despite identical GDN inputs.",
        strategy="For an explicit list of fourteen FLA forward/backward kernels only, with BT=64, when the q/k operand is plain MUSA float32 and mudnn.allow_tf32 is false, add IEEE-only allowed precision and IEEE default launch options. Preserve explicit launch/global Triton precision choices, other kernels/devices/dtypes and all tensor arguments; options distinguish the JIT cache, without global environment or compiler mutation.",
        upstream="Installed fla-core 0.5.2 kernel/caller sources match official release; compared to 0.5.1. Triton 3.2.0 MUSA dot frontend and JIT option/cache contract audited in 2026-10-08 GDN stage evidence; KDA W/U, output and backward call chains audited against official 0.5.1/0.5.2 archives in the 2026-10-10 KDA precision record.",
        remove_when="Remove when native FLA/MUSA fp32 dots honor IEEE precision with TF32 disabled; verify chunk/recurrent outputs and states, gradients, precision toggling/cache and original cached-forward nodes without this patch.",
    ),
)
