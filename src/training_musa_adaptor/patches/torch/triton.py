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


def replace_vendor_sglang_next_power(original: Any) -> Any:
    from ..._engine.compat import distribution_version

    # Missing metadata is not evidence for a known development snapshot.
    if distribution_version("sglang") != "0.0.0.dev13011+gfba6600cd.d20261017":
        return None
    return replace_sglang_next_power(original)


PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="triton.sglang.next-power-of-two.constexpr",
        target="sglang.srt.utils.common:next_power_of_2",
        replace=replace_sglang_next_power,
        rebind_prefixes=("triton",),
        version_gates=(
            "sglang >=0.5.5,<0.6",
            "triton_musa >=3.2,<3.3",
            "torch_musa >=2.7.1,<2.7.2",
        ),
        rationale="SGLang overwrites triton.next_power_of_2 with an int.bit_length helper that rejects tl.constexpr, breaking eager FLA KDA JIT compilation.",
        strategy="Unwrap only actual Triton constexpr arguments and call the captured host helper; preserve ordinary integer/error behavior and repair the proven triton module alias by identity. No source rewriting, global compiler bypass or kernel retry.",
        upstream="sglang/srt/utils/common.py helper and setattr(triton, next_power_of_2) identical in official v0.5.5/v0.5.6.post2/v0.5.7; local dff165e and Triton 3.2.0 runtime verified. Narrow gates retain the tested vendor stack.",
        remove_when="Remove when the installed SGLang helper accepts constexpr or stops overwriting Triton's helper; verify host edge cases, independent JIT, FLA KDA forward/backward and alias ownership on uninstall without this patch.",
    ),
    AttrPatch(
        id="triton.sglang.next-power-of-two.constexpr.vendor-20261017",
        target="sglang.srt.utils.common:next_power_of_2",
        replace=replace_vendor_sglang_next_power,
        rebind_prefixes=("triton",),
        version_gates=(
            "triton_musa >=3.2,<3.3",
            "torch_musa >=2.9.0,<2.10.0",
        ),
        rationale="The audited SGLang vendor snapshot still replaces Triton's helper with int.bit_length, which rejects constexpr arguments during eager JIT.",
        strategy="Reuse the constexpr-only argument adapter and identity-based Triton alias repair; require the exact known SGLang snapshot even when distribution metadata is absent. Keep the released 2.7 variant independent.",
        upstream="SGLang dff165e17615dcb60440e1dd063af859cb234ae8 and fba6600cdcfef10488e9cc77baec81936ecb7a81 have identical helper and setattr caller ASTs. IMAGE_VERSION_GATE_AUDIT_2026-10-19.md records the released-source audit and vendor import/alias validation.",
        remove_when="Remove after this vendor helper natively accepts constexpr or no longer overwrites Triton; verify host boundaries, eager JIT and owned alias restoration without the patch.",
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


_FLA_GDN_FP32_DOT_KERNELS = frozenset(
    (module, name)
    for module, name in _FLA_FP32_DOT_KERNELS
    if module
    in (
        "fla.ops.gated_delta_rule.wy_fast",
        "fla.ops.common.chunk_o",
        "fla.ops.common.chunk_delta_h",
    )
)

_FLA_GDN_213_FP32_DOT_KERNELS = _FLA_GDN_FP32_DOT_KERNELS | frozenset(
    (
        (
            # fla 0.5.2 moves the GDN chunk KKT solve into its own
            # chunk_fwd module; the 2.13 launch record shows it beside the
            # three common modules at BT=64, its A-matrix construction dots
            # take the TF32 default, and its explicit solve dots pass
            # SOLVE_TRIL_DOT_PRECISION, which is 'ieee' on MUSA.
            "fla.ops.gated_delta_rule.chunk_fwd",
            "chunk_gated_delta_rule_fwd_kkt_solve_kernel",
        ),
    )
)


def replace_fla_fp32_dot_launch(
    original: Any, *, kernel_names=_FLA_FP32_DOT_KERNELS
) -> Any:
    """Respect disabled MUSA TF32 in the audited FLA fp32 chunk kernels."""
    import os

    import torch

    from ..._engine.compat import distribution_version, module_source_contains

    if any(
        distribution_version(name) is None
        for name in ("triton-musa", "fla-core", "torch-musa")
    ):
        return None
    musa = getattr(torch, "musa", None)
    if musa is None:
        return None
    # torch_musa registers itself via torch._register_device_module mid-import,
    # and swift 4.6.1's torchada chain imports triton inside that window: the
    # 2.13 _full chain reaches torch.distributed.tensor -> torch._dynamo ->
    # triton before torch_musa.__init__ defines is_available, so the probe may
    # see a registered-but-partial torch.musa here. The registered module is
    # itself the backend-present evidence in that window.
    is_available = getattr(musa, "is_available", None)
    if is_available is not None and not is_available():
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
        if (function.__module__, function.__name__) not in kernel_names:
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
        operand: Any = values.get("q")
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


def replace_fla29_fp32_dot_launch(original: Any) -> Any:
    # The 2.9 evidence covers GDN/common kernels, not the KDA-specific variants.
    return replace_fla_fp32_dot_launch(original, kernel_names=_FLA_GDN_FP32_DOT_KERNELS)


def replace_fla213_fp32_dot_launch(original: Any) -> Any:
    # The 2.13 evidence covers the GDN/common kernels plus the 0.5.2 KKT
    # solve module; KDA-specific variants stay out.
    return replace_fla_fp32_dot_launch(
        original, kernel_names=_FLA_GDN_213_FP32_DOT_KERNELS
    )


PATCHES += (
    AttrPatch(
        id="triton.fla.fp32-chunk-ieee",
        target="triton.runtime.jit:JITFunction.run",
        replace=replace_fla_fp32_dot_launch,
        version_gates=(
            "triton_musa >=3.2,<3.3",
            "fla-core >=0.5,<0.6",
            "torch_musa >=2.7.1,<2.7.2",
        ),
        rationale="With MUSA TF32 disabled, the Triton 3.2 frontend still selects TF32 for default tl.dot in FLA's fp32 chunk W/state/output kernels. Qwen4 and GLM5 Next cached/full differ from independent recurrent reference despite identical GDN inputs.",
        strategy="For an explicit list of fourteen FLA forward/backward kernels only, with BT=64, when the q/k operand is plain MUSA float32 and mudnn.allow_tf32 is false, add IEEE-only allowed precision and IEEE default launch options. Preserve explicit launch/global Triton precision choices, other kernels/devices/dtypes and all tensor arguments; options distinguish the JIT cache, without global environment or compiler mutation.",
        upstream="Installed fla-core 0.5.2 kernel/caller sources match official release; compared to 0.5.1. Triton 3.2.0 MUSA dot frontend and JIT option/cache contract audited per the GDN stage evidence; KDA W/U, output and backward call chains audited against official 0.5.1/0.5.2 archives per the KDA precision record.",
        remove_when="Remove when native FLA/MUSA fp32 dots honor IEEE precision with TF32 disabled; verify chunk/recurrent outputs and states, gradients, precision toggling/cache and original cached-forward nodes without this patch.",
    ),
    AttrPatch(
        id="triton.fla.fp32-chunk-ieee.torch29",
        target="triton.runtime.jit:JITFunction.run",
        replace=replace_fla29_fp32_dot_launch,
        version_gates=(
            "triton_musa >=3.2,<3.3",
            "fla-core >=0.5,<0.6",
            "torch_musa >=2.9.0,<2.10.0",
        ),
        rationale="On MUSA 2.9, FP32 Qwen3-Next cached single-token and chunk continuation disagree when Triton's default dot still chooses TF32 despite mudnn.allow_tf32=False.",
        strategy="Reuse the audited precision launch contract for eight GDN/common kernels only, BT=64 and plain MUSA FP32 q/k with TF32 disabled. Set both IEEE compile options, preserve explicit launch/environment choices, original tensors and cache specialization. The older 2.7 variant and KDA-specific scope stay unchanged.",
        upstream="FLA GDN/common files exactly match official fla-core 0.5.2 and differ from 0.5.1. Current Triton JIT/core match the earlier audited 3.2 vendor sources; current MTGPU compiler options/parser/hash were rechecked. torch_musa mudnn policy API is identical in v2.7.1/v2.9.0/v2.9.1. Hardware evidence is the 2.9.0.post1 stack; <2.10 is an unverified conservative boundary, not a proven incompatibility.",
        remove_when="Remove after native FP32 GDN chunk/recurrent outputs, final states and gradients honor disabled TF32 and pass precision/cache toggling plus Qwen3-Next continuation without this wrapper.",
    ),
)

PATCHES += (
    AttrPatch(
        id="triton.fla.fp32-chunk-ieee.torch213",
        target="triton.runtime.jit:JITFunction.run",
        replace=replace_fla213_fp32_dot_launch,
        version_gates=(
            "triton_musa >=3.2,<3.3",
            "fla-core >=0.5,<0.6",
            "torch_musa >=2.13,<2.14",
        ),
        rationale=(
            "On the 2.13 mirror stack, Qwen3-Next GDN chunked outputs and "
            "states still miss the test's rtol=1e-4 tolerance against the "
            "recurrent reference (up to ~8e-4) when default tl.dot keeps "
            "selecting TF32 while TMA's mirrored install leaves "
            "mudnn.allow_tf32=False."
        ),
        strategy=(
            "Reuse the audited precision launch contract for the eight "
            "GDN/common kernels plus fla 0.5.2's chunk KKT solve kernel "
            "(nine kernels), BT=64 and plain MUSA FP32 q/k with TF32 "
            "disabled. Set both IEEE compile options, preserve explicit "
            "launch/environment choices, original tensors and cache "
            "specialization. The 2.7/2.9 variants and the KDA-specific "
            "scope stay unchanged."
        ),
        upstream=(
            "The nine (module, kernel) pairs were verified present on the "
            "installed fla-core 0.5.2 via importlib, and the 2.13 launch "
            "record (/tmp/tma-upstream-1202/logs/gdn_probe6_*.log) shows "
            "every one launched with BT=64; the test's chunk_size=4 is "
            "filtered away by the Hub decorator's kwarg filter, so fla's "
            "default BT applies. The KKT solve kernel's A-matrix "
            "construction dots pass no explicit input_precision while its "
            "triangular-solve dots pass SOLVE_TRIL_DOT_PRECISION, which is "
            "'ieee' on MUSA because fla's IS_TF32_SUPPORTED is false there, "
            "so the injected ('ieee',) allowed set stays compatible with "
            "the explicit dots. Triton 3.2.0 MUSA semantic.py asserts "
            "explicit input_precision against allowed_dot_input_precisions "
            "and otherwise uses default_dot_input_precision; the MTGPU "
            "compiler defaults are default='tf32', "
            "allowed=('tf32', 'tf32x3', 'ieee'). Hardware evidence is the "
            "2.13.0.post1 mirror stack: the gdn_probe6 IEEE regime passes "
            "all twelve chunk-vs-recurrent assert_close verdicts at ~1e-7 "
            "where the base regime fails them; <2.14 is an unverified "
            "conservative boundary, not a proven incompatibility."
        ),
        remove_when=(
            "Remove after native FP32 GDN chunk/recurrent outputs, final "
            "states and gradients honor disabled TF32 on the 2.13 mirror "
            "stack and pass precision/cache toggling plus the Qwen3-Next "
            "chunk-vs-recurrent comparison without this wrapper."
        ),
    ),
)
