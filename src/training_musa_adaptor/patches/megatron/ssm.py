"""Megatron Core GDN patch: TileLang dispatch of the chunked gated delta rule.

The dispatcher lives in ``ops/gated_delta_rule.py`` (shared with the
mcore-bridge call site).  Disable with
``TRAINING_MUSA_ADAPTOR_DISABLE=megatron.ssm.gated-delta-rule.tilelang``.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch, compat
from ...backends import musa_available
from ...ops.gated_delta_rule import make_tilelang_dispatcher

__all__ = ["PATCHES"]

_CORE_GDN = "megatron.core.ssm.gated_delta_net"


def _replace(original: Any) -> Any:
    return make_tilelang_dispatcher(original)


def _causal_conv1d_min_version(original):
    @functools.wraps(original)
    def available(version, check_equality=True):
        try:
            return original(version, check_equality=check_equality)
        except ModuleNotFoundError as exc:
            if exc.name != "causal_conv1d":
                raise
            return False

    return available


def _gdp_prefill_tile(original):
    """Use the S5000 output tile for the verified packed and dense GDP geometries."""
    if not musa_available():
        return None
    from copy import copy

    import torch
    from triton.runtime.autotuner import Autotuner, Heuristics

    if type(original) is not Heuristics or type(original.fn) is not Autotuner:
        return None
    tuner = original.fn
    configs = [
        cfg
        for cfg in tuner.configs
        if cfg.kwargs == {"BK": 64, "BV": 64}
        and cfg.num_warps == 4
        and cfg.num_stages == 2
    ]
    if len(configs) != 1:
        return None
    # A single-config tuner uses the original JIT code and heuristics. Isolate
    # its cache and selected configuration from any other shape or device.
    stable = copy(tuner)
    stable.configs = configs
    stable.cache = {}

    locked_vendor = (
        compat.distribution_version("torch-musa") is not None
        and not compat.check_version_gate("torch_musa >=2.9,<2.14")[0]
    )

    class PrefillTile(Heuristics):
        def run(self, *args, **kwargs):
            params = dict(zip(self.arg_names, args, strict=False))
            params.update(kwargs)
            q = params.get("q")
            packed = params.get("cu_seqlens") is not None
            heads = params.get("H")
            width = (params.get("K"), params.get("V"))
            substeps = params.get("num_householder")
            supported = (packed and width == (64, 64) and substeps == 2) or (
                locked_vendor
                and (
                    (not packed and width == (16, 64) and heads == 4 and substeps == 3)
                    or (
                        width == (16, 16)
                        and (heads, substeps, packed)
                        in ((2, 3, True), (4, 3, True), (4, 3, False), (16, 2, False))
                    )
                )
            )
            if (
                supported
                and q is not None
                and type(q) is torch.Tensor
                and q.device.type == "musa"
                and q.dtype == torch.bfloat16
                and params.get("g") is not None
                and params.get("BT") == 64
                and torch.musa.get_device_capability(q.device) == (3, 1)
            ):
                return super().run(*args, **kwargs)
            return original.run(*args, **kwargs)

    return PrefillTile(stable, original.arg_names, original.values)


def _dense_dqkwg_tile(original):
    """Select the native gradient tile for the measured K16 BF16 delta-rule layouts."""
    if not musa_available():
        return None
    from copy import copy

    import torch
    from fla.ops.utils.cache import CachedAutotuner
    from triton.runtime.autotuner import Heuristics

    if type(original) is not Heuristics or type(original.fn) is not CachedAutotuner:
        return None
    tuner = original.fn
    configs = [
        cfg
        for cfg in tuner.configs
        if cfg.kwargs == {} and cfg.num_warps == 4 and cfg.num_stages == 2
    ]
    if len(configs) != 1:
        return None
    fixed = copy(tuner)
    fixed.configs = configs
    fixed.cache = {}

    class DenseGradientTile(Heuristics):
        def run(self, *args, **kwargs):
            p = dict(zip(self.arg_names, args, strict=False))
            p.update(kwargs)
            query = p.get("q")
            if (
                query is not None
                and type(query) is torch.Tensor
                and query.device.type == "musa"
                and query.dtype == torch.bfloat16
                and (p.get("BT"), p.get("BK"), p.get("K")) == (64, 16, 16)
                and p.get("H") == p.get("HV")
                and p.get("V") == p.get("BV")
                and (p.get("H"), p.get("V"), p.get("cu_seqlens") is not None)
                in (
                    (4, 64, False),
                    (2, 16, True),
                    (4, 16, True),
                    (4, 16, False),
                    (16, 16, False),
                )
                and p.get("g") is not None
                and p.get("g_gamma") is None
                and p.get("dw") is not None
                and p.get("STATE_V_FIRST") is False
                and torch.musa.get_device_capability(query.device) == (3, 1)
            ):
                return super().run(*args, **kwargs)
            return original.run(*args, **kwargs)

    return DenseGradientTile(fixed, original.arg_names, original.values)


_GDN_STATE_KERNELS = {
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64": (
        "forward",
        "5f86d08d87a58d58d1ceab640b7fea78b180afdeb3e53ac5efdaf33cd7ab1731",
    ),
    "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64": (
        "backward",
        "2860e059a0ac0c9019a48413258b676a78065990b310c1c7a8e526a18ef4d81c",
    ),
}


def _gdn_wide_state_tile(original):
    """Use the tested FLA launch configuration for dense 256-wide S5000 states."""
    if not musa_available():
        return None
    from copy import copy

    import torch
    from fla.ops.utils.cache import CachedAutotuner
    from triton.runtime.autotuner import Heuristics

    if type(original) is not Heuristics or type(original.fn) is not CachedAutotuner:
        return None
    tuner = original.fn
    native = tuner.fn.fn
    metadata = _GDN_STATE_KERNELS.get(native.__name__)
    if metadata is None:
        return None
    direction, digest = metadata
    stages = (2,) if direction == "forward" else (2, 1)
    config = next(
        (
            cfg
            for stage in stages
            for cfg in tuner.configs
            if cfg.kwargs == {"BV": 32}
            and cfg.num_warps == 4
            and cfg.num_stages == stage
        ),
        None,
    )
    if config is None:
        return None
    fixed = copy(tuner)
    fixed.configs = [config]
    fixed.cache = {}

    class WideStateTile(Heuristics):
        def run(self, *args, **kwargs):
            params = dict(zip(self.arg_names, args, strict=False))
            params.update(kwargs)
            key = params.get("k")
            if (
                key is not None
                and type(key) is torch.Tensor
                and key.device.type == "musa"
                and key.dtype in (torch.bfloat16, torch.float16)
                and params.get("K") == params.get("V") == 256
                and params.get("H") in (1, 4)
                and params.get("HV") == 4
                and params.get("BT") == 64
                and params.get("g") is not None
                and not params.get("STATE_V_FIRST")
                and all(
                    params.get(name) is None
                    for name in ("cu_seqlens", "gk", "h0", "ht", "dh0", "dht")
                )
                and torch.musa.get_device_capability(key.device) == (3, 1)
            ):
                return super().run(*args, **kwargs)
            return original.run(*args, **kwargs)

    return WideStateTile(fixed, original.arg_names, original.values)


def _target_row_chunk_scan(kernel):
    from copy import copy

    source = getattr(kernel.fn, "src", None)
    branch = "if HAS_TARGET_ROWS:\n        # Each fixed window starts from its indexed cached state."
    if not isinstance(source, str) or source.count(branch) != 1:
        return None
    import triton

    fixed = triton.jit(kernel.fn.fn)
    if fixed.src != source:
        return None
    # The previous chunk is irrelevant for a decode row. This lane reads its
    # own cached state. Give Triton a defined sequence ID on this branch too.
    fixed.src = source.replace(branch, branch + "\n        seq_idx_prev = seq_idx")
    cached = None

    def launch(grid, kwargs):
        nonlocal cached
        # Core pins and unpins the original autotuner by replacing its configs
        # list. Keep its live tile selection on each decode invocation.
        configs = kernel.configs
        target = cached
        if target is None or target.configs is not configs:
            target = copy(kernel)
            target.fn = fixed
            target.configs = configs
            target.cache = {}
            cached = target
        return target[grid](**kwargs)

    return launch


def _mamba_chunk_scan(original):
    """Preserve the native state selection in the S5000 Triton specializations."""
    if not musa_available():
        return None
    from types import FunctionType

    import torch

    kernel = original.__globals__["_chunk_scan_fwd_kernel"]
    target_kernel = _target_row_chunk_scan(kernel)

    class InitialStateLaunch:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def run(**kwargs):
                states = kwargs["states_ptr"]
                if (
                    target_kernel is not None
                    and kwargs["HAS_TARGET_ROWS"]
                    and kwargs["HAS_INITSTATES"]
                    and states.device.type == "musa"
                    and torch.musa.get_device_capability(states.device) == (3, 1)
                ):
                    return target_kernel(grid, kwargs)
                if (
                    kwargs["initstates_ptr"] is None
                    and not kwargs["HAS_INITSTATES"]
                    and not kwargs["HAS_TARGET_ROWS"]
                    and states.device.type == "musa"
                    and torch.musa.get_device_capability(states.device) == (3, 1)
                ):
                    # The launcher already encoded absence in HAS_INITSTATES.
                    # The compiled runtime branch still needs a typed pointer.
                    kwargs["initstates_ptr"] = states
                return launch(**kwargs)

            return run

    local = FunctionType(
        original.__code__,
        {**original.__globals__, "_chunk_scan_fwd_kernel": InitialStateLaunch()},
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    return functools.update_wrapper(local, original)


def _chunk_decay_grad(x, dt, dA_cumsum, dout, cb):
    """Differentiate the strictly causal decay within each SSD chunk."""
    import torch

    batch, length, heads, _ = x.shape
    _, _, chunks, chunk_size = dt.shape
    groups = cb.shape[2]
    grad = torch.zeros_like(dt, dtype=torch.float32)
    # Bound the temporary H x chunk_size x chunk_size products per launch.
    heads_per_tile = max(1, (1 << 19) // chunk_size**2)
    for sequence in range(batch):
        for chunk in range(chunks):
            start = chunk * chunk_size
            stop = min(start + chunk_size, length)
            count = stop - start
            if count < 2:
                continue
            positions = torch.arange(count, device=x.device)
            causal = positions[:, None] > positions[None, :]
            for first in range(0, heads, heads_per_tile):
                limit = min(first + heads_per_tile, heads)
                tile = slice(first, limit)
                inputs = x[sequence, start:stop, tile].transpose(0, 1).float()
                cotangent = dout[sequence, start:stop, tile].transpose(0, 1).float()
                dot = torch.bmm(cotangent, inputs.transpose(1, 2))
                decay = dA_cumsum[sequence, tile, chunk, :count]
                weights = (decay[:, :, None] - decay[:, None, :]).clamp_max(0).exp()
                group = torch.arange(first, limit, device=x.device) // (heads // groups)
                pairs = (
                    dot
                    * dt[sequence, tile, chunk, None, :count]
                    * cb[sequence, chunk, group, :count, :count]
                    * weights
                )
                # An input at n contributes to a decay at k exactly when n < k <= m.
                prefix = torch.where(causal, pairs, 0.0).cumsum(-1)
                grad[sequence, tile, chunk, 1:count] = torch.where(
                    causal, prefix, 0.0
                ).sum(1)[:, :-1]
    return grad


def _mamba_training_decay(original):
    if not musa_available():
        return None
    import torch

    @functools.wraps(original)
    def backward(x, dt, dA_cumsum, dout, cb):
        if (
            type(x) is torch.Tensor
            and x.device.type == "musa"
            and x.dtype in (torch.bfloat16, torch.float32)
            and x.ndim == 4
            and all(
                type(t) is torch.Tensor
                and t.device == x.device
                and t.layout == torch.strided
                for t in (dt, dA_cumsum, dout, cb)
            )
            and x.layout == torch.strided
            and dout.shape == x.shape
            and dout.dtype == x.dtype
            and dt.dtype == dA_cumsum.dtype == cb.dtype == torch.float32
            and dt.ndim == 4
            and dA_cumsum.shape == dt.shape
            and cb.ndim == 5
            and cb.shape[2] > 0
            and x.shape[2] > 0
            and x.shape[2] % cb.shape[2] == 0
            and dt.shape[:2] == (x.shape[0], x.shape[2])
            and dt.shape[-1] in (64, 128)
            and dt.shape[2] == (x.shape[1] + dt.shape[-1] - 1) // dt.shape[-1]
            and cb.shape
            == (x.shape[0], dt.shape[2], cb.shape[2], dt.shape[-1], dt.shape[-1])
            and torch.musa.get_device_capability(x.device) == (3, 1)
        ):
            with torch.autocast("musa", enabled=False):
                return _chunk_decay_grad(x, dt, dA_cumsum, dout, cb)
        return original(x, dt, dA_cumsum, dout, cb)

    return backward


def _gdp_state_pointers(original):
    if not musa_available():
        return None
    from triton.runtime.autotuner import Heuristics

    if type(original) is not Heuristics:
        return None

    class StatePointerHeuristics(Heuristics):
        def run(self, *args, **kwargs):
            # The reviewed Core launcher passes kernel operands by keyword.
            q = kwargs.get("q")
            states = ("h0", "ht", "intermediate_states")
            if (
                args
                or getattr(getattr(q, "device", None), "type", None) != "musa"
                or not {"o", *states}.issubset(kwargs)
                or all(kwargs[name] is not None for name in states)
            ):
                return original.run(*args, **kwargs)
            # Preserve the upstream feature flags *before* giving missing pointers
            # a tensor type. Triton 3.2 MUSA type-checks even a disabled branch
            # when the constexpr is combined with the dynamic slot predicate.
            for name, heuristic in self.values.items():
                kwargs[name] = heuristic(kwargs)
            for name in states:
                if kwargs[name] is None:
                    kwargs[name] = kwargs["o"]
            return self.fn.run(**kwargs)

    return StatePointerHeuristics(original.fn, original.arg_names, original.values)


PATCHES = (
    AttrPatch(
        id="megatron.ssm.gated-delta-rule.tilelang",
        target=f"{_CORE_GDN}:chunk_gated_delta_rule",
        rebind_prefixes=("megatron",),
        # megatron/core/ssm/gated_delta_net.py:chunk_gated_delta_rule exists
        # from core_v0.16.0. core_v0.19.0 turns it into a package whose
        # __init__ re-exports the same flash-linear-attention binding; the
        # package surface, common.py's FLA import and gdn.py's
        # `self.gated_delta_rule = chunk_gated_delta_rule` binding are
        # unchanged through core_v0.19.2 / core_v0.20.0 / core_v0.20.1
        # (newest tag; installed copy digest == checkout), and 0.20.x still
        # defaults gdn_kernel_backend to "fla" with the training-path call
        # form (q/k/v/g/beta + initial_state/output_final_state/
        # use_qk_l2norm_in_kernel/cu_seqlens) inside the dispatcher envelope.
        # <0.21 is a conservative re-check bound: no core_v0.21 tag exists.
        version_gates=("megatron-core >=0.16,<0.21",),
        replace=_replace,
        rationale=(
            "Megatron's GatedDeltaNet computes the chunked gated delta rule with "
            "flash-linear-attention's Triton kernels. On MUSA that Triton path is "
            "the slowest part of Qwen3.5-style hybrid models (24 of 32 layers are "
            "GDN): torch-musa-op-extension' TileLang implementation of the identical "
            "operator, signature and [B,T,H,D] layout measures 8-10x end to end "
            "against fla 0.5.2 on MTT S5000 (torch_musa_op_extension GDN benchmark)."
        ),
        strategy=(
            "Wrap Megatron's own FLA binding, not the fla package: calls whose "
            "tensors, dtypes and shapes the TileLang kernels document as "
            "supported (MUSA, bf16 q/k/v/beta, fp32 g, gdn_dense_supported / "
            "gdn_varlen_supported) are dispatched to "
            "torch_musa_op_extension.attention.gated_delta_net (tilelang backend), which "
            "handles chunk padding, GVA head expansion and autograd itself. "
            "Every other call -- CPU/CUDA tensors, fp16/fp32 activations, short "
            "sequences, fla-only keywords such as use_beta_sigmoid_in_kernel or "
            "cp_context -- is forwarded to FLA with the arguments untouched, so "
            "FLA stays the correctness reference and the fallback. The dispatch "
            "checks shapes per call from tensor metadata only; packed calls "
            "read cu_seqlens once (small sync) to validate the per-sequence "
            "two-chunk precondition. The TileLang kernels JIT-compile on first "
            "use per head count and dense/unpadded specialization (minutes, "
            "cached in ~/.tilelang); on multi-rank runs pre-warm the cache once "
            "in a single process for the intended shapes before workers start; "
            "every rank compiling the "
            "same kernels into the shared cache concurrently has crashed runs "
            "(device error / SIGABRT). The TileLang stack is version-bound: "
            "tilelang-musa and torch-musa-op-extension upgrade only as a matched set with "
            "the MUSA stack, and a stack change also invalidates the "
            "~/.tilelang kernel cache (drop it and re-warm). "
            "TRAINING_MUSA_ADAPTOR_DISABLE=megatron.ssm.gated-delta-rule.tilelang "
            "restores upstream's FLA binding entirely."
        ),
        upstream="NVIDIA/Megatron-LM megatron/core/ssm/gated_delta_net.py:chunk_gated_delta_rule",
        remove_when=(
            "Remove when flash-linear-attention ships MUSA kernels matching the "
            "TileLang performance, or when Megatron selects a kernel through an "
            "extension seam this package can implement more directly; disable "
            "this patch id and compare the 3-iteration ms-swift Qwen3.5 run and "
            "the gdn smoke before deleting."
        ),
    ),
    AttrPatch(
        id="megatron.ssm.causal-conv1d-availability",
        target="megatron.core.utils:is_causal_conv1d_min_version",
        rebind_prefixes=("megatron",),
        version_gates=("megatron-core >=0.20,<0.21",),
        replace=_causal_conv1d_min_version,
        rationale="Core's SSM packing capability check imports optional causal_conv1d during test collection.",
        strategy="Return False for an absent causal_conv1d package. Preserve the installed package version comparison and propagate missing internal dependencies.",
        upstream="Core 0.20.0/.1 core/utils.py:is_causal_conv1d_min_version and ssm/packed_seq_helpers.py.",
        remove_when="Core's native minimum-version predicate returns False when the optional package is absent.",
    ),
    *(
        AttrPatch(
            id="megatron.ssm.fla-gdn-wide-state-" + direction,
            target="fla.ops.common.chunk_delta_h:" + kernel,
            replace=_gdn_wide_state_tile,
            version_gates=("fla-core >=0.5,<0.6", "triton_musa >=3.2,<3.3"),
            rationale="FLA autotunes dense 256-wide delta-rule states using a configuration that fails to compile on the S5000.",
            strategy="Select the original 32-column, four-warp FLA state kernel for the validated forward and backward specializations.",
            upstream="fla-core 0.5.2 common/chunk_delta_h.py.",
            remove_when="The native tuner finishes on mp31 and the 256-wide dense output and gradient parity tests pass.",
        )
        for kernel, (direction, _) in _GDN_STATE_KERNELS.items()
    ),
    AttrPatch(
        id="megatron.ssm.fla-dense-dqkwg-tile",
        target="fla.ops.common.chunk_o:chunk_bwd_kernel_dqkwg",
        replace=_dense_dqkwg_tile,
        version_gates=("fla-core >=0.5,<0.6", "triton_musa >=3.2,<3.3"),
        rationale="The S5000 compiler aborts on native autotune candidates for K16 GDP gradients in hybrid and packed-sequence training.",
        strategy="Use FLA's four-warp, two-stage kernel for the measured BF16 dense and packed gradient layouts and retain its input, launch grid and accumulation.",
        upstream="fla-core 0.5.2 ops/common/chunk_o.py chunk_bwd_kernel_dqkwg.",
        remove_when="The stock autotuner completes on mp31 and full output and gradient parity holds for the dense delta-rule and GDP training inputs.",
    ),
    AttrPatch(
        id="megatron.ssm.fla-gdp-prefill-tile",
        target="fla.ops.gated_delta_product.chunk_deltaproduct_o:chunk_fwd_kernel_o",
        version_gates=("fla-core >=0.5,<0.6", "triton_musa >=3.2,<3.3"),
        replace=_gdp_prefill_tile,
        rationale="The native FLA tuner tries candidates that abort the S5000 compiler for packed K64/V64 GDP, dense H4/K16/V64 hybrid training and K16/V16 packed or dynamic original models.",
        strategy="Select the measured 64 by 64, four-warp, two-stage output tile for the validated Householder and head geometries and retain the original tuner for other inputs.",
        upstream="fla-core 0.5.2 gated_delta_product/chunk_deltaproduct_o.py:chunk_fwd_kernel_o, consumed by Core 0.20.1 GDP.",
        remove_when="Every candidate in the original tuner compiles and the original gated-delta-product parity test passes on the MUSA stack.",
    ),
    AttrPatch(
        id="megatron.ssm.mamba-chunk-scan.optional-state",
        target="megatron.core.ssm.ops.mamba2.ssd_chunk_scan:_chunk_scan_fwd",
        rebind_prefixes=("megatron.core.ssm",),
        version_gates=("megatron-core >=0.20,<0.21", "triton_musa >=3.2,<3.3"),
        replace=_mamba_chunk_scan,
        rationale="MUSA Triton type-checks persistently disabled state reads and reports an undefined previous sequence ID in a cached target-row decode.",
        strategy="Supply typed storage for the disabled stateless read. In the cached target-row specialization bind the current slot as the previous sequence, keeping its native initial state, arithmetic, masks and autotune configuration.",
        upstream="Megatron Core 0.20.1 ssm/ops/mamba2/ssd_chunk_scan.py.",
        remove_when="The native stateless varlen scan and cached target-row decode compile and match the full recurrence and graph replay on S5000.",
    ),
    AttrPatch(
        id="megatron.ssm.mamba-training.chunk-decay-backward",
        target="mamba_ssm.ops.triton.ssd_chunk_scan:_chunk_scan_bwd_ddAcs_stable",
        rebind_prefixes=("mamba_ssm.ops.triton.ssd_combined",),
        version_gates=("mamba-ssm >=2.3,<2.4", "triton_musa >=3.2,<3.3"),
        replace=_mamba_training_decay,
        rationale="The S5000 Triton compiler fails to lower the two-dimensional cumsum in the locked SSD training backward.",
        strategy="Compute the same strictly causal chunk decay gradient in bounded FP32 ATen tiles for BF16 and FP32 activations on S5000. The remaining official scan and gradient kernels execute unchanged.",
        upstream="Core 0.20.1 uv.lock mamba-ssm 2.3.2.post1, ops/triton/ssd_chunk_scan.py _chunk_scan_bwd_ddAcs_stable and ssd_combined.py.",
        remove_when="The native Triton backward compiles and agrees with an independent recurrent scan for outputs, tail states and gradients.",
    ),
    AttrPatch(
        id="megatron.ssm.gdp-recurrent.optional-state-pointers",
        target="megatron.core.ssm.ops.gdp.fused_recurrent:fused_recurrent_gated_delta_rule_fwd_kernel",
        version_gates=("megatron-core >=0.20,<0.21", "triton_musa >=3.2,<3.3"),
        replace=_gdp_state_pointers,
        rationale="The MUSA Triton compiler type-checks a missing GDP state pointer inside a disabled store/load branch combined with the dynamic slot mask.",
        strategy="Compute the original six specialization flags on the original arguments, then give absent state pointers a tensor type using the existing output. The disabled flags prevent reads and writes. Present cache and speculative snapshot pointers, strides and state slot masks pass through.",
        upstream="Core 0.20.0/.1 ssm/ops/gdp/fused_recurrent.py and the MUSA Triton 3.2 Heuristics.run keyword launcher.",
        remove_when="The compiler prunes the disabled pointer branches in the original slot-indexed and stateless recurrence.",
    ),
)


def _write_gdp_decode_gates(
    beta, decay, ba, A_log, dt_bias, num_householder, num_heads
):
    import torch

    batch, tokens, _ = ba.shape
    beta_logits, delta = ba.split((num_householder * num_heads, num_heads), dim=-1)
    beta.copy_(beta_logits.contiguous().sigmoid().reshape_as(beta))
    # The fused kernel already zeroed every later Householder slot.
    decay.view(batch, tokens, num_householder, num_heads)[:, :, 0].copy_(
        -A_log.float().exp()
        * torch.nn.functional.softplus(delta.contiguous().float() + dt_bias)
    )


def _gdp_decode_eager_gates(original):
    """Use the inference model's own ATen math for the two GDP gates on S5000."""
    if not musa_available():
        return None
    import torch

    @functools.wraps(original)
    def prepare(
        x,
        ba,
        A_log,
        dt_bias,
        num_householder,
        num_heads,
        num_groups,
        head_dim,
        state_dim,
    ):
        args = (
            x,
            ba,
            A_log,
            dt_bias,
            num_householder,
            num_heads,
            num_groups,
            head_dim,
            state_dim,
        )
        if (
            x.device.type != "musa"
            or x.dtype not in (torch.bfloat16, torch.float32)
            or ba.dtype != x.dtype
            or A_log.dtype != torch.float32
            or dt_bias.dtype not in (x.dtype, torch.float32)
            or any(v.device != x.device for v in (ba, A_log, dt_bias))
            or A_log.shape != (num_heads,)
            or dt_bias.shape != (num_heads,)
            or torch.musa.get_device_capability(x.device) != (3, 1)
        ):
            return original(*args)
        with torch.musa.device(x.device), torch.no_grad():
            outputs = original(*args)
            _write_gdp_decode_gates(
                outputs[-2], outputs[-1], ba, A_log, dt_bias, num_householder, num_heads
            )
        return outputs

    return prepare


PATCHES += (
    AttrPatch(
        id="megatron.ssm.gdp-decode.eager-gates",
        target="megatron.core.ssm.ops.gdp.decode_prepare:gdp_decode_prepare",
        rebind_prefixes=("megatron.core.ssm",),
        version_gates=("megatron-core >=0.20,<0.21", "triton_musa >=3.2,<3.3"),
        replace=_gdp_decode_eager_gates,
        rationale="MUSA Triton libdevice and the model's ATen gate functions round differently in GDP decode.",
        strategy="Run Core's original fused kernel for layout and sequence placement. Write sigmoid and the first Householder decay into its output buffers using the same FP32 softplus and exponential as eager inference.",
        upstream="Core 0.20.1 ssm/ops/gdp/decode_prepare.py and Gated Delta Product eager decode.",
        remove_when="The native kernel reproduces all five eager tensors bit for bit on S5000.",
    ),
)


def _mamba_conv_convolve(x, weight, bias, seq_idx, activate):
    import torch
    import torch.nn.functional as F

    channels, width = weight.shape
    with torch.autocast(device_type=x.device.type, enabled=False):
        x32, w32 = x.float(), weight.float()
        b32 = None if bias is None else bias.float()
        if seq_idx is None:
            h = F.conv1d(
                x32, w32.unsqueeze(1), b32, padding=width - 1, groups=channels
            )[..., : x.size(-1)]
        else:
            samples = F.pad(x32, (width - 1, 0)).unfold(-1, width, 1)
            ids = F.pad(seq_idx, (width - 1, 0), value=-1).unfold(-1, width, 1)
            same = (ids == seq_idx.unsqueeze(-1)).unsqueeze(1)
            h = (samples.masked_fill(~same, 0.0) * w32[None, :, None, :]).sum(-1)
            if b32 is not None:
                h = h + b32[None, :, None]
            h = h.masked_fill((seq_idx < 0).unsqueeze(1), 0.0)
        if activate:
            h = F.silu(h)
    # The SSD scan consumes token-major storage through a [batch, channels, time] view.
    return h.to(x.dtype).transpose(1, 2).contiguous().transpose(1, 2)


def _mamba_conv_forward(
    x, weight, bias, seq_idx, initial_states, final_states_out, silu_activation
):
    if initial_states is not None or final_states_out is not None:
        raise ValueError(
            "Mamba2 training convolution expects stateless window arguments"
        )
    return _mamba_conv_convolve(x, weight, bias, seq_idx, silu_activation)


def _mamba_conv_backward(
    x,
    weight,
    bias,
    dout,
    seq_idx,
    initial_states,
    dfinal_states,
    dx,
    return_dinitial_states,
    silu_activation,
):
    import torch

    if (
        initial_states is not None
        or dfinal_states is not None
        or return_dinitial_states
    ):
        raise ValueError(
            "Mamba2 training convolution expects stateless window gradients"
        )
    # Match the extension ABI: accumulate both parameter gradients in FP32 and
    # write the activation gradient into the caller's slice of the packed buffer.
    with torch.enable_grad():
        a = x.detach().float().requires_grad_()
        w = weight.detach().float().requires_grad_()
        b = None if bias is None else bias.detach().float().requires_grad_()
        output = _mamba_conv_convolve(a, w, b, seq_idx, silu_activation)
        grads = torch.autograd.grad(
            output, (a, w) if b is None else (a, w, b), dout.float()
        )
    if dx is None:
        dx = torch.empty_like(x)
    dx.copy_(grads[0])
    return (
        dx,
        grads[1].to(weight.dtype),
        None if b is None else grads[2].to(bias.dtype),
        None,
    )


def _mamba_combined_training_convolution(original):
    """Bind the locked autograd function's two private causal-conv calls on S5000."""
    import inspect
    from types import FunctionType

    if not musa_available():
        return None
    forward, backward = inspect.unwrap(original.forward), inspect.unwrap(
        original.backward
    )
    namespace = forward.__globals__
    if (
        backward.__globals__ is not namespace
        or forward.__closure__
        or backward.__closure__
        or namespace.get("causal_conv1d_fwd_function") is not None
        or namespace.get("causal_conv1d_bwd_function") is not None
    ):
        return None
    import torch

    private = dict(
        namespace,
        causal_conv1d_fwd_function=_mamba_conv_forward,
        causal_conv1d_bwd_function=_mamba_conv_backward,
    )

    def bind(method, decorator):
        fn = FunctionType(
            method.__code__, private, method.__name__, method.__defaults__
        )
        fn.__kwdefaults__ = method.__kwdefaults__
        return staticmethod(namespace[decorator](fn))

    base: Any = original

    class CombinedTraining(base):
        @classmethod
        def apply(cls, *args, **kwargs):
            # Function.apply owns argument binding. Core's locked training entry
            # passes all operands positionally, including optional values.
            if kwargs or len(args) < 2:
                return original.apply(*args, **kwargs)
            zxbcdt, conv1d_weight = args[:2]
            if (
                type(zxbcdt) is torch.Tensor
                and zxbcdt.device.type == "musa"
                and zxbcdt.dtype in (torch.bfloat16, torch.float32)
                and zxbcdt.ndim == 3
                and zxbcdt.size(0) > 0
                and zxbcdt.size(1) > 0
                and isinstance(conv1d_weight, torch.Tensor)
                and conv1d_weight.device == zxbcdt.device
                and conv1d_weight.dtype == zxbcdt.dtype
                and conv1d_weight.ndim == 2
                and conv1d_weight.size(-1) in (2, 3, 4)
                and torch.musa.get_device_capability(zxbcdt.device) == (3, 1)
            ):
                with torch.musa.device(zxbcdt.device):
                    return super().apply(*args)
            return original.apply(*args)

    # Both methods retain their upstream AMP decorators, scan, output projection,
    # recomputation and packed-gradient writes. No optional package global is changed.
    CombinedTraining.forward = bind(forward, "custom_fwd")
    CombinedTraining.backward = bind(backward, "custom_bwd")
    return CombinedTraining


def _mamba_packed_training(original):
    """Enable Core's packed training check for its verified stateless convolution."""
    import inspect
    from types import FunctionType

    if not musa_available():
        return None
    namespace = original.__globals__
    check = namespace.get("_check_mamba_sequence_packing_support")
    split = namespace.get("mamba_split_conv1d_scan_combined")
    if namespace.get("causal_conv1d_fn") is not None or not inspect.isfunction(split):
        return None
    import torch

    combined = split.__globals__.get("MambaSplitConv1dScanCombinedFn")
    if not isinstance(combined, type) or not all(
        getattr(inspect.unwrap(getattr(combined, name)), "__globals__", {}).get(symbol)
        is operation
        for name, symbol, operation in (
            ("forward", "causal_conv1d_fwd_function", _mamba_conv_forward),
            ("backward", "causal_conv1d_bwd_function", _mamba_conv_backward),
        )
    ):
        return None

    def check_training(for_inference_not_training=True):
        if for_inference_not_training:
            return check(for_inference_not_training=True)
        if not namespace["is_mamba_min_version"]("2.0.0"):
            return False, "mamba_ssm >= 2.0.0 is required"
        return True, None

    with_training_conv = FunctionType(
        original.__code__,
        {**namespace, "_check_mamba_sequence_packing_support": check_training},
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )

    @functools.wraps(original)
    def training(self, zxBCdt, packed_seq_params=None):
        if (
            packed_seq_params is not None
            and type(zxBCdt) is torch.Tensor
            and zxBCdt.device.type == "musa"
            and zxBCdt.dtype in (torch.bfloat16, torch.float32)
            and zxBCdt.ndim == 3
            and zxBCdt.size(1) == 1
            and packed_seq_params.qkv_format == "thd"
            and self.use_mem_eff_path
            and self.cp.cp_size == 1
            and self.conv1d_weight.device == zxBCdt.device
            and self.conv1d_weight.dtype == zxBCdt.dtype
            and self.conv1d_weight.size(-1) in (2, 3, 4)
            and self.chunk_size in (64, 128)
            and namespace["_check_mamba_sequence_packing_support"] is check
            and namespace["mamba_split_conv1d_scan_combined"] is split
            and split.__globals__["MambaSplitConv1dScanCombinedFn"] is combined
            and torch.musa.get_device_capability(zxBCdt.device) == (3, 1)
            and not torch.compiler.is_compiling()
            and not torch.musa.is_current_stream_capturing()
        ):
            idx = packed_seq_params.seq_idx
            cu = packed_seq_params.cu_seqlens_q
            if (
                idx is None
                or (
                    type(idx) is torch.Tensor
                    and idx.device == zxBCdt.device
                    and idx.dtype == torch.int32
                    and idx.shape == (1, zxBCdt.size(0))
                )
            ) and (
                type(cu) is torch.Tensor
                and cu.device == zxBCdt.device
                and cu.dtype == torch.int32
                and cu.ndim == 1
            ):
                return with_training_conv(self, zxBCdt, packed_seq_params)
        return original(self, zxBCdt, packed_seq_params)

    return training


PATCHES += (
    AttrPatch(
        id="megatron.ssm.mamba-training.causal-convolution",
        target="mamba_ssm.ops.triton.ssd_combined:MambaSplitConv1dScanCombinedFn",
        version_gates=("mamba-ssm >=2.3,<2.4", "triton_musa >=3.2,<3.3"),
        replace=_mamba_combined_training_convolution,
        rationale="The locked SSD memory-efficient training path invokes two absent causal-conv1d accelerator functions.",
        strategy="Use native FP32 depthwise convolution and SiLU inside the locked combined autograd function for BF16 and FP32. Honor packed sequence IDs and the provided activation-gradient buffer. Keep the remaining official forward and backward intact.",
        upstream="Core 0.20.1 uv.lock mamba-ssm 2.3.2.post1 MambaSplitConv1dScanCombinedFn and causal-conv1d 1.7 stateless forward/backward ABI.",
        remove_when="The vendor causal-conv1d extension supplies both calls and complete training agrees with the recurrent reference.",
    ),
    AttrPatch(
        id="megatron.ssm.mamba-training.packed-sequences",
        target="megatron.core.ssm.mamba_mixer:MambaMixer._ssm_training",
        # MambaMixer._ssm_training contract audited on core_v0.20.0 (685fb8b) and
        # core_v0.20.1 (f7aa73b); <0.21 is a conservative unaudited-release boundary.
        version_gates=(
            "megatron-core >=0.20,<0.21",
            "mamba-ssm >=2.3,<2.4",
            "triton_musa >=3.2,<3.3",
        ),
        replace=_mamba_packed_training,
        rationale="Core tests for the optional causal-conv1d distribution even when its fused training function already has both stateless MUSA convolution operations.",
        strategy="Recognize the bound forward and backward operations in the audited packed training path. Preserve Core's sequence IDs, packed boundaries, Mamba version check and inference capability checks.",
        upstream="Core 0.20.1 MambaMixer._ssm_training and _check_mamba_sequence_packing_support.",
        remove_when="Core recognizes the training convolution backend or the vendor provides the matching native extension.",
    ),
)
