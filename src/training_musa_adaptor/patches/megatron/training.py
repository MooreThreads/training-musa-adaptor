"""Training compatibility policies, not a blanket ban on fusion or overlap.

Keep the user's checkpoint format: ``torch`` and ``torch_dist`` have different
save/load, async-save and FSDP contracts. The bucket-writer workaround in
``checkpointing.py`` must not silently switch formats.
"""

from __future__ import annotations

import functools
import logging
import sys
from typing import Any

from ..._engine import AttrPatch
from ...backends import musa_available

__all__ = ["PATCHES"]

logger = logging.getLogger("training_musa_adaptor")


def _enable_pytorch_profile_validate_args(original: Any) -> Any:
    """Select PyTorch profiling instead of the CUDA runtime/NVTX capture path."""
    if not musa_available():
        return None

    import inspect

    defaults = inspect.signature(original).parameters["defaults"].default

    @functools.wraps(original)
    def validate_args(args, defaults=defaults):
        # Normalize the validated result so defaults and replacement namespaces
        # work too; upstream validation errors still propagate unchanged.
        validated = original(args, defaults=defaults)
        if getattr(validated, "profile", False) and not getattr(
            validated, "use_pytorch_profiler", False
        ):
            validated.use_pytorch_profiler = True
            if getattr(validated, "rank", 0) == 0:
                logger.warning(
                    "training-musa-adaptor: --profile automatically enables "
                    "--use-pytorch-profiler on MUSA. The configured CUDA "
                    "compatibility runtime does not provide Megatron's "
                    "cudaProfilerStart/cudaProfilerStop and NVTX capture path. "
                    "Profiling ranks and step range are preserved."
                )
        return validated

    return validate_args


_OVERLAP_FLAGS = (
    "overlap_grad_reduce",
    "overlap_param_gather",
    "overlap_param_gather_with_optimizer_step",
)


def _ignore_overlap_flags_validate_args(original: Any) -> Any:
    """Conservative DP-overlap policy for the observed fused-wgrad integration.

    Megatron's DDP backward hook requires a non-None ``param.grad`` when overlap
    is enabled. Some MUSA TransformerEngine fused-wgrad paths used during
    bring-up violated that contract. This does not establish that MCCL cannot
    overlap communication, and these flags are DP flags, not ``tp_comm_overlap``.

    Disable this patch by ID to keep upstream behavior. Re-test the TE/DDP combination
    before lifting this default; disabling overlap may reduce throughput.
    """
    if not musa_available():
        return None

    import inspect

    defaults = inspect.signature(original).parameters["defaults"].default

    @functools.wraps(original)
    def validate_args(args, defaults=defaults):
        # Apply before upstream checks dependent options. False also prevents
        # upstream's defaults (which only fill None) from re-enabling overlap.
        requested = [
            name
            for name in _OVERLAP_FLAGS
            if getattr(args, name, None)
            or (getattr(args, name, None) is None and defaults.get(name, False))
        ]
        for name in _OVERLAP_FLAGS:
            setattr(args, name, False)
        if requested and getattr(args, "rank", 0) == 0:
            logger.warning(
                "training-musa-adaptor: disabling DP overlap options %s for the "
                "fused-wgrad/DDP compatibility policy; this may reduce throughput. "
                "Set TRAINING_MUSA_ADAPTOR_DISABLE=megatron.training.overlap-flags.noop "
                "to test upstream overlap "
                "with your MUSA/TransformerEngine stack.",
                ", ".join(requested),
            )
        return original(args, defaults=defaults)

    return validate_args


def _noop_set_jit_fusion_options_core19(original: Any) -> Any:
    """core>=0.19 variant: the helper gains ``tp_size`` and training.py passes
    ``tp_size=args.tensor_model_parallel_size``; same skip policy."""
    if not musa_available():
        return None

    @functools.wraps(original)
    def set_jit_fusion_options(tp_size=None):
        return None

    return set_jit_fusion_options


class _PackedStatsTorch:
    """Torch binding of the packed SFT logging module."""

    def __init__(self, torch):
        self._torch = torch

    def __getattr__(self, name):
        return getattr(self._torch, name)

    def quantile(
        self, input, q, dim=None, keepdim=False, *, interpolation="linear", out=None
    ):
        torch = self._torch
        if (
            type(input) is torch.Tensor
            and input.device.type == "musa"
            and input.dtype == torch.float64
            and input.ndim == 1
            and not input.requires_grad
            and type(q) is float
            and q == 0.5
            and dim is None
            and not keepdim
            and interpolation == "linear"
            and out is None
            and torch.musa.get_device_capability(input.device) == (3, 1)
        ):
            # One length per original sample, after the upstream all-gather.
            # The caller immediately logs this scalar using .item().
            return torch.quantile(input.cpu(), q).to(input.device)
        return torch.quantile(
            input, q, dim, keepdim, interpolation=interpolation, out=out
        )


def _packed_stats_torch(original):
    if not musa_available():
        return None
    module = sys.modules.get("megatron.training.logging.packed_sequence_stats")
    if not callable(
        getattr(module, "consume_packed_sequence_stats_in_iteration", None)
    ):
        return None
    return _PackedStatsTorch(original)


def _accept_fused_musa_l2(original):
    if "_FUSED_L2_NORM_DTYPES" not in getattr(original, "__globals__", {}):
        return None
    torch = original.__globals__["torch"]
    dtypes = original.__globals__["_FUSED_L2_NORM_DTYPES"]

    @functools.wraps(original)
    def accepts(tensor):
        if type(tensor) is torch.Tensor and tensor.device.type == "musa":
            return (
                tensor.numel() > 0
                and tensor.is_contiguous()
                and tensor.dtype in dtypes
                and torch.musa.get_device_capability(tensor.device) == (3, 1)
            )
        return original(tensor)

    return accepts


def _skip_compile_helpers_if_prebuilt(original: Any) -> Any:
    """Skip ``make -C`` when wheel/shim installs ship prebuilt ``helpers_cpp``."""
    import inspect

    if inspect.signature(original).parameters:
        return None

    @functools.wraps(original)
    def compile_helpers():
        import importlib
        import os

        mod = sys.modules.get(original.__module__)
        mod_file = getattr(mod, "__file__", None)
        if mod_file:
            datasets_dir = os.path.abspath(os.path.dirname(mod_file))
            if not os.path.isfile(os.path.join(datasets_dir, "Makefile")):
                try:
                    importlib.import_module("megatron.core.datasets.helpers_cpp")
                except ModuleNotFoundError as exc:
                    if exc.name != "megatron.core.datasets.helpers_cpp":
                        raise
                else:
                    return None
        return original()

    return compile_helpers


PATCHES = (
    AttrPatch(
        id="megatron.datasets.skip-compile-helpers-prebuilt",
        target="megatron.core.datasets.utils:compile_helpers",
        # Audited on core_v0.19.2 (4b4acac), core_v0.20.0 (685fb8b), and
        # core_v0.20.1 (f7aa73b): megatron/core/datasets/utils.py:compile_helpers()
        # has an identical 0-arg signature across all three tags. Gate starts at
        # >=0.20 because only the 0.20 release line is hardware-tested (0.19 is
        # unverified on device); <0.21 is a conservative upper bound.
        version_gates=("megatron-core >=0.20,<0.21",),
        replace=_skip_compile_helpers_if_prebuilt,
        rationale=(
            "Megatron's compile_helpers() unconditionally runs make -C inside "
            "megatron/core/datasets, which fails with exit(1) when megatron-core "
            "is imported from a wheel or metadata shim without a Makefile even "
            "though helpers_cpp is already built and importable."
        ),
        strategy=(
            "Only skip make -C when the datasets directory has no Makefile and "
            "megatron.core.datasets.helpers_cpp imports cleanly; source checkouts "
            "with a Makefile and missing-binary builds delegate unchanged to upstream, "
            "while broken ABI or missing shared-library ImportErrors propagate."
        ),
        upstream="NVIDIA/Megatron-LM core_v0.20.0/.1 megatron/core/datasets/utils.py:compile_helpers.",
        remove_when="Upstream compile_helpers checks for a prebuilt helpers_cpp before invoking make -C.",
    ),
    AttrPatch(
        id="megatron.training.tensor-metric.fused-l2",
        target="megatron.training.tensor_metrics.definitions:_accepts_fused_l2_norm",
        replace=_accept_fused_musa_l2,
        # Audited on TE 2.20.2+14b44a12 (Core 0.20 + TE 2.20 stack): exposes
        # tex.multi_tensor_l2norm working on S5000 while Core checks cuda.
        version_gates=("megatron-core >=0.20,<0.21", "transformer_engine >=2.20,<2.21"),
        rationale="Core's fused L2 admission recognizes only the CUDA device spelling, excluding supported S5000 inputs from the batched TE kernel.",
        strategy="Admit nonempty contiguous plain MUSA tensors in Core's original dtype set on S5000. Core performs grouping, per-tensor reduction and placement.",
        upstream="Megatron Core 0.20.1 megatron/training/tensor_metrics/definitions.py and MUSA TE 2.13/2.20.2 multi_tensor_l2norm.",
        remove_when="Core recognizes the private-use device for TE L2 and passes the original three-dtype replay with the MUSA kernel.",
    ),
    AttrPatch(
        id="megatron.training.packed-stats.fp64-median",
        target="megatron.training.logging.packed_sequence_stats:torch",
        replace=_packed_stats_torch,
        # Audited on torch_musa 2.13.0.post1+ea6d1ac (Core 0.20 + torch_musa 2.13 stack):
        # FP64 torch.quantile on S5000 still fails with muDNN Sort NOT_SUPPORTED.
        version_gates=("megatron-core >=0.20,<0.21", "torch_musa >=2.13,<2.14"),
        rationale="The per-iteration packed SFT median calls torch.quantile on a gathered FP64 length vector. S5000 muDNN rejects the underlying FP64 sort.",
        strategy="Evaluate the scalar FP64 median of sample lengths with native CPU torch.quantile, then return it to the input device. The module keeps its original state, reset and MCCL collectives.",
        upstream="NVIDIA/Megatron-LM core_v0.20.1 megatron/training/logging/packed_sequence_stats.py.",
        remove_when="The native FP64 quantile passes the original eight-rank packed statistics file and returns the exact midpoint of large adjacent integer lengths.",
    ),
    AttrPatch(
        id="megatron.training.profile.pytorch",
        rebind_prefixes=("megatron",),
        target="megatron.training.arguments:validate_args",
        # --profile/use_pytorch_profiler exists from core_v0.9.0 (declared
        # via the config argparse meta since core_v0.16.0, moved to
        # training/config/common_config.py in core_v0.17.0). At core_v0.20.1
        # the field is collected into cfg.profiling by argument_utils
        # profiling_config_from_args (ArgumentGroupFactory does not exclude
        # use_pytorch_profiler; use_pytorch = args.profile and use_pytorch)
        # and training.py consumes cfg.profiling.use_pytorch_profiler, so
        # the wrapper's validated-namespace write still lands. <0.21 is a
        # conservative check boundary: no core_v0.21 tag exists at audit
        # time.
        version_gates=("megatron-core >=0.9,<0.21",),
        replace=_enable_pytorch_profile_validate_args,
        rationale=(
            "Bare --profile enters cudaProfilerStart/Stop and emit_nvtx in "
            "training.py; the configured MUSA CUDA-compatibility runtime does "
            "not supply that capture path."
        ),
        strategy=(
            "After argument validation enable use_pytorch_profiler with a rank-zero "
            "warning, preserving the user's profile ranks and step range."
        ),
        upstream="NVIDIA/Megatron-LM megatron/training/training.py; arguments.py",
        remove_when=(
            "Review on torch_musa/torchada and Megatron upgrades; remove when "
            "Megatron selects a backend-compatible profiler or the original "
            "runtime/NVTX capture path passes rank and step-range smoke tests."
        ),
    ),
    AttrPatch(
        id="megatron.training.set-jit-fusion-options.noop.core19",
        rebind_prefixes=("megatron",),
        target="megatron.training.training:set_jit_fusion_options",
        # core_v0.19.0: set_jit_fusion_options(tp_size=None), called from
        # training.py as set_jit_fusion_options(tp_size=...). The same
        # tp_size contract holds through core_v0.20.1 (initialize.py:537,
        # training.py:1788), the newest release line in the checkout.
        version_gates=("megatron-core >=0.19,<0.21",),
        replace=_noop_set_jit_fusion_options_core19,
        rationale=(
            "Same startup-warmup policy as the <0.19 patch on the core_v0.19.0 "
            "contract: the helper gains tp_size and training.py passes it by "
            "keyword, so the zero-argument replacement would raise TypeError "
            "before the first iteration."
        ),
        strategy=(
            "Separate variant patch with the core_v0.19.0 signature "
            "(tp_size=None); skips the startup helper exactly like the <0.19 "
            "patch and leaves runtime fusion operators untouched. Disabling both "
            "core19 warmup patches retains upstream setup and warmup."
        ),
        upstream="NVIDIA/Megatron-LM megatron/training/training.py; initialize.py",
        remove_when=(
            "Remove together with megatron.training.set-jit-fusion-options.noop after "
            "the unpatched helper passes bias/GELU, SwiGLU, dropout forward/backward and "
            "representative training/compile-latency tests."
        ),
    ),
    AttrPatch(
        id="megatron.training.initialize.set-jit-fusion-options.noop.core19",
        rebind_prefixes=("megatron",),
        target="megatron.training.initialize:set_jit_fusion_options",
        # Same core_v0.19.0 tp_size contract as the training.py alias
        # (verified through core_v0.20.1).
        version_gates=("megatron-core >=0.19,<0.21",),
        replace=_noop_set_jit_fusion_options_core19,
        rationale=(
            "initialize.py defines the core_v0.19.0 helper (tp_size=None) that "
            "training.py imports; direct initialize callers need the same policy."
        ),
        strategy=(
            "Apply the same opt-out warmup replacement at the defining module, "
            "covering direct calls as well as training.py's alias."
        ),
        upstream="NVIDIA/Megatron-LM megatron/training/initialize.py",
        remove_when=(
            "Remove together with the training.set-jit-fusion-options core19 patch "
            "after the configured compiler/fusion stack passes unpatched warmup "
            "training tests."
        ),
    ),
    AttrPatch(
        id="megatron.training.overlap-flags.noop",
        rebind_prefixes=("megatron",),
        target="megatron.training.arguments:validate_args",
        # The DP overlap flags (overlap_grad_reduce et al.) exist from
        # core_v0.6.0 and are still declared in arguments.py at core_v0.20.1,
        # the newest release line in the checkout. <0.21 is a conservative
        # check boundary: no core_v0.21 tag exists at audit time.
        version_gates=("megatron-core >=0.6,<0.21",),
        replace=_ignore_overlap_flags_validate_args,
        rationale=(
            "The observed MUSA TE fused-wgrad integration can leave param.grad "
            "None, violating Megatron DDP's overlap_grad_reduce backward-hook "
            "assertion. This is an integration contract issue, not evidence "
            "that all MCCL stream overlap is unsupported."
        ),
        strategy=(
            "Before validation disable DP gradient reduction, parameter gather "
            "and its optimizer-step overlap dependency, warning on changes. "
            "disabling this patch preserves upstream behavior; "
            "tp_comm_overlap and unrelated communication flags are untouched."
        ),
        upstream=(
            "NVIDIA/Megatron-LM megatron/core/distributed/distributed_data_parallel.py "
            "_make_backward_post_hook; megatron/training/arguments.py"
        ),
        remove_when=(
            "Review on MT-TransformerEngine, torch_musa/MCCL and Megatron upgrades; "
            "remove after the unpatched path passes multi-rank fused-wgrad gradient, "
            "optimizer-state and convergence parity tests plus an overlap benchmark."
        ),
    ),
)
