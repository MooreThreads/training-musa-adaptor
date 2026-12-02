"""DeepSpeed MUSA capability repairs.

Scoped repairs cover gradient-norm dtype, fp16 capability, zero-warmup
scheduler semantics and the installed MUSA Apex fused Adam kernel. Validation
and backend limitations are tracked per patch in the ledger.


DeepSpeed's ZeRO grad-norm reduction accumulates per-tensor norms in fp64
(``deepspeed.runtime.zero.utils.get_norm_dtype`` returns ``torch.double``
whenever ``get_accelerator().is_fp64_supported()`` is true).  The CUDA
accelerator reports ``is_fp64_supported() == True`` on this stack because
``torch.float64`` tensors exist, but torch_musa does not implement the
``norm`` kernel for fp64 -- ZeRO-3's very first optimizer step dies in
``get_grad_norm_direct`` with ``RuntimeError: Norm only supports
Float/Half/BFloat16 input, but now it is Double``.

DeepSpeed's own contract already anticipates devices without usable fp64:
the docstring says gradient norms fall back to fp32 on such devices, and the
MPS accelerator answers ``is_fp64_supported() == False`` for exactly this
reason.  This patch reports the same truth for MUSA: torch_musa tensors
exist in fp64, but the norm kernel the reduction needs does not.

Scope: only the norm-dtype selection.  All seven call sites
(``zero/stage3.py`` and ``zero/stage_1_and_2.py`` norm groups, grad-norm
reductions) read ``get_norm_dtype()`` at call time, so one patch covers the
whole ZeRO family.  Gradient norms are reduced in fp32 instead of fp64 --
the same precision Megatron-LM and PyTorch's own clip_grad_norm_ use; the
norm feeds logging and clipping, not parameter updates.  Non-MUSA processes
keep the original fp64 behavior.

Boundary note: ``zero/stage3.py`` and ``zero/stage_1_and_2.py`` bind
``get_norm_dtype`` with ``from deepspeed.runtime.zero.utils import ...`` at
their import time.  The AttrPatch applies at the ``zero.utils`` execution
boundary, which precedes both, so the patched probe is what they bind.

Version gates: ``get_norm_dtype`` first appears in 0.19.6: hash-verified
PyPI sources for 0.19.0/0.19.3/0.19.4/0.19.5 lack it, while 0.19.6/0.19.7
provide the same no-argument dtype selector. The installed 0.19.3 vendor
builds use the earlier inline norm implementation and must not target this
newer API.  Across the 0.19.7/0.19.8/0.19.9 sdists and the installed
editable 0.19.9 tree (which matches the 0.19.9 sdist):
``lr_schedules.py``, ``op_builder/fused_adam.py``, ``is_fp16_supported``
and ``get_norm_dtype`` are byte-identical across those three, so their gates
keep ``>=0.19.3,<0.20`` / ``>=0.19.6,<0.20``.  ``cpu-adam`` narrows to
``<0.19.8``: 0.19.8 removed the flat ``op_builder/cpu_adam.py`` target and
moved CPUAdamBuilder into the CPU-only ``op_builder/cpu/`` package.  The
``musa``-builder variants narrow to ``<0.19.4``: ``op_builder/musa/`` exists
only in the 0.19.3 vendor fork line (upstream 0.19.3-0.19.9 has none).
0.20.0-0.20.2 exist on the index but remain unverified; ``<0.20`` is a
documented conservative verification boundary, not a proven incompatibility.
"""

from __future__ import annotations

import functools
from typing import Any, cast

from .._engine import AttrPatch


def replace_gathered_parameter_depth(original: Any) -> Any:
    """Publish actual outer ownership for the existing HF gather filters."""
    import torch

    from .._engine.compat import module_source_contains

    if (
        not hasattr(torch, "musa")
        or not isinstance(original, type)
        or original.__module__ != "deepspeed.runtime.zero.partition_parameters"
        or getattr(original, "_tma_depth_tracking", False)
    ):
        return None
    missing = object()
    marker = "_ds_z3_gathered_param_context_depth"
    if module_source_contains(original.__module__, marker) is not False:
        return None

    class GatheredParameters(original):
        _tma_depth_tracking = True

        def __enter__(self):
            result = super().__enter__()
            marked = []
            if self.enabled:
                for parameter in self.params:
                    if (
                        type(parameter) not in (torch.Tensor, torch.nn.Parameter)
                        or parameter.device.type != "musa"
                    ):
                        continue
                    old: Any = getattr(parameter, marker, missing)
                    if old is not missing and type(old) is not int:
                        continue
                    depth = 1 if old is missing else cast(int, old) + 1
                    setattr(parameter, marker, depth)
                    marked.append((parameter, old, depth))
            if not hasattr(self, "_tma_depth_scopes"):
                self._tma_depth_scopes = []
            self._tma_depth_scopes.append(marked)
            return result

        def __exit__(self, *exc):
            try:
                return super().__exit__(*exc)
            finally:
                scopes = getattr(self, "_tma_depth_scopes", [])
                marked = scopes.pop() if scopes else ()
                for parameter, old, depth in reversed(marked):
                    current = getattr(parameter, marker, missing)
                    if type(current) is int and current == depth:
                        if old is missing:
                            delattr(parameter, marker)
                        else:
                            setattr(parameter, marker, old)

    GatheredParameters.__module__ = original.__module__
    GatheredParameters.__qualname__ = original.__qualname__
    GatheredParameters.__doc__ = original.__doc__
    return GatheredParameters


# 2.7.1 and 2.9.0.post1 targets/callers audited; no torch_musa 2.8 line.
# <2.9.1 is an unaudited-release boundary, not a known incompatibility.
# Evidence: docs/PATCH_LEDGER.md, image version-gate audit round.


__all__ = ["PATCHES"]


def replace_get_norm_dtype(original: Any) -> Any:
    """Report fp32 norm dtype on MUSA; defer to DeepSpeed everywhere else.

    DeepSpeed selects fp64 for gradient-norm accumulation when the
    accelerator claims fp64 support.  torch_musa exposes the fp64 *dtype*
    but lacks the *norm kernel* DeepSpeed's reduction calls, so on a MUSA
    device this returns ``torch.float`` (DeepSpeed's documented fallback for
    devices without usable fp64).  Every other device -- and any future
    torch_musa that grows an fp64 norm kernel, should DeepSpeed's probe
    change -- keeps the original answer.
    """

    @functools.wraps(original)
    def get_norm_dtype() -> Any:
        import torch

        dtype = original()
        musa_available = hasattr(torch, "musa") and torch.musa.is_available()
        if dtype is torch.double and musa_available:
            return torch.float
        return dtype

    return get_norm_dtype


def replace_fp16_supported(original: Any) -> Any:
    """Report the tested MUSA fp16 capability to DeepSpeed."""

    import torch

    @functools.wraps(original)
    def is_fp16_supported(self):
        musa = getattr(torch, "musa", None)
        if (
            musa is not None
            and musa.is_available()
            and torch.cuda.is_available()
            and torch.device(self.current_device_name()).type == "musa"
        ):
            return True
        return original(self)

    return is_fp16_supported


def replace_zero_warmup_get_lr(original: Any) -> Any:
    """No warmup means max LR even before the first scheduler step."""
    import torch

    @functools.wraps(original)
    def get_lr(self):
        musa = getattr(torch, "musa", None)
        if (
            musa is not None
            and musa.is_available()
            and self.warmup_num_steps == 0
            and self.last_batch_iteration < 0
        ):
            return list(self.max_lrs)
        return original(self)

    return get_lr


def replace_warmup_lr_init(original: Any) -> Any:
    """Accept exact zero without moving the scheduler's iteration counter."""
    import torch

    @functools.wraps(original)
    def initialize(
        self,
        optimizer,
        warmup_min_lr=0.0,
        warmup_max_lr=None,
        warmup_num_steps=1000,
        warmup_type="log",
        last_batch_iteration=-1,
    ):
        options = dict(
            warmup_min_lr=warmup_min_lr,
            warmup_max_lr=warmup_max_lr,
            warmup_num_steps=warmup_num_steps,
            warmup_type=warmup_type,
            last_batch_iteration=last_batch_iteration,
        )
        musa = getattr(torch, "musa", None)
        if musa is None or not musa.is_available():
            return original(self, optimizer, **options)
        value = warmup_num_steps
        if type(value) is not int or value != 0:
            return original(self, optimizer, **options)
        # Let the original validate optimizer/groups and establish all fields.
        # Keep last_batch_iteration verbatim, including explicit resume values.
        options["warmup_num_steps"] = 1
        result = original(self, optimizer, **options)
        self.warmup_num_steps = 0
        self.inverse_log_warm_up = 0.0
        if self.last_batch_iteration == -1:
            self._last_lr = self.get_lr()
            for group, lr in zip(
                self.optimizer.param_groups, self._last_lr, strict=True
            ):
                group["lr"] = lr
        return result

    return initialize


def replace_cpu_adam_jit_load(original: Any) -> Any:
    """Build the native CPU optimizer without CUDA tools in a MUSA process.

    CPUAdam's audited sources use ATen CPU types and OpenMP. Its inherited
    CUDA builder mistakes torchada's CUDA availability for a CUDA toolchain.
    Keep load()'s prebuilt/cached precedence; only replace its JIT branch.
    """
    import os

    import torch

    @functools.wraps(original)
    def jit_load(self, verbose=True):
        musa = getattr(torch, "musa", None)
        if musa is None or not musa.is_available():
            return original(self, verbose=verbose)
        if not self.is_compatible(verbose):
            raise RuntimeError(
                f"Unable to JIT load the {self.name} op due to it not being "
                f"compatible due to hardware/software issue. {self.error_log}"
            )
        from deepspeed.ops.op_builder.builder import OpBuilder
        from torch.utils.cpp_extension import load

        # Match TorchCPUOpBuilder's CPU flags, without probing nvcc to decide
        # whether to enable CUDA. No process-wide availability/arch changes.
        flags = self.strip_empty_entries(
            [
                self.cpu_arch(),
                "-fopenmp",
                self.simd_width(),
                "-D__DISABLE_CUDA__",
                "-UC10_USE_GLOG",
            ]
        )
        module = load(
            name=self.name,
            sources=[
                os.path.abspath(self.deepspeed_src_path(p)) for p in self.sources()
            ],
            extra_include_paths=[
                os.path.abspath(self.deepspeed_src_path(p))
                for p in self.include_paths()
            ],
            extra_cflags=flags,
            extra_ldflags=["-fopenmp"],
            with_cuda=False,
            verbose=verbose,
        )
        OpBuilder._loaded_ops[self.name] = module
        return module

    return jit_load


PATCHES: tuple[AttrPatch, ...] = (
    AttrPatch(
        id="deepspeed.zero3.gather-ownership-depth",
        target="deepspeed.runtime.zero.partition_parameters:GatheredParameters",
        replace=replace_gathered_parameter_depth,
        rebind_prefixes=("deepspeed.runtime.zero",),
        version_gates=("deepspeed >=0.19.3,<0.20",),
        rationale="HF initialization filters inspect outer-gather depth, but the installed DS fork never publishes it. A nested initializer repartitions a logically nonempty parameter, and the outer broadcast returns None for its now-empty shard.",
        strategy="Subclass the native context without changing its constructor, gather, broadcast or partition operations. Mark plain MUSA parameters only after a successful enter so existing audited HF initializer filters avoid overlapping gathers; restore owned depth on exit, including exceptions. Preserve CPU/subclass inputs and third-party marker writes. This does not suppress None handles or make arbitrary nested native contexts safe.",
        upstream="DS vendor 3791c4da and d9080f7f GatheredParameters init/enter/exit are AST-identical and omit _ds_z3_gathered_param_context_depth; HF zero_init and zero_init_shapes already read that marker. ColPali diagnostic: logical ds_numel=32, ds_shape=(1,1,32), but data is shape(0) at outer exit. Upstream 0.19.7/0.19.8/0.19.9 sdists ship the complete DS_Z3 depth machine (DS_Z3_GATHERED_PARAM_CONTEXT_DEPTH_ATTR constant plus GatheredParameters enter/exit/del depth bookkeeping, line-for-line identical across the three), and the installed editable 0.19.9 tree matches the sdist, so the factory marker probe declines there (live status skipped); transformers 5.17.0 no longer reads the marker anywhere. Upstream 0.19.3-0.19.6 ownership of the machine is unverified, so the gate keeps the conservative <0.20 boundary and the source-fingerprint probe stays authoritative; retirement candidate pending a disabled-patch reproduction.",
        remove_when="Remove after the vendor context supplies compatible outer ownership and all recorded initialization/resize nodes pass with correct two-rank gathered values and repartitioning without this marker bridge.",
    ),
    AttrPatch(
        id="deepspeed.cpu-adam.musa-cpu-jit",
        target="deepspeed.ops.op_builder.cpu_adam:CPUAdamBuilder.jit_load",
        replace=replace_cpu_adam_jit_load,
        version_gates=("deepspeed >=0.19.3,<0.19.8",),
        rationale="CPUAdam inherits CUDA JIT selection and requests nvcc when torchada exposes CUDA availability on MUSA, preventing native CPU optimizer offload.",
        strategy="Only on MUSA, compile the original CPUAdam C++ sources with their CPU architecture/SIMD/OpenMP flags and with_cuda=False. Retain prebuilt/cache precedence in load(), publish the successful module to the native cache, and propagate build failures without optimizer substitution.",
        upstream="CPUAdamBuilder, OpBuilder.load/jit_load, TorchCPUOpBuilder flags and DeepSpeedCPUAdam audited in hash-verified 0.19.3/0.19.4/0.19.5/0.19.6/0.19.7 sdists plus the installed MUSA fork 0.19.3+3791c4da (OpBuilder.load and jit_load are byte-identical across all of them). See TRANSFORMERS_MUSA_CPU_ADAM_2026-10-10.md. 0.19.8 removed the flat op_builder/cpu_adam.py module -- CPUAdamBuilder moved to op_builder/cpu/cpu_adam.py under CPUOpBuilder(OpBuilder), a non-CUDA CppExtension builder whose jit_load passes with_cuda=None, so the inherited-CUDA-JIT/nvcc problem is resolved upstream and the target no longer imports (live ModuleNotFoundError on 0.19.9). 0.19.7 still ships the flat builder as TorchCPUOpBuilder(CUDAOpBuilder): under a CUDA-visible shim build_for_cpu stays False and jit_load passes with_cuda=True, so the problem is real through 0.19.7. Upper bound <0.19.8 is the first target-absent release.",
        remove_when="Remove when DeepSpeed selects a CPU-only CPUAdam build on MUSA; verify native CPUAdam moments, updates, checkpoint continuation and ZeRO offload with the patch disabled.",
    ),
    AttrPatch(
        id="deepspeed.lr-scheduler.zero-warmup-initial-lr",
        target="deepspeed.runtime.lr_schedules:WarmupLR.get_lr",
        replace=replace_zero_warmup_get_lr,
        version_gates=("deepspeed >=0.19.3,<0.20",),
        rationale="WarmupLR.get_lr returns min_lrs before step zero, which contradicts immediate max_lr for an explicitly requested zero-warmup schedule.",
        strategy="Only in a MUSA process with warmup_num_steps=0 and a negative last_batch_iteration, return a fresh list of max_lrs. Delegate all active, positive-warmup and non-MUSA cases to the captured method, retaining WarmupDecayLR's original decay formula.",
        upstream="WarmupLR.get_lr is byte-identical in 0.19.3-0.19.7 and the installed MUSA fork 0.19.3+3791c4da; the __init__ differences are limited to _format_param binding and the default max-LR list, which the delegating wrapper does not touch. See the scheduler audit evidence. lr_schedules.py is byte-identical across the 0.19.7/0.19.8/0.19.9 sdists, so the same get_lr contract holds through the installed 0.19.9.",
        remove_when="Remove with zero-warmup constructor repair once upstream defines zero-warmup LR before step zero and preserves resumed counters and optimizer state.",
    ),
    AttrPatch(
        id="deepspeed.lr-scheduler.zero-warmup",
        target="deepspeed.runtime.lr_schedules:WarmupLR.__init__",
        replace=replace_warmup_lr_init,
        version_gates=("deepspeed >=0.19.3,<0.20",),
        requires=("deepspeed.lr-scheduler.zero-warmup-initial-lr",),
        rationale="DeepSpeed 0.19.3-0.19.7 (and the installed MUSA fork) reject warmup_num_steps=0 although its scheduler formulas naturally define zero warmup as immediate max_lr on the first step; Transformers resume tests use this explicit configuration.",
        strategy="Only in a MUSA process and for exact integer zero, construct through original validation with a temporary positive value, then restore zero warmup. Preserve last_batch_iteration: -1 starts with max_lr, first step is 0, and explicit resumed counters retain the optimizer LR and native get_last_lr precondition. Requires the initial-LR repair; positive warmup, other validation and non-MUSA calls delegate.",
        upstream="deepspeed.runtime.lr_schedules.WarmupLR/WarmupDecayLR __init__, _get_gamma and state_dict in 0.19.3-0.19.7 and the MUSA fork; all reject warmup_num_steps<=0 in __init__, which the wrapper delegates around. lr_schedules.py is byte-identical across the 0.19.7/0.19.8/0.19.9 sdists; 0.19.7+ clamps warmup_num_steps to max(2, ...) after validation, so the wrapper's temporary-value construction (1 -> max(2,1)=2, inverse_log_warm_up=1/log(2)) is safe before it overwrites the real zero, and _get_gamma at warmup=0 returns 1.0 (last_batch_iteration >= 0 is not below it).",
        remove_when="Remove when DeepSpeed accepts and specifies zero warmup; validate zero-warmup optimizer step, scheduler state/resume and WarmupDecayLR on MUSA with this patch disabled.",
    ),
    AttrPatch(
        id="deepspeed.accelerator.musa-fp16-capability",
        target="deepspeed.accelerator.cuda_accelerator:CUDA_Accelerator.is_fp16_supported",
        replace=replace_fp16_supported,
        version_gates=("deepspeed >=0.19.3,<0.20",),
        rationale="DeepSpeed's CUDA capability probe rejects tested MUSA mp_31 devices as compute capability 3.x even though torch_musa supports the fp16 tensor and kernel paths used by the distributed suite.",
        strategy="Only when the accelerator current device resolves to MUSA and the CUDA compatibility interface is available, return the device-tested fp16 capability; preserve the original CUDA/CPU probe and all arguments elsewhere. This changes capability discovery only and does not claim fused Adam, loss scaling or checkpoint support.",
        upstream="deepspeed.accelerator.cuda_accelerator.CUDA_Accelerator.is_fp16_supported is byte-identical in 0.19.3-0.19.7 and the installed MUSA fork; torch_musa 2.7.1 fp16 runtime and distributed test failure signature. is_fp16_supported is byte-identical across the 0.19.7/0.19.8/0.19.9 sdists (the 0.19.8->0.19.9 diff in that file touches only nvtx domain compatibility).",
        remove_when="Remove when DeepSpeed has a MUSA accelerator capability implementation or its probe recognizes mp_31; verify mixed-precision overflow/skip, optimizer and checkpoint nodes with this patch disabled.",
    ),
    AttrPatch(
        id="deepspeed.zero.grad-norm.fp32",
        target="deepspeed.runtime.zero.utils:get_norm_dtype",
        replace=replace_get_norm_dtype,
        version_gates=("deepspeed >=0.19.6,<0.20",),
        rationale=(
            "ZeRO-3's first optimizer step dies on MUSA with 'Norm only "
            "supports Float/Half/BFloat16 input, but now it is Double': "
            "get_norm_dtype returns torch.double because the CUDA "
            "accelerator's is_fp64_supported() only checks that the dtype "
            "exists, while torch_musa implements no fp64 norm kernel. "
            "DeepSpeed's own contract routes devices without usable fp64 "
            "(MPS) to fp32; MUSA belongs in that class."
        ),
        strategy=(
            "Wrap get_norm_dtype only: on a MUSA device (torch.musa "
            "available) a torch.double answer becomes torch.float, so all "
            "ZeRO grad-norm reductions run in fp32 -- the same precision "
            "Megatron-LM and PyTorch clip_grad_norm_ use; the norm feeds "
            "clipping/logging, not parameter updates. Every other device "
            "and every other dtype keeps the original answer, and torch is "
            "imported inside the factory. Boundary: the patch applies at "
            "the deepspeed.runtime.zero.utils exec boundary, before "
            "stage3.py / stage_1_and_2.py bind the name by-value. "
            "TRAINING_MUSA_ADAPTOR_DISABLE=deepspeed.zero.grad-norm.fp32 "
            "restores the fp64 selection (and the crash)."
        ),
        upstream=(
            "deepspeedai/DeepSpeed deepspeed/runtime/zero/utils.py:"
            "get_norm_dtype (0.19.x); callers in zero/stage3.py:"
            "get_grad_norm_direct/_get_norm_groups and "
            "zero/stage_1_and_2.py; accelerator/mps_accelerator.py:"
            "is_fp64_supported precedent. "
            "get_norm_dtype is byte-identical across the 0.19.7/0.19.8/"
            "0.19.9 sdists and the installed editable 0.19.9 tree; both "
            "zero callers still bind the name by-value at module import."
        ),
        remove_when=(
            "Remove when torch_musa implements the fp64 norm kernel or "
            "DeepSpeed's accelerator probes actual kernel support instead "
            "of dtype existence; verify by running a ZeRO-3 step with this "
            "patch disabled."
        ),
    ),
)


def replace_fused_adam_load(original: Any) -> Any:
    """Serve DeepSpeed's native optimizer with the installed MUSA Apex kernel."""
    import inspect
    from types import SimpleNamespace

    import torch

    from .._engine.compat import distribution_version, module_source_contains

    if any(
        distribution_version(name) is None
        for name in ("torch", "deepspeed", "torch-musa", "apex")
    ):
        return None

    # Apex uses a generic 0.1 distribution version for different builds. The
    # installed provider must explicitly declare this vendor's fp32 moments.
    if (
        module_source_contains(
            "apex.optimizers.fused_adam",
            "state['exp_avg'] = torch.zeros_like(p.data).float()",
            "state['exp_avg_sq'] = torch.zeros_like(p.data).float()",
        )
        is not True
    ):
        return None

    # ``OpBuilder.load`` declares ``verbose=False`` while the fork's MUSA
    # override declares ``verbose=True``; bind each target's own declaration.
    try:
        verbose_default = inspect.signature(original).parameters["verbose"].default
    except (KeyError, TypeError, ValueError):
        verbose_default = False

    def select(self, verbose, delegate):
        musa = getattr(torch, "musa", None)
        if musa is None or not musa.is_available() or not torch.cuda.is_available():
            return delegate(self, verbose)
        from deepspeed.accelerator import get_accelerator

        if torch.device(get_accelerator().current_device_name()).type != "musa":
            return delegate(self, verbose)
        # Import/ABI/kernel errors must remain visible. Never JIT or substitute
        # another implementation after this installed backend has failed.
        import amp_C

        kernel = amp_C.multi_tensor_adam

        @torch.no_grad()
        def multi_tensor_adam(
            chunk_size,
            noop_flag,
            tensor_lists,
            lr,
            beta1,
            beta2,
            epsilon,
            step,
            adam_w_mode,
            bias_correction,
            weight_decay,
            /,
        ):
            if len(tensor_lists) != 4 or not tensor_lists[0]:
                raise ValueError(
                    "MUSA fused Adam requires nonempty [grad, param, m, v] lists"
                )
            grads, params, moments, variances = tensor_lists
            count = len(grads)
            if not all(len(values) == count for values in tensor_lists):
                raise ValueError("MUSA fused Adam tensor-list lengths must match")
            first = params[0]
            if type(first) not in (torch.Tensor, torch.nn.Parameter):
                raise TypeError("MUSA fused Adam requires plain tensors or parameters")
            device, dtype = first.device, first.dtype
            if device.type != "musa" or dtype not in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
            ):
                raise ValueError("MUSA fused Adam requires MUSA fp16/bf16/fp32 tensors")
            for tensors in zip(grads, params, moments, variances, strict=True):
                size = tensors[0].numel()
                for value in tensors:
                    if (
                        type(value) not in (torch.Tensor, torch.nn.Parameter)
                        or value.device != device
                        or value.dtype != dtype
                        or not value.is_contiguous()
                        or value.numel() != size
                    ):
                        raise ValueError(
                            "MUSA fused Adam requires matching contiguous tensor groups"
                        )
            if (
                type(noop_flag) is not torch.Tensor
                or noop_flag.device != device
                or noop_flag.dtype != torch.int32
                or noop_flag.numel() != 1
            ):
                raise ValueError(
                    "MUSA fused Adam requires a same-device int32 noop flag"
                )
            # This Apex MUSA build stores moments in fp32, whereas DeepSpeed
            # stores them in parameter dtype. Preserve the checkpoint tensors
            # and round back after each update, just as DeepSpeed's kernel does.
            full_m = [value.float() for value in moments]
            full_v = [value.float() for value in variances]
            result = kernel(
                chunk_size,
                noop_flag,
                [grads, params, full_m, full_v],
                lr,
                beta1,
                beta2,
                epsilon,
                step,
                adam_w_mode,
                bias_correction,
                weight_decay,
            )
            if dtype != torch.float32:
                for dst, src in zip(
                    (*moments, *variances), full_m + full_v, strict=True
                ):
                    dst.copy_(src)
            return result

        return SimpleNamespace(multi_tensor_adam=multi_tensor_adam)

    def delegate(self, verbose):
        return original(self, verbose=verbose)

    if verbose_default is True:

        @functools.wraps(original)
        def load(self, verbose=True):
            return select(self, verbose, delegate)

    else:

        @functools.wraps(original)
        def load(self, verbose=False):
            return select(self, verbose, delegate)

    return load


PATCHES += (
    AttrPatch(
        id="deepspeed.fused-adam.local-musa-apex",
        target="deepspeed.ops.op_builder.fused_adam:FusedAdamBuilder.load",
        replace=replace_fused_adam_load,
        version_gates=(
            "deepspeed >=0.19.3,<0.20",
            "apex >=0.1,<0.2",
        ),
        rationale="DeepSpeed's CUDA FusedAdamBuilder JIT requests unavailable CUDA architecture/toolchain support on MUSA, while the installed MUSA Apex amp_C exposes the same multi_tensor_adam ABI.",
        strategy="Require the Apex provider source to declare fp32 moments; only for the current accelerator resolving to MUSA, return a local kernel binding to amp_C.multi_tensor_adam. Preserve DeepSpeed's optimizer class, steps, closures, groups, bias correction, Adam/AdamW mode and checkpoint state. Adapt low-precision moment storage through temporary fp32 buffers and copy back; fp32 states are reused. Reject unsupported layouts/devices before dispatch; backend errors propagate with no retry or fallback.",
        upstream="DeepSpeed FusedAdam.__init__/step and the inherited OpBuilder.load audited in 0.19.3-0.19.7 plus the installed MUSA fork 0.19.3+3791c4da; installed Apex 0.1 MUSA multi_tensor_adam uses float moments. Only the documented local binary/software stack is device-tested. op_builder/fused_adam.py is byte-identical across the 0.19.7/0.19.8/0.19.9 sdists; FusedAdamBuilder declares no load/jit_load override there, so it inherits OpBuilder.load(verbose=False) (0.19.7 builder.py:557, 0.19.9 :597, identical signature; the 0.19.8->0.19.9 builder.py diff is RISC-V RVV only). Live 0.19.9 dispatch get_accelerator().create_op_builder('FusedAdam') selects this platform-neutral class, and ops/adam/fused_adam.py:94 still consumes builder.load() at optimizer construction.",
        remove_when="Remove once native DeepSpeed FusedAdamBuilder loads a MUSA kernel; compare Adam/AdamW moments/updates, bias correction, mixed precision, skipped steps and checkpoint continuation with the patch disabled.",
    ),
    AttrPatch(
        id="deepspeed.fused-adam.musa-builder-apex",
        target="deepspeed.ops.op_builder.musa.fused_adam:FusedAdamBuilder.load",
        replace=replace_fused_adam_load,
        version_gates=(
            "deepspeed >=0.19.3,<0.19.4",
            "apex >=0.1,<0.2",
        ),
        rationale="The installed MUSA DeepSpeed fork dispatches op builders through get_accelerator().create_op_builder, so the effective FusedAdamBuilder is deepspeed.ops.op_builder.musa.fused_adam, whose load() returns a torch.ops.torch_musa.fused_adam provider this torch_musa build does not export; the platform-neutral class the base patch targets is never selected.",
        strategy="Same Apex-backed selection as the platform-neutral patch, bound to the MUSA subclass's own load(self, verbose=True) declaration: require the Apex provider source to declare fp32 moments, serve MUSA processes from amp_C.multi_tensor_adam with temporary fp32 moment buffers, and delegate every other device, layout or provider error.",
        upstream="deepspeed/ops/op_builder/musa/fused_adam.py (MUSAOpBuilder subclass, load(self, verbose=True) returning MUSAFusedAdam) and ops/op_builder/__init__.py builder_closure/create_op_builder dispatch, in the installed fork 0.19.3+3791c4da; upstream 0.19.3-0.19.7 has no musa/ builder directory. The 0.19.8/0.19.9 sdists ship no musa/ directory either, so no upstream 0.19.3-0.19.9 release ever carried this target; the deepspeed clause stays on the 0.19.3 release line, which the vendor local builds 0.19.3+3791c4da/0.19.3+d9080f7f satisfy under PEP 440 local-version ordering.",
        remove_when="Remove when either torch_musa exports torch.ops.torch_musa.fused_adam or the fork's MUSA builder selects a working native kernel; verify Adam/AdamW updates and checkpoint continuation with the variant disabled.",
    ),
)


PATCHES += (
    AttrPatch(
        id="deepspeed.fused-adam.local-musa-apex.vendor-builder",
        target="deepspeed.ops.op_builder.musa.fused_adam:FusedAdamBuilder.load",
        replace=replace_fused_adam_load,
        version_gates=(
            "deepspeed >=0.19.3,<0.19.4",
            "apex >=0.1,<0.2",
        ),
        rationale="The 0.19.3 MUSA fork overrides the standard builder and returns a torch_musa.fused_adam provider absent from the image, bypassing the base load adapter.",
        strategy="Bind the same checked local Apex multi-tensor ABI at the actual vendor builder entry; keep the DeepSpeed optimizer, moments, counters, validation and native exceptions unchanged.",
        upstream="Installed vendor 0.19.3+d9080f7f ops/op_builder/musa/fused_adam.py load(self, verbose=True), compared with upstream 0.19.0/0.19.3/0.19.4/0.19.5/0.19.6/0.19.7 FusedAdam and the MUSA Apex provider. The 0.19.8/0.19.9 sdists ship no musa/ directory either, so no upstream 0.19.3-0.19.9 release ever carried this target; the deepspeed clause stays on the 0.19.3 release line (the vendor local build 0.19.3+d9080f7f satisfies it under PEP 440 local-version ordering).",
        remove_when="Remove after the vendor builder provides its native fused_adam operator and the independent optimizer/checkpoint checks pass without this binding.",
    ),
)
