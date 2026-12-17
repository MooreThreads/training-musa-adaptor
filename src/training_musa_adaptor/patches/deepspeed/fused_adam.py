"""MUSA Apex provider for DeepSpeed FusedAdam builders.

The fused-Adam selector serves the plain torch_musa form (where
torch.cuda.is_available() stays False) as well as the torchada translation
form. Validation and backend limitations are tracked per patch in the ledger.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def replace_fused_adam_load(original: Any) -> Any:
    """Serve DeepSpeed's native optimizer with the installed MUSA Apex kernel."""
    import inspect
    from types import SimpleNamespace

    import torch

    from ..._engine.compat import distribution_version, module_source_contains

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
        if musa is None or not musa.is_available():
            return delegate(self, verbose)
        if torch.cuda.is_available():
            # Translation form (torchada): the CUDA identity must resolve to
            # a MUSA device; a real CUDA stack still delegates.
            from deepspeed.accelerator import get_accelerator

            if torch.device(get_accelerator().current_device_name()).type != "musa":
                return delegate(self, verbose)
        # Plain torch_musa form: torch.cuda.is_available() stays False while
        # the MUSA stack is live. DeepSpeed's jit_load would build_for_cpu its
        # fallback kernel and run it on MUSA tensors, silently zeroing fp16
        # multi-group moments (exp_avg/exp_avg_sq); serve the installed MUSA
        # Apex kernel instead. Import/ABI/kernel errors must remain visible.
        # Never JIT or substitute another implementation after this backend
        # has failed.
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
                or noop_flag.dtype != torch.int32
                or noop_flag.numel() != 1
            ):
                raise ValueError("MUSA fused Adam requires an int32 noop flag")
            if noop_flag.device != device:
                # DeepSpeed places the dummy overflow flag on whatever its
                # get_accelerator() resolved to; without the translation
                # layer that is the CPU accelerator, so the flag arrives on
                # CPU. Move it next to the tensors (a 4-byte copy per step;
                # the kernel only reads it to skip chunks). Any other device
                # mismatch stays an error.
                if noop_flag.device.type != "cpu":
                    raise ValueError(
                        "MUSA fused Adam requires a same-device int32 noop flag"
                    )
                noop_flag = noop_flag.to(device)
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


PATCHES = (
    AttrPatch(
        id="deepspeed.fused-adam.local-musa-apex",
        target="deepspeed.ops.op_builder.fused_adam:FusedAdamBuilder.load",
        replace=replace_fused_adam_load,
        version_gates=(
            "deepspeed >=0.19.3,<0.21",
            "apex >=0.1,<0.2",
        ),
        rationale="DeepSpeed's CUDA FusedAdamBuilder JIT requests unavailable CUDA architecture/toolchain support on MUSA, while the installed MUSA Apex amp_C exposes the same multi_tensor_adam ABI. In the plain torch_musa form (no translation layer, torch.cuda.is_available() False) the builder's build_for_cpu fallback instead JIT-compiles DeepSpeed's own CPU kernel and runs it on MUSA tensors, silently zeroing fp16 multi-group moments, so the selector must serve that form too.",
        strategy="Require the Apex provider source to declare fp32 moments; only for a MUSA-form process, return a local kernel binding to amp_C.multi_tensor_adam: the torchada translation form must confirm the accelerator identity resolves to a MUSA device (a real CUDA stack still delegates), while the plain torch_musa form (torch.cuda.is_available() stays False) is served directly instead of delegating to build_for_cpu, whose CPU kernel zeroes fp16 multi-group moments on MUSA tensors. Preserve DeepSpeed's optimizer class, steps, closures, groups, bias correction, Adam/AdamW mode and checkpoint state. Adapt low-precision moment storage through temporary fp32 buffers and copy back; fp32 states are reused. The dummy overflow flag DeepSpeed's CPU accelerator places in the plain form is moved next to the tensors (a 4-byte copy per step; the kernel only reads it to skip chunks); any other device mismatch still rejects. Reject unsupported layouts/devices before dispatch; backend errors propagate with no retry or fallback.",
        upstream="DeepSpeed FusedAdam.__init__/step and the inherited OpBuilder.load audited in 0.19.3-0.19.7 plus the installed MUSA fork 0.19.3+3791c4da; installed Apex 0.1 MUSA multi_tensor_adam uses float moments. Only the documented local binary/software stack is device-tested. op_builder/fused_adam.py is byte-identical across the 0.19.7/0.19.8/0.19.9 sdists; FusedAdamBuilder declares no load/jit_load override there, so it inherits OpBuilder.load(verbose=False) (0.19.7 builder.py:557, 0.19.9 :597, identical signature; the 0.19.8->0.19.9 builder.py diff is RISC-V RVV only). Live 0.19.9 wheel-install dispatch get_accelerator().create_op_builder('FusedAdam') selects this platform-neutral class, and ops/adam/fused_adam.py:94 still consumes builder.load() at optimizer construction; a repo checkout instead resolves the top-level op_builder copy, covered by deepspeed.fused-adam.local-musa-apex.top-level-op-builder. Upper bound widened to <0.21 on 2026-12-15: op_builder/fused_adam.py is byte-identical 0.19.9=0.20.0 (bb93463e) and 0.20.1-0.20.3 (d90cd0ca), FusedAdamBuilder declares no load/jit_load override in any audited source, OpBuilder.load keeps the (self, verbose=False) contract in both contract generations (0.19.9/0.20.0 vs 0.20.1-0.20.3), and the 0.20.3 consumer ops/adam/fused_adam.py:15/:94 still imports FusedAdamBuilder and calls FusedAdamBuilder().load() unchanged.",
        remove_when="Remove once native DeepSpeed FusedAdamBuilder loads a MUSA kernel; compare Adam/AdamW moments/updates, bias correction, mixed precision, skipped steps and checkpoint continuation with the patch disabled.",
    ),
    AttrPatch(
        id="deepspeed.fused-adam.local-musa-apex.top-level-op-builder",
        target="op_builder.fused_adam:FusedAdamBuilder.load",
        replace=replace_fused_adam_load,
        version_gates=(
            "deepspeed >=0.19.3,<0.21",
            "apex >=0.1,<0.2",
        ),
        rationale="In a DeepSpeed repo checkout the runtime dispatch resolves the top-level op_builder.fused_adam class: CUDA_Accelerator.op_builder_dir() prefers the top-level directory, deepspeed/ops/op_builder is a symlink to the same files, and the repo's tests/conftest.py inserts the repo root at sys.path position 1. The base patch only wraps the deepspeed.ops.op_builder.fused_adam class object, which that dispatch never selects, so the unpatched top-level load() still reaches torch cpp_extension's CUDA arch probe and rejects MUSA capability strings.",
        strategy="Bind the same checked Apex backend to the top-level class's own load(self, verbose=False) declaration: require the Apex provider source to declare fp32 moments, serve MUSA processes from amp_C.multi_tensor_adam with temporary fp32 moment buffers, and delegate every other device, layout or provider error. The top-level and deepspeed.ops copies of the same file are independent module instances, so each module copy gets its own wrapper and this patch applies independently of the platform-neutral base patch. On a normal wheel install the top-level module is never imported and this patch stays pending.",
        upstream="Top-level op_builder/ package plus the deepspeed/ops/op_builder -> ../../op_builder symlink (builder_closure registration counts two builders per name), CUDA_Accelerator.op_builder_dir() preferring the top-level directory (cuda_accelerator.py lines 331/331/346/343/349/349/352/346-353 across the 0.19.2-0.19.9 sdists) and OpBuilder.load(self, verbose=False) unchanged (builder.py 526/526/526/547/547/557/549/597) verified in every sdist; setup.py find_packages packages only deepspeed*, so a plain wheel install exposes no top-level module (probed: importing op_builder raises ModuleNotFoundError). Live 0.19.9 editable checkout: get_accelerator().create_op_builder('FusedAdam') returns the top-level class while the deepspeed.ops copy stays an orphan, and tests/conftest.py:20 inserts the repo root at sys.path position 1. The gate floor follows the family-consistent 0.19.3 line of the base patch; the 0.19.2 sdist carries the same dual-entry structure but was not executed. Upper bound widened to <0.21 on 2026-12-15: the v0.20.3 tag (9ffa2e8) still ships the top-level op_builder/ package behind the deepspeed/ops/op_builder -> ../../op_builder symlink, setup.py still packages only deepspeed* (:316) so a plain wheel install exposes no top-level module, and its FusedAdamBuilder (fused_adam.py:11, d90cd0ca) declares no load/jit_load override, so the top-level class inherits OpBuilder.load(self, verbose=False) unchanged.",
        remove_when="Remove when native DeepSpeed FusedAdamBuilder loads a MUSA kernel from both module copies; re-run the repo-root dispatch probe and the base patch's optimizer equivalence checks with this patch disabled.",
    ),
    AttrPatch(
        id="deepspeed.fused-adam.local-musa-apex.cpu-op-builder",
        target="deepspeed.ops.op_builder.cpu.fused_adam:FusedAdamBuilder.load",
        replace=replace_fused_adam_load,
        version_gates=(
            "deepspeed >=0.19.3,<0.21",
            "apex >=0.1,<0.2",
        ),
        rationale="In the plain torch_musa form (explicit install, no translation layer) DeepSpeed's accelerator probe falls back to CPU_Accelerator, whose get_op_builder imports deepspeed.ops.op_builder.cpu.fused_adam; the package __init__'s builder_closure then re-exports that CPU copy's FusedAdamBuilder class, and ops/adam/fused_adam.py:94 constructs it and JIT-compiles DeepSpeed's own CPU kernel to run on MUSA tensors, silently zeroing fp16 multi-group moments. The base patch only wraps the deepspeed.ops.op_builder.fused_adam class object, which that CPU dispatch never selects (it stays an orphan module the __init__ registration loop imports for name discovery), and the top-level variant targets the CUDA dispatch path instead.",
        strategy="Bind the same checked Apex backend to the CPU copy's own load(self, verbose=False) declaration: require the Apex provider source to declare fp32 moments, serve MUSA processes from amp_C.multi_tensor_adam with temporary fp32 moment buffers and the CPU-placed dummy overflow flag moved next to the tensors, and delegate every other device, layout or provider error. The CPU copy is a separate module instance from the deepspeed.ops.op_builder and top-level op_builder copies of the same source family, so each module gets its own wrapper and this patch applies independently of them. On a translation-form or CUDA-accelerator process the CPU dispatch never selects this class and this patch stays pending.",
        upstream="op_builder/cpu/fused_adam.py FusedAdamBuilder(CPUOpBuilder) with no load override (op_builder/cpu/builder.py:17 CPUOpBuilder(OpBuilder) also has none, so the class inherits OpBuilder.load(verbose=False)), byte-identical (md5 fd485418154f203ba831a2902e982443) across the 0.19.2/0.19.3/0.19.4/0.19.5/0.19.6/0.19.7/0.19.8/0.19.9 sdists; CPU_Accelerator.op_builder_dir() returning 'op_builder.cpu'/'deepspeed.ops.op_builder.cpu' and get_op_builder's 'from deepspeed.ops.op_builder.cpu import ... FusedAdamBuilder ...' branch exist in every sdist (cpu_accelerator.py 292-294/316-318 in 0.19.2-0.19.4, 295-297/319-321 in 0.19.5, 301-303/325-327 in 0.19.6, 307-309/331-333 in 0.19.7-0.19.9); ops/adam/fused_adam.py:15 'from deepspeed.ops.op_builder import FusedAdamBuilder' and :94 'FusedAdamBuilder().load()' plus the ops/op_builder/__init__.py:41 builder_closure runtime branch resolving through get_accelerator().get_op_builder are unchanged in all eight. Live 0.19.9 plain-form probe (install() then import deepspeed.ops.op_builder.fused_adam): the base patch applies on the deepspeed.ops copy while the package __init__ exports the CPU copy's class, whose load stays native and serves the JIT CPU kernel. The gate floor follows the family-consistent 0.19.3 line of the base patch; the 0.19.2 sdist carries the same structure but was not executed. Upper bound widened to <0.21 on 2026-12-15: op_builder/cpu/fused_adam.py is byte-identical across the 0.19.9/0.20.0/0.20.1/0.20.2/0.20.3 sources (md5 fd485418, FusedAdamBuilder(CPUOpBuilder) at :9 with no load override), and the 0.20.3 dispatch chain keeps the forms this patch rides (cpu_accelerator.py:449/:456/:478/:480 op_builder_dir and the deepspeed.ops.op_builder.cpu import branch; op_builder/__init__.py:28/:34/:53 builder_closure; ops/adam/fused_adam.py:15/:94 import and load call).",
        remove_when="Remove once the plain torch_musa form dispatches a builder that loads a MUSA kernel; re-run the plain-form optimizer equivalence and checkpoint continuation checks with this variant disabled.",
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
