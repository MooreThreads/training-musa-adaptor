"""CPU-only JIT for DeepSpeed CPUAdam."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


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


PATCHES = (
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
)
