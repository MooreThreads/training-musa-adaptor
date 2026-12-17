"""MUSA extension loading and compiler flags for DeepSpeed builders.

DeepSpeed's CUDA JIT builders cannot reach a compiler on this stack.  The
inference-family builders (ragged/spatial/transformer and their kin) start
with an ``is_compatible``/``jit_load`` chain whose stock probes assume
nvcc: ``installed_cuda_version()`` looks for nvcc under CUDA_HOME
(/usr/local/musa ships only mcc), the base-class ``nvcc_args`` re-runs that
probe and adds an nvcc-only ``--threads=N`` flag that mcc (clang-14 family)
rejects, and ``compute_capability_args`` filters the reported capability
through per-builder ``filter_ccs`` rules (0.19.9 RaggedUtilsBuilder keeps
``cc[0] >= 6``, pruning MUSA cc (3, 1) to an empty list and raising).
Three repairs unblock the chain so failures surface at their true location
(the csrc include wall, an upstream gap): ``DS_IGNORE_CUDA_DETECTION`` is
set at import time (setdefault, so an explicit user value wins; the guard
exists in the same eight builder files of every 0.19.2-0.19.9 sdist and is
upstream's own escape hatch for stacks without CUDA detection),
``torch.utils.cpp_extension.load`` is bridged to the torchada fork loader
(same load() contract for mcc and the translation header tree, proven by a
real RaggedUtilsBuilder JIT run in which mcc started and includes resolved
through the translated ATen headers), and the base-class
``CUDAOpBuilder.nvcc_args``/``compute_capability_args`` (both module
instances) lose their probes: flags become the stock set minus the
nvcc-specific parts (no ``--threads``, no installed-cuda lookup,
``-std=c++20`` from torch 2.12 on) and MUSA builds carry no arch flags
because MUSA target selection belongs to its compiler toolchain.  CPU-only and SYCL load() calls
keep the stock loader.  The env write is an irreversible import-time
effect and is recorded as such: it only steers DeepSpeed's own detection
guard and leaves ``builder()``'s prebuilt-path ``MissingCUDAException`` ->
``build_for_cpu`` fallback in 0.19.9 untouched.

The base-class ``CUDAOpBuilder`` ``nvcc_args``/``compute_capability_args``/
``jit_load``/``is_compatible`` bodies are md5-identical across the
0.19.2-0.19.9 sdists (both layouts) and the installed editable 0.19.9
tree, the ``DS_IGNORE_CUDA_DETECTION`` guard exists in all eight
inference-family builder files of every sdist, and ``jit_load``'s ``from
torch.utils.cpp_extension import load`` is a function-level import
(builder.py:636), so the loader bridge intercepts the call site regardless
of apply timing (2026-12-10 audit, /tmp/tma-ds-rerun-1209/).  The loader
bridge therefore carries no deepspeed clause: its target is
``torch.utils.cpp_extension.load`` and its torch-side contract is carried
by the factory's signature probes.

DeepSpeed 0.20.1 opens a second builder contract, verified against the
0.20.0/0.20.1/0.20.2 sdists and the v0.20.3 tag (2026-12-15 audit,
/tmp/tma-ds-0203-1215/): ``OpBuilder.build_for_cpu`` and
``version_dependent_macros`` are gone, ``compute_capability_args``
drops its ``cross_compile_archs`` parameter, and the CUDA-version check
moves from ``CUDAOpBuilder.builder`` into ``CUDAOpBuilder.extra_compile_args``,
which calls the module-level ``assert_no_cuda_mismatch()`` before any
flag method and with no MissingCUDAException escape.  The v1 flag
patches cannot carry across (their guard reads ``self.build_for_cpu``,
removed in 0.20.1, and their cc-args probe pins the old two-parameter
signature), so 0.20.1-0.20.3 get the ``-v2`` variants with an
is_rocm_pytorch-only delegation plus the ``musa-cuda-mismatch-bypass``
pair for the assert wall; without the bypass every CUDA-op JIT entry
dies inside ``extra_compile_args`` before the loader bridge is
reached.  0.20.0 keeps the old contract but its ``nvcc_args`` body
drifted from 0.19.9 (method hash e792367e) and stays unexecuted, so it
sits outside both variant gates as a documented gap.  Two things carry
across the contract change untouched: ``OpBuilder.jit_load`` keeps the
function-level ``torch.utils.cpp_extension`` import (builder.py:562 in
v0.20.3), so the loader bridge needs no deepspeed clause on either
contract, and the import-time ``DS_IGNORE_CUDA_DETECTION`` setdefault
written by this suite still matches the 0.20.1+ guard -- upstream
converged it from the eight 0.19.x builder files into a single site in
``CUDAOpBuilder.is_compatible`` (v0.20.3 builder.py:881), where it
suppresses the ``installed_cuda_version`` probe that ``is_compatible``
would otherwise run on this stack.
"""

from __future__ import annotations

import functools
import os
from typing import Any

from ..._engine import AttrPatch


def _uses_musa_toolchain(torch: Any) -> bool:
    # A registered private backend can coexist with a native CUDA build.
    return hasattr(torch, "musa") and not getattr(torch._C, "_has_cuda", False)


def replace_musa_jit_extension_load(original: Any) -> Any:
    """Bridge torch.utils.cpp_extension.load to the torchada fork loader.

    Stock cpp_extension.load drives nvcc/ninja under a CUDA_HOME contract
    this stack cannot satisfy (no nvcc under /usr/local/musa,
    torch.version.cuda is None), so any DeepSpeed builder JIT that reaches
    a real compile dies before a compiler runs.  The torchada fork
    implements the same load() contract for mcc and the translation header
    tree.  The bridge keeps the stock 14-parameter signature; CPU-only and
    SYCL calls (with_cuda=False, with_sycl/extra_sycl_cflags given) keep
    the stock loader unchanged.

    Pure-C++ builds share that stock route: the fork loader injects the
    musa link libraries (-lmusa_python/-lmusa_kernels) even when sources
    contain no MUSA file, but only adds the -L search paths in its
    "Detected MUSA files" branch, so a with_cuda=None CPU-only builder
    such as CPUAdamBuilder (0.19.9: CPUOpBuilder, not CUDAOpBuilder, so
    jit_load passes with_cuda=None) fails to link through the fork.  Calls
    whose sources carry no MUSA suffix (the fork's own _is_musa_file set:
    .cu/.cuh/.mu/.muh) are therefore forwarded to the stock loader too.

    The fork import is deferred to the first MUSA-routed call: the engine
    can apply this patch at the torch.utils.cpp_extension import boundary
    (trigger="import") while torch's own body is still executing, and
    importing torchada there crashes the enclosing import torch (the
    torchada chain reads torch attributes that do not exist yet in that
    window).  The factory therefore only runs cheap probes (torch.musa
    presence, a find_spec existence query, the stock signature); the fork
    import and its parameter check run on the first bridged call, when
    the torch world is complete.  A fork loader that stops accepting the
    forwarded parameters raises TrainingMusaAdaptorError at that call
    instead of silently falling back to the stock loader.
    """
    import importlib.util
    import inspect

    import torch

    if not _uses_musa_toolchain(torch):
        return None
    if importlib.util.find_spec("torchada") is None:
        return None
    if list(inspect.signature(original).parameters) != [
        "name",
        "sources",
        "extra_cflags",
        "extra_cuda_cflags",
        "extra_sycl_cflags",
        "extra_ldflags",
        "extra_include_paths",
        "build_directory",
        "verbose",
        "with_cuda",
        "with_sycl",
        "is_python_module",
        "is_standalone",
        "keep_intermediates",
    ]:
        return None
    forwarded = [
        "name",
        "sources",
        "extra_cflags",
        "extra_cuda_cflags",
        "extra_ldflags",
        "extra_include_paths",
        "build_directory",
        "verbose",
        "with_cuda",
        "is_python_module",
        "is_standalone",
        "keep_intermediates",
    ]
    resolved: list[Any] = []

    def fork_load():
        if resolved:
            return resolved[0]
        from torchada.utils import cpp_extension as fork_ce

        from ..._engine.errors import TrainingMusaAdaptorError

        fork_fn = fork_ce.load
        if not set(forwarded) <= set(inspect.signature(fork_fn).parameters):
            raise TrainingMusaAdaptorError(
                "torchada.utils.cpp_extension.load no longer accepts the "
                "forwarded parameters of the load() bridge; refusing to "
                "forward DeepSpeed JIT builds through the fork loader"
            )
        resolved.append(fork_fn)
        return fork_fn

    def load(
        name,
        sources,
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_sycl_cflags=None,
        extra_ldflags=None,
        extra_include_paths=None,
        build_directory=None,
        verbose=False,
        with_cuda=None,
        with_sycl=None,
        is_python_module=True,
        is_standalone=False,
        keep_intermediates=True,
    ):
        has_musa_source = any(
            os.path.splitext(str(source))[1] in (".cu", ".cuh", ".mu", ".muh")
            for source in sources or ()
        )
        stock_route = (
            with_cuda is False
            or with_sycl is not None
            or extra_sycl_cflags is not None
            or not has_musa_source
        )
        if stock_route:
            return original(
                name=name,
                sources=sources,
                extra_cflags=extra_cflags,
                extra_cuda_cflags=extra_cuda_cflags,
                extra_sycl_cflags=extra_sycl_cflags,
                extra_ldflags=extra_ldflags,
                extra_include_paths=extra_include_paths,
                build_directory=build_directory,
                verbose=verbose,
                with_cuda=with_cuda,
                with_sycl=with_sycl,
                is_python_module=is_python_module,
                is_standalone=is_standalone,
                keep_intermediates=keep_intermediates,
            )
        return fork_load()(
            name=name,
            sources=sources,
            extra_cflags=extra_cflags,
            extra_cuda_cflags=extra_cuda_cflags,
            extra_ldflags=extra_ldflags,
            extra_include_paths=extra_include_paths,
            build_directory=build_directory,
            verbose=verbose,
            with_cuda=with_cuda,
            is_python_module=is_python_module,
            is_standalone=is_standalone,
            keep_intermediates=keep_intermediates,
        )

    return load


def _musa_compiler_args(builder, torch_version):
    torch_major, torch_minor = torch_version.split(".")[:2]
    std_lib = (
        "-std=c++20"
        if (int(torch_major), int(torch_minor)) >= (2, 12)
        else "-std=c++17"
    )
    args = [
        "-O3",
        "-allow-unsupported-compiler" if os.name == "nt" else "",
        "--use_fast_math",
        std_lib,
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
    ]
    if os.environ.get("DS_DEBUG_CUDA_BUILD", "0") == "1":
        args.append("--ptxas-options=-v")
    args += builder.compute_capability_args()
    return args


def replace_musa_cuda_nvcc_args(original: Any) -> Any:
    """Drop the stock nvcc/toolchain probes from CUDAOpBuilder.nvcc_args.

    The stock base-class flags resolve installed_cuda_version() (nvcc under
    CUDA_HOME) and pass an nvcc-only ``--threads=N`` from DS_NVCC_THREADS;
    both die on this stack (MissingCUDAException before any flag is built,
    and mcc rejects --threads outright).  The replacement keeps the (self)
    signature and the build_for_cpu/ROCm delegations, and returns the stock
    flag set minus the probe-dependent parts; arch flags come from the
    patched compute_capability_args.
    """
    import inspect

    import torch

    if not _uses_musa_toolchain(torch):
        return None
    if getattr(original, "__qualname__", None) != "CUDAOpBuilder.nvcc_args":
        return None
    if list(inspect.signature(original).parameters) != ["self"]:
        return None

    @functools.wraps(original)
    def nvcc_args(self):
        if self.build_for_cpu or self.is_rocm_pytorch():
            return original(self)
        return _musa_compiler_args(self, torch.__version__)

    return nvcc_args


def replace_musa_compute_capability_args(original: Any) -> Any:
    """Short-circuit CUDAOpBuilder.compute_capability_args on MUSA.

    The stock implementation probes torch.cuda.get_device_capability,
    TORCH_CUDA_ARCH_LIST or the installed nvcc and filters the result
    through per-builder filter_ccs; RaggedUtilsBuilder's ``cc[0] >= 6``
    rule prunes MUSA cc (3, 1) to an empty list and the stock code raises.
    The MUSA toolchain selects its own targets, so the replacement
    returns [] for MUSA processes while
    keeping the (self, cross_compile_archs=None) signature and the
    build_for_cpu/ROCm delegations.
    """
    import inspect

    import torch

    if not _uses_musa_toolchain(torch):
        return None
    if (
        getattr(original, "__qualname__", None)
        != "CUDAOpBuilder.compute_capability_args"
    ):
        return None
    if list(inspect.signature(original).parameters) != [
        "self",
        "cross_compile_archs",
    ]:
        return None

    @functools.wraps(original)
    def compute_capability_args(self, cross_compile_archs=None):
        if self.build_for_cpu or self.is_rocm_pytorch():
            return original(self, cross_compile_archs)
        return []

    return compute_capability_args


def replace_musa_cuda_nvcc_args_v2(original: Any) -> Any:
    """0.20.1+ variant of the nvcc-args flag repair.

    The 0.20.1+ stock body no longer probes installed_cuda_version()
    itself.  extra_compile_args now checks the CUDA toolkit, and nvcc_args
    still builds the nvcc-only ``--threads=N`` flag from
    DS_NVCC_THREADS, which mcc (clang-14 family) rejects outright, and
    still ends with the probe-dependent arch flags.  The replacement
    keeps the (self) signature and the ROCm delegation only:
    build_for_cpu is gone on this contract and the v1 guard would
    raise AttributeError.  The flag set matches the v1 wrapper
    (mcc-proven 2026-12-10) minus the cross-contract references.
    """
    import torch

    from ..._engine.compat import has_positional_signature

    if not _uses_musa_toolchain(torch):
        return None
    if getattr(original, "__qualname__", None) != "CUDAOpBuilder.nvcc_args":
        return None
    if not has_positional_signature(original, ("self",)):
        return None

    @functools.wraps(original)
    def nvcc_args(self):
        if self.is_rocm_pytorch():
            return original(self)
        return _musa_compiler_args(self, torch.__version__)

    return nvcc_args


def replace_musa_compute_capability_args_v2(original: Any) -> Any:
    """0.20.1+ variant of the empty-arch-table repair.

    The 0.20.1+ body keeps the whole probe chain (jit arch list,
    TORCH_CUDA_ARCH_LIST, torch.cuda.get_device_capability,
    per-builder filter_ccs) but drops the cross_compile_archs
    parameter. RaggedUtilsBuilder requires capability major >= 6, so its
    filter removes MUSA cc (3, 1) and the stock method raises. The
    MUSA toolchain selects targets independently of CUDA arch flags, so the
    replacement returns [] under the new (self) signature, keeping the
    ROCm delegation and dropping the build_for_cpu one that no longer
    exists.
    """
    import torch

    from ..._engine.compat import has_positional_signature

    if not _uses_musa_toolchain(torch):
        return None
    if (
        getattr(original, "__qualname__", None)
        != "CUDAOpBuilder.compute_capability_args"
    ):
        return None
    if not has_positional_signature(original, ("self",)):
        return None

    @functools.wraps(original)
    def compute_capability_args(self):
        if self.is_rocm_pytorch():
            return original(self)
        return []

    return compute_capability_args


def replace_musa_assert_no_cuda_mismatch(original: Any) -> Any:
    """Pass the 0.20.1+ CUDA-version assert on MUSA processes.

    On the 0.20.1+ contract CUDAOpBuilder.extra_compile_args calls the
    module-level assert_no_cuda_mismatch() before any flag method,
    without the MissingCUDAException handler of the 0.19.9 prebuilt
    builder(). installed_cuda_version() needs nvcc under CUDA_HOME
    (/usr/local/musa ships only mcc) and
    torch.version.cuda is None on this stack, so every CUDA-op JIT
    entry dies at extra_compile_args before the loader bridge is
    reached.  The wrapper returns True, the stock success-path value
    (minor mismatch, DS_SKIP_CUDA_CHECK and a matching pair all return
    True; only a major mismatch raises); non-MUSA processes never see
    it because the factory rejects them, and ROCm processes take the
    assert_rocm_toolkit branch of extra_compile_args instead.
    """
    import torch

    from ..._engine.compat import has_positional_signature

    if not _uses_musa_toolchain(torch):
        return None
    if getattr(original, "__qualname__", None) != "assert_no_cuda_mismatch":
        return None
    if not has_positional_signature(original, ()):
        return None

    @functools.wraps(original)
    def assert_no_cuda_mismatch():
        return True

    return assert_no_cuda_mismatch


PATCHES = (
    AttrPatch(
        id="deepspeed.jit.musa-extension-loader",
        target="torch.utils.cpp_extension:load",
        replace=replace_musa_jit_extension_load,
        rationale=(
            "Stock cpp_extension.load drives nvcc/ninja under a CUDA_HOME "
            "contract this stack cannot satisfy (CUDA_HOME=/usr/local/musa "
            "ships only mcc, torch.version.cuda is None), so every "
            "DeepSpeed builder JIT that reaches a real compile dies with "
            "MissingCUDAException before a compiler runs -- the 347-bucket "
            "inference-family failures never even started mcc. The torchada "
            "fork implements the same load() contract for mcc and the "
            "translation header tree (real RaggedUtilsBuilder JIT run: mcc "
            "starts and includes resolve through the translated ATen "
            "headers)."
        ),
        strategy=(
            "Bridge at the torch.utils.cpp_extension module attribute: "
            "jit_load imports load inside the function body (builder.py:636), "
            "so every call site resolves the bridge regardless of apply "
            "timing. The wrapper keeps the stock 14-parameter signature; "
            "calls that are not CUDA builds (with_cuda=False, any SYCL "
            "flavour) forward all 14 parameters to the stock loader, "
            "everything else forwards the 12 CUDA-relevant parameters to "
            "the fork loader. The fork import is deferred to the first "
            "MUSA-routed call: the patch can be applied at the "
            "torch.utils.cpp_extension import boundary while torch's own "
            "body is still executing, where importing torchada would "
            "crash the enclosing import torch, so the factory only runs "
            "cheap probes (MUSA binding and no native CUDA, a find_spec existence "
            "query, the stock 14-name signature) and the wrapper imports "
            "the fork and checks its accepted names on first use, when "
            "the torch world is complete; a fork that stops accepting "
            "the forwarded names raises TrainingMusaAdaptorError at that "
            "call instead of silently falling back. The factory rejects "
            "with None when torch.musa is absent or native CUDA is present, on the "
            "plain torch_musa form (no torchada to bridge to), and on "
            "stock signature drift. No deepspeed clause: the target is a "
            "torch module and the torch-side contract is carried by the "
            "signature probes."
        ),
        upstream=(
            "torch 2.13.0.post1 torch.utils.cpp_extension.load signature "
            "read from source (/opt/build/py312/pytorch); torchada "
            "0.1.112 torchada.utils.cpp_extension.load exercised by the "
            "RaggedUtilsBuilder JIT probe (2026-12-10, "
            "/tmp/tma-ds-rerun-1209/probe-B2-run3.log): the fork load "
            "accepted the 12 forwarded parameters, mcc compiled both cxx "
            "and cu tasks with the fork's include tree, and the failure "
            "moved to the genuine csrc include wall (c10/cuda/"
            "CUDAStream.h, cuda.h) -- an upstream gap, not a probe death. "
            "DeepSpeed builder.py:636 imports load inside jit_load in "
            "every 0.19.2-0.19.9 sdist (both layouts)."
        ),
        remove_when=(
            "Remove once stock torch.utils.cpp_extension.load works on the "
            "MUSA stack without a CUDA_HOME/nvcc contract; re-run the "
            "ragged_ops and fused-adam JIT builds with this patch "
            "disabled."
        ),
    ),
    AttrPatch(
        id="deepspeed.jit.musa-nvcc-args",
        target="deepspeed.ops.op_builder.builder:CUDAOpBuilder.nvcc_args",
        replace=replace_musa_cuda_nvcc_args,
        version_gates=("deepspeed >=0.19.3,<0.20",),
        rationale=(
            "The stock base-class nvcc_args resolves installed_cuda_version() "
            "(nvcc under CUDA_HOME) and adds an nvcc-only --threads=N flag "
            "from DS_NVCC_THREADS; on this stack the probe raises "
            "MissingCUDAException before any flag is built (the 347-bucket "
            "builders share this base class) and mcc, a clang-14 family "
            "compiler, rejects --threads outright (probe: clang-14: error: "
            "unsupported option '--threads=8')."
        ),
        strategy=(
            "Wrap the class-level declaration with qualname and signature "
            "probes (reject with None on drift). build_for_cpu and ROCm "
            "processes delegate to the original implementation. MUSA "
            "builds get the stock flag set minus the probe-dependent "
            "parts: -O3, --use_fast_math, -std=c++20 from torch 2.12 on "
            "(else c++17), the three half-operator undefines, "
            "DS_DEBUG_CUDA_BUILD=1 -> --ptxas-options=-v, then the arch "
            "flags from the patched compute_capability_args. No --threads "
            "and no DS_NVCC_THREADS: mcc decides its own parallelism."
        ),
        upstream=(
            "builder.py base-class CUDAOpBuilder.nvcc_args is md5-identical "
            "across the 0.19.2-0.19.9 sdists (both layouts) and the "
            "installed editable 0.19.9 tree (2026-12-10 audit, "
            "/tmp/tma-ds-rerun-1209/). The stock probe chain "
            "(installed_cuda_version -> CUDA_HOME/nvcc -> "
            "MissingCUDAException) and the DS_NVCC_THREADS --threads flag "
            "were reproduced live on the RaggedUtilsBuilder JIT probe; "
            "mcc accepted the replacement flag set with no compiler-level "
            "flag error (probe-B2-run3.log). Gate floor follows the "
            "family-consistent 0.19.3 line (0.19.2 fragments match but "
            "stay unclaimed); <0.20 is the documented conservative "
            "verification boundary."
        ),
        remove_when=(
            "Remove when the MUSA stack grows an nvcc-compatible toolchain "
            "contract the stock probe can pass, or DeepSpeed ships "
            "MUSA-aware builder flags; re-run the ragged_ops JIT build "
            "with this patch disabled."
        ),
    ),
    AttrPatch(
        id="deepspeed.jit.musa-nvcc-args.top-level-op-builder",
        target="op_builder.builder:CUDAOpBuilder.nvcc_args",
        replace=replace_musa_cuda_nvcc_args,
        version_gates=("deepspeed >=0.19.3,<0.20",),
        rationale=(
            "In a DeepSpeed repo checkout the runtime dispatch resolves "
            "the top-level op_builder modules (tests/conftest.py inserts "
            "the repo root on sys.path, CUDA_Accelerator.op_builder_dir() "
            "prefers the top-level directory), so the top-level "
            "CUDAOpBuilder class object needs the same probe-free flags; "
            "the deepspeed.ops copy is a separate module instance and its "
            "own patch never reaches the classes this dispatch selects."
        ),
        strategy=(
            "Same wrapper and probes as the base patch, bound to the "
            "top-level module's own class declaration. The top-level and "
            "deepspeed.ops copies are independent module instances, so "
            "each gets its own wrapper. On a normal wheel install the "
            "top-level module is never imported and this patch stays "
            "pending."
        ),
        upstream=(
            "Top-level op_builder/ package plus the deepspeed/ops/"
            "op_builder -> ../../op_builder symlink structure verified in "
            "every 0.19.2-0.19.9 sdist; the top-level builder.py "
            "CUDAOpBuilder.nvcc_args body is md5-identical to the "
            "deepspeed.ops copy in each sdist and to the installed "
            "editable 0.19.9 tree (2026-12-10 audit). Wheel installs "
            "expose no top-level module (setup.py find_packages packages "
            "only deepspeed*), so the target stays pending there."
        ),
        remove_when=(
            "Remove together with the base patch; re-run the repo-root "
            "dispatch probe and the ragged_ops JIT build with both "
            "disabled."
        ),
    ),
    AttrPatch(
        id="deepspeed.jit.musa-compute-capability-args",
        target=(
            "deepspeed.ops.op_builder.builder:" "CUDAOpBuilder.compute_capability_args"
        ),
        replace=replace_musa_compute_capability_args,
        version_gates=("deepspeed >=0.19.3,<0.20",),
        rationale=(
            "The stock implementation probes torch.cuda."
            "get_device_capability, TORCH_CUDA_ARCH_LIST or the installed "
            "nvcc, then filters the result through per-builder filter_ccs "
            "rules; RaggedUtilsBuilder's cc[0] >= 6 rule prunes MUSA cc "
            "(3, 1) to an empty list and the stock code raises "
            "RuntimeError. The MUSA toolchain selects its own target "
            "architectures without CUDA gencode flags."
        ),
        strategy=(
            "Wrap with qualname and signature probes (reject with None on "
            "drift). build_for_cpu and ROCm processes delegate to the "
            "original implementation with the caller's "
            "cross_compile_archs. MUSA builds return an empty CUDA flag list "
            "and leave MUSA target selection to the toolchain."
        ),
        upstream=(
            "builder.py base-class CUDAOpBuilder.compute_capability_args "
            "(self, cross_compile_archs=None) is md5-identical across the "
            "0.19.2-0.19.9 sdists (both layouts) and the installed "
            "editable 0.19.9 tree (2026-12-10 audit, "
            "/tmp/tma-ds-rerun-1209/). The filter_ccs -> empty list -> "
            "RuntimeError chain is documented against the 0.19.9 "
            "ragged_utils.py (cc[0] >= 6) and the cc (3, 1) device "
            "identity the probe reported live. Gate floor follows the "
            "family-consistent 0.19.3 line; <0.20 is the documented "
            "conservative verification boundary."
        ),
        remove_when=(
            "Remove when DeepSpeed or the MUSA toolchain defines an arch "
            "flag vocabulary mcc honours; verify the ragged_ops JIT build "
            "and cross-compile callers with this patch disabled."
        ),
    ),
    AttrPatch(
        id="deepspeed.jit.musa-compute-capability-args.top-level-op-builder",
        target="op_builder.builder:CUDAOpBuilder.compute_capability_args",
        replace=replace_musa_compute_capability_args,
        version_gates=("deepspeed >=0.19.3,<0.20",),
        rationale=(
            "Repo-checkout dispatch resolves the top-level op_builder "
            "module instances (see the top-level nvcc-args variant); the "
            "top-level CUDAOpBuilder.compute_capability_args needs the "
            "same MUSA short-circuit for the inference-family builders "
            "the tests actually drive."
        ),
        strategy=(
            "Same wrapper and probes as the base patch, bound to the "
            "top-level module's own class declaration; each module "
            "instance is wrapped independently. On a normal wheel "
            "install the top-level module is never imported and this "
            "patch stays pending."
        ),
        upstream=(
            "Top-level builder.py compute_capability_args body "
            "md5-identical to the deepspeed.ops copy in every "
            "0.19.2-0.19.9 sdist and the installed editable 0.19.9 tree "
            "(2026-12-10 audit); wheel installs expose no top-level "
            "module."
        ),
        remove_when=(
            "Remove together with the base patch; re-run the repo-root "
            "ragged_ops JIT build with both disabled."
        ),
    ),
    AttrPatch(
        id="deepspeed.jit.musa-nvcc-args-v2",
        target="deepspeed.ops.op_builder.builder:CUDAOpBuilder.nvcc_args",
        replace=replace_musa_cuda_nvcc_args_v2,
        version_gates=("deepspeed >=0.20.1,<0.21",),
        rationale=(
            "On the 0.20.1+ contract the stock nvcc_args no longer probes "
            "installed_cuda_version() itself, but it still builds the "
            "nvcc-only --threads=N flag from DS_NVCC_THREADS (mcc, a "
            "clang-14 family compiler, rejects it outright) and still "
            "appends the arch flags from the probe-dependent "
            "compute_capability_args. The v1 patch cannot carry across: "
            "its guard reads self.build_for_cpu, an attribute removed in "
            "0.20.1, and would raise AttributeError before any flag is "
            "returned."
        ),
        strategy=(
            "Same wrapper shape as the v1 patch with the cross-contract "
            "references dropped: qualname and (self)-signature probes "
            "reject with None on drift, ROCm processes delegate to the "
            "original implementation, MUSA builds get the mcc-proven flag "
            "set (-O3, --use_fast_math, -std=c++20 from torch 2.12 on, "
            "the three half-operator undefines, DS_DEBUG_CUDA_BUILD=1 -> "
            "--ptxas-options=-v) plus the arch flags from the v2 "
            "compute_capability_args patch. No --threads and no "
            "DS_NVCC_THREADS: mcc decides its own parallelism. The "
            "Linux-irrelevant -allow-unsupported-compiler placeholder "
            "stays an empty string and is stripped by the stock "
            "strip_empty_entries in extra_compile_args."
        ),
        upstream=(
            "CUDAOpBuilder.nvcc_args method hash 084225a2 identical "
            "across the 0.20.1/0.20.2 sdists and the v0.20.3 tag "
            "(builder.py:1014; build_for_cpu and version_dependent_macros "
            "absent from all three sources). The 0.20.1+ body dropped the "
            "installed_cuda_version probe that selected the C++ dialect "
            "in 0.19.9 but kept DS_NVCC_THREADS and "
            "the arch append. 0.20.0 keeps the old contract with a "
            "drifted nvcc_args body (e792367e, unexecuted) and stays "
            "outside both variant gates as a documented gap. The 0.20.0 "
            "sdist was audited alongside 0.20.1/0.20.2 from "
            "/tmp/deepspeed-sdists-1215/ (2026-12-15 audit, "
            "/tmp/tma-ds-0203-1215/)."
        ),
        remove_when=(
            "Remove when the MUSA stack grows an nvcc-compatible "
            "toolchain contract the stock probe chain can pass, or "
            "DeepSpeed ships MUSA-aware builder flags; re-run the "
            "ragged_ops JIT build with this patch disabled."
        ),
    ),
    AttrPatch(
        id="deepspeed.jit.musa-nvcc-args-v2.top-level-op-builder",
        target="op_builder.builder:CUDAOpBuilder.nvcc_args",
        replace=replace_musa_cuda_nvcc_args_v2,
        version_gates=("deepspeed >=0.20.1,<0.21",),
        rationale=(
            "In a DeepSpeed repo checkout the runtime dispatch resolves "
            "the top-level op_builder modules (tests/conftest.py inserts "
            "the repo root on sys.path, CUDA_Accelerator.op_builder_dir() "
            "prefers the top-level directory), so the top-level "
            "CUDAOpBuilder class object needs the same v2 flags; the "
            "deepspeed.ops copy is a separate module instance and its own "
            "patch never reaches the classes this dispatch selects."
        ),
        strategy=(
            "Same wrapper and probes as the v2 base patch, bound to the "
            "top-level module's own class declaration. The top-level and "
            "deepspeed.ops copies are independent module instances, so "
            "each gets its own wrapper. On a normal wheel install the "
            "top-level module is never imported and this patch stays "
            "pending."
        ),
        upstream=(
            "The deepspeed/ops/op_builder -> ../../op_builder symlink and "
            "the setup.py find_packages(include=['deepspeed', "
            "'deepspeed.*']) packaging are unchanged in the v0.20.3 tag "
            "(9ffa2e8): the repo checkout still resolves two module names "
            "for one physical builder.py (method hash 084225a2 shared "
            "with 0.20.1/0.20.2), while wheel installs ship no top-level "
            "op_builder package (2026-12-15 audit, "
            "/tmp/tma-ds-0203-1215/)."
        ),
        remove_when=(
            "Remove together with the v2 base patch; re-run the "
            "repo-root dispatch probe and the ragged_ops JIT build with "
            "both disabled."
        ),
    ),
    AttrPatch(
        id="deepspeed.jit.musa-compute-capability-args-v2",
        target=(
            "deepspeed.ops.op_builder.builder:" "CUDAOpBuilder.compute_capability_args"
        ),
        replace=replace_musa_compute_capability_args_v2,
        version_gates=("deepspeed >=0.20.1,<0.21",),
        rationale=(
            "The 0.20.1+ compute_capability_args drops the "
            "cross_compile_archs parameter but keeps the whole probe "
            "chain (jit arch list, TORCH_CUDA_ARCH_LIST, torch.cuda."
            "get_device_capability, per-builder filter_ccs): "
            "RaggedUtilsBuilder's minimum major of 6 still prunes MUSA cc "
            "(3, 1) to an empty list and the stock code raises "
            "RuntimeError. CUDA gencode flags do not select mcc targets. "
            "The v1 patch cannot carry across: its probe "
            "pins the old (self, cross_compile_archs) signature and its "
            "guard reads self.build_for_cpu."
        ),
        strategy=(
            "Qualname and new single-(self)-signature probes reject with "
            "None on drift. ROCm processes delegate to the original "
            "implementation. MUSA builds return an empty CUDA flag list "
            "and leave MUSA target selection to the toolchain."
        ),
        upstream=(
            "compute_capability_args method hash 37140cc7 with the "
            "(self) signature identical across the 0.20.1/0.20.2 sdists "
            "and the v0.20.3 tag (builder.py:745; line offsets only "
            "between the three sources). The 0.19.9/0.20.0 line is "
            "ca7cfce8 with (self, cross_compile_archs=None), which the "
            "signature probe rejects on its own. 2026-12-15 audit, "
            "/tmp/tma-ds-0203-1215/."
        ),
        remove_when=(
            "Remove when DeepSpeed or the MUSA toolchain defines an arch "
            "flag vocabulary mcc honours; verify the ragged_ops JIT "
            "build and cross-compile callers with this patch disabled."
        ),
    ),
    AttrPatch(
        id="deepspeed.jit.musa-compute-capability-args-v2.top-level-op-builder",
        target="op_builder.builder:CUDAOpBuilder.compute_capability_args",
        replace=replace_musa_compute_capability_args_v2,
        version_gates=("deepspeed >=0.20.1,<0.21",),
        rationale=(
            "Repo-checkout dispatch resolves the top-level op_builder "
            "module instances (see the v2 top-level nvcc-args variant); "
            "the top-level CUDAOpBuilder.compute_capability_args needs "
            "the same MUSA short-circuit for the inference-family "
            "builders the tests actually drive."
        ),
        strategy=(
            "Same wrapper and probes as the v2 base patch, bound to the "
            "top-level module's own class declaration; each module "
            "instance is wrapped independently. On a normal wheel "
            "install the top-level module is never imported and this "
            "patch stays pending."
        ),
        upstream=(
            "Top-level builder.py is the symlink twin of the "
            "deepspeed.ops copy in the v0.20.3 tag (37140cc7 shared "
            "with 0.20.1/0.20.2); wheel installs expose no top-level "
            "module (2026-12-15 audit, /tmp/tma-ds-0203-1215/)."
        ),
        remove_when=(
            "Remove together with the v2 base patch; re-run the "
            "repo-root ragged_ops JIT build with both disabled."
        ),
    ),
    AttrPatch(
        id="deepspeed.jit.musa-cuda-mismatch-bypass",
        target="deepspeed.ops.op_builder.builder:assert_no_cuda_mismatch",
        replace=replace_musa_assert_no_cuda_mismatch,
        version_gates=("deepspeed >=0.20.1,<0.21",),
        rationale=(
            "On the 0.20.1+ contract CUDAOpBuilder.extra_compile_args "
            "calls the module-level assert_no_cuda_mismatch() before any "
            "flag method. The 0.19.9 prebuilt builder() caught "
            "MissingCUDAException, but this new call also precedes JIT: "
            "installed_cuda_version() needs nvcc under CUDA_HOME "
            "(/usr/local/musa ships only mcc) and torch.version.cuda is "
            "None on this stack, so every CUDA-op JIT entry would die at "
            "extra_compile_args (v0.20.3 builder.py:962) before the "
            "loader bridge is reached -- the same probe death the v1 "
            "nvcc-args patch removed for the 0.19.9 line."
        ),
        strategy=(
            "Replace the module attribute: extra_compile_args resolves "
            "assert_no_cuda_mismatch as a module global at call time, so "
            "the swap intercepts every call regardless of apply timing. "
            "Qualname and empty-signature probes reject with None on "
            "drift (the 0.19.9 function takes a name parameter and is "
            "rejected even if a gate ever widens). The wrapper returns "
            "True, the stock success-path value: minor mismatch, "
            "DS_SKIP_CUDA_CHECK and a matching pair all return True in "
            "the stock body, only a major mismatch raises. ROCm "
            "processes never reach the call (their extra_compile_args "
            "branch calls assert_rocm_toolkit instead) and non-MUSA "
            "processes are rejected by the factory."
        ),
        upstream=(
            "assert_no_cuda_mismatch is a module-level no-argument "
            "function on 0.20.1/0.20.2/0.20.3 (builder.py:224 in "
            "v0.20.3); its call site moved from CUDAOpBuilder.builder (0.19.9 "
            "builder.py:852, assert_no_cuda_mismatch(self.name) with the "
            "name parameter) to the top of "
            "CUDAOpBuilder.extra_compile_args (v0.20.3 builder.py:962, "
            "bare module-global call) with no DS_IGNORE_CUDA_DETECTION "
            "or try/except guard around it. 2026-12-15 audit, "
            "/tmp/tma-ds-0203-1215/."
        ),
        remove_when=(
            "Remove when this stack grows a real CUDA_HOME/nvcc pair the "
            "stock assert can pass, or when DeepSpeed gates the assert "
            "behind DS_IGNORE_CUDA_DETECTION as the is_compatible probe "
            "is gated (v0.20.3 builder.py:881); re-run the ragged_ops "
            "JIT build with this patch disabled."
        ),
    ),
    AttrPatch(
        id="deepspeed.jit.musa-cuda-mismatch-bypass.top-level-op-builder",
        target="op_builder.builder:assert_no_cuda_mismatch",
        replace=replace_musa_assert_no_cuda_mismatch,
        version_gates=("deepspeed >=0.20.1,<0.21",),
        rationale=(
            "Repo-checkout dispatch resolves the top-level op_builder "
            "module instances (see the v2 top-level nvcc-args variant); "
            "the top-level module's extra_compile_args resolves the "
            "assert as its own module global, so the bypass must be "
            "installed on that module too or the top-level builder "
            "chain dies at the same assert."
        ),
        strategy=(
            "Same wrapper and probes as the base bypass patch, bound to "
            "the top-level module's own function object; each module "
            "instance is wrapped independently. On a normal wheel "
            "install the top-level module is never imported and this "
            "patch stays pending."
        ),
        upstream=(
            "Top-level builder.py is the symlink twin of the "
            "deepspeed.ops copy in the v0.20.3 tag; the module-level "
            "assert_no_cuda_mismatch and its extra_compile_args call "
            "site are identical in both module names (2026-12-15 audit, "
            "/tmp/tma-ds-0203-1215/)."
        ),
        remove_when=(
            "Remove together with the base bypass patch; re-run the "
            "repo-root ragged_ops JIT build with both disabled."
        ),
    ),
)
