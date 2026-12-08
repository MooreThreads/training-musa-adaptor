"""Expose native graph generator registration for Core's graph-safe RNG tracker."""

from __future__ import annotations

import functools
import hashlib
import inspect
import textwrap
from pathlib import Path
from types import CodeType, FunctionType

from ..._engine import AttrPatch, HookPatch
from ...backends import musa_available

_ID = "megatron.tensor-parallel.graph-rng.native-registration"
_GATES = ("megatron-core >=0.20,<0.21", "torch_musa >=2.9,<2.10")
_owned = None


def _load_register(torch_musa):
    from torch.utils.cpp_extension import load
    from torch_musa.utils.musa_extension import include_paths

    src = Path(__file__).resolve().parents[2] / "_native" / "musa_graph_rng.cpp"
    library = Path(torch_musa.__file__).resolve().parent / "lib" / "libmusa_kernels.so"
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    return load(
        name=f"_tma_musa_graph_rng_{digest}",
        sources=[str(src)],
        extra_include_paths=include_paths(),
        extra_ldflags=[str(library)],
        extra_cflags=["-O1", "-g0"],
        with_cuda=False,
        verbose=False,
    ).register_generator_state


def _install_binding(torch, torch_musa):
    global _owned
    cls = torch.musa.MUSAGraph
    if (
        _owned is not None
        or hasattr(cls, "register_generator_state")
        or cls is not torch.cuda.CUDAGraph
        or cls.__bases__ != (torch_musa._MUSAC._MUSAGraph,)
        or torch.musa.get_device_capability() != (3, 1)
    ):
        return False
    native = _load_register(torch_musa)

    def register_generator_state(self, generator):
        if (
            not isinstance(generator, torch._C.Generator)
            or generator.device.type != "musa"
        ):
            raise TypeError("MUSA graph registration requires a MUSA generator")
        # The native state creates its seed and offset tensors on the active device.
        index = generator.device.index
        if index is not None and index >= 0 and index != torch.musa.current_device():
            raise ValueError("generator and current MUSA devices must match")
        if torch.musa.is_current_stream_capturing():
            raise RuntimeError("register the MUSA generator before graph capture")
        return native(self, generator)

    cls.register_generator_state = register_generator_state
    _owned = (cls, register_generator_state)
    return True


def install():
    if not musa_available():
        return False
    import torch
    import torch_musa

    return _install_binding(torch, torch_musa)


def uninstall():
    global _owned
    if _owned is not None:
        cls, method = _owned
        if vars(cls).get("register_generator_state") is method:
            del cls.register_generator_state
        _owned = None


def _register_local_default(original):
    if (
        not musa_available()
        or inspect.unwrap(original) is not original
        or original.__closure__
    ):
        return None
    import torch

    graph = torch.cuda.CUDAGraph
    if graph is not torch.musa.MUSAGraph or _owned != (
        graph,
        vars(graph).get("register_generator_state"),
    ):
        return None
    try:
        lines, start = inspect.getsourcelines(original)
    except (OSError, TypeError):
        return None
    source = textwrap.dedent("".join(lines))
    loop = "for device_idx in range(torch.cuda.device_count()):"
    if source.count(loop) != 1:
        return None
    source = source.replace(loop, "for device_idx in (torch.cuda.current_device(),):")
    unit = compile(
        "\n" * (start - 1) + source,
        original.__code__.co_filename,
        "exec",
        dont_inherit=True,
    )
    (code,) = (
        obj
        for obj in unit.co_consts
        if isinstance(obj, CodeType) and obj.co_name == original.__name__
    )
    local = FunctionType(
        code, original.__globals__, original.__name__, original.__defaults__
    )
    local.__kwdefaults__ = original.__kwdefaults__
    return functools.update_wrapper(local, original)


PATCHES = (
    HookPatch(
        id=_ID,
        trigger="megatron.core.tensor_parallel.random",
        run=install,
        undo=uninstall,
        version_gates=_GATES,
        rationale="Core uses a non-default generator during graph capture. This torch_musa build exports native MUSAGraph generator registration but omits it from the Python graph class.",
        strategy="Bind the installed MUSAGraph method through its existing pybind graph and Torch Generator types. Native registration owns the state, seed and replay offsets for each generator.",
        upstream="Core 0.20.1 tensor_parallel/random.py and torch_musa ea46892e csrc/core/Graph.cpp and csrc/aten/musa/MUSAGraph.cpp.",
        remove_when="The vendor Python class exposes the native registration and the graph-safe RNG tracker and replay tests pass.",
    ),
    AttrPatch(
        id="megatron.local-graph.default-generator",
        target="megatron.core.transformer.cuda_graphs:_CudaGraphRunner.create_fwd_graph",
        version_gates=_GATES,
        replace=_register_local_default,
        rationale="Each S5000 graph owns its device's RNG state. Core registers every visible device's default generator on one graph before capture.",
        strategy="Prepare and register the current device's default generator in the audited loop. Retain the original warmup, explicit generator tracking, capture and global state.",
        upstream="Core 0.20.1 transformer/cuda_graphs.py:_CudaGraphRunner.create_fwd_graph and torch_musa ea46892e MUSAGraph.cpp.",
        remove_when="Core scopes default RNG state registration to each graph's device and the eight-rank local pipeline graph passes.",
    ),
)
