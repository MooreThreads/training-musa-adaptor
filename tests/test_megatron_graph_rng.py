import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.megatron import graph_rng as patch


@pytest.fixture
def backend(monkeypatch):
    class NativeGraph:
        pass

    class Graph(NativeGraph):
        pass

    class Generator:
        def __init__(self, device="musa", index=1):
            self.device = NS(type=device, index=index)

    native = Mock()
    load = Mock(return_value=native)
    monkeypatch.setattr(patch, "_load_register", load)
    musa = NS(
        MUSAGraph=Graph,
        current_device=lambda: 1,
        is_current_stream_capturing=lambda: False,
        get_device_capability=lambda: (3, 1),
    )
    torch = NS(
        version=NS(git_version="2.9.0"),
        musa=musa,
        cuda=NS(CUDAGraph=Graph),
        _C=NS(Generator=Generator),
    )
    vendor = NS(
        version=NS(git_version="2.9.0"),
        _MUSAC=NS(_MUSAGraph=NativeGraph),
    )
    yield torch, vendor, native, load
    patch.uninstall()


@pytest.mark.parametrize("index", [None, -1, 1])
def test_register_passes_real_objects_and_undo(backend, index):
    torch, vendor, native, load = backend
    assert patch._install_binding(torch, vendor)
    assert not patch._install_binding(torch, vendor)
    graph = torch.cuda.CUDAGraph()
    gen = torch._C.Generator(index=index)
    assert graph.register_generator_state(gen) is native.return_value
    native.assert_called_once_with(graph, gen)
    load.assert_called_once_with(vendor)
    patch.uninstall()
    assert not hasattr(type(graph), "register_generator_state")


def test_invalid_generator_or_capture_never_reaches_native(backend):
    torch, vendor, native, _ = backend
    assert patch._install_binding(torch, vendor)
    graph = torch.musa.MUSAGraph()
    for value in (object(), torch._C.Generator(device="cpu")):
        with pytest.raises(TypeError, match="MUSA generator"):
            graph.register_generator_state(value)
    with pytest.raises(ValueError, match="devices must match"):
        graph.register_generator_state(torch._C.Generator(index=4))
    torch.musa.is_current_stream_capturing = lambda: True
    with pytest.raises(RuntimeError, match="before graph capture"):
        graph.register_generator_state(torch._C.Generator())
    native.assert_not_called()


@pytest.mark.parametrize("failure", ["capability", "graph", "base", "provided"])
def test_declines_unaudited_runtime(backend, failure):
    torch, vendor, _, load = backend
    if failure == "capability":
        torch.musa.get_device_capability = lambda: (2, 2)
    elif failure == "graph":
        torch.cuda.CUDAGraph = object
    elif failure == "base":
        vendor._MUSAC._MUSAGraph = object
    else:
        torch.musa.MUSAGraph.register_generator_state = lambda self, g: None
    assert not patch._install_binding(torch, vendor)
    load.assert_not_called()


def test_build_failure_preserves_graph_class(backend):
    torch, vendor, _, load = backend
    load.side_effect = OSError("no headers")
    with pytest.raises(OSError, match="no headers"):
        patch._install_binding(torch, vendor)
    assert not hasattr(torch.musa.MUSAGraph, "register_generator_state")


def test_uninstall_preserves_other_owner(backend):
    torch, vendor, _, _ = backend
    assert patch._install_binding(torch, vendor)

    def other(self, generator):
        return generator

    torch.musa.MUSAGraph.register_generator_state = other
    patch.uninstall()
    assert torch.musa.MUSAGraph.register_generator_state is other


def _sample_capture(warmups, explicit):
    events = list(range(warmups))
    for device_idx in range(torch.cuda.device_count()):
        events.append(torch.cuda.default_generators[device_idx])
    events.extend(explicit)
    return events


def test_capture_scopes_only_the_default_generator_loop(backend, monkeypatch):
    vendor_torch, _, _, _ = backend
    monkeypatch.setitem(sys.modules, "torch", vendor_torch)
    monkeypatch.setattr(patch, "musa_available", lambda: True)
    graph = vendor_torch.cuda.CUDAGraph
    graph.register_generator_state = Mock()
    vendor_torch.cuda.device_count = lambda: 3
    vendor_torch.cuda.current_device = lambda: 1
    vendor_torch.cuda.default_generators = ["first", "second", "third"]
    monkeypatch.setitem(_sample_capture.__globals__, "torch", vendor_torch)
    assert patch._register_local_default(_sample_capture) is None
    monkeypatch.setattr(patch, "_owned", (graph, graph.register_generator_state))
    replacement = patch._register_local_default(_sample_capture)
    assert replacement(3, ["model", "tensor"]) == [0, 1, 2, "second", "model", "tensor"]
    assert _sample_capture(2, []) == [0, 1, "first", "second", "third"]


def test_capture_declines_when_source_unavailable(backend, monkeypatch):
    import inspect

    vendor_torch, _, _, _ = backend
    monkeypatch.setitem(sys.modules, "torch", vendor_torch)
    monkeypatch.setattr(patch, "musa_available", lambda: True)
    graph = vendor_torch.cuda.CUDAGraph
    graph.register_generator_state = Mock()
    monkeypatch.setattr(patch, "_owned", (graph, graph.register_generator_state))
    monkeypatch.setattr(
        inspect, "getsourcelines", Mock(side_effect=OSError("no source"))
    )
    assert patch._register_local_default(_sample_capture) is None
