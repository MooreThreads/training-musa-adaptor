"""CPU-safe lifecycle tests plus optional real MUSA/torchada contracts.

Unit tests use small synthetic modules: importing this test file never imports
an accelerator dependency. Only tests requesting the ``torch`` fixture require
a usable MUSA device; adapter availability alone is not enough to run them.

Engine API notes (``Engine.install()``/``uninstall()``, dict ``report()``,
``TRAINING_MUSA_ADAPTOR_*`` switches):

- hooks run at the real before-exec boundary, so engine-level hook tests use
  synthetic *importable* modules instead of a pre-stubbed ``megatron`` root
  (the engine never re-runs a hook for an already-imported trigger --
  that is the phase_missed contract, and it is asserted here);
- the hook declines (skipped) instead of raising when no MUSA device is
  visible: CPU/CUDA processes keep original behavior;
- subprocess rounds pin the real megatron/transformers trigger boundaries in
  both import orders.
"""

from __future__ import annotations

import dataclasses
import importlib
import os
import subprocess
import sys
import textwrap
import types

import pytest

# The unit process must never auto-activate the global engine: hardware
# contracts below drive ``backends.torch_cuda`` directly and engine-level
# tests build private Engine instances with their own environment.
os.environ["TRAINING_MUSA_ADAPTOR_AUTOLOAD"] = "0"
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

from training_musa_adaptor._engine import Engine  # noqa: E402
from training_musa_adaptor._engine.errors import MusaUnavailable  # noqa: E402
from training_musa_adaptor.backends import torch_cuda  # noqa: E402


@pytest.fixture
def engine(monkeypatch) -> Engine:
    """A private registry, so tests never touch the process-wide one."""
    for name in list(os.environ):
        if name.startswith("TRAINING_MUSA_ADAPTOR"):
            monkeypatch.delenv(name)
    fresh = Engine()
    yield fresh
    fresh.uninstall()


@pytest.fixture
def fake_package(tmp_path, monkeypatch):
    """Create an importable throw-away module on ``sys.path``.

    Returns a factory ``make(name, source)`` that writes ``<tmp>/<name>.py``.
    Modules created this way are removed from ``sys.modules`` at teardown.
    """
    root = tmp_path / "fakepkgs"
    root.mkdir()
    monkeypatch.syspath_prepend(str(root))
    created: list[str] = []

    def make(name: str, source: str) -> str:
        path = root / f"{name}.py"
        path.write_text(textwrap.dedent(source))
        created.append(name)
        return name

    yield make

    for name in created:
        sys.modules.pop(name, None)


@pytest.fixture
def fake_backend(monkeypatch):
    """Model the public torch/torchada API without touching a real runtime."""
    state = {"available": True, "patched": False, "adapter_calls": 0}

    class Tensor:
        type_name = "torch.musa.FloatTensor"

        def type(self, *args, **kwargs):
            return self if args or kwargs else self.type_name

        def musa(self, *args, **kwargs):
            return "original", args, kwargs

        def to(self, *args, **kwargs):
            return "to", args, kwargs

    class Device:
        def __init__(self, device, index=None):
            if isinstance(device, Device):
                self.type, self.index = device.type, device.index
            else:
                kind, _, suffix = device.partition(":")
                self.type = kind
                self.index = int(suffix) if suffix else index
            if self.index is not None and self.index < 0:
                raise RuntimeError("Device index must not be negative")

        def __str__(self):
            return self.type if self.index is None else f"{self.type}:{self.index}"

    torch = types.ModuleType("torch")
    torch.Tensor = Tensor
    torch.device = Device
    torch.preserve_format = object()
    cuda = types.ModuleType("torch.cuda")
    cuda.is_available = lambda: False
    cuda.CUDAGraph = object()
    # Stock CUDA-spelled graph surface of an unadapted build: present but not
    # the MUSA implementations.
    cuda.graph = object()
    cuda.graph_pool_handle = object()
    cuda.is_current_stream_capturing = object()
    musa = types.ModuleType("torch_musa")
    musa.is_available = lambda: state["available"]
    musa.MUSAGraph = object()
    musa.graph = object()
    musa.graph_pool_handle = object()
    musa.is_current_stream_capturing = object()
    graphs = types.ModuleType("torch.musa.graphs")
    musa.graphs = graphs
    torch.cuda, torch.musa = cuda, musa
    adapter = types.ModuleType("torchada")
    adapter.is_patched = lambda: state["patched"]
    adapter.is_musa_platform = lambda: True
    # Pin the verified floor: the fake wheel must pass apply()'s gate.
    adapter.__version__ = "0.1.112"

    def apply_patches():
        state["patched"] = True
        state["adapter_calls"] += 1
        torch.external_adapter_marker = True
        # Faithful to torchada 0.1.112 with TORCHADA_FORCE_CUDA_AVAILABLE=1:
        # the adapter itself routes the availability probe and the graph
        # class on torch.cuda; the graphs-module CUDAGraph binding is this
        # project's gap filler on top.
        torch.cuda.is_available = torch.musa.is_available
        if hasattr(torch.musa, "MUSAGraph"):
            torch.cuda.CUDAGraph = torch.musa.MUSAGraph

    adapter.apply_patches = apply_patches
    for name, module in {
        "torch": torch,
        "torch.cuda": cuda,
        "torch.cuda.graphs": graphs,
        # Keep a previously imported real Inductor from resolving this fake torch.
        "torch._inductor.codegen": None,
        "torch_musa": musa,
        "torchada": adapter,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    # Preserve any unrelated real-runtime backend state a caller already owns.
    monkeypatch.setattr(torch_cuda, "_APPLIED", False)
    monkeypatch.setattr(torch_cuda, "_OVERRIDES", [])
    monkeypatch.setattr(torch_cuda, "_FLAGS", [])
    yield types.SimpleNamespace(
        torch=torch, adapter=adapter, state=state, graphs=graphs
    )
    torch_cuda.unapply()


def test_backend_import_is_lazy():
    env = dict(
        os.environ,
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="0",
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from training_musa_adaptor.backends import torch_cuda; "
            "torch_cuda.torchada_version(); torch_cuda.unapply(); "
            "assert not torch_cuda.is_applied(); "
            "assert not {'torch', 'torch_musa', 'torchada'} & sys.modules.keys()",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_patch_registration_is_lazy():
    """patches/ must import without torch, torchada or any framework."""
    env = dict(
        os.environ,
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="0",
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import training_musa_adaptor.patches as p; "
            "assert len(p.PATCHES) >= 5; "
            "assert not {'torch', 'torch_musa', 'torchada', 'transformers', "
            "'megatron'} & sys.modules.keys(), sys.modules.keys()",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_apply_unapply_reinstall_restores_exact_bindings(fake_backend):
    torch = fake_backend.torch
    originals = (dict(vars(torch.Tensor)), dict(vars(fake_backend.graphs)))
    torch_cuda.unapply()  # Safe before activation.
    torch_cuda.apply()
    first_type = torch.Tensor.type
    first_musa = torch.Tensor.musa
    assert torch_cuda.is_applied()
    # torchada owns these routings; our gap filler owns the graphs module.
    assert torch.cuda.is_available is torch.musa.is_available
    assert torch.cuda.CUDAGraph is torch.musa.MUSAGraph
    assert fake_backend.graphs.CUDAGraph is torch.musa.MUSAGraph
    torch_cuda.apply()
    assert torch.Tensor.type is first_type
    assert torch.Tensor.musa is first_musa
    assert fake_backend.state["adapter_calls"] == 1

    torch_cuda.unapply()
    assert not torch_cuda.is_applied()
    assert not torch_cuda._OVERRIDES
    # The adapter's own routing is not ours to undo (fresh process removes
    # it); only project-owned bindings are restored.
    assert torch.cuda.is_available is torch.musa.is_available
    assert torch.cuda.CUDAGraph is torch.musa.MUSAGraph
    assert dict(vars(torch.Tensor)) == originals[0]
    assert dict(vars(fake_backend.graphs)) == originals[1]
    assert torch.external_adapter_marker  # External adapter is not reversible.
    assert fake_backend.adapter.is_patched()
    torch_cuda.unapply()

    torch_cuda.apply()
    assert torch.Tensor.type is not first_type
    assert torch.Tensor.type.__wrapped__ is originals[0]["type"]
    assert torch.Tensor.musa.__wrapped__ is originals[0]["musa"]
    assert fake_backend.state["adapter_calls"] == 1


def test_ensure_cuda_compat_is_the_idempotent_helper(fake_backend):
    """one helper every framework hook calls; the first call
    owns the layer, later calls decline without acquiring undo ownership."""
    assert torch_cuda.ensure_cuda_compat() is True
    assert torch_cuda.is_applied()
    assert torch_cuda.ensure_cuda_compat() is False  # already active
    assert fake_backend.state["adapter_calls"] == 1
    torch_cuda.unapply()
    assert torch_cuda.ensure_cuda_compat() is True  # re-installs cleanly
    assert fake_backend.state["adapter_calls"] == 1


def test_ensure_cuda_compat_declines_without_musa_and_skips_torchada(fake_backend):
    """CPU/CUDA processes keep original behavior: no torchada import."""
    fake_backend.state["available"] = False
    monkeypatched = sys.modules["torchada"]
    assert torch_cuda.ensure_cuda_compat() is False
    assert not torch_cuda.is_applied()
    assert fake_backend.state["adapter_calls"] == 0
    assert not torch_cuda._OVERRIDES
    assert sys.modules["torchada"] is monkeypatched  # never even looked up


def test_generator_graphsafe_methods_are_restored_from_real_class(fake_backend):
    """The adapter's Generator factory proxy drops graph-safe RNG methods that
    Megatron's CudaRNGStatesTracker asserts on the class; every real generator
    instance still carries them, so delegate from the real class."""
    torch = fake_backend.torch

    class RealGenerator:
        def graphsafe_set_state(self, state):
            return None

        def graphsafe_get_state(self):
            return None

        def clone_state(self):
            return None

    class GeneratorProxy:
        """Adapter-style factory: instances are real generators."""

        def __new__(cls, device=None):
            return RealGenerator()

    torch._C = types.SimpleNamespace(Generator=RealGenerator)
    torch.Generator = GeneratorProxy
    torch_cuda.apply()
    assert torch.Generator.graphsafe_get_state is RealGenerator.graphsafe_get_state
    assert torch.Generator.graphsafe_set_state is RealGenerator.graphsafe_set_state
    assert torch.Generator.clone_state is RealGenerator.clone_state
    torch_cuda.unapply()
    for name in ("graphsafe_set_state", "graphsafe_get_state", "clone_state"):
        assert name not in vars(GeneratorProxy)


def test_generator_restore_is_noop_without_proxy(fake_backend):
    """No wrapper, nothing to restore: the real class stays untouched."""
    torch = fake_backend.torch

    class RealGenerator:
        def clone_state(self):
            return None

    torch._C = types.SimpleNamespace(Generator=RealGenerator)
    torch.Generator = RealGenerator
    before = dict(vars(RealGenerator))
    torch_cuda.apply()
    assert dict(vars(RealGenerator)) == before


def test_no_musa_device_does_not_import_adapter(fake_backend, monkeypatch):
    fake_backend.state["available"] = False
    monkeypatch.setitem(sys.modules, "torchada", None)
    original_type = fake_backend.torch.Tensor.type
    with pytest.raises(MusaUnavailable, match="no MUSA device"):
        torch_cuda.apply()
    assert fake_backend.torch.Tensor.type is original_type
    assert fake_backend.state["adapter_calls"] == 0
    assert not torch_cuda.is_applied()
    assert not torch_cuda._OVERRIDES


@pytest.mark.parametrize("dependency", ["torch", "torch_musa"])
def test_missing_dependencies_are_actionable(fake_backend, monkeypatch, dependency):
    monkeypatch.setitem(sys.modules, dependency, None)
    with pytest.raises(MusaUnavailable, match="not importable"):
        torch_cuda.apply()
    assert not torch_cuda.is_applied()
    assert not torch_cuda._OVERRIDES


def test_missing_torchada_fails_loud_without_native_fallback(fake_backend, monkeypatch):
    """The native fallback is retired: no torchada, no layer."""
    monkeypatch.setitem(sys.modules, "torchada", None)
    with pytest.raises(MusaUnavailable, match="MooreThreads torchada wheel"):
        torch_cuda.apply()
    assert not torch_cuda.is_applied()
    assert fake_backend.state["adapter_calls"] == 0
    assert not torch_cuda._OVERRIDES


def test_adapter_below_the_verified_floor_is_rejected(fake_backend):
    """Older wheels silently leave CUDA spellings unpatched underneath."""
    fake_backend.adapter.__version__ = "0.1.100"
    with pytest.raises(MusaUnavailable, match="0.1.112"):
        torch_cuda.apply()
    assert not torch_cuda.is_applied()
    assert fake_backend.state["adapter_calls"] == 0
    assert not torch_cuda._OVERRIDES


def test_version_tuple_parses_leading_digit_segments():
    assert torch_cuda._version_tuple("0.1.112") == (0, 1, 112)
    assert torch_cuda._version_tuple("0.1.117.post1") == (0, 1, 117)
    assert torch_cuda._version_tuple("0.1.113a1") == (0, 1, 113)
    assert torch_cuda._version_tuple("1.2") == (1, 2)
    assert torch_cuda._version_tuple("") == (0,)


@pytest.mark.musa
def test_cuda_spellings_resolve_to_musa_under_torchada(torch):
    """Keep the cuda-spelling behaviors the retired native fallback covered.

    torchada routes them (probe 2026-12-07); ``pin_memory(device='cuda')``
    is the retired translation's boundary: without it the call now fails
    loudly with the ATen_cuda loader error instead of silently mis-pinning.
    Availability itself is env-gated via ``TORCHADA_FORCE_CUDA_AVAILABLE``
    (read once at torchada import, so an in-process probe cannot control it);
    the subprocess probe test below owns that contract.
    """
    assert torch.zeros(2, device="cuda").device.type == "musa"
    assert torch.zeros(2, device="cuda").is_cuda
    assert torch.device("cuda:0").type == "musa"
    assert torch.Generator(device="cuda").device.type == "musa"
    with pytest.raises(RuntimeError, match="ATen_cuda"):
        torch.zeros(2).pin_memory(device="cuda")


@pytest.mark.musa
def test_factory_device_contexts_subprocess(tmp_path):
    """Cold constructor caches preserve meta models, nesting and like
    semantics under the torchada-bound layer, and again under the vendor
    stack that adds another factory wrapper (TE, as in swift.megatron);
    torch.amp.autocast stays a class with a translated device_type across
    the whole chain."""
    from tests.conftest import integration_env

    runtime = pytest.importorskip("torch")
    pytest.importorskip("torch_musa")
    if not runtime.musa.is_available():
        pytest.skip("no visible MUSA device")
    code = """
import torch
from torch.utils._device import _device_constructors
from training_musa_adaptor.backends import torch_cuda
_device_constructors.cache_clear()
torch_cuda.apply()
assert isinstance(torch.amp.autocast, type)
assert torch.amp.autocast('cuda', enabled=False).device == 'musa'

def check():
    cpu = torch.ones(2, device='cpu')
    with torch.device('meta'):
        assert torch.empty(2).device.type == 'meta'
        assert torch.empty(2, device='cpu').device.type == 'cpu'
        assert torch.zeros_like(cpu).device.type == 'cpu'
        model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.Linear(32, 8))
        assert all(p.is_meta for p in model.parameters())
        with torch.device('cpu'):
            assert torch.ones(2).device.type == 'cpu'
        assert torch.zeros(2).device.type == 'meta'
    assert torch.empty(2).device.type == 'cpu'
    torch.set_default_device('meta')
    try:
        assert torch.arange(3).device.type == 'meta'
        assert torch.ones_like(cpu).device.type == 'cpu'
    finally:
        torch.set_default_device(None)
    with torch.device('cuda:0'):
        assert torch.empty(2).device.type == 'musa'

check()  # torchada's factory translation under the active layer.
try:
    import transformer_engine
except ImportError:
    print('TE_MISSING')  # vendor-stack composition stays stack acceptance
else:
    check()  # TE adds another factory wrapper layer, as in swift.megatron.
torch_cuda.unapply()
with torch.device('meta'):
    assert torch.empty(2).device.type == 'meta'
print('DEVICE_CONTEXT_OK')
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=integration_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "DEVICE_CONTEXT_OK" in result.stdout
    if "TE_MISSING" in result.stdout:
        pytest.skip(
            "transformer_engine unavailable: torchada-layer factory checks passed; "
            "TE composition is stack-machine acceptance"
        )


def _module_available(name: str) -> bool:
    """find_spec that tolerates a missing parent package.

    importlib.util.find_spec("megatron.core") imports the parent "megatron"
    to resolve the dotted name and raises ModuleNotFoundError when that
    parent is absent -- treat that as "not available".
    """
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


@pytest.mark.musa
def test_rng_megatron_tracker_and_te_initialization(tmp_path):
    """megatron's RNG tracker and TE initialization compose under the
    torchada-bound layer (explicit backend apply; autoload alone does not
    apply it). The retired fallback's torch.cuda.random module aliases are
    gone: torchada leaves that module real, per-API routing runs through
    the wrapper (test_torchada_streams_events_and_rng)."""
    from tests.conftest import integration_env

    runtime = pytest.importorskip("torch")
    pytest.importorskip("torch_musa")
    if not runtime.musa.is_available():
        pytest.skip("no visible MUSA device")
    for name in ("megatron.core", "transformer_engine"):
        if not _module_available(name):
            pytest.skip(f"{name} unavailable")
    code = """
import torch
from training_musa_adaptor.backends import torch_cuda

torch_cuda.apply()  # autoload alone does not apply the backend mapping.

device = min(1, torch.musa.device_count() - 1)
torch.musa.set_device(device)

from megatron.core.tensor_parallel.random import CudaRNGStatesTracker
from transformer_engine.pytorch import LayerNormLinear

tracker = CudaRNGStatesTracker()
outer_state = torch.musa.get_rng_state()
tracker.add('model-parallel-rng', 123)
assert torch.equal(outer_state, torch.musa.get_rng_state())
torch.musa.manual_seed(123)
reference1 = torch.rand(16, device='musa')
reference2 = torch.rand(16, device='musa')
torch.musa.set_rng_state(outer_state)
cpu_state = torch.get_rng_state()
with tracker.fork():
    assert torch.equal(torch.rand(16, device='musa'), reference1)
assert torch.equal(outer_state, torch.musa.get_rng_state())
try:
    with tracker.fork():
        assert torch.equal(torch.rand(16, device='musa'), reference2)
        raise ValueError('exercise RNG restoration on exception')
except ValueError:
    pass
assert torch.equal(outer_state, torch.musa.get_rng_state())
assert torch.equal(cpu_state, torch.get_rng_state())

saved = {k: v.clone() for k, v in tracker.get_states().items()}
def build():
    return LayerNormLinear(16, 32, device='cuda', params_dtype=torch.bfloat16,
                           get_rng_state_tracker=lambda: tracker)
first = build()
assert torch.equal(outer_state, torch.musa.get_rng_state())
assert not torch.equal(saved['model-parallel-rng'],
                       tracker.get_states()['model-parallel-rng'])
tracker.set_states(saved)
second = build()
for name, param in first.named_parameters():
    assert param.device.type == 'musa' and param.device.index == device
    assert torch.isfinite(param).all().item()
    assert torch.equal(param, dict(second.named_parameters())[name])
assert torch.equal(outer_state, torch.musa.get_rng_state())
print('RNG_TE_OK')
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=integration_env({"OMP_NUM_THREADS": "1"}),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "RNG_TE_OK" in result.stdout


def test_adapter_non_musa_noop_is_not_success(fake_backend):
    fake_backend.state["patched"] = True
    fake_backend.adapter.is_musa_platform = lambda: False
    with pytest.raises(MusaUnavailable, match="TORCHADA_PLATFORM"):
        torch_cuda.apply()
    assert not torch_cuda.is_applied()
    assert not torch_cuda._OVERRIDES


def test_adapter_failed_to_patch_is_not_success(fake_backend):
    fake_backend.adapter.apply_patches = lambda: None
    with pytest.raises(MusaUnavailable, match="did not finish"):
        torch_cuda.apply()
    assert not torch_cuda.is_applied()
    assert not torch_cuda._OVERRIDES


def test_external_adapter_failure_does_not_claim_rollback(fake_backend):
    original_type = fake_backend.torch.Tensor.type

    def broken_adapter():
        fake_backend.torch.external_adapter_marker = True
        raise RuntimeError("external adapter failed")

    fake_backend.adapter.apply_patches = broken_adapter
    with pytest.raises(RuntimeError, match="external adapter failed"):
        torch_cuda.apply()
    assert fake_backend.torch.external_adapter_marker
    assert fake_backend.torch.Tensor.type is original_type
    assert not torch_cuda.is_applied()
    assert not torch_cuda._OVERRIDES


def test_unversioned_adapter_is_rejected(fake_backend):
    """A wheel without __version__ cannot be verified against the floor."""
    del fake_backend.adapter.__version__
    with pytest.raises(MusaUnavailable, match="unversioned"):
        torch_cuda.apply()
    assert not torch_cuda.is_applied()
    assert fake_backend.state["adapter_calls"] == 0


def test_failed_override_rolls_back_and_can_retry(fake_backend, monkeypatch):
    torch = fake_backend.torch
    originals = (dict(vars(torch.Tensor)), dict(vars(fake_backend.graphs)))
    fix = torch_cuda._fix_tensor_musa_for_subclasses

    def fail_after_mutation(torch):
        fix(torch)
        raise RuntimeError("injected activation failure")

    monkeypatch.setattr(
        torch_cuda, "_fix_tensor_musa_for_subclasses", fail_after_mutation
    )
    with pytest.raises(RuntimeError, match="injected activation failure"):
        torch_cuda.apply()
    assert not torch_cuda.is_applied()
    assert not torch_cuda._OVERRIDES
    # The external adapter's routings are not ours to undo.
    assert torch.cuda.is_available is torch.musa.is_available
    assert torch.cuda.CUDAGraph is torch.musa.MUSAGraph
    assert dict(vars(torch.Tensor)) == originals[0]
    assert dict(vars(fake_backend.graphs)) == originals[1]
    assert fake_backend.adapter.is_patched()
    monkeypatch.setattr(torch_cuda, "_fix_tensor_musa_for_subclasses", fix)
    torch_cuda.apply()
    assert torch.Tensor.type.__wrapped__ is originals[0]["type"]
    assert torch_cuda.is_applied()


def test_assignment_that_mutates_then_raises_is_rolled_back(fake_backend, monkeypatch):
    class FailingGraphs(types.ModuleType):
        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == "CUDAGraph":
                raise RuntimeError("assignment failed after mutation")

    graphs = FailingGraphs("torch.cuda.graphs")
    monkeypatch.setitem(sys.modules, "torch.cuda.graphs", graphs)
    original = dict(vars(graphs))
    with pytest.raises(RuntimeError, match="assignment failed after mutation"):
        torch_cuda.apply()
    assert dict(vars(graphs)) == original
    assert not torch_cuda._OVERRIDES
    assert not torch_cuda.is_applied()


def test_failed_unapply_keeps_cleanup_retryable(fake_backend):
    class FailingUndoC(types.ModuleType):
        def __init__(self):
            super().__init__("torch._C")
            self.reject_undo = False

        def __setattr__(self, name, value):
            if name == "_set_cublas_allow_tf32" and self.reject_undo:
                raise RuntimeError("temporary cleanup failure")
            super().__setattr__(name, value)

    torch_c = FailingUndoC()
    fake_backend.torch._C = torch_c
    _with_tf32_switches(fake_backend)
    original_setter = torch_c._set_cublas_allow_tf32
    torch_cuda.apply()
    torch_c.reject_undo = True
    with pytest.raises(RuntimeError, match="temporary cleanup failure"):
        torch_cuda.unapply()
    assert torch_cuda._OVERRIDES
    torch_c.reject_undo = False
    torch_cuda.unapply()
    assert torch_c._set_cublas_allow_tf32 is original_setter
    assert not torch_cuda._OVERRIDES
    assert not torch_cuda.is_applied()


def test_unapply_uses_post_adapter_baseline(fake_backend):
    torch = fake_backend.torch
    original = torch.Tensor.type

    def adapter_type(self, *args, **kwargs):
        return original(self, *args, **kwargs)

    apply_adapter = fake_backend.adapter.apply_patches

    def adapter_with_type_override():
        apply_adapter()
        torch.Tensor.type = adapter_type

    fake_backend.adapter.apply_patches = adapter_with_type_override
    torch_cuda.apply()
    assert torch.Tensor.type.__wrapped__ is adapter_type
    torch_cuda.unapply()
    assert torch.Tensor.type is adapter_type


def test_unapply_preserves_subsequent_third_party_replacement(fake_backend):
    torch = fake_backend.torch
    torch_cuda.apply()
    later_type = lambda self: "later"
    torch.Tensor.type = later_type
    replacement_graph = object()
    fake_backend.graphs.CUDAGraph = replacement_graph
    torch_cuda.unapply()
    assert torch.Tensor.type is later_type
    assert fake_backend.graphs.CUDAGraph is replacement_graph
    torch_cuda.apply()
    assert torch.Tensor.type.__wrapped__ is later_type
    assert fake_backend.graphs.CUDAGraph is torch.musa.MUSAGraph


def test_tensor_type_query_and_conversion_contract(fake_backend):
    torch_cuda.apply()
    tensor = fake_backend.torch.Tensor()
    assert tensor.type() == "torch.cuda.FloatTensor"
    tensor.type_name = "torch.FloatTensor"
    assert tensor.type() == "torch.FloatTensor"
    tensor.type_name = "torch.musa_like.FloatTensor"
    assert tensor.type() == "torch.musa_like.FloatTensor"
    assert tensor.type("torch.FloatTensor") is tensor
    assert tensor.type(dtype="torch.FloatTensor", non_blocking=True) is tensor


def test_plain_tensor_musa_delegates_unchanged(fake_backend):
    torch_cuda.apply()
    tensor = fake_backend.torch.Tensor()
    marker = object()
    assert tensor.musa(marker, True, option=marker) == (
        "original",
        (marker, True),
        {"option": marker},
    )


@pytest.mark.parametrize(
    "device,index", [(None, None), (2, 2), ("musa", None), ("musa:3", 3)]
)
def test_subclass_musa_preserves_transfer_options(fake_backend, device, index):
    torch = fake_backend.torch

    class Subclass(torch.Tensor):
        pass

    torch_cuda.apply()
    memory_format = object()
    kind, args, kwargs = Subclass().musa(device, True, memory_format=memory_format)
    assert kind == "to"
    assert not args
    assert kwargs["device"].type == "musa"
    assert kwargs["device"].index == index
    assert kwargs["non_blocking"] is True
    assert kwargs["memory_format"] is memory_format
    _, _, defaults = Subclass().musa()
    assert defaults["non_blocking"] is False
    assert defaults["memory_format"] is torch.preserve_format


def test_subclass_musa_accepts_device_object_and_rejects_cpu(fake_backend):
    torch = fake_backend.torch

    class Subclass(torch.Tensor):
        pass

    torch_cuda.apply()
    _, _, kwargs = Subclass().musa(device=torch.device("musa", 1))
    assert kwargs["device"].index == 1
    with pytest.raises(RuntimeError, match="must be musa"):
        Subclass().musa("cpu")
    with pytest.raises(TypeError):
        Subclass().musa(0, device=1)
    with pytest.raises(TypeError):
        Subclass().musa(unexpected=True)


def test_graph_alias_without_graphs_module_import(fake_backend, monkeypatch):
    monkeypatch.delitem(sys.modules, "torch.cuda.graphs")
    torch_cuda.apply()
    assert fake_backend.graphs.CUDAGraph is fake_backend.torch.musa.MUSAGraph
    torch_cuda.unapply()
    assert "CUDAGraph" not in vars(fake_backend.graphs)


def _with_oom_binding(fake_backend):
    """Give the fake runtime torch_musa's allocator hook and an empty torch._C."""
    attach = lambda observer: None
    fake_backend.torch._C = types.ModuleType("torch._C")
    fake_backend.torch.musa._MUSAC = types.SimpleNamespace(
        _musa_attach_out_of_memory_observer=attach
    )
    return attach


def test_oom_observer_binding_uses_the_musa_allocator_hook(fake_backend):
    attach = _with_oom_binding(fake_backend)
    torch_c = fake_backend.torch._C
    torch_cuda.apply()
    assert torch_c._cuda_attach_out_of_memory_observer is attach
    torch_cuda.unapply()
    assert "_cuda_attach_out_of_memory_observer" not in vars(torch_c)


def test_oom_observer_binding_provided_upstream_is_left_alone(fake_backend):
    _with_oom_binding(fake_backend)
    upstream = lambda observer: None
    fake_backend.torch._C._cuda_attach_out_of_memory_observer = upstream
    torch_cuda.apply()
    assert fake_backend.torch._C._cuda_attach_out_of_memory_observer is upstream
    torch_cuda.unapply()
    assert fake_backend.torch._C._cuda_attach_out_of_memory_observer is upstream


def test_backend_without_oom_observer_support_remains_supported(fake_backend):
    fake_backend.torch._C = types.ModuleType("torch._C")
    torch_cuda.apply()
    assert not hasattr(fake_backend.torch._C, "_cuda_attach_out_of_memory_observer")


def _with_tf32_switches(fake_backend, musa_flag=True, standard=False):
    """Model torch_musa's own TF32 flag next to PyTorch's standard switches."""
    state = {"musa": musa_flag, "standard": standard}
    torch_c = getattr(fake_backend.torch, "_C", None) or types.ModuleType("torch._C")
    fake_backend.torch._C = torch_c

    def set_cublas(value):
        state["standard"] = bool(value)

    def set_precision(precision):
        state["standard"] = precision != "highest"

    torch_c._get_cublas_allow_tf32 = lambda: state["standard"]
    torch_c._set_cublas_allow_tf32 = set_cublas
    torch_c._set_float32_matmul_precision = set_precision
    binding = (
        getattr(fake_backend.torch.musa, "_MUSAC", None) or types.SimpleNamespace()
    )
    binding._get_allow_tf32 = lambda: state["musa"]
    binding._set_allow_tf32 = lambda value: state.__setitem__("musa", bool(value))
    fake_backend.torch.musa._MUSAC = binding
    return state, set_cublas, set_precision


def test_tf32_defaults_to_cuda_full_precision(fake_backend):
    state, _, _ = _with_tf32_switches(fake_backend, musa_flag=True, standard=False)
    torch_cuda.apply()
    assert (
        state["musa"] is False
    ), "vendor default (on) must follow the standard switch (off)"
    torch_cuda.unapply()
    assert state["musa"] is True, "undo restores the vendor value it replaced"


def test_tf32_standard_switches_drive_the_musa_flag(fake_backend):
    state, _, _ = _with_tf32_switches(fake_backend)
    torch_c = fake_backend.torch._C
    torch_cuda.apply()
    torch_c._set_float32_matmul_precision("high")
    assert state["musa"] is True
    torch_c._set_cublas_allow_tf32(False)
    assert state["musa"] is False
    torch_c._set_cublas_allow_tf32(True)
    assert state["musa"] is True


def test_tf32_split_mublas_setter_synchronizes_policy_and_mudnn(fake_backend):
    state, _, _ = _with_tf32_switches(fake_backend)
    state["mublas"] = False
    c = fake_backend.torch._C
    binding = fake_backend.torch.musa._MUSAC
    binding._get_mublas_allow_tf32 = lambda: state["mublas"]
    binding._set_mublas_allow_tf32 = lambda value: state.__setitem__(
        "mublas", bool(value)
    )
    c._set_cublas_allow_tf32 = binding._set_mublas_allow_tf32
    torch_cuda.apply()
    c._set_cublas_allow_tf32(True)
    assert state == {"musa": True, "standard": True, "mublas": True}
    c._set_float32_matmul_precision("highest")
    assert state == {"musa": False, "standard": False, "mublas": False}


def test_tf32_new_precision_api_updates_only_effective_matmul_policy(fake_backend):
    state, _, _ = _with_tf32_switches(fake_backend)
    c = fake_backend.torch._C
    current = {"policy": "ieee"}

    def setter(device, operation, value):
        if (device, operation) == ("cuda", "matmul"):
            current["policy"] = value

    c._get_fp32_precision_getter = lambda device, operation: current["policy"]
    c._set_fp32_precision_setter = setter
    torch_cuda.apply()
    c._set_fp32_precision_setter("cuda", "matmul", "tf32")
    assert state["musa"] is True
    c._set_fp32_precision_setter("cuda", "matmul", "ieee")
    assert state["musa"] is False
    c._set_fp32_precision_setter("cuda", "conv", "tf32")
    assert state["musa"] is False


def test_tf32_public_cuda_matmul_proxy_uses_standard_policy(fake_backend):
    state, _, _ = _with_tf32_switches(fake_backend)

    class cuBLASModule:
        def __setattr__(self, name, value):
            state["vendor"] = value

        def __getattr__(self, name):
            return state.get("vendor", False)

    cuBLASModule.__module__ = "torch.backends.cuda"
    backend = cuBLASModule()
    fake_backend.torch.backends = types.SimpleNamespace(
        cuda=types.SimpleNamespace(matmul=backend)
    )
    torch_cuda.apply()
    backend.allow_tf32 = True
    assert state["musa"] and state["standard"] and backend.allow_tf32
    assert "vendor" not in state
    backend.other = 7
    assert state["vendor"] == 7
    torch_cuda.unapply()
    backend.allow_tf32 = False
    assert state["vendor"] is False


def test_tf32_opt_in_before_activation_is_kept(fake_backend):
    state, _, _ = _with_tf32_switches(fake_backend, musa_flag=True, standard=True)
    torch_cuda.apply()
    assert state["musa"] is True
    torch_cuda.unapply()
    assert state["musa"] is True


def test_tf32_undo_restores_setters_and_respects_later_changes(fake_backend):
    state, set_cublas, set_precision = _with_tf32_switches(fake_backend)
    torch_c = fake_backend.torch._C
    torch_cuda.apply()
    assert torch_c._set_cublas_allow_tf32.__wrapped__ is set_cublas
    torch_c._set_cublas_allow_tf32(True)  # the program's own choice after activation
    torch_cuda.unapply()
    assert torch_c._set_cublas_allow_tf32 is set_cublas
    assert torch_c._set_float32_matmul_precision is set_precision
    assert state["musa"] is True, "a flag changed after activation is not rolled back"


def test_backend_without_tf32_flag_remains_supported(fake_backend):
    fake_backend.torch._C = types.ModuleType("torch._C")
    torch_cuda.apply()
    assert "_set_cublas_allow_tf32" not in vars(fake_backend.torch._C)


def test_backend_without_graph_support_remains_supported(fake_backend):
    original_graph = fake_backend.torch.cuda.CUDAGraph
    del fake_backend.torch.musa.MUSAGraph
    torch_cuda.apply()
    assert fake_backend.torch.cuda.CUDAGraph is original_graph


def test_transformers_device_cache_refresh_on_unapply(fake_backend, monkeypatch):
    from functools import lru_cache

    # The lru_cache below models the transformers 5.x frozen-constant
    # mechanism this refresh targets, so simulate that version locally and
    # let the gate and the stub contract agree regardless of the installed
    # transformers (per the stub-test version-simulation rule).
    versions = {"transformers": "5.16.1"}
    monkeypatch.setattr(torch_cuda._compat, "distribution_version", versions.get)

    module = types.ModuleType("transformers.utils.import_utils")

    @lru_cache(None)
    def is_torch_cuda_available():
        return fake_backend.torch.cuda.is_available()

    module.is_torch_cuda_available = is_torch_cuda_available
    monkeypatch.setitem(sys.modules, module.__name__, module)
    assert not is_torch_cuda_available()
    torch_cuda.apply()
    assert is_torch_cuda_available()
    torch_cuda.unapply()
    # torchada's availability routing outlives our undo (only a fresh
    # process removes the external adapter), so the refreshed cache reports
    # the still-routed probe -- what must not happen is serving the stale
    # pre-activation answer.
    assert is_torch_cuda_available()


def test_device_refresh_preserves_unrelated_transformers_cache(
    fake_backend, monkeypatch
):
    from functools import lru_cache

    # Same 5.x simulation as the refresh test above: the selectivity this
    # test asserts only means something when the refresh actually runs.
    versions = {"transformers": "5.16.1"}
    monkeypatch.setattr(torch_cuda._compat, "distribution_version", versions.get)

    module = types.ModuleType("transformers.utils.import_utils")
    calls = []

    @lru_cache(None)
    def is_unrelated_available():
        calls.append(True)
        return True

    module.is_unrelated_available = is_unrelated_available
    monkeypatch.setitem(sys.modules, module.__name__, module)
    is_unrelated_available()
    torch_cuda.apply()
    is_unrelated_available()
    assert calls == [True]


# ---------------------------------------------------------------------------
# Platform hooks (patches/platform.py): before-exec boundary semantics.
# ---------------------------------------------------------------------------


def _platform_hook(engine, fake_package, index, module_name):
    """Re-point one platform HookPatch at a synthetic importable module."""
    from training_musa_adaptor.patches import platform

    hook = dataclasses.replace(platform.PATCHES[index], trigger=module_name)
    fake_package(module_name, "MARKER = 1\n")
    engine.register([hook])
    return hook


def test_platform_hook_metadata(engine):
    from training_musa_adaptor.patches import platform

    (
        megatron_primary,
        megatron_late,
        transformers_primary,
        transformers_late,
        transformers_utils_boundary,
        deepspeed_primary,
        deepspeed_late,
    ) = platform.PATCHES
    assert megatron_primary.id == "torch.cuda.compat-layer"
    assert megatron_primary.trigger == "megatron.core"
    assert megatron_late.trigger == "megatron.core.parallel_state"
    assert transformers_primary.trigger == "transformers"
    assert transformers_late.trigger == "transformers.modeling_utils"
    assert (
        transformers_utils_boundary.id
        == "torch.cuda.compat-layer.transformers-utils-boundary"
    )
    assert transformers_utils_boundary.trigger == "transformers.configuration_utils"
    assert transformers_utils_boundary.version_gates == ("transformers >=5.16,<5.20",)
    assert deepspeed_primary.id == "torch.cuda.compat-layer.deepspeed"
    assert deepspeed_primary.trigger == "deepspeed"
    assert deepspeed_late.trigger == "deepspeed.accelerator.real_accelerator"
    assert (
        deepspeed_primary.version_gates
        == deepspeed_late.version_gates
        == ("deepspeed >=0.19.3,<0.21",)
    )
    for hook in platform.PATCHES:
        assert "torchada" in hook.strategy
        assert "undo only project-owned bindings" in hook.strategy
        assert hook.undo is torch_cuda.unapply
        assert hook.run is torch_cuda.ensure_cuda_compat


@pytest.mark.parametrize(
    "version,allowed",
    [
        ("0.19.2", False),
        ("0.19.3", True),
        ("0.20.0", True),
        ("0.20.3+vendor", True),
        ("0.21.0rc1", False),
        ("0.21", False),
    ],
)
def test_deepspeed_device_hook_gates(
    engine, fake_package, monkeypatch, version, allowed
):
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat
    from training_musa_adaptor.patches import platform

    monkeypatch.setattr(compat, "distribution_version", {"deepspeed": version}.get)
    callbacks = {}
    for index, hook in enumerate(platform.PATCHES[-2:]):
        name = fake_package(f"ds_boundary_{index}", "ready = True")
        callback = Mock(return_value=True)
        callbacks[hook.id] = callback
        engine.register(
            [dataclasses.replace(hook, trigger=name, run=callback, undo=None)]
        )
    engine.install()
    for i in range(2):
        importlib.import_module(f"ds_boundary_{i}")
    for record in engine.report()["patches"]:
        callback = callbacks[record["id"]]
        if allowed:
            assert record["status"] == "applied"
            callback.assert_called_once_with()
        else:
            assert record["status"] == "skipped"
            assert "does not match" in record["detail"]
            callback.assert_not_called()


def test_hook_applies_at_real_import_boundary(fake_backend, engine, fake_package):
    original_type = fake_backend.torch.Tensor.type
    _platform_hook(engine, fake_package, 0, "synth_platform_boundary")
    engine.install()
    # install() alone must not run the hook: the boundary has not fired.
    assert not torch_cuda.is_applied()

    module = importlib.import_module("synth_platform_boundary")
    assert module.MARKER == 1  # hook ran before-exec, upstream exec completed
    assert torch_cuda.is_applied()
    record = engine.report()["patches"][0]
    assert record["status"] == "applied"

    engine.uninstall()
    assert not torch_cuda.is_applied()
    assert fake_backend.torch.Tensor.type is original_type

    # Re-import after uninstall: the hook fires once more, no stacking.
    sys.modules.pop("synth_platform_boundary")
    engine.install()
    importlib.import_module("synth_platform_boundary")
    assert torch_cuda.is_applied()
    assert fake_backend.torch.Tensor.type.__wrapped__ is original_type


def test_hook_for_already_imported_trigger_is_phase_missed_not_rerun_late(
    fake_backend, engine, fake_package
):
    """contract: a hook whose boundary was missed is reported
    phase_missed; the engine never re-runs it late."""
    importlib.import_module(
        _platform_hook(engine, fake_package, 0, "synth_early_boundary").trigger
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped"
    assert "phase_missed" in record["detail"]
    assert not torch_cuda.is_applied()


def test_hook_does_not_acquire_another_callers_active_layer(
    fake_backend, engine, fake_package
):
    _platform_hook(engine, fake_package, 0, "synth_owned_elsewhere")
    torch_cuda.apply()
    active_type = fake_backend.torch.Tensor.type
    engine.install()
    importlib.import_module("synth_owned_elsewhere")
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped"
    assert record["detail"] == "hook declined to run"
    engine.uninstall()
    assert torch_cuda.is_applied()  # still owned by the direct caller
    assert fake_backend.torch.Tensor.type is active_type


def test_hook_declines_without_musa_and_imports_no_torchada(
    fake_backend, engine, fake_package
):
    fake_backend.state["available"] = False
    _platform_hook(engine, fake_package, 0, "synth_cpu_boundary")
    engine.install()
    importlib.import_module("synth_cpu_boundary")
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped"
    assert record["detail"] == "hook declined to run"
    assert not torch_cuda.is_applied()
    assert fake_backend.state["adapter_calls"] == 0


def test_first_fired_hook_owns_the_shared_layer(fake_backend, engine, fake_package):
    """Two framework hooks, one helper: whichever boundary fires first owns
    the undo; the second declines. Multi-framework activation needs no
    cross-framework dependency graph."""
    _platform_hook(engine, fake_package, 0, "synth_framework_a")
    _platform_hook(engine, fake_package, 1, "synth_framework_b")
    engine.install()
    importlib.import_module("synth_framework_a")
    importlib.import_module("synth_framework_b")
    records = {record["id"]: record for record in engine.report()["patches"]}
    by_trigger = {record["target"]: record["status"] for record in records.values()}
    assert by_trigger["synth_framework_a (hook)"] == "applied"
    assert by_trigger["synth_framework_b (hook)"] == "skipped"
    assert torch_cuda.is_applied()
    engine.uninstall()
    assert not torch_cuda.is_applied()


def test_namespace_trigger_is_marked_failed(engine, tmp_path, monkeypatch):
    """A namespace package has no execution body: the engine marks the hook
    failed instead of guessing a boundary."""
    from training_musa_adaptor.patches import platform

    nsroot = tmp_path / "nsroot"
    (nsroot / "synth_ns_pkg").mkdir(parents=True)  # no __init__.py -> namespace
    monkeypatch.syspath_prepend(str(nsroot))
    hook = dataclasses.replace(platform.PATCHES[0], trigger="synth_ns_pkg")
    engine.register([hook])
    engine.install()
    importlib.import_module("synth_ns_pkg")
    record = engine.report()["patches"][0]
    assert record["status"] == "failed"
    assert "namespace package" in record["detail"]
    sys.modules.pop("synth_ns_pkg", None)


# ---------------------------------------------------------------------------
# Real trigger boundaries in subprocesses (both import orders).
# CPU-safe: without a visible MUSA device the hooks decline and the imports
# keep their original behavior; on MUSA they install the layer.
# ---------------------------------------------------------------------------


def _run_activation_script(
    code: str, extra_env: dict | None = None
) -> subprocess.CompletedProcess:
    env = {
        k: v for k, v in os.environ.items() if not k.startswith("TRAINING_MUSA_ADAPTOR")
    }
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "1"
    env["TRAINING_MUSA_ADAPTOR_AUTOLOAD"] = "1"  # the automatic channel is opt-in
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def _parse_output(result: subprocess.CompletedProcess) -> tuple[bool, bool, dict]:
    musa = applied = None
    statuses = {}
    for line in result.stdout.splitlines():
        if line.startswith("MUSA "):
            musa = line == "MUSA 1"
        elif line.startswith("APPLIED "):
            applied = line == "APPLIED 1"
        elif line.startswith("STATUSES "):
            import json

            statuses = json.loads(line[len("STATUSES ") :])
    assert musa is not None and applied is not None, result.stdout + result.stderr
    return musa, applied, statuses


def test_megatron_torch_first_order_uses_megatron_core_boundary():
    pytest.importorskip("torch")
    if not _module_available("megatron.core"):
        pytest.skip(
            "megatron.core unavailable: boundary ownership is stack "
            "integration acceptance"
        )
    result = _run_activation_script("""
        import json
        import torch  # watcher installs at the end of this import
        import megatron.core
        from training_musa_adaptor.backends import musa_available, torch_cuda
        import training_musa_adaptor as tma
        print("MUSA", int(musa_available()))
        print("APPLIED", int(torch_cuda.is_applied()))
        statuses = {p["id"]: p["status"] for p in tma.report()["patches"]}
        print("STATUSES", json.dumps(statuses))
        """)
    assert result.returncode == 0, result.stdout + result.stderr
    musa, applied, statuses = _parse_output(result)
    assert applied is musa
    if musa:
        assert statuses["torch.cuda.compat-layer"] == "applied"
        # Second hook declines: the layer is already active and owned.
        assert statuses["torch.cuda.compat-layer.megatron-late-boundary"] == "skipped"
    else:
        # CPU/CUDA process: original behavior, no torchada side effects.
        assert statuses["torch.cuda.compat-layer"] == "skipped"
        assert statuses["torch.cuda.compat-layer.megatron-late-boundary"] == "skipped"


def test_megatron_first_order_uses_parallel_state_boundary():
    """`import megatron.core` triggers torch's first import inside
    tensor_parallel/cross_entropy.py; megatron.core's own boundary is gone
    before the watcher exists, so the parallel_state hook does the work."""
    pytest.importorskip("torch")
    if not _module_available("megatron.core"):
        pytest.skip(
            "megatron.core unavailable: boundary ownership is stack "
            "integration acceptance"
        )
    result = _run_activation_script("""
        import json
        import megatron.core  # deliberately the first heavy import
        from training_musa_adaptor.backends import musa_available, torch_cuda
        import training_musa_adaptor as tma
        print("MUSA", int(musa_available()))
        print("APPLIED", int(torch_cuda.is_applied()))
        statuses = {p["id"]: p["status"] for p in tma.report()["patches"]}
        print("STATUSES", json.dumps(statuses))
        """)
    assert result.returncode == 0, result.stdout + result.stderr
    musa, applied, statuses = _parse_output(result)
    assert applied is musa
    # The megatron.core hook boundary was missed before the watcher existed:
    # it stays pending (never fired), the fallback boundary carries the load.
    assert statuses["torch.cuda.compat-layer"] == "pending"
    if musa:
        assert statuses["torch.cuda.compat-layer.megatron-late-boundary"] == "applied"
    else:
        assert statuses["torch.cuda.compat-layer.megatron-late-boundary"] == "skipped"


def test_transformers_utils_first_order_uses_utils_boundary():
    """utils/testing-first order: the test suites import
    transformers.testing_utils (and accelerate imports TE) without any
    modeling module, so neither the root boundary nor modeling_utils is
    reachable; transformers.configuration_utils is the first
    transformers boundary that loads after torch. On MUSA it must carry the
    device layer; on CPU/CUDA it declines like every other hook."""
    pytest.importorskip("torch")
    from packaging.version import Version

    version = torch_cuda._compat.distribution_version("transformers")
    # The platform suite gates its transformers hooks to '>=5.16,<5.20'
    # (patches/platform.py); only in-gate transformers reaches the
    # utils-boundary ownership this test asserts. Keep this range in sync
    # with the platform gates.
    if version is None or not Version("5.16") <= Version(version) < Version("5.20"):
        pytest.skip(
            f"transformers {version or 'missing'} outside the platform gate "
            "'>=5.16,<5.20': in-gate boundary ownership is stack acceptance"
        )
    result = _run_activation_script("""
        import json
        import transformers.testing_utils  # first heavy import (no modeling)
        from training_musa_adaptor.backends import musa_available, torch_cuda
        import training_musa_adaptor as tma
        print("MUSA", int(musa_available()))
        print("APPLIED", int(torch_cuda.is_applied()))
        statuses = {p["id"]: p["status"] for p in tma.report()["patches"]}
        print("STATUSES", json.dumps(statuses))
        """)
    assert result.returncode == 0, result.stdout + result.stderr
    musa, applied, statuses = _parse_output(result)
    assert applied is musa
    if musa:
        assert (
            statuses["torch.cuda.compat-layer.transformers-utils-boundary"] == "applied"
        )
        # the root boundary fired before the watcher existed and is skipped
        assert statuses["torch.cuda.compat-layer.transformers"] == "skipped"
    else:
        assert (
            statuses["torch.cuda.compat-layer.transformers-utils-boundary"] == "skipped"
        )


def test_transformers_modeling_first_order_uses_modeling_utils_boundary():
    """A modeling-first import completes both the device and AttrPatch paths."""
    pytest.importorskip("torch")
    if not _module_available("transformers.models.qwen3_vl.modeling_qwen3_vl"):
        pytest.skip(
            "transformers lacks qwen3_vl modeling (5.x-era in-gate stack): "
            "modeling-first boundary ownership is stack acceptance"
        )
    result = _run_activation_script("""
        import json
        import transformers.models.qwen3_vl.modeling_qwen3_vl  # first heavy import
        from training_musa_adaptor.backends import musa_available, torch_cuda
        import training_musa_adaptor as tma
        print("MUSA", int(musa_available()))
        print("APPLIED", int(torch_cuda.is_applied()))
        statuses = {p["id"]: p["status"] for p in tma.report()["patches"]}
        print("STATUSES", json.dumps(statuses))
        """)
    assert result.returncode == 0, result.stdout + result.stderr
    musa, applied, statuses = _parse_output(result)
    assert applied is musa
    # The transformers root boundary ran before the watcher existed (the
    # parent package executed before torch's first import inside the chain):
    # A missed hook is reported phase_missed, not pending.
    assert statuses["torch.cuda.compat-layer.transformers"] == "skipped"
    if musa:
        # configuration_utils is the first post-torch transformers boundary
        # even in this order, so it owns the layer and modeling_utils' own
        # hook declines.
        assert (
            statuses["torch.cuda.compat-layer.transformers-utils-boundary"] == "applied"
        )
        assert (
            statuses["torch.cuda.compat-layer.transformers-late-boundary"] == "skipped"
        )
    else:
        assert (
            statuses["torch.cuda.compat-layer.transformers-utils-boundary"] == "skipped"
        )
    # The in-flight completion boundary applies AttrPatch after model execution;
    # the already missed root Hook above is still not replayed.
    # The wrapper delegates CPU tensors when called; binding is device independent.
    assert statuses["transformers.qwen3-vl.text-rms-norm.fused-torch"] == "applied"


# ---------------------------------------------------------------------------
# torchada-gap helpers: backends.musa, inductor overrides.
# Synthetic objects where possible; the inductor helper runs against the real
# torch install (CPU-safe: it never touches a device).
# ---------------------------------------------------------------------------


def test_backends_musa_namespace_shims_mudnn(monkeypatch):
    """torch.backends.mudnn (this stack) is the real TF32 switch; the shim
    exposes it under the torch.backends.musa spelling frameworks expect."""
    pytest.importorskip("torch")
    pytest.importorskip("torch_musa")  # registers torch.backends.mudnn
    real_torch = pytest.importorskip("torch")
    if not hasattr(real_torch.backends, "mudnn"):
        pytest.skip("torch.backends.mudnn missing in this build")
    # simulate a build without the musa namespace
    monkeypatch.delattr(real_torch.backends, "musa", raising=False)
    torch_cuda._expose_backends_musa(real_torch)
    musa_ns = real_torch.backends.musa
    mudnn = real_torch.backends.mudnn
    assert musa_ns.matmul.allow_tf32 == mudnn.allow_tf32
    musa_ns.matmul.allow_tf32 = not mudnn.allow_tf32
    assert mudnn.allow_tf32 == musa_ns.matmul.allow_tf32
    mudnn.allow_tf32 = not mudnn.allow_tf32


def test_backends_musa_noop_when_present():
    import types

    existing = object()
    backends = types.SimpleNamespace(musa=existing)
    fake_torch = types.SimpleNamespace(backends=backends, mudnn=None)
    torch_cuda._expose_backends_musa(fake_torch)
    assert fake_torch.backends.musa is existing


def test_standard_inductor_overrides_registered(monkeypatch):
    inductor = pytest.importorskip("torch._inductor.codegen.common")
    pytest.importorskip("torch._inductor.codegen.cpu_device_op_overrides")
    pytest.importorskip("torch._inductor.codegen.mps_device_op_overrides")
    # Isolate registry mutations even when an assertion fails.
    musa = object()
    overrides = {"musa": musa}
    monkeypatch.setattr(inductor, "device_op_overrides_dict", overrides)
    torch_cuda._register_standard_inductor_overrides(None)
    assert "cpu" in overrides and "mps" in overrides
    assert overrides["musa"] is musa


@pytest.mark.parametrize("target", ["cpu", "mps"])
@pytest.mark.parametrize("missing_dependency", [False, True])
def test_inductor_broken_registration_propagates(
    monkeypatch, target, missing_dependency
):
    import builtins

    inductor = pytest.importorskip("torch._inductor.codegen.common")
    monkeypatch.setattr(inductor, "device_op_overrides_dict", {"musa": object()})
    original_import = builtins.__import__
    error = (
        ModuleNotFoundError("missing dependency", name="dependency")
        if missing_dependency
        else OSError("broken ABI")
    )

    def import_module(name, *args, **kwargs):
        if name == f"torch._inductor.codegen.{target}_device_op_overrides":
            raise error
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_module)
    with pytest.raises(type(error)) as caught:
        torch_cuda._register_standard_inductor_overrides(None)
    assert caught.value is error


def test_standard_inductor_overrides_skips_when_cpu_present():
    """A dict that already carries 'cpu' is left exactly as is."""
    inductor = pytest.importorskip("torch._inductor.codegen.common")
    torch_cuda._register_standard_inductor_overrides(None)
    before = dict(inductor.device_op_overrides_dict)
    torch_cuda._register_standard_inductor_overrides(None)
    assert inductor.device_op_overrides_dict == before


# ---------------------------------------------------------------------------
# Real hardware contracts: these alone skip on CPU-only environments.
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def torch():
    runtime = pytest.importorskip("torch")
    pytest.importorskip("torch_musa")
    if not runtime.musa.is_available():
        pytest.skip("no visible MUSA device")
    pytest.importorskip("torchada")
    already_applied = torch_cuda.is_applied()
    torch_cuda.apply()
    yield runtime
    if not already_applied:
        torch_cuda.unapply()


@pytest.mark.musa
def test_apply_is_idempotent(torch):
    before = torch.cuda.is_available
    before_type = torch.Tensor.type
    torch_cuda.apply()
    assert torch.cuda.is_available is before
    assert torch.Tensor.type is before_type
    assert torch_cuda.is_applied()


@pytest.mark.musa
def test_torchada_is_the_alias_layer(torch):
    assert importlib.import_module("torchada").is_patched()
    assert torch_cuda.torchada_version() != "unknown"


@pytest.mark.musa
def test_tensor_type_reports_cuda_names(torch):
    """Megatron asserts ``param.grad.type() == 'torch.cuda.FloatTensor'``."""
    assert torch.zeros(3, device="musa").type() == "torch.cuda.FloatTensor"
    assert torch.zeros(3).type() == "torch.FloatTensor"


@pytest.mark.musa
def test_cuda_graph_class_is_bound(torch):
    assert torch.cuda.CUDAGraph is torch.musa.MUSAGraph
    assert (
        importlib.import_module("torch.cuda.graphs").CUDAGraph is torch.musa.MUSAGraph
    )
    # torchada routes the rest of the graph family; retirement guards for
    # the removed _alias_graph_apis (probe 2026-12-07).
    assert torch.cuda.graph is torch.musa.graph
    assert torch.cuda.graph_pool_handle is torch.musa.graph_pool_handle


@pytest.mark.musa
def test_oom_observer_binding_reaches_the_musa_allocator(torch):
    """Megatron / Megatron-Bridge dump a memory snapshot from this observer on OOM.

    Observers cannot be detached, so this one stays registered for the rest of
    the session; it only records its arguments.
    """
    torch_musa = importlib.import_module("torch_musa")
    attach = torch._C._cuda_attach_out_of_memory_observer
    assert attach is torch_musa._MUSAC._musa_attach_out_of_memory_observer
    seen = []
    attach(lambda *args: seen.append(args))
    with pytest.raises(torch.OutOfMemoryError):
        torch.empty(1 << 44, dtype=torch.uint8, device="cuda")  # 16 TiB
    assert len(seen) == 1
    assert len(seen[0]) == 4 and all(isinstance(value, int) for value in seen[0])


@pytest.mark.musa
def test_fp32_matmul_follows_the_standard_tf32_switch(torch):
    """RoPE angles need full fp32; TF32 puts a 1024-position angle 0.35 rad off."""
    dim, positions = 128, 1024
    inv_freq = 1.0 / (5_000_000 ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    seq = torch.arange(positions, dtype=torch.float64)
    reference = inv_freq[:, None] @ seq[None, :]

    def angle_error():
        got = inv_freq.float().musa()[:, None] @ seq.float().musa()[None, :]
        return (got.double().cpu() - reference).abs().max().item()

    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        assert not torch.backends.mudnn.allow_tf32
        assert angle_error() < 1e-3
        torch.backends.cuda.matmul.allow_tf32 = True
        assert torch.backends.mudnn.allow_tf32, "an explicit opt-in still reaches MUSA"
        assert angle_error() > 1e-2
    finally:
        torch.set_float32_matmul_precision(previous)


@pytest.mark.skip(
    reason="FP8 hardware validation is temporarily unsupported; see docs/testing.md#fp8-硬件测试"
)
@pytest.mark.musa
def test_musa_move_works_for_te_float8_tensor(torch):
    """FP8 params survive Megatron's ``module.cuda(current_device())`` move."""
    # MT-TE's patch_after_import_torch rewrites Tensor.is_cuda to a constant
    # True at import time; keep the pre-import descriptor so later tests in
    # this process still observe honest device queries.
    is_cuda_attr = vars(torch.Tensor).get("is_cuda")
    te = pytest.importorskip("transformer_engine.pytorch")
    try:
        with te.fp8_model_init(enabled=True):
            lin = te.Linear(32, 32, params_dtype=torch.bfloat16)
        assert type(lin.weight).__name__ == "Float8Tensor"
        lin.cuda(torch.cuda.current_device())
        assert lin.weight.device.type == "musa"
        assert lin.weight.device.index == torch.cuda.current_device()
    finally:
        if is_cuda_attr is not None:
            torch.Tensor.is_cuda = is_cuda_attr


@pytest.mark.musa
def test_real_subclass_transfer_preserves_memory_format(torch):
    class Subclass(torch.Tensor):
        pass

    tensor = torch.zeros(2, 3, 4, 5).as_subclass(Subclass)
    moved = tensor.musa(non_blocking=True, memory_format=torch.channels_last)
    assert isinstance(moved, Subclass)
    assert moved.device.type == "musa"
    assert moved.is_contiguous(memory_format=torch.channels_last)
    with pytest.raises(RuntimeError, match="must be musa"):
        tensor.musa("cpu")


@pytest.mark.musa
def test_torchada_device_queries(torch):
    assert torch.cuda.device_count() == torch.musa.device_count()
    torch.cuda.set_device(0)
    assert torch.cuda.current_device() == 0
    assert torch.cuda.get_device_properties(0).name == torch.musa.get_device_name(0)


@pytest.mark.musa
def test_torchada_device_string_rewriting(torch):
    assert torch.zeros(3, device="cuda").is_cuda
    assert torch.zeros(3, device="cuda:0").device.type == "musa"
    assert torch.zeros(3, device=torch.device("cuda")).is_cuda
    assert torch.empty(3, device="cuda").device.type == "musa"
    assert torch.arange(3, device="cuda").device.type == "musa"
    assert torch.full((3,), 1.0, device="cuda").device.type == "musa"
    assert torch.ones(3, device="cuda").device.type == "musa"
    assert torch.tensor([1.0], device="cuda").device.type == "musa"


@pytest.mark.musa
def test_torchada_tensor_transfer_helpers(torch):
    # MT-TE rewrites Tensor.is_cuda to a constant True at import time; when an
    # earlier module pulled TE into this shared process, torchada's own wrapper
    # may have captured that shim, and a CPU tensor reports is_cuda=True. Run
    # the honest transfer assertions under torchada's musa-aware semantics for
    # this test only and hand the previous descriptor back afterwards.
    current_is_cuda = vars(torch.Tensor).get("is_cuda")
    dishonest_is_cuda = torch.zeros(1).is_cuda is True
    if dishonest_is_cuda:

        def _musa_aware_is_cuda(self):
            return self.device.type in ("cuda", "musa")

        torch.Tensor.is_cuda = property(_musa_aware_is_cuda)
    try:
        cpu = torch.zeros(3)
        assert cpu.to("cuda").is_cuda
        assert cpu.to(torch.device("cuda")).is_cuda
        assert cpu.cuda().is_cuda
        assert cpu.cuda(0).device == torch.device("musa", 0)
        assert cpu.is_cuda is False
        assert torch.zeros(3, device="musa").is_cuda is True

        module = torch.nn.Linear(4, 4)
        assert module.cuda() is module
        assert module.weight.is_cuda
        assert torch.nn.Linear(4, 4).to("cuda").weight.is_cuda
    finally:
        if dishonest_is_cuda:
            torch.Tensor.is_cuda = current_is_cuda


@pytest.mark.musa
def test_torchada_streams_events_and_rng(torch):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        torch.cuda.current_stream()
    event = torch.cuda.Event()
    event.record()
    torch.cuda.synchronize()
    state = torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(state)
    torch.cuda.manual_seed(0)


@pytest.mark.musa
def test_torchada_nvtx_is_a_noop(torch):
    torch.cuda.nvtx.range_push("x")
    with torch.cuda.nvtx.range("y"):
        pass
    torch.cuda.nvtx.range_pop()


@pytest.mark.musa
def test_torchada_memory_api(torch):
    torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated() >= 0
    assert torch.cuda.memory_reserved() >= 0
    assert torch.cuda.max_memory_allocated() >= 0
    memory = importlib.import_module("torch.cuda.memory")
    assert memory is torch.musa.memory
    memory._record_memory_history(enabled=None)


@pytest.mark.musa
def test_torchada_stream_capture_probe(torch):
    """Pin behavior, not identity: torch_musa may wrap this probe itself."""
    assert torch.cuda.is_current_stream_capturing() is False


@pytest.mark.musa
def test_torchada_rewrites_nccl_to_mccl(torch, tmp_path):
    """``--distributed-backend nccl`` is the only GPU choice Megatron allows."""
    import torch.distributed as dist

    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{tmp_path}/pg_init",
        rank=0,
        world_size=1,
    )
    try:
        assert dist.get_backend() == "mccl"
    finally:
        dist.destroy_process_group()


@pytest.mark.musa
def test_tensor_musa_inside_device_context(torch):
    """P10: Megatron pins a CPU tensor and calls ``.cuda()`` under CP.

    ``get_pos_emb_on_this_cp_rank`` runs ``torch.tensor(..., pin_memory=True)
    .cuda(non_blocking=True)`` while a ``torch.device`` context is active. The
    torch_musa C shim re-enters the Python-level ``Tensor.musa`` with shifted
    arguments, which used to raise ``device() received an invalid combination
    of arguments - got (Tensor)``.
    """
    x = torch.tensor([0, 7], device="cpu", pin_memory=True)
    with torch.device("cuda"):
        moved = x.cuda(non_blocking=True)
    assert moved.device.type == "musa"
    assert moved.tolist() == [0, 7]
    assert x.device.type == "cpu"


@pytest.mark.musa
def test_tensor_musa_reentry_shifts_the_real_tensor_back(torch):
    """The C shim re-enters with (placeholder-self, tensor, ...kwargs).

    Route that call shape through the same transfer path as tensor subclasses
    instead of feeding the placeholder to ``torch.device``.
    """
    x = torch.randn(3)
    wrapper = torch.Tensor.musa
    moved = wrapper(object(), x, non_blocking=True)
    assert moved.device.type == "musa"
    torch.testing.assert_close(moved.cpu(), x.to(torch.device("musa")).cpu())
    # A real tensor in self keeps the existing dispatch.
    assert wrapper(x, 0).device == torch.device("musa", 0)


@pytest.mark.musa
def test_tensor_musa_same_device_transfer_is_no_copy(torch):
    a = torch.randn(4, device="musa")
    assert a.musa().data_ptr() == a.data_ptr()


@pytest.mark.musa
def test_tensor_musa_accepts_musa_device_forms(torch):
    x = torch.randn(3)
    for device in (0, "musa:0", torch.device("musa"), None):
        assert x.musa(device).device.type == "musa"


@pytest.mark.musa
def test_tensor_musa_subclass_accepts_cuda_spelling(torch):
    class Subclass(torch.Tensor):
        pass

    tensor = torch.randn(3).as_subclass(Subclass)
    moved = tensor.musa("cuda:0")
    assert moved.device == torch.device("musa", 0)
    assert isinstance(moved, Subclass)


# ---------------------------------------------------------------------------
# TORCHADA_FORCE_CUDA_AVAILABLE: torchada reads the switch once, while it
# applies its patches at import time.  The ``1`` default now comes from the
# interpreter-startup site bootstrap (``training_musa_adaptor.pth``; its gate
# and translation matrix are covered in test_site_bootstrap.py).  These
# subprocesses pin each value explicitly against the real stack: whatever
# channel set it, the TMA-driven import boundary must honor it -- redirect
# when ``1``, torchada's native opt-out when ``0`` -- and must not mutate the
# environment itself.
# ---------------------------------------------------------------------------

_FORCE_AVAILABILITY_PROBE = """
import os
import torch
import torch_musa  # noqa: F401  # the real stack, before the adapter
from training_musa_adaptor.backends import torch_cuda
assert torch_cuda.ensure_cuda_compat(), "apply declined"
probe = torch.cuda.is_available
print("ENV", os.environ.get("TORCHADA_FORCE_CUDA_AVAILABLE"))
print("IDENT", torch.cuda.is_available is torch.musa.is_available)
print("VALUE", torch.cuda.is_available())
assert torch.cuda.is_available is probe, "late binding change"
"""


@pytest.mark.musa
@pytest.mark.integration
@pytest.mark.parametrize(
    ("force_env", "redirected"),
    [
        pytest.param("1", True, id="set-value-redirects-availability"),
        pytest.param("0", False, id="explicit-opt-out-wins"),
    ],
)
def test_torchada_force_cuda_available_value(force_env, redirected):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_musa")
    if not torch.musa.is_available():
        pytest.skip("requires a visible MUSA device")
    import importlib.util

    if importlib.util.find_spec("torchada") is None:
        pytest.skip("requires torchada")
    env = {
        k: v for k, v in os.environ.items() if not k.startswith("TRAINING_MUSA_ADAPTOR")
    }
    env["TORCHADA_FORCE_CUDA_AVAILABLE"] = force_env
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["TRAINING_MUSA_ADAPTOR_AUTOLOAD"] = "0"
    script = textwrap.dedent(_FORCE_AVAILABILITY_PROBE)
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    fields = {}
    for line in result.stdout.splitlines():
        if line.startswith(("ENV ", "IDENT ", "VALUE ")):
            key, value = line.split(" ", 1)
            fields[key] = value
    assert set(fields) == {"ENV", "IDENT", "VALUE"}, result.stdout
    assert fields["ENV"] == force_env
    assert fields["IDENT"] == str(redirected)
    assert fields["VALUE"] == str(redirected)


def test_missing_dump_serializes_native_allocator_state(tmp_path):
    import pickle
    from types import SimpleNamespace
    from unittest.mock import Mock

    state = {
        "segments": [{"device": 2}],
        "device_traces": [[], [], [{"action": "alloc"}]],
    }
    source = Mock(return_value=state)
    memory = SimpleNamespace(_snapshot=source)
    backend = SimpleNamespace(memory=memory)
    fake_torch = SimpleNamespace(cuda=backend)
    try:
        torch_cuda._expose_memory_dump(fake_torch, backend)
        dump = memory._dump_snapshot
        path = tmp_path / "capture.pickle"
        dump(path)
        with path.open("rb") as stream:
            assert pickle.load(stream) == state
        source.assert_called_once_with()
        torch_cuda._expose_memory_dump(fake_torch, backend)
        assert memory._dump_snapshot is dump
    finally:
        torch_cuda._restore_overrides()
    assert not hasattr(memory, "_dump_snapshot")
    missing = SimpleNamespace(memory=SimpleNamespace())
    try:
        torch_cuda._expose_memory_dump(SimpleNamespace(cuda=missing), missing)
        assert not hasattr(missing.memory, "_dump_snapshot")
    finally:
        torch_cuda._restore_overrides()


def test_device_memory_used_uses_logical_ordinal_and_owns_undo():
    from types import SimpleNamespace

    seen = []

    def memory(device):
        seen.append(device)
        return (1024, 8192)

    cuda = SimpleNamespace()
    musa = SimpleNamespace(mem_get_info=memory)
    fake_torch = SimpleNamespace(cuda=cuda, musa=musa)
    try:
        torch_cuda._expose_device_memory_used(fake_torch, musa)
        installed = cuda.device_memory_used
        assert installed(3) == 7168
        assert seen == [3]
        # Idempotent when already present.
        torch_cuda._expose_device_memory_used(fake_torch, musa)
        assert cuda.device_memory_used is installed
    finally:
        torch_cuda._restore_overrides()
    assert not hasattr(cuda, "device_memory_used")

    # Preserves third-party overwrite on restore and native attribute on install.
    def third_party(device=None):
        return 99

    try:
        torch_cuda._expose_device_memory_used(fake_torch, musa)
        cuda.device_memory_used = third_party
    finally:
        torch_cuda._restore_overrides()
    assert cuda.device_memory_used is third_party

    # Preserves pre-existing native implementation.
    native = SimpleNamespace(device_memory_used=third_party)
    try:
        torch_cuda._expose_device_memory_used(SimpleNamespace(cuda=native), musa)
        assert native.device_memory_used is third_party
    finally:
        torch_cuda._restore_overrides()
    assert native.device_memory_used is third_party

    # No-op when musa.mem_get_info is absent.
    bare = SimpleNamespace()
    try:
        torch_cuda._expose_device_memory_used(
            SimpleNamespace(cuda=bare), SimpleNamespace()
        )
        assert not hasattr(bare, "device_memory_used")
    finally:
        torch_cuda._restore_overrides()
