"""Transformer Engine call-shape adapter tests."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches import transformer_engine as _transformer_engine


@pytest.fixture
def legacy_te_layout(monkeypatch):
    """Synthetic old-layout contracts must not inspect the installed TE build."""
    monkeypatch.setattr(_transformer_engine, "_te_fork_needs_mem_monitor", lambda: True)
    monkeypatch.setattr(_compat, "module_source_contains", lambda *args: True)


def test_te_version_predicate_is_not_overridden(engine, stub_module):
    """The fork's reported version decides; no blanket true result any more."""
    original = Mock(return_value=False, __name__="is_te_min_version")
    module = stub_module("megatron.core.utils", is_te_min_version=original)

    engine.register(_transformer_engine.PATCHES)
    engine.install()

    assert module.is_te_min_version is original
    assert module.is_te_min_version("999.0.0") is False
    original.assert_called_once_with("999.0.0")
    assert all(
        r["id"] != "megatron.core.utils.te-version-check.ignore"
        for r in engine.report()["patches"]
    )


def test_mem_monitor_shim_installs_and_undos(monkeypatch):
    monkeypatch.setattr(_transformer_engine, "_te_fork_needs_mem_monitor", lambda: True)
    import sys

    for name in ("musa_patch", "musa_patch.mem_utils"):
        sys.modules.pop(name, None)
    try:
        assert _transformer_engine._install_mem_monitor_shim() is True
        from musa_patch.mem_utils import MemMonitor  # noqa: PLC0415
    finally:
        installed = _transformer_engine._mem_monitor_owned.copy()
        _transformer_engine._uninstall_mem_monitor_shim()
    assert MemMonitor.max_token_num == 0
    # The fork's accounting idiom keeps its behavior.
    MemMonitor.max_token_num = max(MemMonitor.max_token_num, 5)
    assert MemMonitor.max_token_num == 5
    assert not installed.keys() & sys.modules.keys()
    assert not _transformer_engine._mem_monitor_owned


def test_mem_monitor_shim_never_shadows_an_existing_musa_patch(monkeypatch):
    import sys
    import types

    existing = types.ModuleType("musa_patch")
    monkeypatch.setitem(sys.modules, "musa_patch", existing)
    assert _transformer_engine._install_mem_monitor_shim() is False
    assert sys.modules["musa_patch"] is existing
    assert not _transformer_engine._mem_monitor_owned


def test_mem_monitor_shim_requires_the_musa_fork(monkeypatch):
    import sys

    monkeypatch.setattr(
        _transformer_engine, "_te_fork_needs_mem_monitor", lambda: False
    )
    assert _transformer_engine._install_mem_monitor_shim() is False
    assert "musa_patch" not in sys.modules


def test_mem_monitor_shim_installs_through_engine(engine, tmp_path, monkeypatch):
    """hooks fire at the trigger's real exec boundary, not at install."""
    monkeypatch.setattr(_transformer_engine, "_te_fork_needs_mem_monitor", lambda: True)
    import sys

    sys.modules.pop("musa_patch", None)
    pkg = tmp_path / "megatron" / "core"
    pkg.mkdir(parents=True)
    (tmp_path / "megatron" / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / "parallel_state.py").write_text("X = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    patch = next(
        p
        for p in _transformer_engine.PATCHES
        if p.id == "megatron.te.grouped-linear.mem-monitor-compat"
    )
    engine.register([patch])
    try:
        engine.install()
        import megatron.core.parallel_state  # noqa: F401 - fires the boundary

        statuses = {r["id"]: r["status"] for r in engine.report()["patches"]}
        assert statuses["megatron.te.grouped-linear.mem-monitor-compat"] == "applied"
        assert "musa_patch.mem_utils" in sys.modules
    finally:
        engine.uninstall()
        for name in ("megatron.core.parallel_state", "megatron.core", "megatron"):
            sys.modules.pop(name, None)
    assert "musa_patch" not in sys.modules
    assert not _transformer_engine._mem_monitor_owned


class TeFork:
    """Stands in for the MUSA TE fork's ``cpu_offload`` module."""

    def __init__(self, arity=5, variadic=False):
        self.calls = []
        if variadic:

            def target(*args, **kwargs):
                self.calls.append((args, kwargs))
                return "variadic"

        elif arity == 5:

            def target(
                enabled, num_layers, model_layers, offload_activations, offload_weights
            ):
                self.calls.append(
                    (
                        enabled,
                        num_layers,
                        model_layers,
                        offload_activations,
                        offload_weights,
                    )
                )
                return "five"

        else:

            def target(
                enabled,
                num_layers,
                model_layers,
                offload_activations,
                offload_weights,
                double_buffering,
            ):
                self.calls.append(
                    (
                        enabled,
                        num_layers,
                        model_layers,
                        offload_activations,
                        offload_weights,
                        double_buffering,
                    )
                )
                return "six"

        self.target = target


def _cpu_offload_patch():
    return next(
        p
        for p in _transformer_engine.PATCHES
        if p.id == "megatron.te.cpu-offload-context.signature-dispatch"
    )


def _upstream_wrapper(target):
    """Megatron's own six-argument wrapper as it behaves for a TE >= 2.5 report.

    Upstream picks this branch from ``is_te_min_version("2.5.0")``; the adapter
    keeps the call correct when the fork's real signature lags its version.
    """

    def get_cpu_offload_context(
        enabled,
        num_layers,
        model_layers,
        activation_offloading,
        weight_offloading,
        double_buffering,
    ):
        return target(
            enabled,
            num_layers,
            model_layers,
            activation_offloading,
            weight_offloading,
            double_buffering,
        )

    return get_cpu_offload_context


@pytest.fixture
def core16_contract_version(monkeypatch):
    native_version = _compat.distribution_version
    monkeypatch.setattr(
        _compat,
        "distribution_version",
        lambda name: (
            "0.16.1"
            if name.replace("_", "-") == "megatron-core"
            else native_version(name)
        ),
    )


def test_cpu_offload_context_uses_the_fork_signature(
    engine, stub_module, core16_contract_version
):
    fork = TeFork(arity=5)
    upstream = _upstream_wrapper(fork.target)
    module = stub_module(
        "megatron.core.extensions.transformer_engine",
        _get_cpu_offload_context=fork.target,
        get_cpu_offload_context=upstream,
    )
    engine.register([_cpu_offload_patch()])
    engine.install()

    assert engine.report()["patches"][0]["status"] == "applied"
    assert module.get_cpu_offload_context(True, 4, 4, True, False, True) == "five"
    assert fork.calls == [(True, 4, 4, True, False)]


def test_cpu_offload_context_leaves_a_six_argument_fork_alone(
    engine, stub_module, core16_contract_version
):
    fork = TeFork(arity=6)
    upstream = _upstream_wrapper(fork.target)
    module = stub_module(
        "megatron.core.extensions.transformer_engine",
        _get_cpu_offload_context=fork.target,
        get_cpu_offload_context=upstream,
    )
    engine.register([_cpu_offload_patch()])
    engine.install()

    record = engine.report()["patches"][0]
    assert record["status"] == "skipped"
    assert record["detail"] == "patch declined to run"
    assert module.get_cpu_offload_context(True, 4, 4, True, False, True) == "six"


def test_cpu_offload_context_declines_on_an_unknown_signature(
    engine, stub_module, core16_contract_version
):
    fork = TeFork(variadic=True)
    upstream = _upstream_wrapper(fork.target)
    module = stub_module(
        "megatron.core.extensions.transformer_engine",
        _get_cpu_offload_context=fork.target,
        get_cpu_offload_context=upstream,
    )
    engine.register([_cpu_offload_patch()])
    engine.install()

    record = engine.report()["patches"][0]
    assert record["status"] == "skipped"
    assert record["detail"] == "patch declined to run"
    assert module.get_cpu_offload_context is upstream


def test_cpu_offload_context_declines_without_transformer_engine(
    engine, stub_module, core16_contract_version
):
    module = stub_module(
        "megatron.core.extensions.transformer_engine", get_cpu_offload_context=None
    )
    engine.register([_cpu_offload_patch()])
    engine.install()

    record = engine.report()["patches"][0]
    assert record["status"] == "skipped"
    assert record["detail"] == "patch declined to run"
    assert module.get_cpu_offload_context is None


def _cpu_offload_patch_core17():
    return next(
        p
        for p in _transformer_engine.PATCHES
        if p.id == "megatron.te.cpu-offload-context.signature-dispatch.core17"
    )


def _upstream_wrapper_core17(target):
    """Megatron core_v0.17.0+'s seven-argument public wrapper (TE >= 2.5 branch)."""

    def get_cpu_offload_context(
        enabled,
        num_layers,
        model_layers,
        activation_offloading,
        weight_offloading,
        double_buffering,
        retain_pinned_cpu_buffers,
    ):
        return target(
            enabled,
            num_layers,
            model_layers,
            activation_offloading,
            weight_offloading,
            double_buffering,
            retain_pinned_cpu_buffers=retain_pinned_cpu_buffers,
        )

    return get_cpu_offload_context


@pytest.fixture
def core17_contract_version(monkeypatch):
    # These stubs model core17's seven-argument caller, independently of the
    # developer machine's installed core16 distribution.
    native_version = _compat.distribution_version
    monkeypatch.setattr(
        _compat,
        "distribution_version",
        lambda name: (
            "0.17.0"
            if name.replace("_", "-") == "megatron-core"
            else native_version(name)
        ),
    )


def test_cpu_offload_context_core17_takes_the_seven_argument_call(
    engine, stub_module, core17_contract_version
):
    fork = TeFork(arity=5)
    upstream = _upstream_wrapper_core17(fork.target)
    module = stub_module(
        "megatron.core.extensions.transformer_engine",
        _get_cpu_offload_context=fork.target,
        get_cpu_offload_context=upstream,
    )
    engine.register([_cpu_offload_patch_core17()])
    engine.install()

    assert engine.report()["patches"][0]["status"] == "applied"
    # TransformerBlock (core_v0.17.0+) passes seven positional arguments.
    assert (
        module.get_cpu_offload_context(True, 4, 4, True, False, True, False) == "five"
    )
    assert fork.calls == [(True, 4, 4, True, False)]
    with pytest.raises(TypeError):
        module.get_cpu_offload_context(True, 4, 4, True, False, True)


def test_cpu_offload_context_core17_leaves_a_six_argument_fork_alone(
    engine, stub_module, core17_contract_version
):
    fork = TeFork(arity=6)
    upstream = _upstream_wrapper_core17(fork.target)
    module = stub_module(
        "megatron.core.extensions.transformer_engine",
        _get_cpu_offload_context=fork.target,
        get_cpu_offload_context=upstream,
    )
    engine.register([_cpu_offload_patch_core17()])
    engine.install()

    record = engine.report()["patches"][0]
    assert record["status"] == "skipped"
    assert record["detail"] == "patch declined to run"
    assert module.get_cpu_offload_context is upstream


def test_cpu_offload_context_gates_split_at_core_0_17():
    """Exactly one CPU-offload variant applies on each checked release line;
    the six-argument wrapper never meets the seven-argument caller."""
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    gates = {
        p.id: p.version_gates
        for p in _transformer_engine.PATCHES
        if p.id.startswith("megatron.te.cpu-offload-context")
    }
    assert gates == {
        "megatron.te.cpu-offload-context.signature-dispatch": (
            "megatron-core <0.17.0rc0",
        ),
        "megatron.te.cpu-offload-context.signature-dispatch.core17": (
            "megatron-core >=0.17.0rc0,<0.21",
        ),
    }
    expected = {
        "0.16.1": "megatron.te.cpu-offload-context.signature-dispatch",
        "0.17.0rc0.dev5": "megatron.te.cpu-offload-context.signature-dispatch",
        "0.17.0rc0": "megatron.te.cpu-offload-context.signature-dispatch.core17",
        "0.17.0": "megatron.te.cpu-offload-context.signature-dispatch.core17",
        "0.18.0": "megatron.te.cpu-offload-context.signature-dispatch.core17",
        "0.19.1": "megatron.te.cpu-offload-context.signature-dispatch.core17",
        # core_v0.20.0 and core_v0.20.1 keep the seven-argument wrapper and
        # the positional seven-argument TransformerBlock call (verified in
        # /home/Megatron-LM-v0.20.1: extensions transformer_engine.py:3764
        # and transformer_block.py:307); <0.21 is the check boundary.
        "0.20.0": "megatron.te.cpu-offload-context.signature-dispatch.core17",
        "0.20.1": "megatron.te.cpu-offload-context.signature-dispatch.core17",
    }
    for version, owner in expected.items():
        hits = [
            pid
            for pid, specs in gates.items()
            if all(
                SpecifierSet(spec.split(" ", 1)[1], prereleases=True).contains(
                    Version(version)
                )
                for spec in specs
            )
        ]
        assert hits == [owner], (version, hits)
    assert not any(
        SpecifierSet(spec.split(" ", 1)[1], prereleases=True).contains(
            Version("0.21.0")
        )
        for spec in gates["megatron.te.cpu-offload-context.signature-dispatch.core17"]
    )


def test_quantized_init_context_and_ownership(monkeypatch):
    import sys
    import types
    from contextlib import contextmanager

    import pytest

    module = types.ModuleType("transformer_engine.pytorch")
    recipe_module = types.ModuleType("transformer_engine.common.recipe")

    class DelayedScaling:
        pass

    recipe_module.DelayedScaling = DelayedScaling
    active = []

    @contextmanager
    def fp8_model_init(
        enabled=True, recipe=None, preserve_high_precision_init_val=False
    ):
        active.append((enabled, recipe, preserve_high_precision_init_val))
        try:
            yield
        finally:
            active.pop()

    module.fp8_model_init = fp8_model_init
    import torch

    monkeypatch.setattr(
        torch, "musa", types.SimpleNamespace(is_available=lambda: True), raising=False
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(sys.modules, recipe_module.__name__, recipe_module)
    monkeypatch.setattr(_transformer_engine, "_te_fork_needs_mem_monitor", lambda: True)
    try:
        assert _transformer_engine._install_quantized_model_init()
        assert not _transformer_engine._install_quantized_model_init()
        recipe = DelayedScaling()
        with module.quantized_model_init(
            recipe=recipe, preserve_high_precision_init_val=True
        ):
            assert active == [(True, recipe, True)]
            with pytest.raises(RuntimeError, match="body failed"):
                with module.quantized_model_init(False):
                    assert len(active) == 2
                    raise RuntimeError("body failed")
            assert len(active) == 1
        assert active == []
        with pytest.raises(NotImplementedError):
            module.quantized_model_init(recipe=object())
        _transformer_engine._uninstall_quantized_model_init()
        assert not hasattr(module, "quantized_model_init")
        assert _transformer_engine._install_quantized_model_init()
        foreign = object()
        module.quantized_model_init = foreign
        _transformer_engine._uninstall_quantized_model_init()
        assert module.quantized_model_init is foreign
        assert not _transformer_engine._install_quantized_model_init()
    finally:
        _transformer_engine._uninstall_quantized_model_init()


@pytest.fixture(params=["transformer_engine.musa", "transformer_engine"])
def factory_module(request, monkeypatch):
    """Old TE2.0 and TE2.13 root layouts, independent of the host wheel."""
    module = request.param
    monkeypatch.setattr(
        _transformer_engine,
        "_te_fork_needs_mem_monitor",
        lambda: module == "transformer_engine.musa",
    )
    monkeypatch.setattr(
        _compat, "module_source_contains", lambda name, *markers: name == module
    )
    return module


def test_jit_script_compat_round_trip(monkeypatch, factory_module):
    """Scripting resolves the builtin while eager shims stay installed."""
    import torch

    calls = []
    # The ATen builtin, independent of whether the vendor shim currently
    # owns torch.arange (suite order may import transformer_engine first).
    builtin = torch._C._VariableFunctions.arange

    def make_wrapper():
        # Vendor pattern: the builtin is captured under ``original_<attr>``.
        original_arange = builtin

        def patched_arange(*args, **kwargs):
            calls.append(args)
            return original_arange(*args, **kwargs)

        return patched_arange

    def scripted_probe(n: int):
        return torch.arange(n) + 1

    wrapper = make_wrapper()
    wrapper.__module__ = factory_module
    previous = torch.arange
    monkeypatch.setattr(torch, "arange", wrapper)
    script_before = torch.jit.script
    try:
        assert _transformer_engine._install_jit_script_compat() is True
        assert torch.jit.script is not script_before
        assert torch.jit.script(scripted_probe)(3).tolist() == [1, 2, 3]
        # The scripted graph called the builtin; the eager wrapper stayed installed.
        assert calls == []
        assert torch.arange is wrapper

        assert _transformer_engine._install_jit_script_compat() is False
        _transformer_engine._uninstall_jit_script_compat()
        assert torch.jit.script is script_before
        # The vendor wrapper owns eager calls again after undo.
        assert torch.arange is wrapper
        assert torch.arange(3).tolist() == [0, 1, 2]
        assert calls[-1] == (3,)
    finally:
        _transformer_engine._uninstall_jit_script_compat()
        torch.arange = previous


def test_factory_shim_alias_survives_chained_shims(monkeypatch, factory_module):
    """MT-TE wrappers capturing torchada's factory wrapper still alias.

    This project's torch.cuda compat layer wraps the ATen factory first
    (torchada), so MT-TE's ``original_arange`` closure holds that wrapper
    instead of the raw ATen function. The alias guard must walk the chain;
    the scripted graph then resolves the ATen op and no eager shim runs
    inside it.
    """
    import functools

    import torch

    calls = []
    raw = torch._C._VariableFunctions.arange

    @functools.wraps(raw)
    def torchada_style(*args, **kwargs):
        calls.append(("torchada", args))
        return raw(*args, **kwargs)

    def make_te_wrapper():
        # MT-TE pattern, but the captured original is torchada's wrapper.
        original_arange = torchada_style

        def patched_arange(*args, **kwargs):
            calls.append(("te", args))
            return original_arange(*args, **kwargs)

        return patched_arange

    def scripted_probe(n: int):
        return torch.arange(n) + 1

    wrapper = make_te_wrapper()
    wrapper.__module__ = factory_module
    assert _transformer_engine._reaches_aten_factory(raw, torch, "arange") is True
    assert (
        _transformer_engine._reaches_aten_factory(torchada_style, torch, "arange")
        is True
    )
    previous = torch.arange
    monkeypatch.setattr(torch, "arange", wrapper)
    script_before = torch.jit.script
    try:
        assert _transformer_engine._install_jit_script_compat() is True
        assert torch.jit.script(scripted_probe)(3).tolist() == [1, 2, 3]
        # The graph called the ATen op; neither eager shim ran inside it.
        assert calls == []
        assert torch.arange is wrapper
    finally:
        _transformer_engine._uninstall_jit_script_compat()
        assert torch.jit.script is script_before
        torch.arange = previous


def test_factory_shim_alias_declines_unrelated_capture(monkeypatch, factory_module):
    """A wrapper not delegating to the real ATen factory gets no alias.

    The guard never guesses: with the capture unrelated, the compiler still
    rejects the untyped wrapper (the vendor behavior the shim exists for),
    instead of aliasing an arbitrary callable to ``aten::arange``.
    """
    import torch

    def unrelated(*args, **kwargs):  # pragma: no cover - never executed
        return None

    def make_te_wrapper():
        original_arange = unrelated

        def patched_arange(*args, **kwargs):
            return original_arange(*args, **kwargs)

        return patched_arange

    def scripted_probe(n: int):
        return torch.arange(n) + 1

    wrapper = make_te_wrapper()
    wrapper.__module__ = factory_module
    assert (
        _transformer_engine._reaches_aten_factory(unrelated, torch, "arange") is False
    )
    previous = torch.arange
    monkeypatch.setattr(torch, "arange", wrapper)
    try:
        assert _transformer_engine._install_jit_script_compat() is True
        with pytest.raises(torch.jit.frontend.NotSupportedError):
            torch.jit.script(scripted_probe)
    finally:
        _transformer_engine._uninstall_jit_script_compat()
        torch.arange = previous


def test_factory_shim_compat_end_to_end_subprocess():
    """With auto-activation, eager torch.jit.script over factories survives TE."""
    pytest.importorskip("torch_musa")
    if not __import__("torch").musa.is_available():
        pytest.skip("no visible MUSA device")
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    env = dict(
        os.environ,
        TORCH_DEVICE_BACKEND_AUTOLOAD="1",
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="1",
        OMP_NUM_THREADS="1",
    )
    code = (
        "import torch, transformer_engine\n"
        "from training_musa_adaptor import report\n"
        "def scripted_probe(n: int, device: torch.device):\n"
        "    # ms-swift's zigzag_ring_attn.get_half_lse shape: factory calls\n"
        "    # inside an eager @torch.jit.script function.\n"
        "    return torch.arange(n, device=device) + torch.empty(1, device=device)\n"
        "ref = torch.randn(8, device='musa')\n"
        "torch.jit.script(scripted_probe)(4, ref.device)\n"
        "x = torch.empty(4, device='cuda')\n"
        "assert x.device.type == 'musa', x.device\n"
        "statuses = {r['id']: r['status'] for r in report()['patches']}\n"
        # TE 2.13.0+2f2df9fb no longer rebinds torch's factories (the shim's
        # precondition is absent), so the adaptor declines; the compiled probe
        # above proves scripting still succeeds via torchada's JIT aliases.
        "assert statuses.get('megatron.te.factory-shim.torchscript-compat') == 'skipped', statuses\n"
        "print('FACTORY_SHIM_OK')\n"
    )
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / "factory_shim_probe.py"
        probe.write_text(code, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(probe)],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            cwd=str(root),
        )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FACTORY_SHIM_OK" in result.stdout


@pytest.mark.musa
@pytest.mark.parametrize(
    "torch_first", [False, True], ids=["peft-first", "torch-first"]
)
def test_peft_te_import_uses_safe_utils_subprocess(tmp_path, torch_first):
    """PEFT's optional TE probe must reach the pre-import safe-seed hook."""
    import importlib.util
    import subprocess
    import sys

    from tests.conftest import integration_env

    pytest.importorskip("torch_musa")
    if not __import__("torch").musa.is_available():
        pytest.skip("no visible MUSA device")
    if importlib.util.find_spec("peft") is None:
        pytest.skip("PEFT unavailable")
    if not _transformer_engine._te_fork_needs_mem_monitor():
        pytest.skip("requires the MUSA TransformerEngine fork")
    if (
        _compat.module_source_contains(
            "transformer_engine.musa.pytorch.utils",
            "for k in sys.modules:",
            "getattr(sys.modules[k], target, None)",
        )
        is not True
    ):
        pytest.skip("requires the vendor utils module with the unsafe scan")

    code = ("import torch\n" if torch_first else "") + """
from peft.import_utils import is_te_pytorch_available
from peft.tuners.lora.te import dispatch_transformer_engine
from training_musa_adaptor import report
assert is_te_pytorch_available()
assert callable(dispatch_transformer_engine)
patch = next(p for p in report()['patches']
             if p['id'] == 'megatron.te.utils-module.safe-seed')
assert patch['status'] == 'applied', patch
print('PEFT_TE_IMPORT_OK')
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=integration_env({"OMP_NUM_THREADS": "1"}),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PEFT_TE_IMPORT_OK" in result.stdout


def test_jit_uninstall_preserves_foreign_wrapper(monkeypatch, factory_module):
    """Undo must leave a third-party script wrapper installed after ours."""
    import functools

    import torch

    # The live-binding gate installs only for a TE-owned factory wrapper; the
    # fixture names the vendor module and the vendor pattern (closure over
    # the builtin, round-trip test style) provides the live identity.
    builtin = torch._C._VariableFunctions.arange
    original_arange = builtin

    def patched_arange(*args, **kwargs):
        return original_arange(*args, **kwargs)

    wrapper = patched_arange
    wrapper.__module__ = factory_module
    previous = torch.arange
    monkeypatch.setattr(torch, "arange", wrapper)
    before = torch.jit.script
    try:
        assert _transformer_engine._install_jit_script_compat()
        owned = torch.jit.script

        @functools.wraps(owned)
        def foreign(*args, **kwargs):
            return owned(*args, **kwargs)

        monkeypatch.setattr(torch.jit, "script", foreign)
        _transformer_engine._uninstall_jit_script_compat()
        assert torch.jit.script is foreign
    finally:
        _transformer_engine._uninstall_jit_script_compat()
        torch.jit.script = before
        monkeypatch.setattr(torch, "arange", previous)


def test_jit_compile_keeps_eager_factory_binding(monkeypatch, factory_module):
    """An eager caller must never observe an untranslated factory during compile."""
    import torch

    original_arange = torch._C._VariableFunctions.arange

    def patched_arange(*args, **kwargs):
        return original_arange(*args, **kwargs)

    patched_arange.__module__ = factory_module
    monkeypatch.setattr(torch, "arange", patched_arange)

    from torch.jit import _builtins

    table = _builtins._get_builtin_table()
    table.pop(id(patched_arange), None)

    def compiler(fn, *args, **kwargs):
        assert table[id(patched_arange)] == "aten::arange"
        assert torch.arange is patched_arange
        raise ValueError("compile error")

    monkeypatch.setattr(torch.jit, "script", compiler)
    try:
        assert _transformer_engine._install_jit_script_compat()
        with pytest.raises(ValueError, match="compile error"):
            torch.jit.script(lambda: None)
        assert torch.arange is patched_arange
        assert id(patched_arange) not in table
    finally:
        _transformer_engine._uninstall_jit_script_compat()


@pytest.mark.parametrize(
    "install",
    [
        _transformer_engine._install_jit_script_compat,
        _transformer_engine._install_safe_te_utils_module,
    ],
)
def test_early_te_hooks_decline_non_musa_fork(monkeypatch, install):
    monkeypatch.setattr(_compat, "module_source_contains", lambda name, *markers: False)
    monkeypatch.setattr(
        _transformer_engine, "_te_fork_needs_mem_monitor", lambda: False
    )
    monkeypatch.setattr(_compat, "module_source_contains", lambda *args: False)
    try:
        assert install() is False
    finally:
        _transformer_engine._uninstall_jit_script_compat()
        _transformer_engine._uninstall_safe_te_utils_module()


@pytest.mark.usefixtures("legacy_te_layout")
@pytest.mark.parametrize("foreign", [False, True])
def test_safe_utils_lifecycle_preserves_module_ownership(monkeypatch, foreign):
    import sys
    import types

    name = "transformer_engine.musa.pytorch.utils"
    parent = types.ModuleType("transformer_engine.musa.pytorch")
    monkeypatch.setitem(sys.modules, parent.__name__, parent)
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(
        _compat, "module_source_contains", lambda module, *markers: module == name
    )
    monkeypatch.setattr(_transformer_engine, "_utils_module_owned", None)
    monkeypatch.setattr(_transformer_engine, "_te_fork_needs_mem_monitor", lambda: True)
    try:
        assert _transformer_engine._install_safe_te_utils_module()
        owned = sys.modules[name]
        parent.utils = owned
        assert owned.__package__ == parent.__name__
        assert owned.__spec__.name == name
        original, replacement = object(), object()
        target = types.SimpleNamespace(value=original)
        owned.replace_attr(target, "value", replacement)
        assert target.value is replacement and target._orig_value is original
        assert not _transformer_engine._install_safe_te_utils_module()
        if foreign:
            other = types.ModuleType(name)
            sys.modules[name] = parent.utils = other
        _transformer_engine._uninstall_safe_te_utils_module()
        if foreign:
            assert sys.modules[name] is other and parent.utils is other
        else:
            assert name not in sys.modules and not hasattr(parent, "utils")
    finally:
        _transformer_engine._uninstall_safe_te_utils_module()


@pytest.mark.parametrize(
    "owner",
    [None, "torchada._patch"],
    ids=["native-builtin", "foreign-device-wrapper"],
)
def test_factory_shim_skips_without_te_owned_factory(monkeypatch, owner):
    """Only a live TE-owned factory rebinding may hand torch.jit.script over.

    The gate reads the live bindings: native torch factories are C builtins
    and other device adapters (torchada) rebind the same names from their own
    modules. Neither is the vendor contract this shim exists for, and neither
    may take script ownership. The install-accept path needs no separate gate
    test — the round-trip and chained-shim tests install TE-owned wrappers
    through the same probe.
    """
    import torch

    if owner is None:
        monkeypatch.setattr(torch, "arange", len)  # builtin: not a Python function
    else:

        def foreign_wrapper(*args, **kwargs):
            raise AssertionError("foreign wrapper must not execute")

        foreign_wrapper.__module__ = owner
        monkeypatch.setattr(torch, "arange", foreign_wrapper)
    script_before = torch.jit.script
    assert _transformer_engine._install_jit_script_compat() is False
    assert torch.jit.script is script_before


def test_safe_seed_skips_when_vendor_loop_fixed(monkeypatch):
    """A repaired vendor utils module must not be shadowed by the replica."""
    import sys

    monkeypatch.setattr(_compat, "module_source_contains", lambda name, *m: False)
    name = "transformer_engine.musa.pytorch.utils"
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(_transformer_engine, "_utils_module_owned", None)
    monkeypatch.setattr(_transformer_engine, "_te_fork_needs_mem_monitor", lambda: True)
    assert _transformer_engine._install_safe_te_utils_module() is False
    assert name not in sys.modules


@pytest.mark.usefixtures("legacy_te_layout")
def test_safe_seed_seeds_when_unsafe_loop_present(monkeypatch):
    monkeypatch.setattr(_transformer_engine, "_te_fork_needs_mem_monitor", lambda: True)
    import sys

    name = "transformer_engine.musa.pytorch.utils"
    saved = sys.modules.pop(name, None)
    monkeypatch.setattr(_transformer_engine, "_utils_module_owned", None, raising=False)
    monkeypatch.setattr(_compat, "module_source_contains", lambda name_, *m: True)
    try:
        assert _transformer_engine._install_safe_te_utils_module() is True
        assert name in sys.modules
    finally:
        _transformer_engine._uninstall_safe_te_utils_module()
        if saved is not None:
            sys.modules[name] = saved


def test_mem_monitor_shim_respects_unimported_package(monkeypatch, fake_package):
    import sys

    fake_package("musa_patch", "raise RuntimeError('probe must not execute package')\n")
    monkeypatch.delitem(sys.modules, "musa_patch", raising=False)
    monkeypatch.delitem(sys.modules, "musa_patch.mem_utils", raising=False)
    monkeypatch.setattr(_transformer_engine, "_te_fork_needs_mem_monitor", lambda: True)
    try:
        assert _transformer_engine._install_mem_monitor_shim() is False
        assert "musa_patch" not in sys.modules
        assert not _transformer_engine._mem_monitor_owned
    finally:
        _transformer_engine._uninstall_mem_monitor_shim()


def test_flash_attention_prepare_preserves_interleaved_gradients_and_native_dispatch(
    monkeypatch,
):
    from types import SimpleNamespace

    import torch

    class Native:
        @staticmethod
        def forward():
            pass

        @classmethod
        def apply(cls, *inputs):
            return inputs

    ext = SimpleNamespace()
    monkeypatch.setitem(Native.forward.__globals__, "tex", ext)
    monkeypatch.setattr(
        _transformer_engine._compat, "source_digest_matches", lambda *args: True
    )
    prepared = _transformer_engine._prepare_qkv_for_flash_attention(Native)
    packed = torch.randn(6, 2, 3, 3, 4, requires_grad=True)
    views = packed.unbind(3)
    assert prepared.apply(*views) == views
    musa_views = [
        SimpleNamespace(device=SimpleNamespace(type="musa"), transpose=x.transpose)
        for x in views
    ]
    result = prepared.apply(*musa_views)
    assert all(x.is_contiguous() and x.shape == (2, 6, 3, 4) for x in result)
    dy = [torch.randn_like(x) for x in result]
    torch.autograd.backward(result, dy)
    torch.testing.assert_close(
        packed.grad, torch.stack([g.transpose(0, 1) for g in dy], dim=3)
    )
    ext.fa_prepare_fwd = ext.fa_prepare_bwd = lambda x: x
    assert _transformer_engine._prepare_qkv_for_flash_attention(Native) is None


def test_prepare_qkv_for_flash_attention_probes_te220_custom_op(monkeypatch):
    from types import FunctionType, SimpleNamespace

    ext = SimpleNamespace()
    init_fn = FunctionType((lambda qkvi: qkvi).__code__, {"tex": ext})
    custom_op = SimpleNamespace(_init_fn=init_fn)

    def forward():
        pass

    te220_forward = FunctionType(forward.__code__, {"fa_prepare_fwd": custom_op})

    class Native220:
        forward = staticmethod(te220_forward)

        @classmethod
        def apply(cls, *inputs):
            return inputs

    prepared = _transformer_engine._prepare_qkv_for_flash_attention(Native220)
    assert prepared is not None
    ext.fa_prepare_fwd = ext.fa_prepare_bwd = lambda x: x
    assert _transformer_engine._prepare_qkv_for_flash_attention(Native220) is None


def test_s5000_mask_permutation_keeps_one_row_map_layout(monkeypatch):
    from types import FunctionType, SimpleNamespace

    def vendor_forward(inp, fp8, num_experts):
        global use_musa_kernel
        if not inp.numel():
            return None
        if use_musa_kernel is None:
            use_musa_kernel = not fp8 and num_experts % 4 == 0
        return use_musa_kernel

    caps = Mock(return_value=(3, 1))
    namespace = {
        "torch": SimpleNamespace(musa=SimpleNamespace(get_device_capability=caps)),
        "use_musa_kernel": None,
    }
    raw = FunctionType(vendor_forward.__code__, namespace)
    forward = _transformer_engine._s5000_mask_permutation(raw)
    target = SimpleNamespace(device=SimpleNamespace(type="musa"), numel=lambda: 4)
    assert forward(SimpleNamespace(numel=lambda: 0), False, 16) is None
    assert namespace["use_musa_kernel"] is None
    assert forward(target, False, 16) is False
    caps.return_value = (3, 5)
    assert forward(target, False, 16) is False
    caps.assert_called_once_with(target.device)
    namespace["use_musa_kernel"] = None
    assert forward(target, False, 16) is True
    caps.return_value = (3, 1)
    assert forward(target, False, 16) is True
    namespace["use_musa_kernel"] = None
    assert forward(target, True, 16) is False
    namespace["use_musa_kernel"] = None
    assert forward(target, False, 3) is False
    namespace["use_musa_kernel"] = None
    target.device.type = "cuda"
    assert forward(target, False, 16) is True


def test_musa_mask_permutation_fills_the_optional_buffer(monkeypatch):
    from types import FunctionType, SimpleNamespace

    def original(
        inp, routing_map, num_out_tokens=-1, max_token_num=-1, map_type="mask"
    ):
        return inp, routing_map, num_out_tokens, max_token_num, map_type

    mask = SimpleNamespace(
        forward=lambda ctx, inp, route, count, probs, offsets: None,
        apply=Mock(return_value=("out", "map", None)),
    )
    raw = FunctionType(
        original.__code__,
        {"_moe_permute_mask_map": mask},
        argdefs=original.__defaults__,
    )
    assert _transformer_engine._mask_permute_without_probabilities(raw) is None
    mask.forward = lambda ctx, inp, route, count, probs, offsets, buf=None: None
    call = _transformer_engine._mask_permute_without_probabilities(raw)
    x = SimpleNamespace(device=SimpleNamespace(type="musa"))
    route = object()
    assert call(x, route, 9) == ("out", "map")
    mask.apply.assert_called_once_with(x, route, 9, None, None, None)
    assert call(x, route, 9, 16, "index") == (x, route, 9, 16, "index")
    x.device.type = "cpu"
    assert call(x, route) == (x, route, -1, -1, "mask")


def test_s5000_inverse_delegates_activation_and_restores_only_routed_probs(monkeypatch):
    from contextlib import nullcontext
    from types import FunctionType, SimpleNamespace

    def unpermute(inp, rows, merge, probs, padding, n, e, h, buffer=None):
        return native(inp, rows, merge, probs, padding, n, e, h, buffer)

    native = Mock(return_value=("native-activations", None))
    musa = SimpleNamespace(
        get_device_capability=Mock(return_value=(3, 1)),
        device=lambda device: nullcontext(),
    )
    raw = FunctionType(
        unpermute.__code__,
        {"torch": SimpleNamespace(musa=musa)},
        argdefs=unpermute.__defaults__,
        closure=unpermute.__closure__,
    )
    restore = Mock(return_value="dense-probabilities")
    monkeypatch.setattr(_transformer_engine, "_restore_probabilities", restore)
    call = _transformer_engine._s5000_inverse_probabilities(raw)
    dev = SimpleNamespace(type="musa")
    x = SimpleNamespace(device=dev)
    rows = SimpleNamespace(device=dev, shape=(9, 17))
    probs = SimpleNamespace(device=dev, ndim=1)
    merge, padding, buffer = object(), object(), object()
    assert call(x, rows, merge, probs, padding, 9, 8, 64, buffer) == (
        "native-activations",
        "dense-probabilities",
    )
    native.assert_called_once_with(x, rows, merge, None, padding, 9, 8, 64, buffer)
    restore.assert_called_once_with(rows, probs, padding, 9, 8)
    assert call(x, rows, merge, None, padding, 9, 8, 64, buffer) == (
        "native-activations",
        None,
    )
    musa.get_device_capability.return_value = (3, 5)
    assert call(x, rows, merge, probs, padding, 9, 8, 64, buffer) == (
        "native-activations",
        None,
    )
    native.assert_called_with(x, rows, merge, probs, padding, 9, 8, 64, buffer)
    assert restore.call_count == 1


def test_graph_pool_uses_native_allocator_for_the_cuda_placeholder(
    monkeypatch, stub_module
):
    from types import FunctionType, SimpleNamespace
    from unittest.mock import Mock

    from training_musa_adaptor.patches import transformer_engine as patch

    class Dummy:
        def __new__(cls):
            raise RuntimeError("CUDA pool unavailable")

    Dummy.__module__ = "torch._utils"
    Dummy.__name__ = "_graph_pool_handle"

    def te_pool():
        return globals()["_graph_pool_handle"]()

    original = FunctionType(te_pool.__code__, {"_graph_pool_handle": Dummy})
    cap = Mock(return_value=(3, 1))
    handle = Mock(return_value=(0, 17))
    native = SimpleNamespace(
        is_available=lambda: True, get_device_capability=cap, graph_pool_handle=handle
    )
    runtime = stub_module(
        "torch", _C=SimpleNamespace(_graph_pool_handle=Dummy), musa=native
    )
    monkeypatch.setattr(patch._compat, "distribution_version", lambda _: "0.20.1")
    wrapped = patch._graph_pool_handle(original)
    assert wrapped() == (0, 17)
    handle.assert_called_once_with()
    cap.return_value = (2, 2)
    with pytest.raises(RuntimeError, match="CUDA pool unavailable"):
        wrapped()
    runtime._C._graph_pool_handle = lambda: (0, 42)
    assert patch._graph_pool_handle(original) is None
    monkeypatch.setattr(patch._compat, "distribution_version", lambda _: "0.19.1")
    assert patch._graph_pool_handle(original) is None


@pytest.mark.parametrize("layout", ["contiguous", "offset", "empty", "scalar"])
def test_graph_borrowed_storage_preserves_metadata_and_lifetime(layout):
    import gc
    import weakref

    import torch

    from training_musa_adaptor.patches import transformer_engine as suite

    owner = torch.arange(77, dtype=torch.float32).requires_grad_()
    matrix = owner.view(7, 11)
    src = {
        "contiguous": matrix,
        "offset": matrix[1:, 1::2].t(),
        "empty": matrix[:0],
        "scalar": matrix[1, 3],
    }[layout]
    alias = suite._borrow_graph_storage(torch, src)
    assert alias.data_ptr() == src.data_ptr()
    assert alias.untyped_storage()._cdata != src.untyped_storage()._cdata
    assert alias.shape == src.shape and alias.stride() == src.stride()
    assert alias.storage_offset() == src.storage_offset()
    assert not alias.requires_grad
    with torch.no_grad():
        src.add_(2)
    torch.testing.assert_close(alias, src)
    ref = weakref.ref(owner)
    del src, matrix, owner
    gc.collect()
    assert ref() is None
    # A non-owning alias has no live buffer once the owner is released.
    del alias


def test_graph_weak_ref_declines_unverified_source_and_version(monkeypatch):
    from training_musa_adaptor.patches import transformer_engine as suite

    monkeypatch.setattr(suite._compat, "distribution_version", lambda _: "0.19.1")
    assert suite._graph_weak_ref(object()) is None
    monkeypatch.setattr(suite._compat, "distribution_version", lambda _: "0.20.1")
    monkeypatch.setattr(suite._compat, "source_digest_matches", lambda *_: False)
    assert suite._graph_weak_ref(object()) is None


def test_padded_mask_keeps_metadata_and_completes_autograd_call(monkeypatch):
    from types import FunctionType, SimpleNamespace

    def original(inp, probs, routing_map, tokens_per_expert, align_size):
        a, indices, p = globals()["_moe_permute_mask_map"].apply(
            inp, routing_map, align_size, probs, tokens_per_expert
        )
        return a, p, indices, tokens_per_expert, align_size

    mask = SimpleNamespace(
        forward=lambda ctx, inp, route, count, probs, offsets: None,
        apply=Mock(return_value=("out", "map", "probs")),
    )
    raw = FunctionType(original.__code__, {"_moe_permute_mask_map": mask})
    assert _transformer_engine._padded_mask_permute_buffer(raw) is None
    mask.forward = lambda ctx, inp, route, count, probs, offsets, buf=None: None
    wrapped = _transformer_engine._padded_mask_permute_buffer(raw)
    counts, route, probs = object(), object(), object()
    for device in ("cpu", "musa"):
        x = SimpleNamespace(device=SimpleNamespace(type=device))
        assert wrapped(x, probs, route, counts, 16) == (
            "out",
            "probs",
            "map",
            counts,
            16,
        )
        expected = (x, route, 16, probs, counts) + ((None,) if device == "musa" else ())
        mask.apply.assert_called_with(*expected)


def test_bf16_gelu_boundary_preserves_native_quantizer_and_host_calls(
    stub_module, monkeypatch
):
    from types import SimpleNamespace

    import torch

    from training_musa_adaptor import backends

    scope = SimpleNamespace(
        _activation_forward_impl=lambda: None,
        _activation_backward_impl=lambda: None,
        op_forward=lambda: None,
        op_backward=lambda: None,
    )
    stub_module("transformer_engine.pytorch.ops.basic.activation", GELU=scope)
    stub_module("transformer_engine.pytorch.quantization", FP8GlobalStateManager=Mock())
    monkeypatch.setattr(backends, "musa_available", lambda: True)
    monkeypatch.setattr(_compat, "source_digest_matches", lambda *args: True)
    native = Mock()
    wrapped = _transformer_engine._bf16_gelu_extension(native)
    x = torch.ones(2, 3, 4, dtype=torch.bfloat16)
    assert wrapped.gelu(x, None) is native.gelu.return_value
    native.gelu.assert_called_once_with(x, None)
    quantizer = object()
    assert wrapped.dgelu(x, x, quantizer) is native.dgelu.return_value
    native.dgelu.assert_called_once_with(x, x, quantizer)
    wrapped.gelu(input=x, quantizer=None)
    assert native.gelu.call_args.kwargs == {"input": x, "quantizer": None}
    assert wrapped.relu is native.relu


@pytest.mark.parametrize(
    "te_version,applied",
    [("2.13.0", False), ("2.20.2+14b44a12", True), ("2.21.0", False)],
)
def test_te220_fa2_capability_and_softmax_gates(
    engine, stub_module, monkeypatch, te_version, applied
):
    from types import SimpleNamespace

    from training_musa_adaptor import backends

    monkeypatch.setattr(_compat, "distribution_version", lambda _name: te_version)
    monkeypatch.setattr(backends, "musa_available", lambda: True)

    def get_cap():
        return (3, 1)

    class Softmax:
        def is_kernel_available(self, mask, b, np, sq, sk):
            return True

    utils_mod = stub_module(
        "transformer_engine.pytorch.attention.dot_product_attention.utils",
        get_device_compute_capability=get_cap,
    )
    softmax_mod = stub_module(
        "transformer_engine.pytorch.attention.dot_product_attention.softmax",
        FusedScaleMaskSoftmax=Softmax,
    )
    wanted = {
        "transformer_engine.attention.fa2-capability.s5000",
        "transformer_engine.softmax.kernel-availability.musa",
    }
    engine.register([p for p in _transformer_engine.PATCHES if p.id in wanted])
    engine.install()
    statuses = {r["id"]: r["status"] for r in engine.report()["patches"]}
    assert statuses == {pid: ("applied" if applied else "skipped") for pid in wanted}
    if applied:
        import torch

        monkeypatch.setattr(
            torch,
            "musa",
            SimpleNamespace(get_device_capability=lambda: (3, 1)),
            raising=False,
        )
        assert utils_mod.get_device_compute_capability() == (8, 0)
        assert (
            softmax_mod.FusedScaleMaskSoftmax().is_kernel_available(None, 2, 4, 16, 16)
            is False
        )
        cpu_mask = SimpleNamespace(device=SimpleNamespace(type="cpu"))
        assert (
            softmax_mod.FusedScaleMaskSoftmax().is_kernel_available(
                cpu_mask, 2, 4, 16, 16
            )
            is True
        )
    engine.uninstall()
    assert utils_mod.get_device_compute_capability is get_cap


@pytest.mark.parametrize("zero_centered", [False, True])
@pytest.mark.parametrize("with_bias", [True, False])
def test_te220_layernorm_fwd_bwd_matches_fp64_autograd(
    monkeypatch, stub_module, zero_centered, with_bias
):
    import torch
    import torch.nn.functional as F

    from training_musa_adaptor import backends

    monkeypatch.setattr(backends, "musa_available", lambda: True)
    te_dtypes = {torch.float32: 1, torch.float16: 2, torch.bfloat16: 3}
    stub_module("transformer_engine.pytorch.constants", TE_DType=te_dtypes)
    # Exercise exact FP32 forward/backward math on CPU tensors by mocking the
    # device-type predicate (keeps test fast and hardware-independent).
    orig_tensors = _transformer_engine._layernorm_tensors

    def cpu_as_musa(x, weight, bias):
        return (
            isinstance(x, torch.Tensor)
            and isinstance(weight, torch.Tensor)
            and x.ndim >= 1
            and weight.ndim == 1
            and x.shape[-1] == weight.numel()
            and (
                bias is None
                or (isinstance(bias, torch.Tensor) and bias.shape == weight.shape)
            )
        )

    monkeypatch.setattr(_transformer_engine, "_layernorm_tensors", cpu_as_musa)
    native_fwd = Mock(return_value="native-fwd")
    native_bwd = Mock(return_value="native-bwd")
    fwd = _transformer_engine._layernorm_fwd_musa(native_fwd)
    bwd = _transformer_engine._layernorm_bwd_musa(native_bwd)

    torch.manual_seed(0)
    x = torch.randn(2, 5, 16, dtype=torch.float32)
    w = torch.randn(16, dtype=torch.float32)
    b = torch.randn(16, dtype=torch.float32) if with_bias else None
    dz = torch.randn_like(x)
    eps = 1e-5
    ln_out = torch.empty_like(x)

    y, mu, rsigma = fwd(
        x, w, b, eps, ln_out, None, te_dtypes[torch.float32], 0, zero_centered
    )
    assert y is ln_out
    assert mu.shape == (10,) and rsigma.shape == (10,)
    dx, dw, db = bwd(dz, x, mu, rsigma, w, 0, zero_centered)

    x_ref = x.double().requires_grad_(True)
    w_ref = w.double().requires_grad_(True)
    b_ref = b.double().requires_grad_(True) if with_bias else None
    scale_ref = w_ref + 1.0 if zero_centered else w_ref
    y_ref = F.layer_norm(x_ref, (16,), scale_ref, b_ref, eps)
    y_ref.backward(dz.double())

    torch.testing.assert_close(y.double(), y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dx.double(), x_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dw.double(), w_ref.grad, atol=1e-5, rtol=1e-5)
    if with_bias:
        torch.testing.assert_close(db.double(), b_ref.grad, atol=1e-5, rtol=1e-5)

    # Empty 0-row input produces empty output and zero parameter gradients.
    x0 = torch.empty(0, 16, dtype=torch.float32)
    y0, mu0, rs0 = fwd(
        x0, w, b, eps, None, None, te_dtypes[torch.float32], 0, zero_centered
    )
    assert y0.shape == (0, 16) and mu0.shape == (0,) and rs0.shape == (0,)
    dx0, dw0, db0 = bwd(torch.empty_like(x0), x0, mu0, rs0, w, 0, zero_centered)
    assert (
        dx0.shape == (0, 16)
        and torch.equal(dw0, torch.zeros_like(w))
        and torch.equal(db0, torch.zeros_like(w))
    )

    # Quantizer != None delegates unchanged to native_fwd.
    assert (
        fwd(x, w, b, eps, None, object(), te_dtypes[torch.float32], 0, zero_centered)
        == "native-fwd"
    )
    native_fwd.assert_called_once()
    # Non-MUSA tensors delegate unchanged with the real predicate.
    monkeypatch.setattr(_transformer_engine, "_layernorm_tensors", orig_tensors)
    assert (
        fwd(x, w, b, eps, None, None, te_dtypes[torch.float32], 0, zero_centered)
        == "native-fwd"
    )
    assert bwd(dz, x, mu, rsigma, w, 0, zero_centered) == "native-bwd"
    native_bwd.assert_called_once()


def test_layernorm_musa_uninstall_preserves_third_party_wrapper(
    monkeypatch, stub_module
):
    import functools

    from training_musa_adaptor import backends

    monkeypatch.setattr(backends, "musa_available", lambda: True)
    monkeypatch.setattr(_transformer_engine, "_layernorm_owned", {})

    def orig_fwd(*args, **kwargs):
        return "orig-fwd"

    def orig_bwd(*args, **kwargs):
        return "orig-bwd"

    tex = stub_module(
        "transformer_engine_torch",
        layernorm_fwd=orig_fwd,
        layernorm_bwd=orig_bwd,
    )
    cpp_ext = stub_module(
        "transformer_engine.pytorch.cpp_extensions",
        layernorm_fwd=orig_fwd,
        layernorm_bwd=orig_bwd,
    )

    try:
        assert _transformer_engine._install_layernorm_musa() is True
        installed_fwd = tex.layernorm_fwd
        assert installed_fwd is not orig_fwd
        assert cpp_ext.layernorm_fwd is installed_fwd

        # Third-party wrapper wrapping the same original (shares __wrapped__ is orig_fwd).
        @functools.wraps(orig_fwd)
        def third_party_fwd(*args, **kwargs):
            return "third-party-fwd"

        tex.layernorm_fwd = third_party_fwd
        _transformer_engine._uninstall_layernorm_musa()

        assert tex.layernorm_fwd is third_party_fwd
        assert tex.layernorm_bwd is orig_bwd
        assert cpp_ext.layernorm_fwd is orig_fwd
        assert cpp_ext.layernorm_bwd is orig_bwd
    finally:
        _transformer_engine._uninstall_layernorm_musa()


def test_s5000_mask_permutation_declines_on_unreadable_source(monkeypatch):
    import inspect

    def dummy_forward():
        return None

    monkeypatch.setattr(
        inspect, "getsourcelines", lambda fn: (_ for _ in ()).throw(OSError("no src"))
    )
    assert _transformer_engine._s5000_mask_permutation(dummy_forward) is None
