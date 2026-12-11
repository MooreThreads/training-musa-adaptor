"""Gated delta rule on MUSA: torch-musa-op-extension' TileLang dispatch behind the FLA seam.

The unit rounds are torch-free of MUSA hardware: the dispatcher's decisions are
exercised against stub torch-musa-op-extension modules and CPU tensors wearing a fake
``musa`` device, so the whole contract runs on any torch build.  The real
kernels are exercised by ``gdn_smoke.py`` on a MUSA stack.
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.ops import gated_delta_rule as _gdn_ops
from training_musa_adaptor.patches.mcore_bridge import ssm as _bridge
from training_musa_adaptor.patches.megatron import ssm as _ssm

CORE_GDN = "megatron.core.ssm.gated_delta_net"
BRIDGE_GDN = "mcore_bridge.model.modules.gated_delta_net"

CORE_ID = "megatron.ssm.gated-delta-rule.tilelang"
BRIDGE_ID = "mcore_bridge.ssm.gated-delta-rule.tilelang"

#: The clauses of torch-musa-op-extension' audited envelope the stubs mirror (the real
#: guards stay the authority; here they only have to behave like a predicate).
_MIN_SEQ = 128
_HEAD_DIMS = (64, 128)


@pytest.fixture(autouse=True)
def _pin_megatron_core(monkeypatch):
    """AGENTS 5.1: stub rounds must not depend on the host installation.

    Pin megatron-core to the newest source-checked line of the CORE gate so
    the stub contract, not the machine, decides; other distributions keep
    their real resolved versions.
    """
    real = _compat.distribution_version

    def pinned(name):
        return "0.20.1" if name == "megatron-core" else real(name)

    monkeypatch.setattr(_compat, "distribution_version", pinned)


def test_causal_conv1d_version_preserves_comparison_and_internal_import_errors():
    native = Mock(return_value=True)
    available = _ssm._causal_conv1d_min_version(native)
    assert available("1.4.0", False)
    native.assert_called_once_with("1.4.0", check_equality=False)
    native.side_effect = ModuleNotFoundError(name="causal_conv1d")
    assert not available("1.7.0")
    native.side_effect = ModuleNotFoundError(name="causal_conv1d_cuda")
    with pytest.raises(ModuleNotFoundError) as error:
        available("1.7.0")
    assert error.value is native.side_effect


def test_gdp_heuristics_keep_state_flags_and_real_pointers(stub_module, monkeypatch):
    class Heuristics:
        def __init__(self, fn, arg_names, values):
            self.fn, self.arg_names, self.values = fn, arg_names, values
            self.native_run = Mock()

        def run(self, *args, **kwargs):
            return self.native_run(*args, **kwargs)

    stub_module("triton.runtime.autotuner", Heuristics=Heuristics)
    monkeypatch.setattr(_ssm, "musa_available", lambda: True)
    inner = Mock()
    flags = {
        "USE_INITIAL_STATE": lambda a: a["h0"] is not None,
        "STORE_FINAL_STATE": lambda a: a["ht"] is not None,
        "STORE_INTERMEDIATE": lambda a: a["intermediate_states"] is not None,
    }
    native = Heuristics(inner, (), flags)
    fused = _ssm._gdp_state_pointers(native)
    gpu, output, state = fake_musa(torch.zeros(1)), object(), object()
    args = dict(
        q=gpu, o=output, h0=state, ht=state, intermediate_states=None, grid=(1, 3)
    )
    assert fused.run(**args) is inner.run.return_value
    inner.run.assert_called_once_with(
        **{**args, "intermediate_states": output},
        USE_INITIAL_STATE=True,
        STORE_FINAL_STATE=True,
        STORE_INTERMEDIATE=False,
    )
    args = dict(args, q=torch.zeros(1))
    assert fused.run(**args) is native.native_run.return_value
    native.native_run.assert_called_once_with(**args)


class Recorder:
    """Callable stand-in for fla's kernel or the torch-musa-op-extension front door."""

    def __init__(self, result="fla-result"):
        self.result = result
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


class FakeDevice:
    """Duck-typed device: the dispatcher only reads ``.type`` and compares."""

    def __init__(self, type_):
        self.type = type_

    def __eq__(self, other):
        if isinstance(other, torch.device):
            return other.type == self.type
        return isinstance(other, FakeDevice) and other.type == self.type

    def __hash__(self):
        return hash((FakeDevice, self.type))

    def __repr__(self):
        return f"FakeDevice({self.type!r})"


class FakeMusaTensor(torch.Tensor):
    """A CPU tensor that reports the device the dispatcher must select on."""

    @property
    def device(self):  # noqa: D102 - overrides the C-level property
        return FakeDevice("musa")


def fake_musa(t):
    return t.as_subclass(FakeMusaTensor)


def gdn_inputs(
    batch=1, seq=512, heads=8, dim=128, dtype=torch.bfloat16, g_dtype=torch.float32
):
    """fla-shaped tensors on the fake musa device (B, S, H, D / B, S, H)."""
    return (
        fake_musa(torch.randn(batch, seq, heads, dim, dtype=dtype)),
        fake_musa(torch.randn(batch, seq, heads, dim, dtype=dtype)),
        fake_musa(torch.randn(batch, seq, heads, dim, dtype=dtype)),
        fake_musa(torch.rand(batch, seq, heads, dtype=g_dtype)),
        fake_musa(torch.rand(batch, seq, heads, dtype=dtype)),
    )


class StubStack:
    """torch-musa-op-extension stand-ins plus a record of every shape-guard consult."""

    def __init__(self, stub_module, *, front_door=None, dense=True, varlen=True):
        self.front_door = front_door or Recorder("tk-result")
        self.guard_calls = {"dense": [], "varlen": []}

        def dense_supported(B, S, H, DK, DV, chunk_size=64):
            self.guard_calls["dense"].append((B, S, H, DK, DV))
            return dense and DK == DV and DK in _HEAD_DIMS and S >= _MIN_SEQ

        def varlen_supported(lengths, H, DK, DV, chunk_size=64):
            lengths = list(lengths)
            self.guard_calls["varlen"].append((lengths, H, DK, DV))
            return (
                varlen
                and DK == DV
                and DK in _HEAD_DIMS
                and all(length >= _MIN_SEQ for length in lengths)
            )

        stub_module("tilelang")
        stub_module("torch_musa_op_extension", __path__=[])
        self.attention = stub_module(
            "torch_musa_op_extension.attention", gated_delta_net=self.front_door
        )
        self.gdn_module = stub_module(
            "torch_musa_op_extension.attention.gated_delta_net",
            gated_delta_net=self.front_door,
            is_backend_available=lambda name: name == "tilelang",
        )
        tilelang = stub_module(
            "torch_musa_op_extension.attention.tilelang", __path__=[]
        )
        flash_linear_attention = stub_module(
            "torch_musa_op_extension.attention.tilelang.flash_linear_attention",
            __path__=[],
        )
        flash_linear_attention.gdn_shapes = stub_module(
            "torch_musa_op_extension.attention.tilelang.flash_linear_attention.gdn_shapes",
            gdn_dense_supported=dense_supported,
            gdn_varlen_supported=varlen_supported,
        )
        tilelang.flash_linear_attention = flash_linear_attention


def install(
    engine,
    stub_module,
    *,
    core_original=None,
    bridge_original=None,
    stack=True,
    **stack_kwargs,
):
    """Stub the two GDN bindings (and optionally torch-musa-op-extension) for the engine."""
    core_original = core_original or Recorder("fla-result")
    bridge_original = bridge_original or Recorder("bridge-fla-result")
    core = stub_module(CORE_GDN, chunk_gated_delta_rule=core_original)
    bridge = stub_module(BRIDGE_GDN, chunk_gated_delta_rule=bridge_original)
    stub_stack = StubStack(stub_module, **stack_kwargs) if stack else None
    return core, bridge, core_original, bridge_original, stub_stack


def call_kwargs(g, beta, **overrides):
    kwargs = {"g": g, "beta": beta, "initial_state": None, "output_final_state": False}
    kwargs.update(overrides)
    return kwargs


# --- argument normalization (pure logic, no torch) --------------------------


def test_unknown_keyword_stays_with_fla():
    assert (
        _gdn_ops._normalized_call(
            ("q", "k", "v", "g", "beta"), {"use_beta_sigmoid_in_kernel": True}
        )
        is None
    )


def test_positional_and_keyword_forms_normalize():
    assert _gdn_ops._normalized_call(
        ("q", "k", "v"), {"g": "g", "beta": "b", "scale": 0.5}
    ) == {
        "q": "q",
        "k": "k",
        "v": "v",
        "g": "g",
        "beta": "b",
        "scale": 0.5,
    }
    assert _gdn_ops._normalized_call(("q", "k", "v", "g", "beta", "extra"), {}) is None
    assert (
        _gdn_ops._normalized_call(("q", "k", "v"), {"g": "g"}) is None
    )  # beta missing
    assert _gdn_ops._normalized_call((), {"q": "q"}) is None  # fla requires all five


def test_duplicate_binding_stays_with_fla():
    assert (
        _gdn_ops._normalized_call(
            ("q", "k"), {"k": "k2", "v": "v", "g": "g", "beta": "b"}
        )
        is None
    )


# --- selection --------------------------------------------------------------


def test_supported_call_dispatches_to_tilelang(engine, stub_module):
    core, _, core_original, _, stack = install(engine, stub_module)
    engine.register(_ssm.PATCHES + _bridge.PATCHES)
    engine.install()

    assert core.chunk_gated_delta_rule is not core_original
    assert getattr(core.chunk_gated_delta_rule, _gdn_ops.MARKER, False)

    q, k, v, g, beta = gdn_inputs()
    result = core.chunk_gated_delta_rule(q, k, v, **call_kwargs(g, beta))
    assert result == "tk-result"
    assert stack.front_door.calls, "the supported call must reach the front door"
    args, kwargs = stack.front_door.calls[-1]
    assert args == (q, k, v, g, beta)
    assert kwargs["backend"] == "tilelang"
    assert kwargs["scale"] is None
    assert kwargs["initial_state"] is None
    assert kwargs["output_final_state"] is False
    assert kwargs["use_qk_l2norm_in_kernel"] is False
    assert kwargs["cu_seqlens"] is None
    assert stack.guard_calls["dense"] == [(1, 512, 8, 128, 128)]
    assert core_original.calls == [], "the fallback must not run for a dispatched call"


def test_scale_and_state_are_forwarded(engine, stub_module):
    core, _, _, _, stack = install(engine, stub_module)
    engine.register(_ssm.PATCHES + _bridge.PATCHES)
    engine.install()

    q, k, v, g, beta = gdn_inputs()
    state = fake_musa(torch.zeros(1, 8, 128, 128, dtype=torch.bfloat16))
    core.chunk_gated_delta_rule(
        q, k, v, g, beta, scale=0.25, initial_state=state, output_final_state=True
    )
    _, kwargs = stack.front_door.calls[-1]
    assert kwargs["scale"] == 0.25
    assert kwargs["initial_state"] is state
    assert kwargs["output_final_state"] is True


def test_cpu_and_cuda_tensors_stay_with_fla(engine, stub_module):
    core, _, core_original, _, stack = install(engine, stub_module)
    engine.register(_ssm.PATCHES + _bridge.PATCHES)
    engine.install()

    q = torch.randn(1, 512, 8, 128, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    g = torch.randn(1, 512, 8, dtype=torch.float32)
    beta = torch.rand(1, 512, 8, dtype=torch.bfloat16)
    core.chunk_gated_delta_rule(q, k, v, g=g, beta=beta)
    assert core_original.calls == [((q, k, v), {"g": g, "beta": beta})]
    assert stack.front_door.calls == []


def test_fla_only_keywords_stay_with_fla(engine, stub_module):
    core, _, core_original, _, stack = install(engine, stub_module)
    engine.register(_ssm.PATCHES + _bridge.PATCHES)
    engine.install()

    q, k, v, g, beta = gdn_inputs()
    core.chunk_gated_delta_rule(
        q, k, v, g=g, beta=beta, use_beta_sigmoid_in_kernel=True
    )
    assert core_original.calls == [
        ((q, k, v), {"g": g, "beta": beta, "use_beta_sigmoid_in_kernel": True})
    ]
    assert stack.front_door.calls == []


def test_unsupported_dtypes_stay_with_fla(engine, stub_module):
    core, _, core_original, _, stack = install(engine, stub_module)
    engine.register(_ssm.PATCHES + _bridge.PATCHES)
    engine.install()

    q, k, v, g, beta = gdn_inputs(dtype=torch.float16)
    core.chunk_gated_delta_rule(q, k, v, g=g, beta=beta)
    assert (
        len(core_original.calls) == 1
    ), "fp16 activations are outside the TileLang envelope"

    q, k, v, g, beta = gdn_inputs(g_dtype=torch.bfloat16)
    core.chunk_gated_delta_rule(q, k, v, g=g, beta=beta)
    assert len(core_original.calls) == 2, "g must be fp32 log-space decay"
    assert stack.front_door.calls == []


def test_shape_guard_is_consulted_per_call(engine, stub_module):
    core, _, core_original, _, stack = install(engine, stub_module)
    engine.register(_ssm.PATCHES + _bridge.PATCHES)
    engine.install()

    # Short sequences and head dims outside the audited tiers are FLA's calls.
    for batch, seq, heads, dim in ((1, 64, 8, 128), (1, 512, 8, 96), (1, 512, 12, 128)):
        q, k, v, g, beta = gdn_inputs(batch, seq, heads, dim)
        core.chunk_gated_delta_rule(q, k, v, g=g, beta=beta)
    assert len(core_original.calls) == 3
    assert stack.front_door.calls == []
    assert (1, 512, 12, 128) not in [
        shape for shape in stack.guard_calls["dense"]
    ], "the relayout head-divisibility guard must demote H=12 before asking the operator"


def test_divisible_head_counts_are_not_demoted(engine, stub_module):
    core, _, core_original, _, stack = install(engine, stub_module)
    engine.register(_ssm.PATCHES + _bridge.PATCHES)
    engine.install()

    q, k, v, g, beta = gdn_inputs(1, 512, 16, 128)
    core.chunk_gated_delta_rule(q, k, v, g=g, beta=beta)
    assert stack.front_door.calls and not core_original.calls


def test_packed_calls_check_per_sequence_lengths(engine, stub_module):
    core, _, core_original, _, stack = install(engine, stub_module)
    engine.register(_ssm.PATCHES + _bridge.PATCHES)
    engine.install()

    q, k, v, g, beta = gdn_inputs()
    cu_seqlens = fake_musa(torch.tensor([0, 256, 512], dtype=torch.int32))
    core.chunk_gated_delta_rule(q, k, v, g=g, beta=beta, cu_seqlens=cu_seqlens)
    assert (
        stack.front_door.calls
    ), "a packed batch every sequence can serve must dispatch"
    assert stack.front_door.calls[-1][1]["cu_seqlens"] is cu_seqlens
    assert stack.guard_calls["varlen"] == [([256, 256], 8, 128, 128)]

    short = fake_musa(torch.tensor([0, 64, 512], dtype=torch.int32))
    core.chunk_gated_delta_rule(q, k, v, g=g, beta=beta, cu_seqlens=short)
    assert core_original.calls, "a one-chunk sequence must fall back to fla"


# --- megatron-core gate boundaries (AGENTS 6.4) ------------------------------


@pytest.mark.parametrize(
    ("installed", "applied"),
    [
        ("0.15.9", False),
        ("0.16.0rc1", False),
        ("0.16.0", True),
        ("0.16.1rc1", True),
        ("0.19.2", True),
        ("0.20.0", True),
        ("0.20.1", True),
        ("0.20.1.post1", True),
        ("0.20.1+local", True),
        ("0.21rc0", False),
        ("0.21", False),
        ("0.25", False),
    ],
)
def test_core_gate_boundaries(installed, applied, engine, stub_module, monkeypatch):
    """`megatron-core >=0.16,<0.21`: the floor is the first line carrying the
    GDN target; the package-isomorphic release lines through core_v0.20.1 are
    in; a prerelease of the floor or of the bound version stays out (PEP 440
    ``>=V`` / ``<V``), a prerelease inside the range passes per the engine's
    documented vendor-rc policy, post/local suffixes stay on the line, and
    ``<0.21`` is the conservative re-check bound (no core_v0.21 tag)."""
    monkeypatch.setattr(
        _compat,
        "distribution_version",
        lambda name: installed if name == "megatron-core" else None,
    )
    core, _, core_original, _, _ = install(engine, stub_module)
    engine.register(_ssm.PATCHES)
    engine.install()
    record = engine.report()["patches"][0]
    assert record["id"] == CORE_ID
    if applied:
        assert record["status"] == "applied"
        assert core.chunk_gated_delta_rule is not core_original
        assert getattr(core.chunk_gated_delta_rule, _gdn_ops.MARKER, False)
    else:
        assert record["status"] == "skipped"
        assert "megatron-core" in record["detail"]
        assert installed in record["detail"]
        assert core.chunk_gated_delta_rule is core_original
        assert core_original.calls == []


# --- transformers qwen35 tilelang gate boundaries (AGENTS 6.4) -------------


@pytest.mark.parametrize(
    ("hf_version", "musa_version", "applied", "rejected"),
    [
        # The gate follows the audited
        # module-level binding line (transformers v5.16.1..v5.19.0) and the
        # shared TileLang dispatcher line (torch-musa 2.13 stack hardware
        # smoke, megatron.ssm). Interior prereleases and vendor/post
        # suffixes pass; the floor's and the bound's own rc stay out
        # (PEP 440 >=V / <V); <5.20 / <2.14 are conservative re-check
        # bounds (no audited sources/tags beyond 5.19.0 / 2.13).
        ("5.15.1", "2.9.0", False, "transformers"),
        ("5.16.0rc1", "2.9.0", False, "transformers"),
        ("5.16", "2.9.0", True, None),
        ("5.16.1", "2.8.0", False, "torch-musa"),
        ("5.16.1", "2.9.0rc1", False, "torch-musa"),
        ("5.16.1", "2.9.0", True, None),
        ("5.16.1+vendor", "2.9.0.post1", True, None),
        ("5.17.0", "2.13.0.post1+ea6d1ac", True, None),
        ("5.19.0", "2.13", True, None),
        ("5.19.0+vendor", "2.13", True, None),
        ("5.20.0rc1", "2.13", False, "transformers"),
        ("5.20.0", "2.13", False, "transformers"),
        ("5.16.1", "2.14.0rc1", False, "torch-musa"),
        ("5.16.1", "2.14", False, "torch-musa"),
    ],
)
def test_qwen35_tilelang_gate_boundaries(
    hf_version, musa_version, applied, rejected, engine, stub_module, monkeypatch
):
    """``transformers >=5.16,<5.20`` + ``torch_musa >=2.9.0,<2.14`` for both
    transformers.qwen35 gated-delta-rule.tilelang patches: the current stack
    line and the audited tips apply, and each clause independently declines
    the gate past its bound with the factory never called and the module
    bindings untouched."""
    from dataclasses import replace

    from training_musa_adaptor.patches.transformers import qwen35

    monkeypatch.setattr(
        _compat,
        "distribution_version",
        {"transformers": hf_version, "torch-musa": musa_version}.get,
    )
    calls = []
    sentinel = object()

    def original(*args, **kwargs):
        return "reference"

    def factory(current):
        calls.append(current)
        return sentinel

    modules = {}
    for model in ("qwen3_5", "qwen3_5_moe"):
        name = f"transformers.models.{model}.modeling_{model}"
        modules[name] = stub_module(name, torch_chunk_gated_delta_rule=original)

    specs = tuple(replace(spec, replace=factory) for spec in qwen35.PATCHES[:2])
    engine.register(specs)
    engine.install()
    rows = engine.report()["patches"]
    assert [row["id"] for row in rows] == [
        "transformers.qwen3_5.gated-delta-rule.tilelang",
        "transformers.qwen3_5_moe.gated-delta-rule.tilelang",
    ]
    if applied:
        assert all(row["status"] == "applied" for row in rows)
        assert calls == [original, original]
        assert all(
            module.torch_chunk_gated_delta_rule is sentinel
            for module in modules.values()
        )
    else:
        # A known out-of-range version never calls the factory.
        assert calls == []
        assert all(row["status"] == "skipped" for row in rows)
        assert all("does not match" in row["detail"] for row in rows)
        assert all(rejected in row["detail"] for row in rows)
        assert all(
            module.torch_chunk_gated_delta_rule is original
            for module in modules.values()
        )
    engine.uninstall()
    assert all(
        module.torch_chunk_gated_delta_rule is original for module in modules.values()
    )


# --- patch lifecycle --------------------------------------------------------


@pytest.mark.parametrize("missing", ["tilelang", "compiler_internal_dependency"])
def test_registered_tilelang_checks_optional_compiler(
    stub_module, monkeypatch, missing
):
    import builtins

    stack = StubStack(stub_module)
    original = Recorder()
    original_import = builtins.__import__
    error = ModuleNotFoundError(f"No module named {missing!r}", name=missing)

    def import_compiler(name, *args, **kwargs):
        if name == "tilelang":
            raise error
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_compiler)
    if missing == "tilelang":
        assert _gdn_ops.make_tilelang_dispatcher(original) is None
    else:
        with pytest.raises(ModuleNotFoundError) as failure:
            _gdn_ops.make_tilelang_dispatcher(original)
        assert failure.value is error
    assert not original.calls and not stack.front_door.calls


def test_broken_torch_musa_op_extension_stack_reports_original_error(
    engine, stub_module
):
    # A ``torch_musa_op_extension.attention`` without the front door (editable installs
    # bypass the parent's __path__, so break the attribute, not the package):
    # An installed but broken backend must retain the original import error.
    core, bridge, core_original, bridge_original, _ = install(
        engine, stub_module, stack=False
    )
    stub_module("torch_musa_op_extension", __path__=[])
    stub_module("torch_musa_op_extension.attention", flash_attention=object())
    stub_module("torch_musa_op_extension.attention.gated_delta_net")
    import pytest

    from training_musa_adaptor._engine.errors import TrainingMusaAdaptorError

    engine.register(_ssm.PATCHES + _bridge.PATCHES)
    with pytest.raises(TrainingMusaAdaptorError, match="gated_delta_net") as failure:
        engine.install()
    assert isinstance(failure.value.__cause__, ImportError)
    assert core.chunk_gated_delta_rule is core_original
    assert bridge.chunk_gated_delta_rule is bridge_original


def test_missing_flas_binding_declines(engine, stub_module):
    core = stub_module(CORE_GDN, chunk_gated_delta_rule=None)
    bridge = stub_module(BRIDGE_GDN, chunk_gated_delta_rule=None)
    StubStack(stub_module)
    engine.register(_ssm.PATCHES + _bridge.PATCHES)
    engine.install()
    assert core.chunk_gated_delta_rule is None
    assert bridge.chunk_gated_delta_rule is None


def test_patches_are_independently_selectable(
    engine, stub_module, monkeypatch, tmp_path
):
    from tests.conftest import write_patch_config

    core, bridge, core_original, bridge_original, _ = install(engine, stub_module)
    monkeypatch.setenv(
        "TRAINING_MUSA_ADAPTOR_CONFIG", write_patch_config(tmp_path, only=[CORE_ID])
    )
    engine.register(_ssm.PATCHES + _bridge.PATCHES)
    engine.install()

    assert core.chunk_gated_delta_rule is not core_original
    assert bridge.chunk_gated_delta_rule is bridge_original
    statuses = {record["id"]: record["status"] for record in engine.report()["patches"]}
    assert statuses[CORE_ID] == "applied"
    assert statuses[BRIDGE_ID] == "skipped"


def test_reapply_does_not_stack_wrappers(engine, stub_module):
    core, _, core_original, _, _ = install(engine, stub_module)
    engine.register(_ssm.PATCHES + _bridge.PATCHES)
    engine.install()
    first = core.chunk_gated_delta_rule
    engine.install()
    assert core.chunk_gated_delta_rule is first

    engine.uninstall()
    assert core.chunk_gated_delta_rule is core_original
    assert getattr(core_original, _gdn_ops.MARKER, False) is False


def test_fla_fallback_receives_the_original_arguments(engine, stub_module):
    core, _, core_original, _, _ = install(engine, stub_module)
    engine.register(_ssm.PATCHES + _bridge.PATCHES)
    engine.install()

    q, k, v, g, beta = gdn_inputs(1, 32, 8, 128)  # below the two-chunk floor
    kwargs = call_kwargs(g, beta, use_qk_l2norm_in_kernel=False)
    core.chunk_gated_delta_rule(q, k, v, **kwargs)
    assert core_original.calls == [((q, k, v), kwargs)]


@pytest.mark.musa
def test_gdn_hardware_smoke():
    """Real-kernel GDN validation on MUSA (TileLang dispatch, numerics,
    demotion and switch-off)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    import pytest

    if os.environ.get("TMA_RUN_INTEGRATION") != "1":
        pytest.skip("set TMA_RUN_INTEGRATION=1 with a working Megatron/MUSA stack")
    from tests.conftest import integration_env

    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("gdn_smoke.py"))],
        env=integration_env(),
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SSM_PASS all" in result.stdout


def test_inconsistent_gdn_shapes_stay_with_fla(engine, stub_module):
    core, _, original, _, stack = install(engine, stub_module)
    engine.register(_ssm.PATCHES)
    engine.install()
    q, k, v, g, beta = gdn_inputs(seq=128)
    for tensors in (
        (q, k[:, :64], v, g, beta),
        (q, k[..., :64], v, g, beta),
        (q[:, :, :3], k[:, :, :3], v, g, beta),
        (q, k, v, g[:, :64], beta),
        (q, k, v, g, beta[:, :, :4]),
    ):
        assert core.chunk_gated_delta_rule(*tensors) == "fla-result"
        assert original.calls[-1][0] == tensors
    assert stack.front_door.calls == []
    assert stack.guard_calls == {"dense": [], "varlen": []}


def test_invalid_packed_offsets_stay_with_fla(engine, stub_module):
    core, _, original, _, stack = install(engine, stub_module)
    engine.register(_ssm.PATCHES)
    engine.install()
    tensors = gdn_inputs(seq=256)
    for offsets, dtype in (
        ([1, 257], torch.int32),
        ([0, 128], torch.int32),
        ([0, 256], torch.float32),
        ([0, 256, 128, 256], torch.int32),
    ):
        cu = fake_musa(torch.tensor(offsets, dtype=dtype))
        assert core.chunk_gated_delta_rule(*tensors, cu_seqlens=cu) == "fla-result"
        assert original.calls[-1][1]["cu_seqlens"] is cu
    assert stack.front_door.calls == []


def test_grouped_value_heads_remain_supported(engine, stub_module):
    core, _, original, _, stack = install(engine, stub_module)
    engine.register(_ssm.PATCHES)
    engine.install()
    q, k, v, g, beta = gdn_inputs(seq=128)
    assert (
        core.chunk_gated_delta_rule(q[:, :, :4], k[:, :, :4], v, g, beta) == "tk-result"
    )
    assert len(stack.front_door.calls) == 1
    assert not original.calls


def test_gdp_prefill_keeps_the_native_tuner_for_other_shapes(stub_module, monkeypatch):
    from types import SimpleNamespace

    class Tuner:
        def __init__(self):
            self.fn = SimpleNamespace(fn=lambda: None)
            self.configs = [
                SimpleNamespace(kwargs={"BK": k, "BV": k}, num_warps=4, num_stages=2)
                for k in (64, 128)
            ]
            self.cache = {"old": True}

    class Heuristics:
        def __init__(self, fn, arg_names, values):
            self.fn, self.arg_names, self.values = fn, arg_names, values

        def run(self, *args, **kwargs):
            return self.fn

    class Tensor:
        device = SimpleNamespace(type="musa")
        dtype = "BF16"

    stub_module("triton.runtime.autotuner", Autotuner=Tuner, Heuristics=Heuristics)
    stub_module(
        "torch",
        Tensor=Tensor,
        bfloat16="BF16",
        musa=SimpleNamespace(get_device_capability=lambda d: (3, 1)),
    )
    monkeypatch.setattr(_ssm, "musa_available", lambda: True)
    monkeypatch.setattr(_ssm.compat, "source_digest_matches", lambda *args: True)
    monkeypatch.setattr(_ssm.compat, "distribution_version", lambda _: "2.9.0.post1")
    native = Tuner()
    kernel = _ssm._gdp_prefill_tile(Heuristics(native, ["q"], {}))
    kwargs = dict(K=64, V=64, BT=64, num_householder=2, cu_seqlens=object(), g=object())
    selected = kernel.run(Tensor(), **kwargs)
    assert selected.configs == native.configs[:1] and selected.cache == {}
    assert len(native.configs) == 2 and native.cache == {"old": True}
    assert kernel.run(Tensor(), **{**kwargs, "cu_seqlens": None}) is native
    assert kernel.run(Tensor(), **{**kwargs, "num_householder": 1}) is native
    dense = dict(kwargs, K=16, H=4, num_householder=3, cu_seqlens=None)
    assert kernel.run(Tensor(), **dense).configs == native.configs[:1]
    assert kernel.run(Tensor(), **dict(dense, H=8)) is native
    assert kernel.run(Tensor(), **dict(dense, cu_seqlens=object())) is native
    small = dict(dense, V=16)
    for h, m, cu in [(2, 3, object()), (4, 3, object()), (4, 3, None), (16, 2, None)]:
        assert (
            kernel.run(Tensor(), **dict(small, H=h, num_householder=m, cu_seqlens=cu))
            is selected
        )
    for changed in (
        dict(H=2),
        dict(H=8),
        dict(num_householder=2),
        dict(BT=32),
        dict(g=None),
    ):
        assert kernel.run(Tensor(), **{**small, **changed}) is native


def test_dense_dqkwg_preserves_other_layouts_and_the_upstream_tuner(
    stub_module, monkeypatch
):
    from types import SimpleNamespace

    class CachedTuner:
        def __init__(self):
            self.fn = SimpleNamespace(fn=lambda: None)
            self.configs = [
                SimpleNamespace(kwargs={}, num_warps=n, num_stages=2) for n in (2, 4, 8)
            ]
            self.cache = {"prior": True}

    class Heuristics:
        def __init__(self, fn, arg_names, values):
            self.fn, self.arg_names, self.values = fn, arg_names, values

        def run(self, *args, **kwargs):
            return self.fn

    class Tensor:
        device = SimpleNamespace(type="musa")
        dtype = "bf16"

    stub_module("fla.ops.utils.cache", CachedAutotuner=CachedTuner)
    stub_module("triton.runtime.autotuner", Heuristics=Heuristics)
    stub_module(
        "torch",
        Tensor=Tensor,
        bfloat16="bf16",
        musa=SimpleNamespace(get_device_capability=lambda dev: (3, 1)),
    )
    monkeypatch.setattr(_ssm, "musa_available", lambda: True)
    monkeypatch.setattr(_ssm.compat, "source_digest_matches", lambda *args: True)
    original = CachedTuner()
    kernel = _ssm._dense_dqkwg_tile(Heuristics(original, ["q"], {}))
    query = Tensor()
    kwargs = dict(
        H=4,
        HV=4,
        K=16,
        V=64,
        BT=64,
        BK=16,
        BV=64,
        cu_seqlens=None,
        g=object(),
        g_gamma=None,
        dw=object(),
        STATE_V_FIRST=False,
    )
    fixed = kernel.run(query, **kwargs)
    assert fixed.configs == original.configs[1:2] and fixed.cache == {}
    assert len(original.configs) == 3 and original.cache == {"prior": True}
    small = dict(kwargs, V=16, BV=16)
    for heads, cu in [(2, object()), (4, object()), (4, None), (16, None)]:
        assert (
            kernel.run(query, **dict(small, H=heads, HV=heads, cu_seqlens=cu)) is fixed
        )
    assert kernel.run(query, **dict(small, H=2, HV=2)) is original
    assert kernel.run(query, **dict(small, H=8, HV=8)) is original

    for change in (
        dict(HV=8),
        dict(K=32),
        dict(BV=32),
        dict(STATE_V_FIRST=True),
        dict(cu_seqlens=object()),
        dict(g_gamma=object()),
        dict(dw=None),
    ):
        assert kernel.run(query, **{**kwargs, **change}) is original


def test_chunk_scan_supplies_a_typed_operand_only_to_the_disabled_branch(
    monkeypatch, stub_module
):
    from types import FunctionType, SimpleNamespace
    from unittest.mock import MagicMock

    def launcher(state, init=None, target=False):
        return globals()["_chunk_scan_fwd_kernel"][(1,)](
            states_ptr=state,
            initstates_ptr=init,
            HAS_INITSTATES=init is not None,
            HAS_TARGET_ROWS=target,
        )

    kernel = MagicMock()
    decoded = MagicMock()
    monkeypatch.setattr(_ssm, "_target_row_chunk_scan", lambda _: decoded)
    native = FunctionType(
        launcher.__code__,
        {"_chunk_scan_fwd_kernel": kernel},
        argdefs=launcher.__defaults__,
    )
    monkeypatch.setattr(_ssm, "musa_available", lambda: True)
    monkeypatch.setattr(_ssm.compat, "source_digest_matches", lambda *args: True)
    stub_module("torch", musa=SimpleNamespace(get_device_capability=lambda dev: (3, 1)))
    patch = _ssm._mamba_chunk_scan(native)
    target = kernel.__getitem__.return_value
    gpu = SimpleNamespace(device=SimpleNamespace(type="musa"))
    cpu = SimpleNamespace(device=SimpleNamespace(type="cpu"))
    real = object()
    for state, initial, compact, expected in (
        (gpu, None, False, gpu),
        (gpu, real, False, real),
        (cpu, None, False, None),
        (gpu, None, True, None),
    ):
        assert patch(state, initial, compact) is target.return_value
        assert target.call_args.kwargs == dict(
            states_ptr=state,
            initstates_ptr=expected,
            HAS_INITSTATES=initial is not None,
            HAS_TARGET_ROWS=compact,
        )
    assert patch(gpu, real, True) is decoded.return_value
    grid, values = decoded.call_args.args
    assert grid == (1,) and values["initstates_ptr"] is real
    assert patch(cpu, real, True) is target.return_value
    assert decoded.call_count == 1
    assert native.__globals__["_chunk_scan_fwd_kernel"] is kernel


def test_cached_row_scan_tracks_core_autotuner_pinning(stub_module):
    from types import SimpleNamespace

    branch = "if HAS_TARGET_ROWS:\n        # Each fixed window starts from its indexed cached state."
    source = branch + "\n        prev_states_ptr = initstates_ptr"
    original_jit = SimpleNamespace(src=source, fn=object())
    stub_module("triton", jit=lambda _: SimpleNamespace(src=source))

    class Tuner:
        fn = original_jit
        configs = ["first", "second"]
        cache = {"original": True}

        def __getitem__(self, grid):
            return lambda **kwargs: (self, grid, kwargs)

    original = Tuner()
    launch = _ssm._target_row_chunk_scan(original)
    grid = (2, 3)
    unpinned, _, _ = launch(grid, {})
    original.configs = ["first"]
    pinned, used_grid, kwargs = launch(grid, {"HAS_TARGET_ROWS": True})
    assert unpinned is not pinned and pinned is launch(grid, {})[0]
    assert pinned.configs is original.configs and used_grid == grid
    assert kwargs == {"HAS_TARGET_ROWS": True}
    assert pinned.fn.src == source.replace(
        branch, branch + "\n        seq_idx_prev = seq_idx"
    )
    assert not pinned.cache and original.cache == {"original": True}
    assert original.fn.src == source


@pytest.mark.parametrize("length, groups", [(1, 4), (16, 1), (17, 2)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_chunk_decay_backward_matches_scalar_autograd(length, groups, dtype):
    import torch

    heads, width, chunk_size = 4, 5, 8
    chunks = (length + chunk_size - 1) // chunk_size
    rng = torch.Generator().manual_seed(864)
    x = torch.randn(1, length, heads, width, generator=rng).to(dtype)
    dy = torch.randn(x.shape, generator=rng).to(dtype)
    steps = torch.rand(1, heads, chunks, chunk_size, generator=rng)
    decay = -torch.rand(
        steps.shape, dtype=torch.float64, generator=rng
    ).requires_grad_()
    cb = torch.randn(1, chunks, groups, chunk_size, chunk_size, generator=rng)
    cost = decay.sum() * 0
    for chunk in range(chunks):
        start = chunk * chunk_size
        size = min(length - start, chunk_size)
        for head in range(heads):
            for target in range(size):
                for source in range(target + 1):
                    ds = decay[0, head, chunk, source + 1 : target + 1].sum()
                    pair = cb[0, chunk, head // (heads // groups), target, source]
                    dot = (
                        x[0, start + source, head].double()
                        @ dy[0, start + target, head].double()
                    )
                    cost = cost + dot * steps[0, head, chunk, source] * pair * ds.exp()
    (expected,) = torch.autograd.grad(cost, decay)
    actual = _ssm._chunk_decay_grad(x, steps, decay.detach().cumsum(-1).float(), dy, cb)
    torch.testing.assert_close(actual.double(), expected, rtol=8e-5, atol=3e-6)


def test_mamba_training_decay_delegates_and_declines(monkeypatch):
    from unittest.mock import Mock

    import torch

    monkeypatch.setattr(_ssm, "musa_available", lambda: True)
    original = Mock()
    wrapped = _ssm._mamba_training_decay(original)
    args = (torch.zeros(2),) * 5
    assert wrapped(*args) is original.return_value
    original.assert_called_once_with(*args)


def test_decode_gates_use_strided_logits_and_first_householder_slot():
    import torch

    h, m = 4, 3
    whole = torch.linspace(
        -85, 26, 2 * 3 * (h * (m + 1) + 9), dtype=torch.float32
    ).view(2, 3, -1)
    ba = whole[..., 1 : 1 + h * (m + 1)]
    A_log = torch.tensor([-0.7, 0.2, 1.2, -1.3])
    bias = torch.tensor([1.0, -0.1, 0.3, -0.5])
    beta = torch.empty(2, 3 * m, h)
    decay = torch.full_like(beta, 97.0)
    _ssm._write_gdp_decode_gates(beta, decay, ba, A_log, bias, m, h)
    torch.testing.assert_close(
        beta, torch.sigmoid(ba[..., : h * m].contiguous()).view_as(beta), atol=0, rtol=0
    )
    view = decay.view(2, 3, m, h)
    torch.testing.assert_close(
        view[:, :, 0],
        -A_log.exp() * torch.nn.functional.softplus(ba[..., -h:].contiguous() + bias),
        atol=0,
        rtol=0,
    )
    assert (view[:, :, 1:] == 97.0).all()


def test_mamba_training_convolution_sequence_boundaries_and_buffer():

    x = torch.tensor([[[1.0, 2.0, 10.0, 20.0, 99.0], [2.0, 1.0, 20.0, 10.0, 88.0]]])
    weight = torch.tensor([[1.0, 2.0], [-2.0, 1.0]])
    ids = torch.tensor([[0, 0, 1, 1, -1]], dtype=torch.int32)
    y = _ssm._mamba_conv_forward(x, weight, None, ids, None, None, False)
    expected = torch.tensor(
        [[[2.0, 5.0, 20.0, 50.0, 0.0], [2.0, -3.0, 20.0, -30.0, 0.0]]]
    )
    assert torch.equal(y, expected)
    storage = torch.full((1, 2, 10), 311.0)
    view = storage[..., ::2]
    dx, dw, db, di = _ssm._mamba_conv_backward(
        x, weight, None, torch.ones_like(x), ids, None, None, view, False, False
    )
    assert dx.data_ptr() == view.data_ptr() and (storage[..., 1::2] == 311.0).all()
    assert torch.equal(
        dx, torch.tensor([[[3.0, 2.0, 3.0, 2.0, 0.0], [-1.0, 1.0, -1.0, 1.0, 0.0]]])
    )
    assert torch.equal(dw, torch.tensor([[11.0, 33.0], [22.0, 33.0]]))
    assert db is None and di is None


def test_training_conv_keeps_published_optional_bindings(monkeypatch):
    from types import FunctionType

    # Model the upstream custom AMP wrappers and have both methods read their
    # optional operations through the module globals, as the locked source does.
    def template(ctx, x, w, *args):
        return globals()["causal_conv1d_fwd_function"]

    def derivative(ctx, grad):
        return globals()["causal_conv1d_bwd_function"]

    scope = {
        "causal_conv1d_fwd_function": None,
        "causal_conv1d_bwd_function": None,
        "custom_fwd": lambda fn: fn,
        "custom_bwd": lambda fn: fn,
    }

    class Original(torch.autograd.Function):
        forward = staticmethod(FunctionType(template.__code__, scope))
        backward = staticmethod(FunctionType(derivative.__code__, scope))

    monkeypatch.setattr(_ssm, "musa_available", lambda: True)
    monkeypatch.setattr(_ssm.compat, "source_digest_matches", lambda *_: True)
    replacement = _ssm._mamba_combined_training_convolution(Original)
    assert replacement.forward(None, None, None) is _ssm._mamba_conv_forward
    assert replacement.backward(None, None) is _ssm._mamba_conv_backward
    assert (
        Original.forward(None, None, None) is None
        and Original.backward(None, None) is None
    )
    x, w = torch.ones(1), torch.ones(1)
    assert replacement.apply(x, w) is Original.apply(x, w) is None
    for args, kwargs in (((), {}), ((x,), {}), ((x, w), {"unexpected": x})):
        with pytest.raises(TypeError) as native_error:
            Original.apply(*args, **kwargs)
        with pytest.raises(TypeError) as fallback_error:
            replacement.apply(*args, **kwargs)
        assert str(fallback_error.value) == str(native_error.value)
    scope["causal_conv1d_fwd_function"] = object()
    assert _ssm._mamba_combined_training_convolution(Original) is None


def test_packed_mamba_training_requires_both_operations_and_preserves_checks(
    monkeypatch,
):
    from types import FunctionType

    def check(for_inference_not_training=True):
        return False, (
            "native inference" if for_inference_not_training else "native training"
        )

    def training(self, zxBCdt, packed_seq_params=None):
        return globals()["_check_mamba_sequence_packing_support"](False)

    def split():
        return globals()["MambaSplitConv1dScanCombinedFn"]

    def operation():
        pass

    bindings = {
        "causal_conv1d_fwd_function": _ssm._mamba_conv_forward,
        "causal_conv1d_bwd_function": _ssm._mamba_conv_backward,
    }

    class Combined:
        forward = staticmethod(FunctionType(operation.__code__, bindings))
        backward = staticmethod(FunctionType(operation.__code__, bindings))

    scope = {
        "_check_mamba_sequence_packing_support": check,
        "mamba_split_conv1d_scan_combined": FunctionType(
            split.__code__, {"MambaSplitConv1dScanCombinedFn": Combined}
        ),
        "causal_conv1d_fn": None,
    }
    original = FunctionType(training.__code__, scope, argdefs=(None,))
    monkeypatch.setattr(_ssm, "musa_available", lambda: True)
    monkeypatch.setattr(_ssm.compat, "distribution_version", lambda _: "2.3.2.post1")
    monkeypatch.setattr(_ssm.compat, "source_digest_matches", lambda *_: True)
    wrapped = _ssm._mamba_packed_training(original)
    assert wrapped is not None
    assert wrapped(None, torch.ones(3), object()) == check(False)
    assert scope["_check_mamba_sequence_packing_support"] is check
    assert check() == (False, "native inference")
    bindings["causal_conv1d_bwd_function"] = None
    assert _ssm._mamba_packed_training(original) is None
