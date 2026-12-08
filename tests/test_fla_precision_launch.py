"""FLA precision routing is local, respects explicit choices and never retries."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.conftest import integration_env
from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.torch import triton as patch


@pytest.fixture
def launch_runtime(stub_module, monkeypatch):
    monkeypatch.delenv("TRITON_F32_DEFAULT", raising=False)
    monkeypatch.setattr(_compat, "distribution_version", lambda name: "known")
    monkeypatch.setattr(_compat, "module_source_contains", lambda *args: True)

    class Tensor:
        def __init__(self, device="musa", dtype="fp32"):
            self.device = SimpleNamespace(type=device)
            self.dtype = dtype

    runtime = stub_module(
        "torch",
        Tensor=Tensor,
        float32="fp32",
        musa=SimpleNamespace(is_available=lambda: True),
        backends=SimpleNamespace(mudnn=SimpleNamespace(allow_tf32=False)),
    )
    owner = SimpleNamespace(
        fn=SimpleNamespace(
            __module__="fla.ops.common.chunk_o", __name__="chunk_fwd_kernel_o"
        ),
        arg_names=["q", "k", "v"],
    )
    return runtime, owner


@pytest.mark.parametrize("form", ["positional", "keyword"])
def test_ieee_uses_distinct_launch_options_without_mutating_inputs(
    launch_runtime, form
):
    runtime, owner = launch_runtime
    tensor = runtime.Tensor()
    original = Mock(return_value=object())
    wrapped = patch.replace_fla_fp32_dot_launch(original)
    args, kwargs = ((tensor,), {}) if form == "positional" else ((), {"q": tensor})
    kwargs.update(grid=(1,), warmup=False, BT=64)
    before = dict(kwargs)
    assert wrapped(owner, *args, **kwargs) is original.return_value
    original.assert_called_once_with(
        owner,
        *args,
        **kwargs,
        allowed_dot_input_precisions=("ieee",),
        default_dot_input_precision="ieee",
    )
    assert kwargs == before


@pytest.mark.parametrize(
    "case",
    [
        "cpu",
        "half",
        "tf32",
        "other_kernel",
        "explicit_allowed",
        "explicit_default",
        "subclass",
        "short_chunk",
    ],
)
def test_other_precision_paths_delegate_exactly(launch_runtime, case):
    runtime, owner = launch_runtime
    tensor = runtime.Tensor()
    kwargs = {"q": tensor, "grid": (1,), "warmup": False, "BT": 64}
    if case == "cpu":
        tensor.device.type = "cpu"
    if case == "half":
        tensor.dtype = "fp16"
    if case == "tf32":
        runtime.backends.mudnn.allow_tf32 = True
    if case == "other_kernel":
        owner.fn.__module__ = "unrelated"
    if case == "explicit_allowed":
        kwargs["allowed_dot_input_precisions"] = ("tf32", "ieee")
    if case == "explicit_default":
        kwargs["default_dot_input_precision"] = "tf32"
    if case == "short_chunk":
        kwargs["BT"] = 16
    if case == "subclass":

        class Child(runtime.Tensor):
            pass

        kwargs["q"] = Child()
    original = Mock(return_value=object())
    assert (
        patch.replace_fla_fp32_dot_launch(original)(owner, **kwargs)
        is original.return_value
    )
    original.assert_called_once_with(owner, **kwargs)


def test_backend_error_is_not_retried(launch_runtime):
    runtime, owner = launch_runtime
    failure = RuntimeError("compiler error")
    original = Mock(side_effect=failure)
    with pytest.raises(RuntimeError) as caught:
        patch.replace_fla_fp32_dot_launch(original)(
            owner, q=runtime.Tensor(), BT=64, grid=(1,), warmup=False
        )
    assert caught.value is failure
    assert original.call_count == 1


def test_explicit_environment_and_unknown_vendor_decline(launch_runtime, monkeypatch):
    monkeypatch.setenv("TRITON_F32_DEFAULT", "tf32")
    assert patch.replace_fla_fp32_dot_launch(Mock()) is None
    monkeypatch.delenv("TRITON_F32_DEFAULT")
    monkeypatch.setattr(_compat, "module_source_contains", lambda *args: None)
    assert patch.replace_fla_fp32_dot_launch(Mock()) is None
    monkeypatch.setattr(_compat, "distribution_version", lambda name: None)
    assert patch.replace_fla_fp32_dot_launch(Mock()) is None


def test_partial_torch_musa_during_autoload_still_installs(launch_runtime):
    """On torch_musa 2.13, triton imports during torch_musa._full before is_available binds."""
    runtime, owner = launch_runtime
    runtime.musa = SimpleNamespace()  # no is_available yet
    original = Mock(return_value="ok")
    wrapped = patch.replace_fla_fp32_dot_launch(original)
    assert wrapped is not None
    assert wrapped(owner, q=runtime.Tensor(), grid=(1,), warmup=False, BT=64) == "ok"
    assert original.call_args.kwargs["default_dot_input_precision"] == "ieee"
    runtime.musa = SimpleNamespace(is_available=lambda: False)
    assert patch.replace_fla_fp32_dot_launch(Mock()) is None


@pytest.mark.parametrize(
    "package,version",
    [
        ("triton-musa", "3.1.0"),
        ("triton-musa", "3.3.0"),
        ("fla-core", "0.4.9"),
        ("fla-core", "0.6.0"),
        ("torch-musa", "2.10.0"),
    ],
)
def test_precision_gate_rejects_before_factory(
    engine, stub_module, monkeypatch, package, version
):
    from dataclasses import replace

    versions = {"triton-musa": "3.2.0", "fla-core": "0.5.2", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    target = stub_module("fla_precision_target", run=object())
    original = target.run
    factory = Mock()
    spec = next(p for p in patch.PATCHES if p.id == "triton.fla.fp32-chunk-ieee")
    engine.register([replace(spec, target="fla_precision_target:run", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped" and "does not match" in record["detail"]
    factory.assert_not_called()
    assert target.run is original


@pytest.mark.musa
def test_real_chunk_gradients_and_precision_cache():
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    script = Path(__file__).with_name("fla_precision_smoke.py")
    env = integration_env()
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"status": "passed"' in result.stdout


@pytest.mark.parametrize(
    "module,name",
    [
        ("fla.ops.kda.wy_fast", "recompute_w_u_fwd_kda_kernel"),
        ("fla.ops.kda.chunk_bwd", "chunk_kda_bwd_kernel_dAv"),
        ("fla.ops.kda.chunk_bwd", "chunk_kda_bwd_kernel_wy_dqkg_fused"),
        ("fla.ops.gla.chunk", "chunk_gla_fwd_kernel_o"),
        ("fla.ops.kda.chunk_intra", "chunk_kda_fwd_kernel_inter_solve_fused"),
        ("fla.ops.kda.chunk_intra", "chunk_kda_bwd_kernel_intra"),
    ],
)
def test_kda_precision_launches_follow_tf32_policy(launch_runtime, module, name):
    runtime, owner = launch_runtime
    owner.fn = SimpleNamespace(__module__=module, __name__=name)
    tensor = runtime.Tensor()
    original = Mock()
    wrapped = patch.replace_fla_fp32_dot_launch(original)
    wrapped(owner, tensor, grid=(1,), warmup=False, BT=64)
    assert original.call_args.kwargs["default_dot_input_precision"] == "ieee"
    runtime.backends.mudnn.allow_tf32 = True
    original.reset_mock()
    wrapped(owner, tensor, grid=(1,), warmup=False, BT=64)
    original.assert_called_once_with(owner, tensor, grid=(1,), warmup=False, BT=64)


def test_kda_missing_query_uses_key_precision(launch_runtime):
    runtime, owner = launch_runtime
    owner.fn = SimpleNamespace(
        __module__="fla.ops.kda.wy_fast",
        __name__="recompute_w_u_fwd_kda_kernel",
    )
    original = Mock()
    patch.replace_fla_fp32_dot_launch(original)(
        owner, q=None, k=runtime.Tensor(), grid=(1,), warmup=False, BT=64
    )
    assert original.call_args.kwargs["default_dot_input_precision"] == "ieee"


def test_torch29_routes_only_gdn_and_shared_kernels(launch_runtime):
    runtime, owner = launch_runtime
    tensor = runtime.Tensor()
    original = Mock(return_value=object())
    wrapped = patch.replace_fla29_fp32_dot_launch(original)
    kwargs = dict(grid=(1,), warmup=False, q=tensor, BT=64)
    assert wrapped(owner, **kwargs) is original.return_value
    assert original.call_args.kwargs["allowed_dot_input_precisions"] == ("ieee",)
    owner.fn = SimpleNamespace(
        __module__="fla.ops.kda.wy_fast", __name__="recompute_w_u_fwd_kda_kernel"
    )
    original.reset_mock()
    wrapped(owner, **kwargs)
    original.assert_called_once_with(owner, **kwargs)


_TORCH213_KERNELS = (
    # The eight GDN/common kernels inherited from the 2.9 GDN window...
    ("fla.ops.gated_delta_rule.wy_fast", "recompute_w_u_fwd_kernel"),
    ("fla.ops.gated_delta_rule.wy_fast", "prepare_wy_repr_bwd_kernel"),
    ("fla.ops.common.chunk_o", "chunk_fwd_kernel_o"),
    ("fla.ops.common.chunk_o", "chunk_bwd_kernel_dqkwg"),
    ("fla.ops.common.chunk_o", "chunk_bwd_kernel_dv"),
    ("fla.ops.common.chunk_o", "chunk_bwd_kernel_dv_local"),
    (
        "fla.ops.common.chunk_delta_h",
        "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
    ),
    (
        "fla.ops.common.chunk_delta_h",
        "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64",
    ),
    # ...plus fla 0.5.2's chunk KKT solve kernel, the 2.13 addition.
    (
        "fla.ops.gated_delta_rule.chunk_fwd",
        "chunk_gated_delta_rule_fwd_kkt_solve_kernel",
    ),
)


@pytest.mark.parametrize("module,name", _TORCH213_KERNELS)
def test_torch213_routes_gdn_and_kkt_solve_kernels(launch_runtime, module, name):
    runtime, owner = launch_runtime
    owner.fn = SimpleNamespace(__module__=module, __name__=name)
    tensor = runtime.Tensor()
    original = Mock(return_value=object())
    wrapped = patch.replace_fla213_fp32_dot_launch(original)
    kwargs = dict(grid=(1,), warmup=False, q=tensor, BT=64)
    assert wrapped(owner, **kwargs) is original.return_value
    assert original.call_args.kwargs["allowed_dot_input_precisions"] == ("ieee",)
    assert original.call_args.kwargs["default_dot_input_precision"] == "ieee"


@pytest.mark.parametrize(
    "module,name",
    [
        ("fla.ops.kda.wy_fast", "recompute_w_u_fwd_kda_kernel"),
        ("fla.ops.kda.chunk_bwd", "chunk_kda_bwd_kernel_dAv"),
        ("fla.ops.kda.chunk_bwd", "chunk_kda_bwd_kernel_wy_dqkg_fused"),
        ("fla.ops.gla.chunk", "chunk_gla_fwd_kernel_o"),
        ("fla.ops.kda.chunk_intra", "chunk_kda_fwd_kernel_inter_solve_fused"),
        ("fla.ops.kda.chunk_intra", "chunk_kda_bwd_kernel_intra"),
    ],
)
def test_torch213_keeps_kda_and_gla_on_native_launch(launch_runtime, module, name):
    # The 2.13 evidence covers the GDN/common set plus the KKT solve kernel
    # only; KDA-specific and GLA variants keep the native launch untouched.
    runtime, owner = launch_runtime
    owner.fn = SimpleNamespace(__module__=module, __name__=name)
    tensor = runtime.Tensor()
    original = Mock(return_value=object())
    wrapped = patch.replace_fla213_fp32_dot_launch(original)
    kwargs = dict(grid=(1,), warmup=False, q=tensor, BT=64)
    assert wrapped(owner, **kwargs) is original.return_value
    original.assert_called_once_with(owner, **kwargs)


def test_torch213_probe_tolerates_musa_registration_window(launch_runtime):
    # swift 4.6.1 imports torchada, whose torch_musa (2.13) import reaches
    # triton mid-initialization: torch_musa._full registers the "musa"
    # device module before torch_musa.__init__ defines is_available, so the
    # factory sees a registered-but-partial torch.musa. The probe must treat
    # that module as available instead of raising, which previously killed
    # the triton import, evicted torch_musa and surfaced as a double device
    # registration when torchada re-imported it inside `import swift`.
    runtime, owner = launch_runtime
    runtime.musa = SimpleNamespace()
    original = Mock(return_value=object())
    wrapped = patch.replace_fla213_fp32_dot_launch(original)
    assert callable(wrapped)
    kwargs = dict(grid=(1,), warmup=False, q=runtime.Tensor(), BT=64)
    assert wrapped(owner, **kwargs) is original.return_value
    assert original.call_args.kwargs["default_dot_input_precision"] == "ieee"


def test_torch213_probe_declines_when_musa_missing_or_unavailable(launch_runtime):
    runtime, _ = launch_runtime
    runtime.musa = SimpleNamespace(is_available=lambda: False)
    assert patch.replace_fla213_fp32_dot_launch(Mock()) is None
    runtime.musa = None
    assert patch.replace_fla213_fp32_dot_launch(Mock()) is None


@pytest.mark.parametrize(
    "torch_version,musa_version,active",
    [
        ("2.7.1", "2.7.1.post1", "triton.fla.fp32-chunk-ieee"),
        ("2.8.0", "2.8.0", None),
        ("2.9.0.post1", "2.9.0.post1", "triton.fla.fp32-chunk-ieee.torch29"),
        ("2.9.0", "2.7.2", None),
        # torch metadata no longer participates: the musa 2.9 window picks torch29.
        ("2.9.1", "2.9.0", "triton.fla.fp32-chunk-ieee.torch29"),
        ("2.9.0", "2.9.1", "triton.fla.fp32-chunk-ieee.torch29"),
        ("2.13.0.post1", "2.13.0.post1", "triton.fla.fp32-chunk-ieee.torch213"),
        # torch metadata no longer participates: the musa 2.13 window picks torch213.
        ("2.9.0", "2.13.0", "triton.fla.fp32-chunk-ieee.torch213"),
        ("2.13.0.post1", "2.12.9", None),
        # prereleases stay outside the windows (packaging contains default).
        ("2.13.0.post1", "2.14.0rc1", None),
    ],
)
def test_precision_variants_do_not_overlap(
    engine, stub_module, monkeypatch, torch_version, musa_version, active
):
    from dataclasses import replace

    versions = {
        "triton-musa": "3.2.0",
        "fla-core": "0.5.2",
        "torch": torch_version,
        "torch-musa": musa_version,
    }
    monkeypatch.setattr(_compat, "distribution_version", versions.get)
    before = object()
    target = stub_module("fla_variant_target", run=before)
    factories = {}
    specs = []
    for spec in patch.PATCHES:
        if spec.id.startswith("triton.fla.fp32-chunk-ieee"):
            factory = Mock(return_value=object())
            factories[spec.id] = factory
            specs.append(
                replace(spec, target="fla_variant_target:run", replace=factory)
            )
    engine.register(specs)
    engine.install()
    records = {row["id"]: row for row in engine.report()["patches"]}
    for name, factory in factories.items():
        if name == active:
            assert records[name]["status"] == "applied"
            factory.assert_called_once_with(before)
            assert target.run is factory.return_value
        else:
            assert records[name]["status"] == "skipped"
            assert "does not match" in records[name]["detail"]
            factory.assert_not_called()
    if active is None:
        assert target.run is before
