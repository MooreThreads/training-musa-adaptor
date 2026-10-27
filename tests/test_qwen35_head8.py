"""Head8 dispatch preserves delegation, Hub ownership and error boundaries."""

import functools
import inspect
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor._engine import compat
from training_musa_adaptor.patches.transformers import qwen35 as patch

VERSIONS = {
    "transformers": "5.16.1",
    "torch": "2.9.0.post1",
    "torch-musa": "2.9.0.post1",
    "triton": "3.2.0",
    "fla-core": "0.5.2",
    "kernels": "0.16.2",
}


class Tensor:
    def __init__(self, shape=(1, 8, 2, 8), dtype=torch.bfloat16, device="musa"):
        self.shape, self.dtype = shape, dtype
        self.device = SimpleNamespace(type=device, index=0)
        self.ndim = len(shape)
        self.layout = torch.strided
        self.is_nested = False


@pytest.fixture
def binding(monkeypatch, stub_module):
    monkeypatch.setattr(patch, "distribution_version", VERSIONS.get)
    namespace = {
        "__name__": "transformers.models.qwen3_5.modeling_qwen3_5",
        "__file__": "qwen_reference_contract.py",
        "reference": Mock(return_value="reference"),
    }
    exec(
        compile(
            "def torch_chunk_gated_delta_rule(query, key, value, g, beta, "
            "chunk_size=64, initial_state=None, output_final_state=False, "
            "use_qk_l2norm_in_kernel=False, **kwargs):\n"
            "    return reference(query, key, value, g, beta, chunk_size, "
            "initial_state, output_final_state, use_qk_l2norm_in_kernel, **kwargs)\n",
            namespace["__file__"],
            "exec",
        ),
        namespace,
    )
    reference = namespace["torch_chunk_gated_delta_rule"]
    native = Mock(return_value="native")
    stub_module(
        "torch",
        Tensor=Tensor,
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        strided=torch.strided,
        nn=torch.nn,
    )

    def build(module=False, foreign=False):
        created = []

        def factory(name, package, internal_path=None):
            def decorate(function):
                @functools.wraps(function)
                def accelerated(*args, **kwargs):
                    return native(*args, **kwargs)

                class Func(torch.nn.Module):
                    def forward(self, *args, **kwargs):
                        return accelerated(*args, **kwargs)

                Func.__module__ = "foreign" if foreign else "kernels.layer.layer"
                Func.__qualname__ = "_create_func_module.<locals>.Func"
                result = Func() if module else accelerated
                created.append(result)
                return result

            return decorate

        wrapped = patch.replace_small_head_reference(factory)(
            "chunk_gated_delta_rule", "fla"
        )(reference)
        return wrapped, created[0]

    return build, namespace["reference"], native, reference


def inputs():
    return [
        Tensor(),
        Tensor(),
        Tensor(),
        Tensor((1, 8, 2), torch.float32),
        Tensor((1, 8, 2)),
    ]


@pytest.mark.parametrize("module", [False, True])
def test_reference_selection_and_explicit_kernel_ownership(binding, module):
    build, reference, native, original = binding
    wrapped, created = build(module)
    values = inputs()
    assert wrapped(*values, cu_seqlens=None, use_cache=True) == "reference"
    reference.assert_called_once_with(
        *values, 64, None, False, False, cu_seqlens=None, use_cache=True
    )
    native.assert_not_called()
    if module:
        assert wrapped is created

        class ExplicitKernel(torch.nn.Module):
            def forward(self, *args, **kwargs):
                return "explicit"

        wrapped.__class__ = ExplicitKernel
        assert wrapped(*values) == "explicit"
    else:
        assert inspect.signature(wrapped) == inspect.signature(original)


@pytest.mark.parametrize(
    "case",
    [
        "cpu",
        "width",
        "dtype",
        "packed",
        "scale",
        "unknown",
        "chunk",
        "state",
        "flags",
        "beta",
        "subclass",
    ],
)
def test_unsupported_calls_preserve_native_arguments(binding, case):
    build, reference, native, _ = binding
    wrapped, _ = build(True)
    values, kwargs = inputs(), {}
    if case == "cpu":
        values[0].device.type = "cpu"
    elif case == "width":
        values[0].shape = (1, 8, 2, 16)
    elif case == "dtype":
        values[0].dtype = torch.float32
    elif case == "packed":
        kwargs["cu_seqlens"] = object()
    elif case == "scale":
        kwargs["scale"] = 0.5
    elif case == "unknown":
        kwargs["use_beta_sigmoid_in_kernel"] = True
    elif case == "chunk":
        kwargs["chunk_size"] = 32
    elif case == "state":
        kwargs["initial_state"] = Tensor((1, 2, 8, 8), torch.float32, "cpu")
    elif case == "flags":
        kwargs["output_final_state"] = 1
    elif case == "beta":
        values[-1].dtype = torch.float32
    else:

        class Derived(Tensor):
            pass

        values[0] = Derived()
    assert wrapped(*values, **kwargs) == "native"
    native.assert_called_once_with(*values, **kwargs)
    reference.assert_not_called()


def test_unknown_hub_class_and_execution_errors_are_preserved(binding):
    build, reference, native, _ = binding
    foreign, created = build(True, foreign=True)
    assert foreign is created and foreign(*inputs()) == "native"
    native.reset_mock()
    wrapped, _ = build(True)
    error = RuntimeError("reference failed")
    reference.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        wrapped(*inputs())
    assert caught.value is error
    native.assert_not_called()
    reference.reset_mock()
    native.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        wrapped(*inputs(), scale=0.5)
    assert caught.value is error
    native.assert_called_once()
    reference.assert_not_called()


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("transformers", "5.16.0", False),
        ("transformers", "5.16.1", True),
        ("transformers", "5.17.0", False),
        ("torch", "2.8.0", False),
        ("torch", "2.9.1", False),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.1", False),
        ("triton", "3.3.0", False),
        ("fla-core", "0.5.1", False),
        ("kernels", "0.16.3", False),
    ],
)
def test_gates(engine, stub_module, monkeypatch, package, version, allowed):
    versions = {**VERSIONS, package: version}
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    before, after = object(), object()
    target = stub_module("qwen_small_gate", decorate=before)
    factory = Mock(return_value=after)
    engine.register(
        [replace(patch.PATCHES[-1], target="qwen_small_gate:decorate", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.decorate is after
        factory.assert_called_once_with(before)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.decorate is before
        factory.assert_not_called()


def test_plain_fallback_applies_without_kernels(binding, monkeypatch):
    build, reference, native, original = binding
    monkeypatch.setattr(
        patch, "distribution_version", {**VERSIONS, "kernels": None}.get
    )
    wrapped, created = build(module=False)
    values = inputs()
    assert wrapped(*values) == "reference"
    native.assert_not_called()
    assert inspect.signature(wrapped) == inspect.signature(original)


def test_missing_vendor_metadata_declines(monkeypatch):
    monkeypatch.setattr(patch, "distribution_version", lambda name: None)
    assert patch.replace_small_head_reference(Mock()) is None


@pytest.mark.musa
def test_real_values_state_gradients_and_rng():
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    pytest.importorskip("torch_musa")
    if not torch.musa.is_available():
        pytest.skip("no visible MUSA device")
    if any(
        compat.check_version_gate(gate)[0] for gate in patch.PATCHES[-1].version_gates
    ):
        pytest.skip("requires the audited head8 compiler stack")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("qwen35_head8_smoke.py"))],
        env=integration_env({"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "HEAD8_ORACLE_PASS 4" in result.stdout
