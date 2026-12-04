"""Native FA2 adaptation leaves unsupported calls and loader slots untouched."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.transformers import fa2_unequal as patch


def test_cpu_delegation_arguments_errors_and_no_retry():
    result = object()
    native = Mock(return_value=result)
    varlen = Mock()
    wrapped = patch.replace_dense(native, varlen)
    q, k, v = torch.ones(2, 1, 4, 8), torch.ones(2, 3, 2, 8), torch.ones(2, 3, 2, 8)
    assert wrapped(q, k, v, causal=True, softcap=2.0) is result
    assert native.call_args.args == (q, k, v)
    assert native.call_args.kwargs["causal"] is True
    assert native.call_args.kwargs["softcap"] == 2.0
    error = RuntimeError("native kernel failure")
    native.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        wrapped(q, k, v)
    assert caught.value is error
    varlen.assert_not_called()
    with pytest.raises(TypeError):
        wrapped(q, k, v, unknown=True)


def _fake_dense_routing_call(stub_module, q_len, k_len, width):
    """Build a wrapped ``replace_dense`` over fake MUSA tensors and Mock kernels.

    The vendor constraint under test (the muDNN dense workspace validation
    rejects equal-length square heads that are not multiples of 8, verified
    4 and 12 on flash-attn 2.8.3.post4 / muDNN v3500) is a device property;
    the stub reproduces only the tensor metadata the guard reads so routing
    decisions can be asserted on CPU.
    """
    device = SimpleNamespace(type="musa")

    class FakeTensor:
        layout = "strided"
        is_nested = False
        ndim = 4
        dtype = "bf16"

        def __init__(self, shape):
            self.shape = shape
            self.device = device

        def numel(self):
            product = 1
            for size in self.shape:
                product *= size
            return product

        def __getitem__(self, _):
            return self

        def __mul__(self, _):
            return self

        def contiguous(self):
            return self

        def reshape(self, *_):
            return self

    functional = SimpleNamespace(pad=lambda tensor, pads: tensor)
    stub_module(
        "torch",
        Tensor=FakeTensor,
        Parameter=FakeTensor,
        strided="strided",
        float16="fp16",
        bfloat16="bf16",
        int32="i32",
        arange=lambda *args, **kwargs: FakeTensor(()),
        nn=SimpleNamespace(Parameter=FakeTensor, functional=functional),
    )
    stub_module("torch.nn", Parameter=FakeTensor, functional=functional)
    stub_module("torch.nn.functional", pad=functional.pad)
    dense, varlen = Mock(), Mock()
    # The kernels' return values flow through indexing and slicing before the
    # final slice, so they must behave like tensors, not plain Mocks.
    output = FakeTensor((2, max(q_len, k_len), 4, width))
    dense.return_value = output
    varlen.return_value = output
    wrapped = patch.replace_dense(dense, varlen)
    tensors = (
        FakeTensor((2, q_len, 4, width)),
        FakeTensor((2, k_len, 2, width)),
        FakeTensor((2, k_len, 2, width)),
    )
    return wrapped, dense, varlen, tensors


@pytest.mark.parametrize(
    "q_len,k_len,width,causal,scale,expected",
    [
        # Equal-length narrow (non-multiple-of-8) square prefill routes
        # through the pad-to-64 normalization: muDNN rejects 4 and 12.
        (13, 13, 4, True, None, "route-dense"),
        (13, 13, 12, True, None, "route-dense"),
        (13, 13, 12, False, None, "route-varlen"),
        # The original scale survives padding; it is not recomputed for 64.
        (13, 13, 4, True, 0.7, "route-dense"),
        # Unequal narrow calls keep their existing routing.
        (1, 13, 4, True, None, "route-varlen"),
        (13, 17, 8, True, None, "route-dense"),
        # Equal lengths with muDNN-supported widths (multiples of 8) and
        # wide heads keep the native kernel.
        (13, 13, 8, True, None, "delegate"),
        (13, 13, 16, False, None, "delegate"),
        (13, 13, 64, True, None, "delegate"),
    ],
)
def test_dense_routing_by_length_and_width(
    stub_module, q_len, k_len, width, causal, scale, expected
):
    wrapped, dense, varlen, (q, k, v) = _fake_dense_routing_call(
        stub_module, q_len, k_len, width
    )
    result = wrapped(q, k, v, causal=causal, softmax_scale=scale)
    passthrough = dict(
        dropout_p=0.0,
        softmax_scale=scale,
        causal=causal,
        window_size=(-1, -1),
        softcap=0.0,
        alibi_slopes=None,
        deterministic=False,
        return_attn_probs=False,
    )
    if expected == "delegate":
        dense.assert_called_once_with(q, k, v, **passthrough)
        varlen.assert_not_called()
        assert result is dense.return_value
        return
    target, other = (dense, varlen) if expected == "route-dense" else (varlen, dense)
    assert result is target.return_value
    target.assert_called_once()
    other.assert_not_called()
    assert target.call_args.args[:3] == (q, k, v)
    kwargs = target.call_args.kwargs
    assert kwargs["causal"] is (True if expected == "route-dense" else False)
    assert kwargs["softmax_scale"] == (scale if scale is not None else width**-0.5)
    assert kwargs["dropout_p"] == 0.0
    assert kwargs["return_attn_probs"] is False


def test_routed_kernel_error_is_not_retried(stub_module):
    wrapped, dense, varlen, (q, k, v) = _fake_dense_routing_call(stub_module, 13, 13, 4)
    error = RuntimeError("RunFlash MUDNN failed")
    dense.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        wrapped(q, k, v, causal=True)
    assert caught.value is error
    dense.assert_called_once()
    varlen.assert_not_called()


def test_loader_preserves_other_slots_and_custom_providers(monkeypatch):
    monkeypatch.setattr(torch, "musa", object(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    entries = (Mock(), Mock(), object(), object(), object())
    native = Mock(return_value=entries)
    probe = Mock(return_value=True)
    monkeypatch.setattr(patch, "native_provider", probe)
    wrapped = patch.replace_imports(native)
    actual = wrapped("flash_attention_2")
    assert actual[0].__wrapped__ is entries[0]
    assert all(a is b for a, b in zip(actual[1:], entries[1:], strict=True))
    for implementation, wrapper in (
        ("flash_attention_3", None),
        ("flash_attention_2", object()),
    ):
        assert wrapped(implementation, wrapper, allow_all_kernels=True) is entries
    probe.return_value = False
    assert wrapped("flash_attention_2") is entries
    error = ImportError("broken vendor dependency")
    native.side_effect = error
    with pytest.raises(ImportError) as caught:
        wrapped("flash_attention_2")
    assert caught.value is error


def test_provider_contract_and_namespace_boundaries(tmp_path, monkeypatch):
    from training_musa_adaptor.patches import flash_attn

    path = tmp_path / "musa.py"
    source = b"def dense_fwd(): pass\ndef dense_bwd(): pass\ndef varlen_fwd(): pass\ndef varlen_bwd(): pass"
    path.write_bytes(source)
    backend = SimpleNamespace(__file__=str(path))
    exec(
        "def dense_fwd(): pass\ndef dense_bwd(): pass\ndef varlen_fwd(): pass\ndef varlen_bwd(): pass",
        vars(backend),
    )
    namespace = {"flash_attn_musa": backend}
    exec("def flash_attn_func(): pass\ndef flash_attn_varlen_func(): pass", namespace)
    dense, varlen = namespace["flash_attn_func"], namespace["flash_attn_varlen_func"]
    dense.__module__ = varlen.__module__ = "flash_attn.flash_attn_interface"
    assert patch.native_provider(dense, varlen)
    # Default installation also wraps the public FA API. Those independently
    # gated wrappers must not disable the HF feature/unequal-length selectors.
    monkeypatch.setattr(flash_attn, "distribution_version", lambda _: "0.2.8")
    monkeypatch.setattr(flash_attn, "module_source_contains", lambda *args: True)
    public_dense = flash_attn.replace_dense_gqa(dense)
    public_varlen = varlen
    for provider in (
        (public_dense, public_varlen),
        (patch.replace_dense(public_dense, public_varlen), public_varlen),
        (
            patch.replace_feature_dense(public_dense, Mock()),
            patch.replace_feature_varlen(public_varlen, Mock()),
        ),
    ):
        assert patch.native_provider(*provider)
    original_body = backend.dense_fwd
    exec("def dense_fwd(): return 42", vars(backend))
    assert not patch.native_provider(dense, varlen)
    backend.dense_fwd = original_body
    assert not patch.native_provider(lambda: None, varlen)
    path.unlink()
    assert not patch.native_provider(dense, varlen)


def test_foreign_wrapper_cannot_claim_public_fa_patch_identity():
    import functools

    from training_musa_adaptor.patches import flash_attn

    def native():
        return None

    @functools.wraps(native)
    def foreign():
        return native()

    foreign.__module__ = flash_attn.__name__
    assert patch._unwrap_local(foreign) is foreign


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("transformers", "5.16.0", False),
        ("transformers", "5.16.1", True),
        ("transformers", "5.19.0", True),
        ("transformers", "5.20.0", False),
        ("flash-attn", "2.8.2", False),
        ("flash-attn", "2.8.3", True),
        ("flash-attn", "2.8.3.post2", True),
        ("flash-attn", "2.9.0", False),
    ],
)
@pytest.mark.parametrize("patch_index", (0, 1))
def test_gate(engine, stub_module, monkeypatch, package, version, allowed, patch_index):
    from training_musa_adaptor._engine import compat

    versions = {
        "transformers": "5.16.1",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
        "flash-attn": "2.8.3.post2",
        "triton-musa": "3.2.0+musa5.3.0",
    }
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    before, after = object(), object()
    target = stub_module("fa2_unequal_gate", load=before)
    factory = Mock(return_value=after)
    engine.register(
        [
            replace(
                patch.PATCHES[patch_index],
                target="fa2_unequal_gate:load",
                replace=factory,
            )
        ]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.load is after
        factory.assert_called_once_with(before)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.load is before
        factory.assert_not_called()


def test_feature_cpu_calls_preserve_all_arguments_and_errors():
    native, apply = Mock(), Mock()
    marker = object()
    native.return_value = marker
    dense = patch.replace_feature_dense(native, apply)
    packed = patch.replace_feature_varlen(native, apply)
    q = torch.ones(2, 3, 4, 8)
    k = v = torch.ones(2, 5, 2, 8)
    options = dict(softcap=2.0, window_size=(3, 1), causal=True, softmax_scale=0.17)
    assert dense(q, k, v, **options) is marker
    for key, value in options.items():
        assert native.call_args.kwargs[key] == value
    cq, ck = torch.tensor([0, 3, 6]), torch.tensor([0, 5, 10])
    assert packed(q[0], k[0], v[0], cq, ck, 3, 5, **options) is marker
    assert native.call_args.args[3:7] == (cq, ck, 3, 5)
    apply.assert_not_called()
    error = RuntimeError("native boundary")
    native.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        dense(q, k, v, **options)
    assert caught.value is error
    with pytest.raises(TypeError):
        packed(q, k, v, cq, ck, 3, 5, unsupported=True)


def test_local_unwrap_does_not_trust_foreign_wrapped_chain():
    import functools

    def native(*args, **kwargs):
        return args, kwargs

    dense = patch.replace_dense(native, Mock())
    features = patch.replace_feature_dense(dense, Mock())
    assert patch._unwrap_local(features) is native
    reverse = patch.replace_dense(patch.replace_feature_dense(native, Mock()), Mock())
    assert patch._unwrap_local(reverse) is native
    packed = patch.replace_feature_varlen(native, Mock())
    assert patch._unwrap_local(packed) is native

    @functools.wraps(native)
    def foreign(*args, **kwargs):
        return native(*args, **kwargs)

    assert patch._unwrap_local(foreign) is foreign


def test_feature_loader_slots_capability_and_independent_wrapping(monkeypatch):
    import sys

    monkeypatch.setattr(torch, "musa", object(), raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(patch, "find_spec", lambda name: object())
    registry = {"mtgpu": object()}
    monkeypatch.setitem(
        sys.modules, "triton.backends", SimpleNamespace(backends=registry)
    )
    apply = Mock()
    monkeypatch.setitem(
        sys.modules,
        "training_musa_adaptor.backends.flash_attention",
        SimpleNamespace(TiledFlash=SimpleNamespace(apply=apply)),
    )
    entries = (Mock(), Mock(), object(), object(), object())
    original = Mock(return_value=entries)
    probe = Mock(return_value=True)
    monkeypatch.setattr(patch, "native_provider", probe)
    load = patch.replace_feature_imports(original)
    actual = load("flash_attention_2")
    assert actual[0].__wrapped__ is entries[0]
    assert actual[1].__wrapped__ is entries[1]
    assert actual[2:] == entries[2:]
    assert load("flash_attention_3") is entries
    assert load("flash_attention_2", object()) is entries
    probe.return_value = False
    assert load("flash_attention_2") is entries
    registry.clear()
    assert patch.replace_feature_imports(original) is None
    apply.assert_not_called()


@pytest.mark.parametrize(
    "version,allowed",
    [
        ("3.1.0", False),
        ("3.2.0", True),
        ("3.2.0+musa5.3.0", True),
        ("3.3.0", False),
    ],
)
def test_feature_triton_gate(engine, stub_module, monkeypatch, version, allowed):
    from training_musa_adaptor._engine import compat

    versions = {
        "transformers": "5.16.1",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
        "flash-attn": "2.8.3.post2",
        "triton-musa": version,
    }
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    before, after = object(), object()
    target = stub_module("fa2_feature_triton_gate", load=before)
    factory = Mock(return_value=after)
    engine.register(
        [
            replace(
                patch.PATCHES[1], target="fa2_feature_triton_gate:load", replace=factory
            )
        ]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.load is after
        factory.assert_called_once_with(before)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.load is before
        factory.assert_not_called()
