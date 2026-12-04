"""Stream tracing and cache-prefetch selection contract boundaries."""

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.torch import streams
from training_musa_adaptor.patches.transformers import cache_offload


class StreamVariable:
    """torch 2.9 布局下 torch._dynamo.variables.ctx_manager.StreamVariable 的桩。

    torch 2.10+ 将该类移至 torch._dynamo.variables.streams 且构造签名改为
    (proxy, value, user_object_index)；被测补丁的契约与 gate 均锚定 2.9 栈
    （torch_musa >=2.9,<2.10），故按 2.9 契约模拟该依赖：工厂对
    ctx_manager 的延迟导入由测试在真实模块上临时挂载的同契约桩类承接
    （2026-12-04，torch 2.13.0.post1 editable 下收集失败的同范围适配）。
    """

    def __init__(self, proxy, example_value, device, **options):
        self.proxy = proxy
        self.value = example_value
        self.device = device
        self.options = options


def output_original(example_value, tx, proxy, options, subclass_type, target_cls):
    if False:
        return StreamVariable
    return (example_value, tx, proxy, options, subclass_type, target_cls)


output_original.__module__ = "torch._dynamo.variables.builder"
output_original.__name__ = "handle_traced_output"


def prefetch_original(self, layer_idx, only_non_sliding=True):
    if False:
        return _is_torch_greater_or_equal_than_2_7  # noqa: F821
    return self.fallback(layer_idx, only_non_sliding)


prefetch_original.__module__ = "transformers.cache_utils"
prefetch_original.__qualname__ = "Cache.prefetch"


def test_native_stream_result_and_unrelated_outputs(monkeypatch):
    class Stream:
        def __init__(self, device="musa"):
            self.device = SimpleNamespace(type=device)

    def default_stream(device=None):
        return Stream()

    default_stream.__module__ = "torch_musa.core.stream"
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(default_stream=default_stream, Stream=Stream),
        raising=False,
    )
    monkeypatch.setattr(torch.version, "cuda", None)
    from torch._dynamo.variables import ctx_manager

    monkeypatch.setattr(ctx_manager, "StreamVariable", StreamVariable, raising=False)
    monkeypatch.setattr(
        torch._dynamo.utils,
        "set_example_value",
        lambda node, value: node.meta.update(example_value=value),
    )
    wrapped = streams.replace_traced_output(output_original)
    value = Stream()
    proxy = SimpleNamespace(
        node=SimpleNamespace(op="call_function", target=default_stream, meta={})
    )
    actual = wrapped(value, None, proxy, {}, None, object)
    assert isinstance(actual, StreamVariable)
    assert actual.value is value and actual.proxy is proxy
    assert proxy.node.meta["example_value"] is value
    for other in (Stream("cpu"), object()):
        args = (other, None, proxy, {}, None, object)
        assert wrapped(*args) == args
    proxy.node.target = lambda: None
    args = (value, None, proxy, {}, None, object)
    assert wrapped(*args) == args


@pytest.mark.parametrize(
    "start,only,selected", [(0, True, 2), (3, True, 2), (1, False, 1)]
)
def test_prefetch_selection_and_context_cleanup(monkeypatch, start, only, selected):
    stream = object()
    events = []

    @contextmanager
    def context(value):
        assert value is stream
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(torch, "musa", SimpleNamespace(stream=context), raising=False)
    layers = [
        SimpleNamespace(device=SimpleNamespace(type="musa"), prefetch=Mock())
        for _ in range(3)
    ]
    owner = SimpleNamespace(
        is_linear=[True, False, False],
        is_sliding=[False, True, False],
        layers=layers,
        prefetch_stream=stream,
        fallback=Mock(),
    )
    wrapped = cache_offload.replace_prefetch(prefetch_original)
    wrapped(owner, start, only)
    for index, layer in enumerate(layers):
        assert layer.prefetch.call_count == int(index == selected)
    assert events == ["enter", "exit"]
    owner.fallback.assert_not_called()
    error = RuntimeError("prefetch failed")
    layers[selected].prefetch.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        wrapped(owner, start, only)
    assert caught.value is error and events[-2:] == ["enter", "exit"]


def test_eager_cpu_and_no_eligible_layer(monkeypatch):
    owner = SimpleNamespace(
        is_linear=[True],
        is_sliding=[False],
        layers=[SimpleNamespace(device=torch.device("cpu"))],
        fallback=Mock(return_value=17),
    )
    wrapped = cache_offload.replace_prefetch(prefetch_original)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    assert wrapped(owner, 5, False) == 17
    owner.fallback.assert_called_once_with(5, False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with pytest.raises(ValueError):
        wrapped(owner, 0)
    owner.is_linear = [False]
    assert wrapped(owner, 0) == 17
    owner.fallback.assert_called_with(0, True)
    assert cache_offload.replace_prefetch(lambda: None) is None
    assert streams.replace_traced_output(lambda: None) is None


_SPECS = [streams.PATCHES[0], *cache_offload.PATCHES]


@pytest.mark.parametrize(
    "spec_index,package,version,allowed",
    [
        (0, "torch-musa", "2.8.0", False),
        (0, "torch-musa", "2.9.0.post1", True),
        (0, "torch-musa", "2.9.1", True),
        # The dynamo stream patch no longer consults torch metadata.
        (0, "torch", "2.8.0", True),
        (1, "torch-musa", "2.8.0", False),
        (1, "torch-musa", "2.9.1", True),
        # The bart reuse patch applies regardless of the torch_musa release.
        (2, "torch-musa", "2.7.0", True),
    ],
)
def test_gate(engine, stub_module, monkeypatch, spec_index, package, version, allowed):
    from training_musa_adaptor._engine import compat

    spec = _SPECS[spec_index]

    versions = {
        "transformers": "5.16.1",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
    }
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    before, after = object(), object()
    target = stub_module("stream_gate", fn=before)
    factory = Mock(return_value=after)
    engine.register([replace(spec, target="stream_gate:fn", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.fn is after
        factory.assert_called_once_with(before)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.fn is before
        factory.assert_not_called()


@pytest.mark.parametrize(
    "version,allowed",
    [("5.16.0", False), ("5.16.1", True), ("5.19.0", True), ("5.20.0", False)],
)
@pytest.mark.parametrize("spec", cache_offload.PATCHES)
def test_prefetch_hf_gate(engine, stub_module, monkeypatch, version, allowed, spec):
    test_gate(
        engine,
        stub_module,
        monkeypatch,
        _SPECS.index(spec),
        "transformers",
        version,
        allowed,
    )


def test_fixed_or_foreign_builder_declined():
    def fixed(example_value, tx, proxy, options, subclass_type, target_cls):
        if False:
            return StreamVariable
        return torch.musa.default_stream()

    fixed.__module__ = output_original.__module__
    fixed.__name__ = output_original.__name__
    assert streams.replace_traced_output(fixed) is None


def test_bart_cross_reuse_transfer_order_and_exception_cleanup(monkeypatch):
    import sys

    from transformers.cache_utils import EncoderDecoderCache

    events = []

    class Tensor:
        device = SimpleNamespace(type="musa")

    def original(
        self,
        hidden_states,
        key_value_states=None,
        past_key_values=None,
        attention_mask=None,
        **kwargs,
    ):
        if False:
            return past_key_values.cross_attention_cache
        events.append("forward")
        assert kwargs == {"custom": 17}
        if self.error is not None:
            raise self.error
        return self.result

    original.__module__ = "transformers.models.bart.modeling_bart"
    original.__qualname__ = "BartAttention.forward"
    cross = SimpleNamespace(
        offloading=True, is_linear=[False], is_sliding=[False], prefetch_stream=object()
    )
    cross.prefetch = Mock(side_effect=lambda *a, **k: events.append("prefetch"))
    cross.offload = Mock(side_effect=lambda *a, **k: events.append("offload"))
    default = SimpleNamespace(
        wait_stream=Mock(side_effect=lambda s: events.append("wait"))
    )
    cache = object.__new__(EncoderDecoderCache)
    cache.is_updated = {0: True}
    cache.cross_attention_cache = cross
    owner = SimpleNamespace(layer_idx=0, error=None, result=object())
    state = {"grad": False}
    fake = SimpleNamespace(
        Tensor=Tensor,
        is_grad_enabled=lambda: state["grad"],
        musa=SimpleNamespace(default_stream=lambda device: default),
    )
    with monkeypatch.context() as local:
        local.setitem(sys.modules, "torch", fake)
        wrapped = cache_offload.replace_bart_cross_cache(original)
    hidden, key = Tensor(), Tensor()
    assert wrapped(owner, hidden, key, cache, custom=17) is owner.result
    assert events == ["prefetch", "wait", "forward", "offload"]
    cross.prefetch.assert_called_once_with(0, only_non_sliding=False)
    default.wait_stream.assert_called_once_with(cross.prefetch_stream)
    cross.offload.assert_called_once_with(0, only_non_sliding=False)

    class DerivedTensor(Tensor):
        pass

    for mode in ("grad", "initial", "resident", "sliding", "cpu", "subclass", "self"):
        events.clear()
        state["grad"] = mode == "grad"
        cache.is_updated[0] = mode != "initial"
        cross.offloading = mode != "resident"
        cross.is_sliding[0] = mode == "sliding"
        hidden.device = SimpleNamespace(type="cpu" if mode == "cpu" else "musa")
        selected_hidden = DerivedTensor() if mode == "subclass" else hidden
        selected_key = None if mode == "self" else key
        assert (
            wrapped(owner, selected_hidden, selected_key, cache, custom=17)
            is owner.result
        )
        assert events == ["forward"]
    state["grad"] = False
    cross.is_sliding[0] = False
    owner.error = RuntimeError("attention failed")
    events.clear()
    with pytest.raises(RuntimeError) as caught:
        wrapped(owner, hidden, key, cache, custom=17)
    assert caught.value is owner.error
    assert events == ["prefetch", "wait", "forward", "offload"]
