"""ZeRO initialization gathers parameters without skipping empty local shards."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from training_musa_adaptor.patches.transformers import zero_init as patch


def test_recursive_gather_is_limited_to_audited_parametrized_audio_modules():
    class AudioModel:
        pass

    AudioModel.__module__ = "transformers.models.sew.modeling_sew"
    conv = torch.nn.Conv1d(2, 2, 1)
    conv.parametrizations = object()
    assert patch._needs_recursive_zero_gather(AudioModel(), conv)
    Container = type(
        "SEWPositionalConvEmbedding", (), {"__module__": AudioModel.__module__}
    )
    container = Container()
    container.conv = conv
    assert patch._needs_recursive_zero_gather(AudioModel(), container)
    assert not patch._needs_recursive_zero_gather(AudioModel(), torch.nn.Linear(2, 2))


@pytest.mark.parametrize("keyword", [False, True])
def test_partitioned_initialization_runs_inside_gather(
    stub_module, monkeypatch, keyword
):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    param = SimpleNamespace(ds_id=4, numel=lambda: 0)
    module = SimpleNamespace(parameters=lambda recurse: [param])
    events = []

    @contextmanager
    def gather(params, modifier_rank):
        assert params == [param] and modifier_rank == 0
        events.append("gather")
        try:
            yield
        finally:
            events.append("partition")

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))

    def original(self, mod, is_custom_code=False):
        assert events[-1] == "gather"
        events.append(("initialize", is_custom_code))
        return "initialized"

    wrapped = patch.replace_initialize_weights(original)
    result = (
        wrapped("model", module, is_custom_code=True)
        if keyword
        else wrapped("model", module, True)
    )
    assert result == "initialized"
    assert events == ["gather", ("initialize", True), "partition"]


def test_nested_gather_filters_outer_parameters():
    from contextlib import nullcontext

    outer = SimpleNamespace(_ds_z3_gathered_param_context_depth=1)
    inner = SimpleNamespace(_ds_z3_gathered_param_context_depth=0)
    calls = []

    def gather(params, modifier_rank=None, fwd_module=None, enabled=True):
        calls.append((params, modifier_rank, fwd_module, enabled))
        return nullcontext()

    wrapped = patch._non_overlapping_gather_factory(gather)
    with wrapped([outer, inner], modifier_rank=0):
        pass
    assert calls == [([inner], 0, None, True)]
    with wrapped(outer, modifier_rank=0):
        pass
    assert calls == [([inner], 0, None, True)]

    owner = object()
    with wrapped([outer, inner], modifier_rank=1, fwd_module=owner, enabled=False):
        pass
    assert calls[-1] == ([inner], 1, owner, False)


def test_model_initializer_restores_deepspeed_binding_on_error(
    stub_module, monkeypatch
):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    original_gather = object()
    zero = SimpleNamespace(GatheredParameters=original_gather)
    stub_module("deepspeed", zero=zero)

    def original(*args, **kwargs):
        assert zero.GatheredParameters is not original_gather
        raise ValueError("initializer failed")

    wrapped = patch.replace_model_owned_initializer(original)
    with pytest.raises(ValueError, match="initializer failed"):
        wrapped(None, object())
    assert zero.GatheredParameters is original_gather


def test_failure_repartitions_and_propagates(stub_module, monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    parameter = SimpleNamespace(ds_id=1)
    module = SimpleNamespace(parameters=lambda recurse: [parameter])
    cleaned = []

    @contextmanager
    def gather(*args, **kwargs):
        try:
            yield
        finally:
            cleaned.append(True)

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))
    error = ValueError("initialization failed")

    def original(self, module, is_custom_code=False):
        assert is_custom_code is False
        raise error

    with pytest.raises(ValueError) as caught:
        patch.replace_initialize_weights(original)(None, module)
    assert caught.value is error and cleaned == [True]


def test_ordinary_or_initialized_module_delegates(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    ordinary = SimpleNamespace(parameters=lambda recurse: [object()])
    initialized = SimpleNamespace(
        _is_hf_initialized=True, parameters=lambda recurse: []
    )
    seen = []
    wrapped = patch.replace_initialize_weights(
        lambda self, module, is_custom_code=False: seen.append((module, is_custom_code))
    )
    wrapped(None, ordinary)
    wrapped(None, initialized)
    assert seen == [(ordinary, False), (initialized, False)]


def test_partitioner_boundary_is_idempotent_and_preserves_later_writer(
    stub_module, monkeypatch
):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )

    class Model:
        def _initialize_weights(self, module, is_custom_code=False):
            return module

    original = Model._initialize_weights
    stub_module("transformers.modeling_utils", PreTrainedModel=Model)
    try:
        assert patch.install_before_partitioner()
        assert getattr(Model._initialize_weights, "_tma_zero_initializer", False)
        assert not patch.install_before_partitioner()
        assert patch.replace_initialize_weights(Model._initialize_weights) is None
        later = lambda *args: None
        Model._initialize_weights = later
        patch.undo_before_partitioner()
        assert Model._initialize_weights is later
    finally:
        patch.undo_before_partitioner()
        Model._initialize_weights = original


def test_partitioner_boundary_does_not_import_missing_or_in_progress_framework(
    monkeypatch, stub_module
):
    import sys

    monkeypatch.delitem(sys.modules, "transformers.modeling_utils", raising=False)
    assert not patch.install_before_partitioner()
    assert "transformers.modeling_utils" not in sys.modules
    stub_module(
        "transformers.modeling_utils", __spec__=SimpleNamespace(_initializing=True)
    )
    assert not patch.install_before_partitioner()


def test_local_initialized_flag_cannot_skip_collective(stub_module, monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    parameter = SimpleNamespace(ds_id=3)
    module = SimpleNamespace(
        _is_hf_initialized=True, parameters=lambda recurse: [parameter]
    )
    events = []

    @contextmanager
    def gather(params, modifier_rank):
        events.append("gather")
        yield
        events.append("partition")

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))
    original = lambda self, module, is_custom_code=False: events.append(
        ("delegate", is_custom_code)
    )
    patch.replace_initialize_weights(original)(None, module)
    assert events == ["gather", ("delegate", False), "partition"]


@pytest.fixture
def nested_config(stub_module, monkeypatch):
    import types

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    namespace = {
        "_is_ds_init_called": False,
        "is_deepspeed_zero3_enabled": lambda: True,
    }

    @contextmanager
    def guard():
        namespace["_is_ds_init_called"] = True
        try:
            yield
        finally:
            namespace["_is_ds_init_called"] = False

    namespace["set_zero3_state"] = guard
    exec(
        "def original(cls, config, **kwargs):\n    return callback(cls, config, **kwargs)\n",
        namespace,
    )
    partition = stub_module(
        "deepspeed.runtime.zero.partition_parameters",
        zero_init_context=1,
        top_level_context=SimpleNamespace(local_device=SimpleNamespace(type="musa")),
    )
    return types.SimpleNamespace(
        namespace=namespace, original=namespace["original"], partition=partition
    )


def test_nested_config_preserves_descriptor_config_and_flag(
    engine, stub_module, monkeypatch, nested_config
):
    from dataclasses import replace

    from training_musa_adaptor._engine import compat as _compat

    versions = {"transformers": "5.16.1", "deepspeed": "0.19.7", "torch-musa": "2.7.1"}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    config = {"zero_optimization": {"stage": 3}}
    ns = nested_config.namespace

    def callback(cls, received, **kwargs):
        assert ns["_is_ds_init_called"] is True
        assert received is config and kwargs == {"dtype": "fp32"}
        return cls

    ns["callback"] = callback

    class Base:
        _from_config = classmethod(nested_config.original)

    class Child(Base):
        pass

    target = stub_module("zero_nested_target", Base=Base)
    spec = next(
        p
        for p in patch.PATCHES
        if p.id == "transformers.zero3.from-config.reuse-outer-init"
    )
    original = vars(Base)["_from_config"]
    engine.register([replace(spec, target="zero_nested_target:Base._from_config")])
    engine.install()
    assert Child._from_config(config, dtype="fp32") is Child
    assert ns["_is_ds_init_called"] is False
    assert config == {"zero_optimization": {"stage": 3}}
    engine.uninstall()
    assert vars(target.Base)["_from_config"] is original


@pytest.mark.parametrize(
    "scenario",
    ["no_outer", "cpu", "hf_disabled", "quantized", "already_guarded", "failure"],
)
def test_nested_config_boundaries_and_cleanup(nested_config, scenario):
    ns, partition = nested_config.namespace, nested_config.partition
    if scenario == "no_outer":
        partition.zero_init_context = 0
    if scenario == "cpu":
        partition.top_level_context.local_device.type = "cpu"
    if scenario == "hf_disabled":
        ns["is_deepspeed_zero3_enabled"] = lambda: False
    if scenario == "quantized":
        ns["_is_quantized"] = True
    if scenario == "already_guarded":
        ns["_is_ds_init_called"] = True
    seen = []
    boom = ValueError("original config failure")

    def callback(*args, **kwargs):
        seen.append(ns["_is_ds_init_called"])
        if scenario == "failure":
            raise boom
        return "original"

    ns["callback"] = callback
    wrapped = patch.replace_nested_zero_config(nested_config.original)
    if scenario == "failure":
        with pytest.raises(ValueError) as caught:
            wrapped(object(), {})
        assert caught.value is boom
    else:
        assert wrapped(object(), {}) == "original"
    assert seen == [scenario in {"already_guarded", "failure"}]
    assert ns["_is_ds_init_called"] is (scenario == "already_guarded")


def test_nested_late_hook_owns_only_its_descriptor(nested_config, stub_module):
    class Model:
        _from_config = classmethod(nested_config.original)

    stub_module("transformers.modeling_utils", PreTrainedModel=Model)
    try:
        assert patch.install_nested_before_partitioner()
        assert getattr(Model._from_config, "_tma_nested_zero_config", False)
        assert not patch.install_nested_before_partitioner()
        later = classmethod(lambda cls, config: config)
        Model._from_config = later
        patch.undo_nested_before_partitioner()
        assert vars(Model)["_from_config"] is later
    finally:
        patch.undo_nested_before_partitioner()


@pytest.mark.parametrize("kind", ["funnel", "t5"])
def test_child_initializer_gathers_only_owned_child(kind, stub_module, monkeypatch):
    import types

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    parameter = SimpleNamespace(ds_id=3, device=SimpleNamespace(type="musa"))
    unused = object()

    class ChildModule:
        def __init__(self):
            self.word_embeddings = SimpleNamespace(weight=parameter)
            self.out_proj = SimpleNamespace(weight=parameter, bias=None)
            self.unrelated = unused

    events = []

    @contextmanager
    def gather(params, modifier_rank):
        assert params == [parameter] and modifier_rank == 0
        events.append("gather")
        try:
            yield
        finally:
            events.append("partition")

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))

    def original(self, mod):
        events.append("delegate")
        return mod

    name = "FunnelEmbeddings" if kind == "funnel" else "T5GemmaLMHead"
    original = types.FunctionType(
        original.__code__,
        dict(original.__globals__, **{name: ChildModule}),
        closure=original.__closure__,
    )
    wrapper = patch.replace_child_initializer(original)
    child = ChildModule()
    assert wrapper(None, child) is child
    assert events == ["gather", "delegate", "partition"]
    parameter.device.type = "cpu"
    events.clear()
    assert wrapper(None, child) is child
    assert events == ["delegate"]
