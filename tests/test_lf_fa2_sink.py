"""FA2 registry ownership, including an already imported TF 5.6 lookup."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest

from training_musa_adaptor._engine import Engine
from training_musa_adaptor.patches.transformers import fa2_optional_sink as sink

FA2 = "flash_attention_2"
PATCH = "transformers.fa2.optional-sink-musa"


@pytest.fixture
def registry(monkeypatch):
    provider = ModuleType("transformers.integrations.flash_attention")
    modeling = ModuleType("transformers.modeling_utils")
    exec(
        "def flash_attention_forward(module, query, key, value, attention_mask, "
        "dropout, scaling, sliding_window, softcap, is_causal, s_aux, **kwargs):\n"
        "    return s_aux.to(query.dtype), kwargs",
        vars(provider),
    )
    forward = modeling.flash_attention_forward = provider.flash_attention_forward

    class GeneralInterface:
        def __getitem__(self, key):
            if key in self.local:
                return self.local[key]
            return self.shared[key]

    class AttentionInterface(GeneralInterface):
        shared = dict.fromkeys([FA2, "flash_attention_3", "flash_attention_4"], forward)

        def __init__(self):
            self.local = {}

    modeling.AttentionInterface = AttentionInterface
    for module in (provider, modeling):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(sink.compat, "distribution_version", lambda _: "5.6.0")
    monkeypatch.setattr(sink.compat, "module_source_contains", lambda *args: True)
    engine = Engine()
    engine.register(sink.PATCHES)
    try:
        yield engine, AttentionInterface(), forward
    finally:
        engine.uninstall()


def test_late_lookup_and_uninstall_restore_inherited_method(registry):
    engine, api, forward = registry
    cls = type(api)
    original = cls.__getitem__
    assert "__getitem__" not in vars(cls)
    for _ in range(2):
        engine.install()
        assert engine.is_applied(PATCH)
        fn = api[FA2]
        engine.install()
        assert fn is api[FA2] and fn.__wrapped__ is forward
        assert inspect.signature(
            cls.__getitem__, follow_wrapped=False
        ) == inspect.signature(original)
        assert api["flash_attention_3"] is api["flash_attention_4"] is forward
        assert all(value is forward for value in api.shared.values())
        with pytest.raises(KeyError):
            api["unknown"]
        q = SimpleNamespace(device=SimpleNamespace(type="musa"), dtype="bf16")
        assert fn(None, q, q, q, None, extra=1) == (None, {"extra": 1})
        q.device.type = "cpu"
        with pytest.raises(AttributeError, match="to"):
            fn(None, q, q, q, None)
        engine.uninstall()
        assert api[FA2] is forward and "__getitem__" not in vars(cls)


def test_preserves_local_global_and_method_writes(registry):
    engine, api, forward = registry
    other = type(api)()
    local, third = object(), object()
    other.local[FA2] = local
    engine.install()
    assert other[FA2] is local and api[FA2] is not forward
    api.shared[FA2] = third
    assert api[FA2] is third and other[FA2] is local
    engine.uninstall()
    assert api[FA2] is third and other[FA2] is local
    engine.install()
    assert api[FA2] is third

    def external(self, key):
        return key

    type(api).__getitem__ = external
    engine.uninstall()
    assert type(api).__getitem__ is external


@pytest.mark.parametrize("case", ["provider", "alias", "both", "version", "guarded"])
def test_unknown_provider_or_build_declines(monkeypatch, registry, case):
    engine, api, forward = registry
    provider = sys.modules["transformers.integrations.flash_attention"]
    modeling = sys.modules["transformers.modeling_utils"]

    def foreign():
        raise AssertionError("must not execute a provider during installation")

    if case in ("provider", "both"):
        provider.flash_attention_forward = foreign
    if case in ("alias", "both"):
        modeling.flash_attention_forward = foreign
    if case == "version":
        monkeypatch.setattr(sink.compat, "distribution_version", lambda _: "5.6.1")
    if case == "guarded":
        monkeypatch.setattr(sink.compat, "module_source_contains", lambda *args: False)
    engine.install()
    (record,) = engine.report()["patches"]
    assert (record["status"], record["detail"]) == ("skipped", "patch declined to run")
    assert api[FA2] is forward
    assert "__getitem__" not in vars(type(api))


@pytest.mark.parametrize("version", ["5.5.0", "5.6.0rc1", "5.6.0+vendor", "5.7.0"])
def test_sink_release_bounds(monkeypatch, registry, version):
    engine, api, forward = registry
    monkeypatch.setattr(sink.compat, "distribution_version", lambda _: version)
    engine.install()
    (row,) = engine.report()["patches"]
    if version == "5.6.0+vendor":
        assert row["status"] == "applied" and api[FA2].__wrapped__ is forward
    else:
        assert row["status"] == "skipped" and "does not match" in row["detail"]
        assert "__getitem__" not in vars(type(api)) and api[FA2] is forward
