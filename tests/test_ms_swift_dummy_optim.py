"""DeepSpeed's DummyOptim survives SwiftMixin.create_optimizer."""

from dataclasses import replace

import pytest

from training_musa_adaptor.patches.ms_swift import dummy_optim as patch


class _Param:
    pass


class _Real:
    """Stand-in for an optimizer that owns parameter groups."""

    def __init__(self, groups):
        self.param_groups = groups


class _Callback:
    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.calls = []

    def create_optimizer(self, model=None):
        self.calls.append(model)
        return self.optimizer


def _swift_create_optimizer(self, model=None):
    """The audited unfixed body, minus the torch-version foreach branch.

    Empty-group filtering and the foreach call are what the wrapper must
    preserve.  The foreach helper is a method on the trainer so a test can
    observe that it ran.
    """
    self._optimizer_ori = self.optimizer = self.optimizer_callback.create_optimizer(
        model=model
    )
    if self.optimizer is not None:
        self.optimizer.param_groups = [
            group for group in self.optimizer.param_groups if len(group["params"]) > 0
        ]
        self._disable_foreach_for_deepspeed()
    return self.optimizer


class _Trainer:
    def __init__(self, optimizer):
        self.optimizer_callback = _Callback(optimizer)
        self.optimizer = None
        self._optimizer_ori = None
        self.foreach_calls = 0

    def _disable_foreach_for_deepspeed(self):
        self.foreach_calls += 1


@pytest.fixture
def wrapped():
    built = patch.replace_create_optimizer(_swift_create_optimizer)
    assert built is not None
    return built


def test_dummy_optim_is_returned_unchanged(wrapped, monkeypatch):
    dummy = _install_dummy(monkeypatch)
    trainer = _Trainer(dummy)
    assert wrapped(trainer, model="model") is dummy
    assert trainer.optimizer is dummy
    assert trainer._optimizer_ori is dummy
    assert trainer.foreach_calls == 0
    assert trainer.optimizer_callback.calls == ["model"]
    assert not hasattr(dummy, "param_groups")


def test_real_optimizer_drops_empty_groups_and_runs_foreach(wrapped):
    live = _Param()
    optimizer = _Real([{"params": [live]}, {"params": []}, {"params": [live, live]}])
    trainer = _Trainer(optimizer)
    assert wrapped(trainer) is optimizer
    assert optimizer.param_groups == [{"params": [live]}, {"params": [live, live]}]
    assert trainer.foreach_calls == 1
    assert trainer.optimizer is optimizer
    assert trainer._optimizer_ori is optimizer


def test_none_optimizer_is_unchanged(wrapped):
    trainer = _Trainer(None)
    assert wrapped(trainer, model=None) is None
    assert trainer.optimizer is None
    assert trainer._optimizer_ori is None
    assert trainer.foreach_calls == 0


def test_deepspeed_unavailable_does_not_import_dummy(wrapped, monkeypatch):
    captured = {}

    def available():
        captured["checked"] = True
        return False

    def explode():
        raise AssertionError("DummyOptim must not be imported")

    _install_accelerate(monkeypatch, available=available, dummy_cls=explode)
    optimizer = _Real([{"params": [_Param()]}])
    trainer = _Trainer(optimizer)
    assert wrapped(trainer) is optimizer
    assert captured == {}
    assert trainer.foreach_calls == 1


def test_unrelated_attribute_error_propagates(wrapped, monkeypatch):
    class Broken:
        @property
        def param_groups(self):
            raise AttributeError("unrelated missing piece")

    _install_dummy(monkeypatch)
    trainer = _Trainer(Broken())
    with pytest.raises(AttributeError, match="unrelated missing piece"):
        wrapped(trainer)
    assert trainer.foreach_calls == 0


def test_missing_accelerate_propagates_attribute_error(wrapped, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == "accelerate.utils" or name.startswith("accelerate."):
            raise ImportError("accelerate is not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    trainer = _Trainer(_ForeignDummy())
    with pytest.raises(AttributeError, match="param_groups"):
        wrapped(trainer)


def test_wraps_audited_signature(wrapped):
    assert wrapped.__wrapped__ is _swift_create_optimizer
    assert wrapped.__name__ == _swift_create_optimizer.__name__
    code = wrapped.__code__
    assert code.co_argcount == 2
    assert code.co_varnames[:2] == ("self", "model")
    assert code.co_flags & 0x0C == 0


def test_keyword_model_and_extra_argument(wrapped):
    trainer = _Trainer(_Real([{"params": [_Param()]}]))
    assert wrapped(trainer, model="explicit") is trainer.optimizer
    assert trainer.optimizer_callback.calls == ["explicit"]
    with pytest.raises(TypeError):
        wrapped(trainer, model="explicit", extra=True)


@pytest.mark.parametrize(
    ("distribution", "version", "allowed"),
    [
        ("ms-swift", "4.2.0", False),  # filter exists, DummyOptim unaudited
        ("ms-swift", "4.5.2", False),  # last release below the reproduction
        ("ms-swift", "4.5.3", True),  # first version the bug was reproduced on
        ("ms-swift", "4.6.0", True),
        ("ms-swift", "4.6.1", True),  # audited local checkout
        ("ms-swift", "4.6.2", True),  # reported failing release
        ("ms-swift", "4.7.0", False),  # unaudited, and main already has the fix
        ("ms-swift", "5.0.0", False),
        ("ms-swift", "4.5.3rc0", False),
        ("ms-swift", "4.6.0rc1", True),
        ("ms-swift", "4.6.1+musa", True),
        ("torch", "2.8.0", True),
        ("torch", "2.13.0", True),
        ("torch-musa", "2.7.1", True),
    ],
)
def test_registration_gate_and_reversible_bindings(
    engine, stub_module, monkeypatch, distribution, version, allowed
):
    from training_musa_adaptor._engine import compat

    class SwiftMixin:
        def create_optimizer(self, model=None):
            raise AssertionError("gate test must not execute the method")

    original = SwiftMixin.create_optimizer
    module = stub_module("swift_mixin_gate", SwiftMixin=SwiftMixin)
    versions = {
        "ms-swift": "4.6.1",
        "torch": "2.13.0.post1",
        "torch-musa": "2.13.0.post1",
    }
    versions[distribution] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    engine.register(
        [
            replace(
                item,
                target=item.target.replace("swift.trainers.mixin", "swift_mixin_gate"),
                rebind_prefixes=(),
            )
            for item in patch.PATCHES
        ]
    )
    engine.install()
    records = engine.report()["patches"]
    assert [record["status"] for record in records] == [
        "applied" if allowed else "skipped"
    ]
    if not allowed:
        assert all("does not match" in record["detail"] for record in records)
    bound = module.SwiftMixin.create_optimizer
    if allowed:
        assert bound is not original and bound.__wrapped__ is original
    else:
        assert bound is original
    engine.uninstall()
    assert module.SwiftMixin.create_optimizer is original


class _ForeignDummy:
    """Optimizer shape that raises the audited AttributeError."""

    def __init__(self):
        self.seen = False

    @property
    def param_groups(self):
        self.seen = True
        raise AttributeError("'DummyOptim' object has no attribute 'param_groups'")


def _install_dummy(monkeypatch):
    class DummyOptim(_ForeignDummy):
        pass

    _install_accelerate(monkeypatch, available=lambda: True, dummy_cls=DummyOptim)
    return DummyOptim()


def _install_accelerate(monkeypatch, available, dummy_cls):
    import types

    utils = types.ModuleType("accelerate.utils")
    utils.is_deepspeed_available = available
    utils.DummyOptim = dummy_cls
    monkeypatch.setitem(__import__("sys").modules, "accelerate.utils", utils)
    parent = __import__("sys").modules.get("accelerate")
    if parent is None:
        parent = types.ModuleType("accelerate")
        monkeypatch.setitem(__import__("sys").modules, "accelerate", parent)
    parent.utils = utils
