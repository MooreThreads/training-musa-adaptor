"""Bootstrap inside a target import must not lose its attribute boundary."""

import cProfile
import importlib
import sys
from importlib.machinery import ModuleSpec

import pytest

from training_musa_adaptor._engine import AttrPatch, Engine, HookPatch
from training_musa_adaptor._engine.errors import TrainingMusaAdaptorError


def wrap(old):
    return lambda: old() + "!"


def setup_import(
    engine, fake_package, stub_module, *, body="", factory=wrap, hook=False
):
    owner = stub_module("inflight_owner", engine=engine, ready=[], calls=[], fail=False)
    boot = fake_package(
        "inflight_boot",
        "import inflight_owner as owner\nowner.start()\nowner.ready.append(owner.engine._config_ready)\n",
    )
    name = fake_package(
        "inflight_target",
        f"import {boot}\nimport sys\nimport inflight_owner as owner\nowner.spec = __spec__\n{body}\ndef fn(): return 'base'\nowner.loaded = sys.modules[__name__]\n",
    )

    def start():
        specs = [AttrPatch("inflight.attr", f"{name}:fn", factory)]
        if hook:
            specs.append(
                HookPatch("inflight.hook", name, lambda: owner.calls.append("hook"))
            )
        engine.register(specs)
        engine.install(eager=False)

    owner.start = start
    return owner, name


def assert_clean(engine, module):
    assert type(module.__spec__) is ModuleSpec
    assert not module.__spec__._initializing
    assert not engine._watcher._inflight
    assert "_training_musa_adaptor_import_completion" not in vars(module.__spec__)


def test_framework_first_from_import_and_missed_hook(engine, fake_package, stub_module):
    owner, name = setup_import(engine, fake_package, stub_module, hook=True)
    consumer = fake_package(
        "inflight_consumer", f"from {name} import fn\nvalue = fn()\n"
    )
    assert importlib.import_module(consumer).value == "base!"
    module = sys.modules[name]
    assert owner.ready == [False]
    assert owner.calls == []
    records = {record["id"]: record for record in engine.report()["patches"]}
    assert records["inflight.attr"]["status"] == "applied"
    assert records["inflight.attr"]["detail"] == "trigger=in-flight-import"
    assert records["inflight.hook"]["status"] == "skipped"
    assert "phase_missed" in records["inflight.hook"]["detail"]
    assert_clean(engine, module)


def test_lazy_install_does_not_finish_its_bootstrap_module(
    engine, fake_package, stub_module
):
    owner = stub_module("bootstrap_owner", engine=engine)
    name = fake_package(
        "only_bootstrap",
        "import bootstrap_owner as owner\nowner.start()\ndef fn(): return 'base'\n",
    )
    owner.start = lambda: engine.install(eager=False)
    engine.register([AttrPatch("bootstrap.attr", f"{name}:fn", wrap)])
    module = importlib.import_module(name)
    assert module.fn() == "base"
    assert not engine._config_ready
    assert not engine._watcher._inflight
    engine.install()
    assert module.fn() == "base!"


def test_failed_import_retains_error_and_retries_after_lazy_freeze(
    engine, fake_package, stub_module
):
    owner, name = setup_import(
        engine, fake_package, stub_module, body="if owner.fail: raise owner.error"
    )
    owner.fail = True
    owner.error = RuntimeError("native body failed")
    with pytest.raises(RuntimeError) as caught:
        importlib.import_module(name)
    assert caught.value is owner.error
    assert name not in sys.modules
    assert not engine._config_ready
    assert not engine._watcher._inflight
    assert type(owner.spec) is ModuleSpec and not owner.spec._initializing
    record = engine.report()["patches"][0]
    assert record["status"] == "failed" and "native body failed" in record["detail"]
    owner.fail = False
    module = importlib.import_module(name)
    assert module.fn() == "base!"
    assert engine.is_applied("inflight.attr")
    assert_clean(engine, module)


def test_factory_error_cleans_module_cache_and_restores_spec(
    engine, fake_package, stub_module
):
    error = RuntimeError("factory failed")

    def factory(old):
        raise error

    owner, name = setup_import(engine, fake_package, stub_module, factory=factory)
    with pytest.raises(RuntimeError) as caught:
        importlib.import_module(name)
    assert caught.value.__cause__ is error
    assert name not in sys.modules
    assert owner.loaded.fn() == "base"
    assert type(owner.spec) is ModuleSpec and not owner.spec._initializing
    assert not engine._watcher._inflight
    assert engine.report()["patches"][0]["status"] == "failed"


def test_uninstall_cancels_pending_completion(engine, fake_package, stub_module):
    owner, name = setup_import(
        engine, fake_package, stub_module, body="owner.engine.uninstall()"
    )
    module = importlib.import_module(name)
    assert module.fn() == "base"
    assert_clean(engine, module)
    engine.install()
    assert module.fn() == "base!"


def test_existing_profiler_is_untouched(engine, fake_package, stub_module):
    _, name = setup_import(engine, fake_package, stub_module)
    before = sys.getprofile()
    profiler = cProfile.Profile()
    profiler.enable()
    try:
        assert importlib.import_module(name).fn() == "base!"
        if sys.version_info >= (3, 12):
            # cProfile registers through sys.monitoring, not sys.setprofile.
            monitoring = sys.monitoring
            assert monitoring.get_tool(monitoring.PROFILER_ID) == "cProfile"
        else:
            assert sys.getprofile() is profiler
    finally:
        profiler.disable()
        sys.setprofile(before)


def test_multiple_engines_share_one_completion_in_install_order(
    engine, fake_package, stub_module
):
    second = Engine()
    owner = stub_module("shared_inflight_owner")
    boot = fake_package(
        "shared_inflight_boot", "import shared_inflight_owner as owner\nowner.start()\n"
    )
    name = fake_package(
        "shared_inflight_target", f"import {boot}\ndef fn(): return 'base'\n"
    )

    def start():
        for number, active in enumerate((engine, second)):
            active.register(
                [
                    AttrPatch(
                        f"shared.{number}",
                        f"{name}:fn",
                        lambda old, number=number: lambda: old() + str(number),
                    )
                ]
            )
            active.install(eager=False)

    owner.start = start
    try:
        module = importlib.import_module(name)
        assert module.fn() == "base01"
        assert_clean(engine, module)
        assert_clean(second, module)
    finally:
        second.uninstall()
    assert module.fn() == "base0"


def test_disabled_selection_remains_lazy_and_unmodified(
    engine, fake_package, stub_module, monkeypatch
):
    from unittest.mock import Mock

    factory = Mock(side_effect=wrap)
    monkeypatch.setenv("TRAINING_MUSA_ADAPTOR_DISABLE", "inflight.attr")
    owner, name = setup_import(engine, fake_package, stub_module, factory=factory)
    module = importlib.import_module(name)
    assert owner.ready == [False]
    assert module.fn() == "base"
    factory.assert_not_called()
    record = engine.report()["patches"][0]
    assert (
        record["status"] == "skipped"
        and record["detail"] == "disabled by configuration"
    )
    assert_clean(engine, module)


def test_foreign_spec_class_is_not_replaced_on_cancel(
    engine, fake_package, stub_module
):
    owner, name = setup_import(
        engine, fake_package, stub_module, body="__spec__.__class__ = owner.ForeignSpec"
    )

    class ForeignSpec(ModuleSpec):
        pass

    owner.ForeignSpec = ForeignSpec
    module = importlib.import_module(name)
    assert type(module.__spec__) is ForeignSpec
    assert module.fn() == "base"
    engine.uninstall()
    assert type(module.__spec__) is ForeignSpec
    assert not engine._watcher._inflight
    assert "_training_musa_adaptor_import_completion" not in vars(module.__spec__)


def test_nonstandard_spec_declines_completion_but_explicit_install_works(
    engine, fake_package, stub_module
):
    owner = stub_module("custom_spec_owner")
    boot = fake_package(
        "custom_spec_boot", "import custom_spec_owner as owner\nowner.start()\n"
    )
    name = fake_package(
        "custom_spec_target",
        f"import custom_spec_owner as owner\n__spec__.__class__ = owner.ForeignSpec\nimport {boot}\ndef fn(): return 'base'\n",
    )

    class ForeignSpec(ModuleSpec):
        pass

    owner.ForeignSpec = ForeignSpec
    engine.register([AttrPatch("custom.attr", f"{name}:fn", wrap)])
    owner.start = lambda: engine.install(eager=False)
    module = importlib.import_module(name)
    assert module.fn() == "base"
    record = engine.report()["patches"][0]
    assert (
        record["status"] == "pending" and "nonstandard ModuleSpec" in record["detail"]
    )
    assert not engine._watcher._inflight
    engine.install()
    assert module.fn() == "base!"
    assert type(module.__spec__) is ForeignSpec


def test_other_importer_waits_until_attribute_commit(engine, fake_package, stub_module):
    import concurrent.futures
    import threading

    entered, release, consumer_started, consumer_done = (
        threading.Event() for _ in range(4)
    )

    def factory(old):
        entered.set()
        assert release.wait(5), "test failed to release factory"
        return wrap(old)

    owner, name = setup_import(engine, fake_package, stub_module, factory=factory)

    def consume():
        consumer_started.set()
        result = importlib.import_module(name).fn()
        consumer_done.set()
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        producer = pool.submit(importlib.import_module, name)
        try:
            assert entered.wait(5)
            consumer = pool.submit(consume)
            assert consumer_started.wait(5)
            assert owner.spec._initializing
            assert not consumer_done.is_set()
        finally:
            release.set()
        assert producer.result(timeout=5).fn() == "base!"
        assert consumer.result(timeout=5) == "base!"
    assert_clean(engine, sys.modules[name])


def test_only_importlibs_final_assignment_completes(engine, fake_package, stub_module):
    owner, name = setup_import(
        engine,
        fake_package,
        stub_module,
        body="__spec__._initializing = False\nassert not owner.engine.is_applied('inflight.attr')\n__spec__._initializing = True",
    )
    module = importlib.import_module(name)
    assert module.fn() == "base!"
    assert_clean(engine, module)


def test_replaced_module_is_patched_before_from_import(
    engine, fake_package, stub_module
):
    owner = stub_module("replacement_owner", engine=engine)
    boot = fake_package(
        "replacement_boot", "import replacement_owner as owner\nowner.start()\n"
    )
    name = fake_package(
        "replacement_target",
        f"import {boot}\nimport sys, types\nreplacement = types.ModuleType(__name__)\nreplacement.__spec__ = __spec__\nreplacement.fn = lambda: 'new'\nsys.modules[__name__] = replacement\n",
    )
    engine.register([AttrPatch("replacement.attr", f"{name}:fn", wrap)])
    owner.start = lambda: engine.install(eager=False)
    module = importlib.import_module(name)
    assert module.fn() == "new!"
    assert_clean(engine, module)


def test_factory_failure_preserves_foreign_module_replacement(
    engine, fake_package, stub_module
):
    import types

    foreign = types.ModuleType("foreign")
    error = RuntimeError("failed after foreign write")

    def factory(old):
        sys.modules[name] = foreign
        raise error

    owner, name = setup_import(engine, fake_package, stub_module, factory=factory)
    with pytest.raises(RuntimeError) as caught:
        importlib.import_module(name)
    assert caught.value.__cause__ is error
    assert sys.modules[name] is foreign
    assert type(owner.spec) is ModuleSpec and not owner.spec._initializing
    assert not engine._watcher._inflight


@pytest.mark.parametrize("late_register", [False, True])
def test_explicit_setup_inside_the_target_import(
    engine, fake_package, stub_module, late_register
):
    owner = stub_module("explicit_inflight_owner")
    name = fake_package(
        "explicit_inflight_target",
        "import explicit_inflight_owner as owner\nowner.start()\ndef fn(): return 'base'\n",
    )
    if late_register:
        engine.install()

    def start():
        engine.register([AttrPatch("explicit.attr", f"{name}:fn", wrap)])
        if not late_register:
            engine.install()

    owner.start = start
    module = importlib.import_module(name)
    assert module.fn() == "base!"
    assert_clean(engine, module)


def test_cancelled_state_cleanup_is_idempotent(engine, fake_package, stub_module):
    owner, name = setup_import(
        engine,
        fake_package,
        stub_module,
        body="owner.state = next(iter(owner.engine._watcher._inflight))\nowner.engine.uninstall()\nassert owner.state.finish() is False\nowner.state.cancel(owner.engine._watcher)",
    )
    module = importlib.import_module(name)
    assert module.fn() == "base"
    assert owner.state.spec is None and owner.state.namespace == {}
    assert_clean(engine, module)


def test_lazy_install_with_enclosing_observation_finishes_innermost(
    engine, fake_package, stub_module
):
    owner = stub_module("enclosing_owner", engine=engine)
    name = fake_package(
        "enclosing_bootstrap",
        "import enclosing_owner as owner\nowner.start()\ndef fn(): return 'base'\n",
    )
    engine.register([AttrPatch("enclosing.attr", f"{name}:fn", wrap)])

    def start():
        engine.install(eager=False)
        engine.observe_enclosing_import()
        engine.install(eager=False)
        engine.observe_enclosing_import()

    owner.start = start
    module = importlib.import_module(name)
    assert module.fn() == "base!"
    assert engine._config_ready
    record = engine.report()["patches"][0]
    assert record["status"] == "applied"
    assert record["detail"] == "trigger=in-flight-import"
    assert_clean(engine, module)


def test_guarded_enclosing_completion_failure_is_saved_not_raised(
    engine, fake_package, stub_module
):
    owner = stub_module("guarded_owner", engine=engine)
    name = fake_package(
        "guarded_bootstrap",
        "import guarded_owner as owner\nowner.start()\nowner.spec = __spec__\ndef fn(): return 'base'\n",
    )
    error = RuntimeError("guarded failure")

    def factory(old):
        raise error

    engine.register([AttrPatch("guarded.attr", f"{name}:fn", factory)])

    def start():
        engine.install(eager=False)
        engine.observe_enclosing_import()

    owner.start = start
    module = importlib.import_module(name)
    assert module.fn() == "base"
    assert sys.modules.get(name) is module
    assert isinstance(engine.saved_error, TrainingMusaAdaptorError)
    assert engine.saved_error.__cause__ is error
    record = engine.report()["patches"][0]
    assert record["status"] == "failed"
    assert type(owner.spec) is ModuleSpec and not owner.spec._initializing
    assert_clean(engine, module)


def test_guarded_failure_surfaces_at_the_next_boundary(
    engine, fake_package, stub_module
):
    owner = stub_module("guarded_next_owner", engine=engine)
    name = fake_package(
        "guarded_next_bootstrap",
        "import guarded_next_owner as owner\nowner.start()\ndef fn(): return 'base'\n",
    )
    other = fake_package("guarded_next_other", "value = 1\n")

    def factory(old):
        raise RuntimeError("guarded failure")

    engine.register(
        [
            AttrPatch("guarded_next.attr", f"{name}:fn", factory),
            AttrPatch("guarded_next.other", f"{other}:value", lambda old: 2),
        ]
    )

    def start():
        engine.install(eager=False)
        engine.observe_enclosing_import()

    owner.start = start
    module = importlib.import_module(name)
    assert module.fn() == "base"
    with pytest.raises(TrainingMusaAdaptorError) as caught:
        importlib.import_module(other)
    assert "initialization failed earlier" in str(caught.value)
    assert caught.value.__cause__ is engine.saved_error


def test_guarded_completion_lets_control_flow_exceptions_through(
    engine, fake_package, stub_module
):
    owner = stub_module("ctrl_owner", engine=engine)
    name = fake_package(
        "ctrl_bootstrap",
        "import ctrl_owner as owner\nowner.start()\nowner.spec = __spec__\ndef fn(): return 'base'\n",
    )

    def factory(old):
        raise KeyboardInterrupt

    engine.register([AttrPatch("ctrl.attr", f"{name}:fn", factory)])

    def start():
        engine.install(eager=False)
        engine.observe_enclosing_import()

    owner.start = start
    with pytest.raises(KeyboardInterrupt):
        importlib.import_module(name)
    assert engine.saved_error is None
    assert type(owner.spec) is ModuleSpec and not owner.spec._initializing
    assert not engine._watcher._inflight
