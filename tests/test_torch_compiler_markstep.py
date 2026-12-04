"""Step the musagraph generation counter from the public cudagraph mark step."""

import builtins
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.torch import inductor as patch

MARKSTEP_PATCH = next(
    item for item in patch.PATCHES if item.id == "torch.compiler.musagraph-mark-step"
)


@pytest.fixture
def fingerprint(monkeypatch):
    """Bypass the source probe: stub modules have no readable source."""
    monkeypatch.setattr(patch.compat, "module_source_contains", lambda *a, **k: True)


@pytest.fixture
def musagraph_stub(stub_module):
    """Synthetic musagraph tree manager with an observable step counter."""
    counter = {"value": 0}

    def mark_step_begin():
        counter["value"] -= 1

    trees = stub_module(
        "torch_musa._inductor.musagraph_trees",
        mark_step_begin=mark_step_begin,
    )
    stub_module("torch_musa._inductor")
    stub_module("torch_musa")
    trees.counter = counter
    return trees


def test_wrapper_steps_both_counters(fingerprint, musagraph_stub):
    original = Mock(return_value=None)
    wrapper = patch.replace_cudagraph_mark_step_begin(original)
    assert wrapper() is None
    original.assert_called_once_with()
    assert musagraph_stub.counter["value"] == -1
    wrapper()
    original.assert_called_with()
    assert musagraph_stub.counter["value"] == -2


def test_original_error_propagates_without_musagraph_step(fingerprint, musagraph_stub):
    error = RuntimeError("native mark step")
    wrapper = patch.replace_cudagraph_mark_step_begin(Mock(side_effect=error))
    with pytest.raises(RuntimeError) as caught:
        wrapper()
    assert caught.value is error
    assert musagraph_stub.counter["value"] == 0


def test_musagraph_step_error_propagates(fingerprint, musagraph_stub):
    original = Mock(return_value=None)

    def boom():
        raise RuntimeError("musagraph step")

    musagraph_stub.mark_step_begin = boom
    wrapper = patch.replace_cudagraph_mark_step_begin(original)
    with pytest.raises(RuntimeError, match="musagraph step"):
        wrapper()
    original.assert_called_once_with()
    assert musagraph_stub.counter["value"] == 0


def test_wrapper_signature_is_argumentless(fingerprint, musagraph_stub):
    wrapper = patch.replace_cudagraph_mark_step_begin(Mock(return_value=None))
    code = wrapper.__code__
    assert code.co_argcount == 0
    assert code.co_varnames[: code.co_argcount] == ()


@pytest.mark.parametrize("probe", [False, None])
@pytest.mark.parametrize(
    "module_name",
    ["torch.compiler", "torch_musa._inductor.musagraph_trees"],
)
def test_source_probe_declines(monkeypatch, probe, module_name):
    def fake(name, *markers):
        return True if name != module_name else probe

    monkeypatch.setattr(patch.compat, "module_source_contains", fake)
    assert patch.replace_cudagraph_mark_step_begin(Mock()) is None


def test_source_probe_error_is_not_swallowed(monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("unreadable source")

    monkeypatch.setattr(patch.compat, "module_source_contains", boom)
    with pytest.raises(OSError, match="unreadable source"):
        patch.replace_cudagraph_mark_step_begin(Mock())


def test_musagraph_handle_missing_raises(fingerprint, stub_module):
    # A damaged torch_musa install must fail loudly, not silently decline;
    # the handle resolves on first call, so the failure surfaces there.
    stub_module("torch_musa._inductor.musagraph_trees")
    stub_module("torch_musa._inductor")
    stub_module("torch_musa")
    wrapper = patch.replace_cudagraph_mark_step_begin(Mock())
    with pytest.raises(ImportError):
        wrapper()


def test_factory_does_not_import_torch_musa(fingerprint, monkeypatch):
    # Applying at the torch.compiler import boundary runs while torch is
    # still partially initialized; importing torch_musa there crashes on
    # torch_musa's own module-scope torch.compiler access.  The factory
    # must resolve the musagraph handle lazily on the first call instead.
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == "torch_musa" or name.startswith("torch_musa."):
            raise AssertionError("factory must not import torch_musa")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    assert patch.replace_cudagraph_mark_step_begin(Mock()) is not None


def test_engine_apply_and_restore(engine, stub_module, fingerprint, musagraph_stub):
    def native_mark_step():
        return None

    module = stub_module("torch.compiler", cudagraph_mark_step_begin=native_mark_step)
    engine.register([MARKSTEP_PATCH])
    engine.install()
    assert module.cudagraph_mark_step_begin is not native_mark_step
    module.cudagraph_mark_step_begin()
    assert musagraph_stub.counter["value"] == -1

    engine.uninstall()
    assert module.cudagraph_mark_step_begin is native_mark_step
    module.cudagraph_mark_step_begin()
    assert musagraph_stub.counter["value"] == -1


@pytest.mark.parametrize(
    "version,allowed",
    [
        ("2.12.9", False),
        ("2.13.0", True),
        ("2.13.0.post1+ea6d1ac", True),
        ("2.13.5", True),
        ("2.14.0", False),
        ("3.0.0", False),
    ],
)
def test_version_gate(
    engine, stub_module, monkeypatch, fingerprint, musagraph_stub, version, allowed
):
    versions = {"torch-musa": version}
    monkeypatch.setattr(patch.compat, "distribution_version", versions.get)
    native = Mock(side_effect=AssertionError("unreachable"))
    module = stub_module("torch.compiler", cudagraph_mark_step_begin=native)
    engine.register([MARKSTEP_PATCH])
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied"
        assert module.cudagraph_mark_step_begin is not native
    else:
        assert record["status"] == "skipped"
        assert "does not match" in record["detail"]
        assert module.cudagraph_mark_step_begin is native
    native.assert_not_called()
