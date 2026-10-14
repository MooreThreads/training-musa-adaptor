"""ASR input ownership, lazy generator protocol and native binding guards."""

import functools
import inspect
from dataclasses import replace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.transformers import asr_inputs as patch


def native_metadata(fn):
    # Synthetic native-method contract, not an actual upstream implementation.
    fn.__module__ = "transformers.pipelines.automatic_speech_recognition"
    fn.__qualname__ = "AutomaticSpeechRecognitionPipeline.preprocess"
    return fn


@pytest.fixture
def processor():
    events = []

    @native_metadata
    def native(self, inputs, chunk_length_s=0, stride_length_s=None):
        events.append((inputs, chunk_length_s, stride_length_s))
        try:
            if isinstance(inputs, dict):
                inputs.pop("stride", None)
                audio = inputs.pop("array")
                inputs.pop("sampling_rate")
                if "error" in inputs:
                    raise inputs["error"]
            else:
                audio = inputs
            reply = yield audio, inputs
            return reply
        finally:
            events.append("closed")

    return patch.replace_preprocess(native), events, native


def test_plain_dict_is_reusable_and_shallow(processor):
    wrapped, events, _ = processor
    audio, metadata = object(), object()
    inputs = {
        "array": audio,
        "sampling_rate": 16000,
        "stride": (0, 0),
        "metadata": metadata,
    }
    snapshot = inputs.copy()
    assert inspect.isgeneratorfunction(wrapped)
    for _ in range(2):
        generator = wrapped(None, inputs, 1, 0.2)
        # No validation, copying or original execution before iteration.
        before = len(events)
        assert inputs == snapshot
        value, forwarded = next(generator)
        assert len(events) == before + 1
        assert value is audio and forwarded["metadata"] is metadata
        assert forwarded is not inputs and inputs == snapshot
        with pytest.raises(StopIteration) as result:
            generator.send("return-value")
        assert result.value.value == "return-value"
        assert events[-1] == "closed"
        assert events[-2][1:] == (1, 0.2)


def test_partial_close_and_error_leave_input_intact(processor):
    wrapped, events, _ = processor
    inputs = {"array": object(), "sampling_rate": 16000, "stride": (1, 2)}
    snapshot = inputs.copy()
    generator = wrapped(None, inputs)
    next(generator)
    generator.close()
    assert events[-1] == "closed" and inputs == snapshot
    error = ValueError("bad input")
    inputs["error"] = error
    snapshot = inputs.copy()
    generator = wrapped(None, inputs)
    with pytest.raises(ValueError) as result:
        next(generator)
    assert result.value is error and inputs == snapshot


@pytest.mark.parametrize("inputs", [object(), "audio.wav", [1, 2], (1, 2)])
def test_other_inputs_preserve_identity(processor, inputs):
    wrapped, events, _ = processor
    generator = wrapped(None, inputs)
    assert next(generator)[0] is inputs
    assert events[0][0] is inputs
    generator.close()


def test_dict_subclass_preserves_custom_ownership(processor):
    wrapped, events, _ = processor

    class Custom(dict):
        pass

    inputs = Custom(array=object(), sampling_rate=16000)
    generator = wrapped(None, inputs)
    next(generator)
    assert events[0][0] is inputs and "array" not in inputs
    generator.close()


def test_copy_observes_changes_before_iteration(processor):
    wrapped, _, _ = processor
    inputs = {"array": object(), "sampling_rate": 16000}
    iterator = wrapped(None, inputs)
    replacement = object()
    inputs["array"] = replacement
    assert next(iterator)[0] is replacement
    iterator.close()


def test_custom_preprocessor_is_not_wrapped(processor):
    _, _, native = processor

    @functools.wraps(native)
    def custom(*args, **kwargs):
        yield from native(*args, **kwargs)

    assert patch.replace_preprocess(custom) is None
    assert patch.replace_preprocess(lambda: iter(())) is None


@pytest.mark.parametrize(
    "package,version",
    [
        ("transformers", "5.15.1"),
        ("transformers", "5.20.0"),
        ("torch-musa", "2.7.0"),
        ("torch-musa", "2.10.0"),
    ],
)
def test_version_rejection(engine, stub_module, monkeypatch, package, version):
    from training_musa_adaptor._engine import compat

    versions = {"transformers": "5.16.1", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", lambda name: versions[name])
    target = stub_module("asr_guard", preprocess=object())
    before, factory = target.preprocess, Mock()
    engine.register(
        [replace(patch.PATCHES[0], target="asr_guard:preprocess", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped" and "does not match" in record["detail"]
    assert target.preprocess is before
    factory.assert_not_called()


@pytest.mark.musa
def test_native_preprocess_contract():
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("asr_input_smoke.py"))],
        env=integration_env(),
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"native_preprocess_cases": 8' in result.stdout
