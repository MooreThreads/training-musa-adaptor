"""Integer image normalization values retain strict validation elsewhere."""

from types import SimpleNamespace

import pytest

from training_musa_adaptor.patches.transformers import image_numeric as patch


@pytest.mark.parametrize(
    "value,expected",
    [
        (0, 0.0),
        (1, 1.0),
        ([0, 1, 2], [0.0, 1.0, 2.0]),
        ((0, 1.0), (0.0, 1.0)),
        (2**53, float(2**53)),
    ],
)
def test_exact_numeric_conversion(value, expected):
    result = patch._float_values(value)
    assert result == expected
    if type(value) in (list, tuple):
        assert result is not value
        assert all(type(x) is float for x in result)
    else:
        assert type(result) is float


@pytest.mark.parametrize(
    "value",
    [True, [False, 1], [0, "1"], 2**53 + 1, [2**53 + 1], [], [0.0, 1.0], None],
)
def test_other_values_preserve_identity(value):
    assert patch._float_values(value) is value


def test_schema_ownership_and_error_propagation(monkeypatch):
    schema = object()
    calls = []
    error = ValueError("native validation")

    def original(self, images, *args, **kwargs):
        calls.append((images, args, kwargs))
        raise error

    # Synthetic native-method contract for the factory test.
    original.__module__ = "transformers.image_processing_utils"
    original.__qualname__ = "BaseImageProcessor.preprocess"
    monkeypatch.setitem(original.__globals__, "ImagesKwargs", schema)
    wrapper = patch.replace_preprocess(original)
    mean = [0, 0, 0]
    kwargs = {"image_mean": mean, "other": object()}
    for selected in (schema, object()):
        with pytest.raises(ValueError) as caught:
            wrapper(SimpleNamespace(valid_kwargs=selected), "image", 7, **kwargs)
        assert caught.value is error
        assert calls[-1][1] == (7,)
        assert calls[-1][2]["other"] is kwargs["other"]
        assert (calls[-1][2]["image_mean"] is mean) == (selected is not schema)
    assert mean == [0, 0, 0] and all(type(x) is int for x in mean)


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
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat

    versions = {"transformers": "5.16.1", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", lambda name: versions[name])
    target = stub_module("image_gate", preprocess=object())
    before = target.preprocess
    factory = Mock()
    engine.register(
        [replace(patch.PATCHES[0], target="image_gate:preprocess", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped" and "does not match" in record["detail"]
    assert target.preprocess is before
    factory.assert_not_called()


@pytest.mark.musa
def test_real_normalization():
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("image_numeric_smoke.py"))],
        env=integration_env(),
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"exact_cases": 6' in result.stdout


def test_preexisting_wrapper_keeps_preprocessing_ownership(monkeypatch):
    import functools

    def native(self, images, *args, **kwargs):
        return kwargs

    native.__module__ = "transformers.image_processing_utils"
    native.__qualname__ = "BaseImageProcessor.preprocess"
    monkeypatch.setitem(native.__globals__, "ImagesKwargs", object())

    @functools.wraps(native)
    def custom(self, images, *args, **kwargs):
        assert type(kwargs["image_mean"][0]) is int
        return native(self, images, *args, **kwargs)

    assert patch.replace_preprocess(custom) is None


def test_non_native_preprocessor_declines():
    assert patch.replace_preprocess(object()) is None
    assert patch.replace_preprocess(lambda *args, **kwargs: None) is None
