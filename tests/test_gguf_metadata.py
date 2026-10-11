"""Version recovery requires real distribution ownership, never a guessed tag."""

import importlib.metadata
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.transformers import gguf_metadata as patch


@pytest.fixture
def metadata(monkeypatch, tmp_path):
    origin = tmp_path / "gguf" / "__init__.py"
    distribution = SimpleNamespace(
        version="0.19.0",
        files=[Path("gguf/__init__.py")],
        locate_file=lambda path: tmp_path / path,
    )
    spec = SimpleNamespace(origin=str(origin))
    lookup = Mock(return_value=distribution)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)
    monkeypatch.setattr(importlib.metadata, "distribution", lookup)
    return spec, distribution, lookup


def test_owned_distribution_recovers_actual_version(metadata):
    original = Mock(return_value=(True, "N/A"))
    assert patch.replace_package_probe(original)("gguf", True) == (True, "0.19.0")
    original.assert_called_once_with("gguf", return_version=True)


@pytest.mark.parametrize(
    "name,requested,result",
    [
        ("other", True, (True, "N/A")),
        ("gguf", False, (True, None)),
        ("gguf", True, (False, "N/A")),
        ("gguf", True, (True, "0.18.0")),
    ],
)
def test_unrelated_or_known_result_preserved(metadata, name, requested, result):
    original = Mock(return_value=result)
    assert patch.replace_package_probe(original)(name, requested) is result
    metadata[2].assert_not_called()


@pytest.mark.parametrize(
    "case", ["shadow", "namespace", "no_record", "missing_distribution"]
)
def test_unknown_ownership_does_not_invent_version(metadata, case):
    spec, distribution, lookup = metadata
    if case == "shadow":
        spec.origin = "/unrelated/gguf.py"
    if case == "namespace":
        spec.origin = None
    if case == "no_record":
        distribution.files = None
    if case == "missing_distribution":
        lookup.side_effect = importlib.metadata.PackageNotFoundError("gguf")
    result = (True, "N/A")
    assert (
        patch.replace_package_probe(Mock(return_value=result))("gguf", True) is result
    )


def test_real_metadata_errors_propagate(metadata):
    metadata[2].side_effect = RuntimeError("metadata failure")
    with pytest.raises(RuntimeError, match="metadata failure"):
        patch.replace_package_probe(Mock(return_value=(True, "N/A")))("gguf", True)


@pytest.mark.parametrize(
    "package,value",
    [("transformers", "5.17.0"), ("gguf", "0.18.0"), ("torch-musa", "2.8.0")],
)
def test_outside_stack_declines_before_factory(
    engine, stub_module, monkeypatch, package, value
):
    from dataclasses import replace

    from training_musa_adaptor._engine import compat as _compat

    versions = {"transformers": "5.16.1", "gguf": "0.19.0", "torch-musa": "2.7.1"}
    versions[package] = value
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    original = object()
    module = stub_module("gguf_probe_gate", probe=original)
    factory = Mock()
    engine.register(
        [replace(patch.PATCHES[0], target="gguf_probe_gate:probe", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped" and "does not match" in record["detail"]
    assert module.probe is original
    factory.assert_not_called()
