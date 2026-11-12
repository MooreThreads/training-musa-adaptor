"""SeedableRandomSampler wrapper: gate bounds, CPU-generator fix and passthrough."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.accelerate import data_loader as patch

PATCH_ID = "accelerate.seedable-random-sampler.cpu-generator-musa"


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("accelerate", "1.11.0", False),
        ("accelerate", "1.12.0", True),
        ("accelerate", "1.12.0+local", True),
        ("accelerate", "1.13.0", True),
        ("accelerate", "1.14.0", True),
        ("accelerate", "1.15.0", True),
        ("accelerate", "1.16.0", False),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0", True),
        ("torch-musa", "2.9.0.post1+08d66e7", True),
        ("torch-musa", "2.9.1", False),
        ("torch-musa", "2.11.0.post2", False),
    ],
)
def test_gate(engine, stub_module, monkeypatch, package, version, allowed):
    versions = {"accelerate": "1.12.0", "torch-musa": "2.9.0.post1"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    target = stub_module("srs_gate", probe=object())
    old, new = target.probe, object()
    factory = Mock(return_value=new)
    spec = next(p for p in patch.PATCHES if p.id == PATCH_ID)
    engine.register([replace(spec, target="srs_gate:probe", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.probe is new
        factory.assert_called_once_with(old)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.probe is old
        factory.assert_not_called()


def _factory(monkeypatch):
    monkeypatch.setattr(
        _compat,
        "distribution_version",
        lambda name: "2.9.0.post1" if name == "torch-musa" else None,
    )
    return patch.replace_seedable_random_sampler_iter


class _SamplerStub:
    """Minimal SeedableRandomSampler surface the wrapper reads."""

    def __init__(self, generator=None, initial_seed=1234, epoch=0):
        self.generator = generator
        self.initial_seed = initial_seed
        self.epoch = epoch


def _recording_original(seen):
    def __iter__(self):
        seen.append(self.generator)
        if self.generator is not None:
            yield from torch.randperm(8, generator=self.generator).tolist()

    return __iter__


def _default_device(monkeypatch, device):
    monkeypatch.setattr(torch, "get_default_device", lambda: device)


def test_factory_declines_without_torch_musa(monkeypatch):
    monkeypatch.setattr(_compat, "distribution_version", lambda name: None)
    assert patch.replace_seedable_random_sampler_iter(Mock()) is None


def test_musa_default_device_gets_a_cpu_generator(monkeypatch):
    seen = []
    wrapped = _factory(monkeypatch)(_recording_original(seen))
    _default_device(monkeypatch, SimpleNamespace(type="musa"))
    sampler = _SamplerStub()
    assert (
        list(wrapped(sampler))
        == torch.randperm(8, generator=torch.Generator().manual_seed(1234)).tolist()
    )
    generator = sampler.generator
    assert type(generator) is torch.Generator and generator.device.type == "cpu"
    assert generator.initial_seed() == 1234
    assert seen == [generator]


def test_sequence_matches_an_explicit_cpu_reference(monkeypatch):
    """The wrapper's CPU stream equals the unpatched CPU path, epoch included."""

    def upstream_like(self):
        # accelerate 1.12 __iter__: keep an existing generator, reseed per
        # epoch, then iterate.
        self.generator.manual_seed(self.epoch + self.initial_seed)
        yield from torch.randperm(8, generator=self.generator).tolist()

    wrapped = _factory(monkeypatch)(upstream_like)
    _default_device(monkeypatch, SimpleNamespace(type="musa"))
    patched = _SamplerStub(epoch=2)
    result = list(wrapped(patched))

    reference = _SamplerStub(
        generator=torch.Generator(device="cpu").manual_seed(1234), epoch=2
    )
    assert result == list(upstream_like(reference))
    assert patched.epoch == 2  # epoch bookkeeping stays with the original


@pytest.mark.parametrize("device", [SimpleNamespace(type="cpu"), "cpu"])
def test_non_musa_default_device_passes_through(monkeypatch, device):
    seen = []
    wrapped = _factory(monkeypatch)(_recording_original(seen))
    _default_device(monkeypatch, device)
    sampler = _SamplerStub()
    assert list(wrapped(sampler)) == []
    assert sampler.generator is None and seen == [None]


def test_existing_generator_is_never_replaced(monkeypatch):
    seen = []
    wrapped = _factory(monkeypatch)(_recording_original(seen))
    _default_device(monkeypatch, SimpleNamespace(type="musa"))
    generator = torch.Generator(device="cpu").manual_seed(7)
    sampler = _SamplerStub(generator=generator)
    assert (
        list(wrapped(sampler))
        == torch.randperm(8, generator=torch.Generator().manual_seed(7)).tolist()
    )
    assert sampler.generator is generator and seen == [generator]


def test_torch_without_get_default_device_passes_through(monkeypatch):
    seen = []
    wrapped = _factory(monkeypatch)(_recording_original(seen))
    monkeypatch.delattr(torch, "get_default_device")
    sampler = _SamplerStub()
    assert list(wrapped(sampler)) == []
    assert sampler.generator is None and seen == [None]


def test_real_musa_factory_keeps_native_generator_creation(monkeypatch):
    seen = []
    wrapped = _factory(monkeypatch)(_recording_original(seen))
    _default_device(monkeypatch, SimpleNamespace(type="musa"))
    fake = lambda *a, **k: SimpleNamespace(device=SimpleNamespace(type="musa"))
    monkeypatch.setattr(torch, "randperm", fake)
    monkeypatch.setattr(torch, "randint", fake)
    sampler = _SamplerStub()
    assert list(wrapped(sampler)) == []
    assert sampler.generator is None and seen == [None]


def test_factory_probe_preserves_continuous_cpu_generator(monkeypatch):
    """The exact factory probe is only used while the generator is missing."""
    seen = []

    def upstream_like(self):
        self.generator.manual_seed(self.epoch + self.initial_seed)
        values = list(torch.randperm(8, generator=self.generator))
        self.epoch += 1
        seen.append(self.generator)
        yield from values

    wrapped = _factory(monkeypatch)(upstream_like)
    _default_device(monkeypatch, SimpleNamespace(type="musa"))
    sampler = _SamplerStub(epoch=0)
    first, second = list(wrapped(sampler)), list(wrapped(sampler))
    assert seen[0] is seen[1] is sampler.generator
    reference = _SamplerStub(
        generator=torch.Generator(device="cpu").manual_seed(1234), epoch=0
    )
    expected = [list(upstream_like(reference)), list(upstream_like(reference))]
    assert [first, second] == expected


@pytest.mark.musa
def test_real_sampler_factory_and_generator_contracts():
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if _compat.distribution_version("torch-musa") is None:
        pytest.skip("torch_musa unavailable")
    spec = next(item for item in patch.PATCHES if item.id == PATCH_ID)
    if any(_compat.check_version_gate(gate)[0] for gate in spec.version_gates):
        pytest.skip("installed stack outside sampler variant gates")
    script = Path(__file__).with_name("sampler_device_smoke.py")
    for mode in ("native", "torch", "accelerate", "both", "vendor_hook"):
        result = subprocess.run(
            [sys.executable, str(script), mode],
            env=integration_env({"TRAINING_MUSA_ADAPTOR_AUTOLOAD": "0"}),
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode == 77:
            pytest.skip("no MUSA device")
        assert result.returncode == 0, result.stdout + result.stderr
        assert '"status": "PASS"' in result.stdout


@pytest.mark.musa
def test_real_distribution_metadata_gate():
    """The production metadata spelling and gate must agree without stubs."""
    from importlib.metadata import version

    if _compat.distribution_version("torch-musa") is None:
        pytest.skip("torch_musa unavailable")
    assert version("torch-musa") == version("torch_musa")
    blocked, detail = _compat.check_version_gate("torch_musa >=2.9.0,<2.9.1")
    if blocked:
        pytest.skip(detail)
    assert not blocked, detail
