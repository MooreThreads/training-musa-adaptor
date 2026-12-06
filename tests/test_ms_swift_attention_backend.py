"""Swift's flash attention fallback degrades only on sub-sm80 MUSA devices."""

import enum
from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.ms_swift import attention_backend as patch


class _AttnBackend(enum.Enum):
    flash = "flash"
    fused = "fused"
    unfused = "unfused"
    local = "local"
    auto = "auto"


class _NoUnfusedBackend(enum.Enum):
    flash = "flash"
    fused = "fused"


_FALLBACK_MESSAGE = (
    "attention backend flash is not available on this device "
    "(compute capability (3, 1) < (8, 0); "
    "Transformer Engine rejects every flash variant), "
    "so the attention backend falls back to unfused."
)


@pytest.fixture(autouse=True)
def _fresh_probe(monkeypatch):
    monkeypatch.setattr(patch, "_cached_capability", patch._CAP_UNSET)


@pytest.fixture
def fake_device(monkeypatch):
    """Direct what the torch device-properties probe reports."""

    def set_caps(major, minor, *, musa=True, error=None):
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0, raising=False)
        if error is not None:

            def _boom(*args, **kwargs):
                raise error

            monkeypatch.setattr(
                torch.cuda, "get_device_properties", _boom, raising=False
            )
        else:
            monkeypatch.setattr(
                torch.cuda,
                "get_device_properties",
                lambda index: SimpleNamespace(major=major, minor=minor),
                raising=False,
            )
        if musa:
            monkeypatch.setattr(torch.version, "musa", "2.13.0", raising=False)
        else:
            monkeypatch.delattr(torch.version, "musa", raising=False)

    return set_caps


def make_original(source=None, with_logger=True, backend_enum=_AttnBackend):
    """A synthetic upstream ``_init_attention_backend`` in a module namespace."""
    namespace = {"events": []}
    if with_logger:
        namespace["logger"] = Mock()
    namespace["AttnBackend"] = backend_enum
    namespace.setdefault(
        "source",
        source or """
def _init_attention_backend(self):
    events.append('original')
    self.attention_backend = AttnBackend[self.attention_backend]
""",
    )
    exec(namespace.pop("source"), namespace)
    return namespace, namespace["_init_attention_backend"]


def test_musa_below_sm80_flash_downgrades_to_unfused_and_warns(fake_device):
    fake_device(3, 1)
    namespace, original = make_original()
    fixed = patch.replace_init_attention_backend(original)
    holder = SimpleNamespace(attention_backend="flash")
    fixed(holder)
    assert namespace["events"] == ["original"]
    assert holder.attention_backend is namespace["AttnBackend"].unfused
    namespace["logger"].warning.assert_called_once_with(_FALLBACK_MESSAGE)


def test_musa_sm80_boundary_keeps_flash(fake_device):
    # FA2's gate is >= (8, 0): the boundary device keeps flash.
    fake_device(8, 0)
    namespace, original = make_original()
    fixed = patch.replace_init_attention_backend(original)
    holder = SimpleNamespace(attention_backend="flash")
    fixed(holder)
    assert holder.attention_backend is namespace["AttnBackend"].flash
    namespace["logger"].warning.assert_not_called()


def test_musa_sm90_keeps_flash(fake_device):
    fake_device(9, 0)
    namespace, original = make_original()
    fixed = patch.replace_init_attention_backend(original)
    holder = SimpleNamespace(attention_backend="flash")
    fixed(holder)
    assert holder.attention_backend is namespace["AttnBackend"].flash
    namespace["logger"].warning.assert_not_called()


@pytest.mark.parametrize("backend", ["fused", "unfused", "local", "auto"])
def test_musa_below_sm80_non_flash_backends_untouched(fake_device, backend):
    # Only the flash default is re-degraded; explicit choices stay as asked.
    fake_device(3, 1)
    namespace, original = make_original()
    fixed = patch.replace_init_attention_backend(original)
    holder = SimpleNamespace(attention_backend=backend)
    fixed(holder)
    assert holder.attention_backend is namespace["AttnBackend"][backend]
    namespace["logger"].warning.assert_not_called()


def test_non_musa_build_keeps_flash(fake_device):
    fake_device(3, 1, musa=False)
    namespace, original = make_original()
    fixed = patch.replace_init_attention_backend(original)
    holder = SimpleNamespace(attention_backend="flash")
    fixed(holder)
    assert holder.attention_backend is namespace["AttnBackend"].flash
    namespace["logger"].warning.assert_not_called()


def test_no_visible_device_keeps_flash(fake_device):
    # CPU-only argument contexts never authorise a downgrade.
    fake_device(3, 1, error=RuntimeError("Found no NVIDIA driver"))
    namespace, original = make_original()
    fixed = patch.replace_init_attention_backend(original)
    holder = SimpleNamespace(attention_backend="flash")
    fixed(holder)
    assert holder.attention_backend is namespace["AttnBackend"].flash
    namespace["logger"].warning.assert_not_called()
    assert patch._cached_capability is None


def test_flash_n_force_failure_propagates(fake_device):
    # 'flash_N' is Swift's explicit force path: its own metadata probe raises
    # and the wrapper must pass that failure through untouched.
    fake_device(3, 1)
    namespace, original = make_original("""
def _init_attention_backend(self):
    events.append('original')
    raise ValueError('flash-attn v2 is not installed.')
""")
    fixed = patch.replace_init_attention_backend(original)
    holder = SimpleNamespace(attention_backend="flash2")
    with pytest.raises(ValueError, match="flash-attn v2"):
        fixed(holder)
    assert holder.attention_backend == "flash2"
    namespace["logger"].warning.assert_not_called()


def test_original_failure_propagates_without_downgrade(fake_device):
    fake_device(3, 1)
    namespace, original = make_original("""
def _init_attention_backend(self):
    events.append('original')
    raise ValueError('argument validation failed')
""")
    fixed = patch.replace_init_attention_backend(original)
    holder = SimpleNamespace(attention_backend="flash")
    with pytest.raises(ValueError, match="argument validation failed"):
        fixed(holder)
    assert holder.attention_backend == "flash"
    namespace["logger"].warning.assert_not_called()


def test_drifted_enum_without_unfused_keeps_flash(fake_device):
    # An enum drift that renamed/removed the unfused member must not crash
    # argument parsing; the requested backend stays as resolved.
    fake_device(3, 1)
    namespace, original = make_original(backend_enum=_NoUnfusedBackend)
    fixed = patch.replace_init_attention_backend(original)
    holder = SimpleNamespace(attention_backend="flash")
    fixed(holder)
    assert holder.attention_backend is namespace["AttnBackend"].flash
    namespace["logger"].warning.assert_not_called()


def test_drifted_str_backend_untouched(fake_device):
    # If upstream stopped resolving the enum (value stays a plain str), the
    # wrapper leaves it alone instead of guessing.
    fake_device(3, 1)
    namespace, original = make_original("""
def _init_attention_backend(self):
    events.append('original')
""")
    fixed = patch.replace_init_attention_backend(original)
    holder = SimpleNamespace(attention_backend="flash")
    fixed(holder)
    assert holder.attention_backend == "flash"
    namespace["logger"].warning.assert_not_called()


def test_missing_logger_falls_back_to_warnings(fake_device):
    fake_device(3, 1)
    namespace, original = make_original(with_logger=False)
    fixed = patch.replace_init_attention_backend(original)
    holder = SimpleNamespace(attention_backend="flash")
    with pytest.warns(UserWarning, match="attention backend"):
        fixed(holder)
    assert holder.attention_backend is namespace["AttnBackend"].unfused


def test_capability_probe_cached_across_calls(fake_device):
    fake_device(3, 1)
    assert patch._device_capability() == (3, 1)
    fake_device(9, 0)  # device state changed; the cached probe wins
    assert patch._device_capability() == (3, 1)


def test_wraps_metadata_and_declared_parameters():
    namespace, original = make_original()
    fixed = patch.replace_init_attention_backend(original)
    assert fixed.__wrapped__ is original
    assert fixed.__name__ == "_init_attention_backend"
    assert fixed.__qualname__ == original.__qualname__
    code = fixed.__code__
    assert code.co_argcount == 1
    assert code.co_varnames[: code.co_argcount] == ("self",)
    assert code.co_flags & 0x0C == 0  # no *args / **kwargs escape hatch


def test_rejects_extra_arguments_before_original():
    namespace, original = make_original()
    fixed = patch.replace_init_attention_backend(original)
    holder = SimpleNamespace(attention_backend="unfused")
    with pytest.raises(TypeError):
        fixed(holder, None)
    with pytest.raises(TypeError):
        fixed(holder, unknown=True)
    assert namespace["events"] == []


def test_dataclass_resolves_wrapped_method_dynamically(fake_device):
    # __post_init__ looks up self._init_attention_backend on the class at
    # instantiation time, so a class-attribute replacement suffices without
    # rebinding importers — the same property the live patch relies on.
    fake_device(3, 1)
    namespace = {
        "dataclass": dataclass,
        "AttnBackend": _AttnBackend,
        "logger": Mock(),
        "events": [],
    }
    exec(
        """
@dataclass
class MegatronArguments:
    attention_backend: str = 'flash'

    def __post_init__(self):
        events.append('post_init')
        self._init_attention_backend()

    def _init_attention_backend(self):
        events.append('original')
        self.attention_backend = AttnBackend[self.attention_backend]
""",
        namespace,
    )
    arguments = namespace["MegatronArguments"]
    arguments._init_attention_backend = patch.replace_init_attention_backend(
        arguments._init_attention_backend
    )
    instance = arguments()
    assert instance.attention_backend is _AttnBackend.unfused
    assert namespace["events"] == ["post_init", "original"]
    namespace["logger"].warning.assert_called_once_with(_FALLBACK_MESSAGE)


@pytest.mark.parametrize(
    "distribution,version,allowed",
    [
        ("ms-swift", "3.12.6", False),
        ("ms-swift", "4.2.0", False),
        ("ms-swift", "4.2.9", False),
        ("ms-swift", "4.3.0", True),
        ("ms-swift", "4.5.3", True),
        ("ms-swift", "4.6.1", True),
        ("ms-swift", "4.7.0", False),
        ("ms-swift", "4.3.0rc0", False),
        ("ms-swift", "4.6.0rc1", True),
        ("ms-swift", "4.5.3+musa", True),
        ("torch", "2.8.0", True),
        ("torch", "3.1.0", True),
        ("torch-musa", "2.7.1", True),
    ],
)
def test_registration_gate_and_reversible_bindings(
    engine, stub_module, monkeypatch, distribution, version, allowed
):
    from training_musa_adaptor._engine import compat

    class MegatronArguments:
        def _init_attention_backend(self):
            pass

    original = MegatronArguments._init_attention_backend
    module = stub_module(
        "swift_megatron_args_gate", MegatronArguments=MegatronArguments
    )
    versions = {
        "ms-swift": "4.5.3",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
    }
    versions[distribution] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    engine.register(
        [
            replace(
                p,
                target=p.target.replace(
                    "swift.megatron.arguments.megatron_args",
                    "swift_megatron_args_gate",
                ),
                rebind_prefixes=(),
            )
            for p in patch.PATCHES
        ]
    )
    engine.install()
    records = engine.report()["patches"]
    assert [r["status"] for r in records] == ["applied" if allowed else "skipped"]
    if not allowed:
        assert all("does not match" in r["detail"] for r in records)
    bound = module.MegatronArguments._init_attention_backend
    if allowed:
        assert bound is not original and bound.__wrapped__ is original
    else:
        assert bound is original
    engine.uninstall()
    assert module.MegatronArguments._init_attention_backend is original
