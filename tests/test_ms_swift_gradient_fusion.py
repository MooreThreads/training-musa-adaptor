"""Swift's fused-wgrad probe degrades fusion only when the kernel is absent."""

import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.ms_swift import gradient_fusion as patch

_FUSED_MESSAGE = (
    "fused_weight_gradient_mlp_cuda is not installed, "
    "so gradient accumulation fusion is disabled."
)


class _KernelFinder:
    """Deterministic import resolution for the fused kernel module.

    ``missing`` raises the ModuleNotFoundError a genuinely absent module
    produces; ``broken`` raises a plain ImportError so the probe's
    catch clause is exercised exactly; ``present`` falls through because
    ``kernel_import`` injects the module into ``sys.modules`` first.
    """

    def __init__(self, name, outcome):
        self._name = name
        self._outcome = outcome

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self._name:
            return None
        if self._outcome == "missing":
            raise ModuleNotFoundError(f"No module named {self._name!r}")
        if self._outcome == "broken":
            raise ImportError(f"{self._name} is present but broken")
        return None


@contextmanager
def kernel_import(outcome):
    """Take over how importing the fused kernel resolves for this block."""
    name = patch._FUSED_MODULE
    saved_module = sys.modules.pop(name, None)
    saved_meta_path = sys.meta_path[:]
    if outcome == "present":
        sys.modules[name] = types.ModuleType(name)
    sys.meta_path.insert(0, _KernelFinder(name, outcome))
    try:
        yield
    finally:
        sys.meta_path[:] = saved_meta_path
        sys.modules.pop(name, None)
        if saved_module is not None:
            sys.modules[name] = saved_module


@pytest.fixture(autouse=True)
def _fresh_probe(monkeypatch):
    monkeypatch.setattr(patch, "_probe_result", patch._PROBE_UNSET)
    monkeypatch.delitem(sys.modules, patch._FUSED_MODULE, raising=False)


def make_original(source=None, with_logger=True):
    """A synthetic upstream ``__post_init__`` in a module-like namespace."""
    namespace = {"events": []}
    if with_logger:
        namespace["logger"] = Mock()
    namespace.setdefault(
        "source",
        source or """
def __post_init__(self):
    events.append('original')
""",
    )
    exec(namespace.pop("source"), namespace)
    return namespace, namespace["__post_init__"]


def test_missing_kernel_downgrades_and_warns_like_swift():
    namespace, original = make_original()
    fixed = patch.replace_post_init(original)
    holder = SimpleNamespace(gradient_accumulation_fusion=True)
    with kernel_import("missing"):
        fixed(holder)
    assert namespace["events"] == ["original"]
    assert holder.gradient_accumulation_fusion is False
    namespace["logger"].warning.assert_called_once_with(_FUSED_MESSAGE)


def test_present_kernel_keeps_fusion_and_stays_silent():
    namespace, original = make_original()
    fixed = patch.replace_post_init(original)
    holder = SimpleNamespace(gradient_accumulation_fusion=True)
    with kernel_import("present"):
        fixed(holder)
    assert holder.gradient_accumulation_fusion is True
    namespace["logger"].warning.assert_not_called()


def test_broken_kernel_import_propagates_and_is_not_cached():
    namespace, original = make_original()
    fixed = patch.replace_post_init(original)
    holder = SimpleNamespace(gradient_accumulation_fusion=True)
    with kernel_import("broken"):
        with pytest.raises(ImportError, match="present but broken") as record:
            fixed(holder)
    assert not isinstance(record.value, ModuleNotFoundError)
    assert holder.gradient_accumulation_fusion is True
    namespace["logger"].warning.assert_not_called()
    assert patch._probe_result is patch._PROBE_UNSET
    # The failed attempt must not poison later imports.
    with kernel_import("present"):
        fixed(holder)
    assert holder.gradient_accumulation_fusion is True


def test_explicit_false_never_probes():
    namespace, original = make_original()
    fixed = patch.replace_post_init(original)
    holder = SimpleNamespace(gradient_accumulation_fusion=False)
    fixed(holder)
    assert namespace["events"] == ["original"]
    assert holder.gradient_accumulation_fusion is False
    namespace["logger"].warning.assert_not_called()
    assert patch._probe_result is patch._PROBE_UNSET


def test_drifted_field_absent_is_tolerated():
    namespace, original = make_original()
    fixed = patch.replace_post_init(original)
    holder = SimpleNamespace()  # upstream dropped/renamed the field
    fixed(holder)
    assert namespace["events"] == ["original"]
    assert not hasattr(holder, "gradient_accumulation_fusion")
    namespace["logger"].warning.assert_not_called()


def test_original_failure_propagates_without_downgrade():
    namespace, original = make_original("""
def __post_init__(self):
    events.append('original')
    raise ValueError('argument validation failed')
""")
    fixed = patch.replace_post_init(original)
    holder = SimpleNamespace(gradient_accumulation_fusion=True)
    with kernel_import("missing"):
        with pytest.raises(ValueError, match="argument validation failed"):
            fixed(holder)
    assert holder.gradient_accumulation_fusion is True
    namespace["logger"].warning.assert_not_called()
    assert patch._probe_result is patch._PROBE_UNSET


def test_originals_own_downgrade_is_respected():
    # Swift's apex guard already disabled fusion: no second warning.
    namespace, original = make_original("""
def __post_init__(self):
    events.append('original')
    if self.gradient_accumulation_fusion:
        self.gradient_accumulation_fusion = False
        logger.warning(
            'apex is not installed, '
            'so gradient accumulation fusion is disabled.')
""")
    fixed = patch.replace_post_init(original)
    holder = SimpleNamespace(gradient_accumulation_fusion=True)
    with kernel_import("missing"):
        fixed(holder)
    assert namespace["events"] == ["original"]
    assert holder.gradient_accumulation_fusion is False
    namespace["logger"].warning.assert_called_once_with(
        "apex is not installed, so gradient accumulation fusion is disabled."
    )


def test_missing_logger_falls_back_to_warnings():
    namespace, original = make_original(with_logger=False)
    fixed = patch.replace_post_init(original)
    holder = SimpleNamespace(gradient_accumulation_fusion=True)
    with kernel_import("missing"):
        with pytest.warns(UserWarning, match="gradient accumulation fusion"):
            fixed(holder)
    assert holder.gradient_accumulation_fusion is False


def test_probe_result_is_cached_across_calls():
    with kernel_import("present"):
        assert patch._fused_wgrad_available() is True
    with kernel_import("missing"):
        # Cached: the import state is not consulted a second time.
        assert patch._fused_wgrad_available() is True


def test_wraps_metadata_and_declared_parameters():
    namespace, original = make_original()
    fixed = patch.replace_post_init(original)
    assert fixed.__wrapped__ is original
    assert fixed.__name__ == "__post_init__"
    assert fixed.__qualname__ == original.__qualname__
    code = fixed.__code__
    assert code.co_argcount == 1
    assert code.co_varnames[: code.co_argcount] == ("self",)
    assert code.co_flags & 0x0C == 0  # no *args / **kwargs escape hatch


def test_rejects_extra_arguments_before_original():
    namespace, original = make_original()
    fixed = patch.replace_post_init(original)
    holder = SimpleNamespace(gradient_accumulation_fusion=False)
    with pytest.raises(TypeError):
        fixed(holder, None)
    with pytest.raises(TypeError):
        fixed(holder, unknown=True)
    assert namespace["events"] == []


def test_dataclass_resolves_wrapped_post_init_dynamically():
    # The dataclass-generated __init__ looks up __post_init__ on the class
    # at instantiation time, which is why the class-attribute replacement
    # needs no rebinding of importers.
    namespace = {
        "dataclass": dataclass,
        "logger": Mock(),
        "events": [],
    }
    exec(
        """
@dataclass
class MegatronArguments:
    gradient_accumulation_fusion: bool = True

    def __post_init__(self):
        events.append('original')
""",
        namespace,
    )
    arguments = namespace["MegatronArguments"]
    arguments.__post_init__ = patch.replace_post_init(arguments.__post_init__)
    with kernel_import("missing"):
        instance = arguments()
    assert instance.gradient_accumulation_fusion is False
    assert namespace["events"] == ["original"]
    namespace["logger"].warning.assert_called_once_with(_FUSED_MESSAGE)


@pytest.mark.parametrize(
    "distribution,version,allowed",
    [
        ("ms-swift", "3.12.6", False),
        ("ms-swift", "4.0.0", True),
        ("ms-swift", "4.5.3", True),
        ("ms-swift", "4.6.0", True),
        ("ms-swift", "4.6.1", True),
        ("ms-swift", "4.7.0", False),
        ("ms-swift", "4.0.0rc0", False),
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
        def __post_init__(self):
            pass

    original = MegatronArguments.__post_init__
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
    bound = module.MegatronArguments.__post_init__
    if allowed:
        assert bound is not original and bound.__wrapped__ is original
    else:
        assert bound is original
    engine.uninstall()
    assert module.MegatronArguments.__post_init__ is original
