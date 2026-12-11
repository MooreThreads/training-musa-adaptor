"""Boolean-key sorting contract: same permutation, nothing else touched."""

from __future__ import annotations

import pytest

from training_musa_adaptor.patches.torch import sort as _sort

torch = pytest.importorskip("torch")


def _argsort(original):
    return _sort._argsort_via_uint8(original)


def _sort_fn(original):
    return _sort._sort_via_uint8(original)


@pytest.fixture
def on_musa(monkeypatch):
    """Treat the CPU tensors under test as living on the MUSA device."""
    monkeypatch.setattr(_sort, "_on_musa", lambda tensor: True)


def test_bool_keys_are_sorted_as_uint8(on_musa):
    seen = {}

    def original(input, *args, **kwargs):
        seen.update(dtype=input.dtype, kwargs=kwargs)
        return torch.argsort(input, *args, **kwargs)

    wrapped = _argsort(original)
    keys = torch.tensor([[False, True, False, True]])

    indices = wrapped(keys, dim=-1, descending=True, stable=True)

    assert seen["dtype"] is torch.uint8, "the uint8 view keeps False<True ordering"
    assert seen["kwargs"] == {"dim": -1, "descending": True, "stable": True}
    assert indices.tolist() == [[1, 3, 0, 2]], "stable descending permutation preserved"


def test_the_permutation_matches_the_native_bool_sort(on_musa):
    torch.manual_seed(7)
    keys = torch.randint(0, 2, (4, 64)).bool()
    wrapped = _argsort(torch.argsort)

    for descending, stable in ((True, True), (False, True), (True, False)):
        expected = torch.argsort(keys, dim=-1, descending=descending, stable=stable)
        got = wrapped(keys, dim=-1, descending=descending, stable=stable)
        if stable:
            assert torch.equal(got, expected)
        else:
            assert torch.equal(keys.gather(-1, got), keys.gather(-1, expected))


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.uint8])
def test_other_dtypes_reach_the_original_untouched(dtype, on_musa):
    def original(input, *args, **kwargs):
        assert input.dtype is dtype, "no conversion for dtypes the kernel serves"
        return "untouched"

    wrapped = _argsort(original)
    assert wrapped(torch.zeros(4, dtype=dtype)) == "untouched"


def test_bool_keys_off_the_musa_device_are_untouched(monkeypatch):
    monkeypatch.setattr(_sort, "_on_musa", lambda tensor: False)

    def original(input, *args, **kwargs):
        assert input.dtype is torch.bool, "only the MUSA kernel is missing"
        return "untouched"

    wrapped = _argsort(original)
    assert wrapped(torch.zeros(4, dtype=torch.bool)) == "untouched"


def test_non_tensor_inputs_are_passed_through():
    wrapped = _argsort(lambda input, *a, **k: ("sorted", input))
    assert wrapped([3, 1, 2]) == ("sorted", [3, 1, 2])


def test_sort_casts_its_values_back_to_bool(on_musa):
    wrapped = _sort_fn(torch.sort)
    keys = torch.tensor([False, True, True, False])

    values, indices = wrapped(keys, descending=True, stable=True)

    assert values.dtype is torch.bool
    assert values.tolist() == [True, True, False, False]
    assert indices.tolist() == [1, 2, 0, 3]


def test_the_hook_owns_all_four_spellings_and_undoes_them(monkeypatch):
    """torch is imported before activation, so this is a hook, not an AttrPatch."""
    import sys

    fake_torch = type(sys)("torch")
    fake_torch.musa = type("M", (), {"is_available": staticmethod(lambda: True)})()
    fake_torch.Tensor = type("Tensor", (), {})
    originals = {}
    for owner in (fake_torch, fake_torch.Tensor):
        for name in ("argsort", "sort"):
            originals[(id(owner), name)] = lambda *a, **k: "original"
            setattr(owner, name, originals[(id(owner), name)])
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(_sort, "_owned", {})
    monkeypatch.setattr(_sort, "musa_available", lambda: True)

    assert _sort._install_bool_sort() is None
    assert len(_sort._owned) == 4, "both ops in both spellings"
    for owner in (fake_torch, fake_torch.Tensor):
        for name in ("argsort", "sort"):
            assert getattr(owner, name) is not originals[(id(owner), name)]

    _sort._uninstall_bool_sort()
    for owner in (fake_torch, fake_torch.Tensor):
        for name in ("argsort", "sort"):
            assert getattr(owner, name) is originals[(id(owner), name)]
    assert _sort._owned == {}


def test_the_hook_declines_without_a_live_musa_device(monkeypatch):
    import sys

    fake_torch = type(sys)("torch")
    fake_torch.musa = type("M", (), {"is_available": staticmethod(lambda: False)})()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(_sort, "_owned", {})
    monkeypatch.setattr(_sort, "musa_available", lambda: False)

    assert _sort._install_bool_sort() is False
    assert _sort._owned == {}


def test_undo_keeps_a_later_owners_binding(monkeypatch):
    import sys

    fake_torch = type(sys)("torch")
    fake_torch.musa = type("M", (), {"is_available": staticmethod(lambda: True)})()
    fake_torch.Tensor = type("Tensor", (), {})
    for owner in (fake_torch, fake_torch.Tensor):
        for name in ("argsort", "sort"):
            setattr(owner, name, lambda *a, **k: "original")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(_sort, "_owned", {})
    monkeypatch.setattr(_sort, "musa_available", lambda: True)
    _sort._install_bool_sort()

    later = lambda *a, **k: "later"  # noqa: E731 - a third party replaced it afterwards
    fake_torch.argsort = later

    _sort._uninstall_bool_sort()

    assert fake_torch.argsort is later
    assert _sort._owned == {}


def test_second_boundary_declines_once_the_first_owns(monkeypatch):
    import sys

    fake_torch = type(sys)("torch")
    fake_torch.Tensor = type("Tensor", (), {})
    for owner in (fake_torch, fake_torch.Tensor):
        for name in ("argsort", "sort"):
            setattr(owner, name, lambda *a, **k: "original")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(_sort, "_owned", {})
    monkeypatch.setattr(_sort, "musa_available", lambda: True)
    early, late = _sort.PATCHES

    assert early.run() is None
    assert late.run() is False, "the late boundary never stacks a second wrapper"
    early.undo()
    assert fake_torch.argsort() == "original"


def test_hooks_use_real_megatron_boundaries_and_checked_gates():
    from packaging.specifiers import SpecifierSet

    ids = {p.id: p for p in _sort.PATCHES}
    assert ids["torch.sort.bool-keys"].trigger == "megatron.core"
    assert (
        ids["torch.sort.bool-keys.megatron-late-boundary"].trigger
        == "megatron.core.parallel_state"
    )
    for patch in _sort.PATCHES:
        assert patch.undo is not None
        assert (
            patch.rationale and patch.strategy and patch.upstream and patch.remove_when
        )
        core, musa = patch.version_gates
        core_spec = SpecifierSet(core.split(" ", 1)[1], prereleases=True)
        # core_v0.16.1 argsorts an int8 copy; the boolean argsort starts in 0.17.
        # <0.21 keeps out the excluded bound's own prereleases (0.21.0rc0).
        checked = (
            "0.16.1",
            "0.17.0rc0",
            "0.17.0",
            "0.19.1",
            "0.20.0",
            "0.20.1+vendor",
            "0.21.0rc0",
            "0.21",
        )
        assert [v for v in checked if core_spec.contains(v)] == [
            "0.17.0rc0",
            "0.17.0",
            "0.19.1",
            "0.20.0",
            "0.20.1+vendor",
        ]
        musa_spec = SpecifierSet(musa.split(" ", 1)[1], prereleases=True)
        # Sort.cpp passes torch.bool to muDNN unchanged on 2.7.1, 2.9.0, 2.9.1
        # and 2.13.0.post1; <2.14 excludes 2.14.0 and its same-base rc.
        checked = (
            "2.6.0",
            "2.7.0",
            "2.7.1.post1",
            "2.9.0.post1",
            "2.9.1.post1",
            "2.10.0",
            "2.13.0.post1",
            "2.14.0",
        )
        assert [v for v in checked if musa_spec.contains(v)] == [
            "2.7.0",
            "2.7.1.post1",
            "2.9.0.post1",
            "2.9.1.post1",
            "2.10.0",
            "2.13.0.post1",
        ]


@pytest.mark.skipif(
    not (hasattr(torch, "musa") and torch.musa.is_available()),
    reason="requires a live MUSA device",
)
@pytest.mark.musa
def test_musa_bool_argsort_fails_natively_and_matches_cpu_once_adapted():
    """The failure this patch exists for, plus the permutation it must preserve."""
    keys = torch.randint(0, 2, (8, 512), device="musa").bool()

    native = getattr(torch.Tensor.argsort, "__wrapped__", torch.Tensor.argsort)
    with pytest.raises(RuntimeError, match="Sort"):
        native(keys, dim=-1, descending=True, stable=True)

    wrapped = _argsort(native)
    indices = wrapped(keys, dim=-1, descending=True, stable=True)

    assert torch.equal(
        indices.cpu(), keys.cpu().argsort(dim=-1, descending=True, stable=True)
    )


@pytest.mark.parametrize("as_list", [False, True])
def test_bool_sort_preserves_out_identity_and_return_type(on_musa, as_list):
    keys = torch.tensor([[True, False, True, False]])
    values = torch.empty_like(keys)
    indices = torch.empty_like(keys, dtype=torch.long)
    outputs = [values, indices] if as_list else (values, indices)
    result = _sort_fn(torch.sort)(keys, stable=True, out=outputs)
    assert type(result) is torch.return_types.sort_out
    assert result.values is values and result.indices is indices
    assert values.tolist() == [[False, False, True, True]]
    assert indices.tolist() == [[1, 3, 0, 2]]


@pytest.mark.parametrize("operation", ["sort", "argsort"])
def test_tensor_sort_requires_positional_receiver(on_musa, operation):
    factory = _sort._sort_via_uint8 if operation == "sort" else _sort._argsort_via_uint8
    wrapped = factory(getattr(torch.Tensor, operation), method=True)
    keys = torch.tensor([True, False])
    with pytest.raises(TypeError):
        wrapped(input=keys)
    expected = getattr(keys, operation)(stable=True)
    actual = wrapped(keys, stable=True)
    torch.testing.assert_close(actual, expected)


def test_sort_rejects_wrong_out_dtype_without_writing_it(on_musa):
    keys = torch.tensor([True, False])
    values = torch.full((2,), 7, dtype=torch.uint8)
    indices = torch.full((2,), 9, dtype=torch.long)
    with pytest.raises(RuntimeError, match="dtype"):
        _sort_fn(torch.sort)(keys, out=(values, indices))
    assert values.tolist() == [7, 7] and indices.tolist() == [9, 9]


def test_tensor_sort_rejects_function_only_out_overload(on_musa):
    keys = torch.tensor([True, False])
    outputs = (torch.empty_like(keys), torch.empty(2, dtype=torch.long))
    wrapped = _sort._sort_via_uint8(torch.Tensor.sort, method=True)
    with pytest.raises(TypeError):
        wrapped(keys, out=outputs)


@pytest.mark.musa
def test_sort_output_contract_on_real_musa():
    import os
    import subprocess
    import sys
    import textwrap
    from pathlib import Path

    code = textwrap.dedent("""
        import torch
        import torch_musa
        from training_musa_adaptor.patches.torch import sort as patch

        if not torch.musa.is_available():
            raise SystemExit(77)
        host = torch.tensor([[True, False, True, False], [False, True, False, True]])
        cases = 0
        for strided in (False, True):
            reference = host.T if strided else host
            keys = reference.to("musa")
            for descending in (False, True):
                for stable in (False, True):
                    options = dict(dim=-1, descending=descending, stable=stable)
                    expected = torch.sort(reference, **options)
                    for method in (False, True):
                        sort = patch._sort_via_uint8(torch.Tensor.sort if method else torch.sort, method=method)
                        argsort = patch._argsort_via_uint8(torch.Tensor.argsort if method else torch.argsort, method=method)
                        actual = sort(keys, **options)
                        torch.testing.assert_close(actual.values.cpu(), expected.values)
                        indices = argsort(keys, **options)
                        torch.testing.assert_close(keys.gather(-1, indices).cpu(), expected.values)
                        if stable:
                            torch.testing.assert_close(actual.indices.cpu(), expected.indices)
                            torch.testing.assert_close(indices.cpu(), expected.indices)
                        cases += 1
                    for as_list in (False, True):
                        values = torch.empty(0, device="musa", dtype=torch.bool)
                        indices = torch.empty(0, device="musa", dtype=torch.long)
                        out = [values, indices] if as_list else (values, indices)
                        actual = patch._sort_via_uint8(torch.sort)(keys, out=out, **options)
                        assert type(actual) is torch.return_types.sort_out
                        assert actual.values is values and actual.indices is indices
                        torch.testing.assert_close(values.cpu(), expected.values)
                        if stable:
                            torch.testing.assert_close(indices.cpu(), expected.indices)
                        cases += 1
        print("MUSA_SORT_CONTRACT_PASSED", cases, torch.musa.get_device_name(0))
    """)
    env = dict(
        os.environ,
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="0",
    )
    env["PYTHONPATH"] = (
        str(Path(__file__).parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no visible MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "MUSA_SORT_CONTRACT_PASSED 32" in result.stdout


@pytest.mark.parametrize("factory", [_argsort, _sort_fn])
def test_tensor_subclass_keeps_native_dispatch(factory, on_musa):
    from unittest.mock import Mock

    class Subclass(torch.Tensor):
        pass

    keys = torch.tensor([True, False]).as_subclass(Subclass)
    original = Mock(return_value=object())
    result = factory(original)(keys, stable=True)
    assert result is original.return_value
    original.assert_called_once_with(keys, stable=True)


def test_argsort_output_subclass_keeps_original_input_dtype(on_musa):
    from unittest.mock import Mock

    class Indices(torch.Tensor):
        pass

    keys = torch.tensor([True, False])
    out = torch.empty(2, dtype=torch.long).as_subclass(Indices)
    original = Mock(return_value=out)
    assert _argsort(original)(keys, stable=True, out=out) is out
    original.assert_called_once_with(keys, stable=True, out=out)
    assert original.call_args.args[0].dtype == torch.bool
