"""Host semantics and the specific SGLang -> Triton alias are preserved."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.torch import triton as patch


@pytest.fixture
def constexpr(stub_module):
    class Constexpr:
        def __init__(self, value):
            self.value = value

    stub_module(
        "torch",
        musa=SimpleNamespace(is_available=lambda: True),
        version=SimpleNamespace(cuda=None),
    )
    stub_module("triton.language", constexpr=Constexpr)
    return Constexpr


def test_constexpr_unwrap_and_host_edge_cases(constexpr):
    def host(n):
        return 1 << (n - 1).bit_length() if n > 0 else 1

    fn = patch.replace_sglang_next_power(host)
    for value, expected in [(-1, 1), (0, 1), (1, 1), (48, 64), (64, 64), (129, 256)]:
        assert fn(value) == fn(constexpr(value)) == expected
    with pytest.raises(TypeError):
        fn(None)


@pytest.mark.parametrize(
    "index,sglang,musa",
    [
        (0, "0.5.6.post2", "2.7.1"),
        (1, "0.0.0.dev13011+gfba6600cd.d20261017", "2.9.0.post1"),
    ],
)
def test_alias_repaired_and_owned_undo(
    engine, stub_module, monkeypatch, constexpr, index, sglang, musa
):
    versions = {"sglang": sglang, "triton-musa": "3.2.0", "torch-musa": musa}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])

    def old(n):
        return 1 << (n - 1).bit_length()

    target = stub_module("sglang_constexpr_target", next_power_of_2=old)
    alias = stub_module("triton", next_power_of_2=old)
    engine.register(
        [
            replace(
                patch.PATCHES[index], target="sglang_constexpr_target:next_power_of_2"
            )
        ]
    )
    engine.install()
    assert target.next_power_of_2 is alias.next_power_of_2
    assert target.next_power_of_2(constexpr(48)) == 64
    external = object()
    alias.next_power_of_2 = external
    engine.uninstall()
    assert target.next_power_of_2 is old
    assert alias.next_power_of_2 is external


def test_outside_gate_does_not_import_factory(engine, stub_module, monkeypatch):
    from unittest.mock import Mock

    # Since the sglang window widened to >=0.5.5,<0.6, 0.5.7 no longer
    # rejects; the triton clause is now the out-of-window anchor.
    versions = {"sglang": "0.5.6.post2", "triton-musa": "3.3.0", "torch-musa": "2.7.1"}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    old = object()
    target = stub_module("sglang_rejected_target", helper=old)
    factory = Mock()
    engine.register(
        [
            replace(
                patch.PATCHES[0],
                target="sglang_rejected_target:helper",
                replace=factory,
            )
        ]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped" and "does not match" in record["detail"]
    assert target.helper is old
    factory.assert_not_called()


@pytest.mark.parametrize("version", [None, "0.0.0.dev13012+gunknown.d20261018"])
def test_vendor_variant_requires_known_snapshot(monkeypatch, version):
    monkeypatch.setattr(_compat, "distribution_version", lambda name: version)
    monkeypatch.setattr(
        patch,
        "replace_sglang_next_power",
        lambda original: pytest.fail("unknown snapshot must not build a wrapper"),
    )
    assert patch.replace_vendor_sglang_next_power(object()) is None
