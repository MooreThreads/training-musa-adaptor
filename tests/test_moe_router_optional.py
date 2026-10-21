"""Optional router capability must not break unrelated attention backends."""

import sys

import pytest

from training_musa_adaptor.patches.megatron import moe


@pytest.fixture(autouse=True)
def isolated_router_module(monkeypatch):
    # Other tests can import the real child before we replace its parent.
    # Restore that child at teardown; each test owns only its synthetic package.
    monkeypatch.delitem(sys.modules, "torch_musa_op_extension.router", raising=False)


def test_attention_only_package_keeps_upstream_router(stub_module, monkeypatch):
    stub_module("torch_musa_op_extension", __path__=[])
    # An editable install's finder may resolve the real child despite the
    # synthetic parent's empty path. Model an absent child explicitly.
    monkeypatch.setitem(sys.modules, "torch_musa_op_extension.router", None)
    monkeypatch.setattr(moe, "_musa_live", lambda: True)
    assert moe._TOPK_BRIDGE(None) is None
    assert moe._AUX_LOSS_BRIDGE(None) is None
    assert moe._SCORE_BRIDGE(None) is None


def test_present_router_exports_are_preserved(stub_module):
    stub_module("torch_musa_op_extension", __path__=[])
    entries = tuple(object() for _ in range(3))
    stub_module(
        "torch_musa_op_extension.router",
        fused_topk_with_score_function=entries[0],
        fused_moe_aux_loss=entries[1],
        fused_compute_score_for_moe_aux_loss=entries[2],
    )
    assert moe._torch_musa_op_extension_router_entry_points() == entries


def test_internal_router_dependency_failure_is_not_hidden(stub_module, tmp_path):
    (tmp_path / "router.py").write_text("import missing_router_internal_dependency\n")
    stub_module("torch_musa_op_extension", __path__=[str(tmp_path)])
    with pytest.raises(ModuleNotFoundError) as error:
        moe._torch_musa_op_extension_router_entry_points()
    assert error.value.name == "missing_router_internal_dependency"


def test_missing_exports_from_present_router_are_not_hidden(stub_module):
    stub_module("torch_musa_op_extension", __path__=[])
    stub_module("torch_musa_op_extension.router")
    with pytest.raises(ImportError, match="fused_compute_score_for_moe_aux_loss"):
        moe._torch_musa_op_extension_router_entry_points()


def test_real_te_symbol_wins_without_querying_optional_backend(monkeypatch):
    def must_not_import():
        raise AssertionError("a real TE symbol must win")

    monkeypatch.setattr(
        moe, "_torch_musa_op_extension_router_entry_points", must_not_import
    )
    assert moe._TOPK_BRIDGE(object()) is None
