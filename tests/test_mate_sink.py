"""MATE sink patch calling convention, failure and exact gate boundaries."""

import inspect
from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches import PATCH_SUITES
from training_musa_adaptor.patches.mate import PATCHES, replace_sink_gradient


def test_cpu_signature_and_delegation():
    original = Mock(return_value=object())
    fn = replace_sink_gradient(original)
    names = "q k v cu_seqlens_q cu_seqlens_k max_seqlen_q max_seqlen_k seqused_q seqused_k page_table softmax_scale causal qv q_descale k_descale v_descale window_size learnable_sink attention_chunk softcap scheduler_metadata num_splits pack_gqa deterministic sm_margin return_softmax_lse backend cp_world_size cp_rank cp_tot_seqused_k out".split()
    signature = inspect.signature(fn, follow_wrapped=False)
    assert list(signature.parameters) == names
    assert all(
        p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        for p in signature.parameters.values()
    )
    q = torch.ones(1, 2, 2, 64)
    sink = torch.ones(2, requires_grad=True)
    assert (
        fn(q, q, q, learnable_sink=sink, return_softmax_lse=True, backend="mutlass")
        is original.return_value
    )
    assert original.call_args.args == (q, q, q)
    assert original.call_args.kwargs["learnable_sink"] is sink
    assert original.call_args.kwargs["return_softmax_lse"] is True
    assert original.call_args.kwargs["backend"] == "mutlass"
    original.side_effect = RuntimeError("native failure")
    with pytest.raises(RuntimeError, match="native failure"):
        fn(q, q, q, learnable_sink=sink)
    assert original.call_count == 2
    with pytest.raises(TypeError):
        fn(q, q, q, invalid=True)
    assert PATCH_SUITES[PATCHES[0].id] == "mate"


@pytest.mark.parametrize(
    "package,version,accepted",
    [
        ("mate", "0.2.3", True),
        ("mate", "0.2.6", True),
        ("mate", "0.2.6+vendor", True),
        ("mate", "0.2.7", True),
        ("mate", "0.2.2", False),
        ("mate", "0.3.0", False),
        ("mate", "0.2.2rc1", False),
        ("torch", "2.7.0", False),
        ("torch", "2.9.1", False),
        ("torch-musa", "2.7.0", False),
        ("torch-musa", "2.9.1", False),
        ("torch-musa", "2.7.1rc1", False),
    ],
)
def test_gate(engine, stub_module, monkeypatch, package, version, accepted):
    versions = {"mate": "0.2.6", "torch": "2.7.1", "torch-musa": "2.7.1"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    original, replacement = object(), object()
    target = stub_module("mate_sink_gate", function=original)
    factory = Mock(return_value=replacement)
    engine.register(
        [replace(PATCHES[0], target="mate_sink_gate:function", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if accepted:
        assert record["status"] == "applied"
        factory.assert_called_once_with(original)
        assert target.function is replacement
    else:
        factory.assert_not_called()
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.function is original
