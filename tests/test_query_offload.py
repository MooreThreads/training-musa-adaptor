"""Query read repair is limited to pure hooked meta embeddings and full slices."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.transformers import query_offload as patch


@pytest.mark.parametrize(
    "option",
    [
        {"padding_idx": 0},
        {"max_norm": 1.0},
        {"sparse": True},
        {"scale_grad_by_freq": True},
    ],
)
def test_nondefault_embedding_contract_is_not_changed(option):
    query = torch.nn.Embedding(3, 4, device="meta", **option)
    query._hf_hook = object()
    assert patch._query_reader()(query) is None


def test_missing_hook_real_weight_and_subclass_are_not_changed():
    mode = patch._query_reader()
    assert mode(torch.nn.Embedding(3, 4, device="meta")) is None
    query = torch.nn.Embedding(3, 4)
    query._hf_hook = object()
    assert mode(query) is None

    class CustomEmbedding(torch.nn.Embedding):
        pass

    custom = CustomEmbedding(3, 4, device="meta")
    custom._hf_hook = object()
    assert mode(custom) is None


def test_only_exact_full_slice_uses_child_call():
    query = torch.nn.Embedding(3, 4, device="meta")
    query._hf_hook = object()
    table = torch.arange(12).reshape(3, 4).float()
    query.forward = Mock(return_value=table)
    unrelated = torch.empty(3, 4, device="meta")
    with patch._query_reader()(query):
        assert query.weight[:, :].device.type == "meta"
        assert query.weight[None, :1, :].device.type == "meta"
        assert unrelated[None, :, :].device.type == "meta"
        first = query.weight[None, :, :]
        second = query.weight[None, :, :]
    torch.testing.assert_close(first, table[None])
    torch.testing.assert_close(second, table[None])
    assert query.forward.call_count == 2
    for call in query.forward.call_args_list:
        torch.testing.assert_close(call.args[0], torch.arange(3))
        assert call.args[0].device.type == "cpu"


@pytest.mark.parametrize(
    "factory", [patch.replace_eomt_query_read, patch.replace_videomt_query_read]
)
def test_forward_arguments_errors_and_mode_cleanup(factory):
    query = torch.nn.Embedding(3, 4, device="meta")
    query._hf_hook = object()
    owner = SimpleNamespace(query=query)
    original = Mock(return_value=object())
    wrapped = factory(original)
    values = [
        SimpleNamespace(device=SimpleNamespace(type="musa")),
        *[object() for _ in range(4)],
    ]
    assert wrapped(owner, *values[:4], extra=values[4]) is original.return_value
    original.assert_called_once_with(owner, *values[:4], extra=values[4])
    error = RuntimeError("native forward failed")
    original.side_effect = error
    before = torch.overrides._get_current_function_mode_stack()
    with pytest.raises(RuntimeError) as caught:
        wrapped(owner, values[0])
    assert caught.value is error
    assert torch.overrides._get_current_function_mode_stack() == before


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("transformers", "5.16.0", False),
        ("transformers", "5.16.1", True),
        ("transformers", "5.19.0", True),
        ("transformers", "5.20.0", False),
        ("accelerate", "1.11.0", False),
        ("accelerate", "1.12.0", True),
        ("accelerate", "1.13.0", False),
        ("torch-musa", "2.8.0", False),
        ("torch-musa", "2.9.0.post1", True),
        ("torch-musa", "2.9.1", False),
    ],
)
def test_version_gate(
    engine, stub_module, monkeypatch, index, package, version, allowed
):
    from training_musa_adaptor._engine import compat

    versions = {
        "transformers": "5.16.1",
        "accelerate": "1.12.0",
        "torch-musa": "2.9.0.post1",
    }
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    before, after = object(), object()
    target = stub_module("query_gate", forward=before)
    factory = Mock(return_value=after)
    engine.register(
        [replace(patch.PATCHES[index], target="query_gate:forward", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.forward is after
        factory.assert_called_once_with(before)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.forward is before
        factory.assert_not_called()


@pytest.mark.parametrize(
    "factory", [patch.replace_eomt_query_read, patch.replace_videomt_query_read]
)
def test_cpu_forward_retains_original_meta_read(factory):
    query = torch.nn.Embedding(3, 4, device="meta")
    query._hf_hook = object()
    query.forward = Mock(return_value=torch.ones(3, 4))

    def original(
        self, pixels, mask_labels=None, class_labels=None, patch_offsets=None, **kwargs
    ):
        return self.query.weight[None, :, :]

    result = factory(original)(SimpleNamespace(query=query), torch.ones(2, 3, 4))
    assert result.device.type == "meta"
    query.forward.assert_not_called()


def test_mismatched_embedding_metadata_is_not_reinterpreted():
    query = torch.nn.Embedding(3, 4, device="meta")
    query._hf_hook = object()
    query.weight = torch.nn.Parameter(torch.empty(4, 4, device="meta"))
    assert patch._query_reader()(query) is None
