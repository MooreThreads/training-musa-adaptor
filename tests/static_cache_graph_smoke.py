"""Diagnostic: native MUSA graphs with fresh, unguarded static cache inputs.

Run explicitly with adaptor autoload enabled. This proves primitive behavior,
not the safety or completeness of a Transformers cache lifecycle patch.
"""

import json

import torch
from torch._dynamo.utils import counters
from torch_musa._inductor import musagraph_trees as trees


def fn(cache, x):
    cache.add_(x)
    return cache * 2


def check_initializers():
    from transformers.cache_utils import (
        LinearAttentionLayer,
        StaticIndexedLayer,
        StaticLayer,
    )

    for device in ("cpu", "musa"):
        key = torch.ones(1, 2, 3, 4, device=device)
        cache = StaticIndexedLayer(max_cache_len=8)
        cache.lazy_initialization(key, key)
        cache.lazy_initialization_indexer(key[:, 0])
        expected = "unguarded" if device == "musa" else "guarded"
        for name in (
            "keys",
            "values",
            "cumulative_length",
            "indexer_keys",
            "indexer_cumulative_length",
        ):
            assert getattr(cache, name)._dynamo_static_input_type == expected
        linear = LinearAttentionLayer(number_of_states=2)
        linear.lazy_initialization(conv_states=key, recurrent_states=key, state_idx=1)
        assert linear.conv_states[0] is None
        assert linear.recurrent_states[0] is None
        assert linear.conv_states[1]._dynamo_static_input_type == expected
        assert linear.recurrent_states[1]._dynamo_static_input_type == expected
        recorded = LinearAttentionLayer()
        recorded.record_past = True
        recorded.lazy_initialization(conv_states=key)
        assert not hasattr(recorded.conv_states[0], "_dynamo_static_input_type")

    with (
        torch._dynamo.config.patch(inline_inbuilt_nn_modules=False),
        torch._inductor.config.patch(
            {"triton.cudagraph_support_input_mutation": False}
        ),
    ):
        cache = StaticLayer(max_cache_len=8)
        cache.lazy_initialization(key, key)
        assert cache.keys._dynamo_static_input_type == "guarded"
    from transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import (
        MiniMaxM3VLSparseStaticCacheLayer,
    )

    for device in ("cpu", "musa"):
        index = torch.arange(16, device=device, dtype=torch.float32).reshape(2, 1, 2, 4)
        left, right = (
            MiniMaxM3VLSparseStaticCacheLayer(max_cache_len=8) for _ in range(2)
        )
        left.update_index(index)
        right.update_index(index + 17)
        expected = "unguarded" if device == "musa" else "guarded"
        assert left.idx_keys._dynamo_static_input_type == expected
        assert left.idx_cumulative_length._dynamo_static_input_type == expected
        assert left.idx_keys.data_ptr() != right.idx_keys.data_ptr()
        saved = right.idx_keys.clone()
        left.update_index(index + 100)
        torch.testing.assert_close(left.idx_keys[:, :, 2:4], index + 100)
        left.reset()
        assert left.idx_cumulative_length.item() == 0
        assert not left.idx_keys.count_nonzero().item()
        left.update_index(index)
        left.reorder_cache(torch.tensor([1, 0], device=device))
        torch.testing.assert_close(left.idx_keys[:, :, :2], index.flip(0))
        torch.testing.assert_close(right.idx_keys, saved)
    with (
        torch._dynamo.config.patch(inline_inbuilt_nn_modules=False),
        torch._inductor.config.patch(
            {"triton.cudagraph_support_input_mutation": False}
        ),
    ):
        index = torch.ones(1, 1, 2, 4, device="musa")
        layer = MiniMaxM3VLSparseStaticCacheLayer(max_cache_len=8)
        layer.update_index(index)
        assert layer.idx_keys._dynamo_static_input_type == "guarded"
    print(
        "PASS native KV/indexer/linear/MiniMax initialization, ownership, reset/reorder and config boundaries"
    )


def main():
    check_initializers()
    compiled = torch.compile(fn, fullgraph=True, mode="reduce-overhead")
    caches = [torch.zeros(32, device="musa") for _ in range(3)]
    for cache in caches:
        torch._dynamo.mark_static_address(cache, guard=False)
    expected = [torch.zeros(32) for _ in caches]
    x = torch.arange(32, device="musa", dtype=torch.float32)
    records = []
    for index in [0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 1, 2]:
        torch.compiler.cudagraph_mark_step_begin()
        result = compiled(caches[index], x)
        expected[index] += torch.arange(32)
        torch.testing.assert_close(result.cpu(), expected[index] * 2)
        del result
        for cache, ref in zip(caches, expected, strict=True):
            torch.testing.assert_close(cache.cpu(), ref)
        manager = trees.get_manager(0, create_if_none_exists=False)
        roots = list(manager.get_roots()) if manager else []
        records.append(
            {
                "index": index,
                "graphs": sum(1 + r.num_descendants() for r in roots),
                "unique_graphs": counters["stats"]["unique_graphs"],
            }
        )
    print(json.dumps(records))
    assert counters["stats"]["unique_graphs"] == 1
    assert records[-1]["graphs"] >= 3
    assert records[-1]["graphs"] == records[8]["graphs"]
    print("PASS: isolated cache mutations, graph rerecord/replay, one compilation")


if __name__ == "__main__":
    main()
