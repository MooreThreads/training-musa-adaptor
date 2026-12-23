"""Unit tests for MP31 DSA optimizations in training-musa-adaptor."""

from __future__ import annotations

import pytest

from training_musa_adaptor.backends import dsa_mp31
from training_musa_adaptor.patches.megatron import dsa as dsa_patch


def test_indexer_backward_b_gt_1_maps_invalid_zero_slots_to_minus_one():
    torch = pytest.importorskip("torch")
    captured = {}

    class _FakeDsa:
        def indexer_backward_wrapper(self, index_q, weights, index_k, attn_score, index_score, topk_indices, **kwargs):
            captured["local_ids"] = topk_indices.clone()
            captured["topk_indices_global"] = kwargs.get("topk_indices_global")
            return {"d_weights": torch.zeros_like(weights)}

    adapter = dsa_patch._MudnnDsaAdapter(_FakeDsa())
    b, sq, sk, h, d, k = 2, 2, 100, 32, 128, 4
    index_q = torch.zeros((b, sq, h, d), dtype=torch.bfloat16)
    weights = torch.zeros((b, sq, h), dtype=torch.bfloat16)
    index_k = torch.zeros((b, sk, d), dtype=torch.bfloat16)
    attn_score = torch.zeros((b, sq, k), dtype=torch.float32)
    index_score = torch.zeros((b, sq, k), dtype=torch.float32)
    # Batch 0 valid: [0, 5, 10], invalid slot=0; Batch 1 valid: [100, 105], invalid slots=0 (zeroed by Megatron)
    global_ids = torch.tensor(
        [
            [[0, 5, 10, 0], [3, 4, 0, 0]],
            [[100, 105, 0, 0], [199, 0, 0, 0]],
        ],
        dtype=torch.int32,
    )
    adapter.indexer_backward_wrapper(
        index_q, weights, index_k, attn_score, index_score, global_ids, topk_indices_global=True
    )
    assert captured["topk_indices_global"] is False
    # Batch 0 keeps [0, 5, 10, 0]; Batch 1 maps valid [100, 105] -> [0, 5] and invalid 0 -> -1!
    expected = torch.tensor(
        [
            [[0, 5, 10, 0], [3, 4, 0, 0]],
            [[0, 5, -1, -1], [99, -1, -1, -1]],
        ],
        dtype=torch.int32,
    )
    assert torch.equal(captured["local_ids"], expected)


def test_mate_sparse_fwd_pads_h32_to_h64_and_slices_back(monkeypatch):
    torch = pytest.importorskip("torch")
    seen = {}

    def _fake_prefill(*, q, kv, indices, sm_scale, d_v, attn_sink, topk_length):
        seen["q_shape"] = tuple(q.shape)
        seen["sink_shape"] = None if attn_sink is None else tuple(attn_sink.shape)
        seen["pad_zero"] = bool((q[:, 32:, :] == 0).all())
        seen["sink_pad_ninf"] = bool(torch.isneginf(attn_sink[32:]).all())
        out = torch.arange(q.numel() // 576 * 512, dtype=torch.bfloat16).view(q.size(0), q.size(1), 512)
        lse = torch.ones((q.size(0), q.size(1)), dtype=torch.float32) * 3.5
        return out, torch.zeros_like(lse), lse

    monkeypatch.setattr(dsa_mp31, "_load_mate_sparse_mla_prefill", lambda: _fake_prefill)

    q = torch.ones((4, 32, 576), dtype=torch.bfloat16)
    kv = torch.ones((64, 1, 576), dtype=torch.bfloat16)
    idx = torch.zeros((4, 1, 64), dtype=torch.int32)
    sink = torch.full((32,), float("-inf"), dtype=torch.float32)
    lengths = torch.full((4,), 64, dtype=torch.int32)

    res = dsa_mp31.run_mate_sparse_mla_fwd(
        q, kv, idx, 0.072, d_v=512, attn_sink=sink, topk_length=lengths, indexer_topk=0
    )
    assert res is not None
    out, max_l, lse = res
    assert seen["q_shape"] == (4, 64, 576)
    assert seen["sink_shape"] == (64,)
    assert seen["pad_zero"] is True
    assert seen["sink_pad_ninf"] is True
    assert tuple(out.shape) == (4, 32, 512)
    assert max_l is None
    assert tuple(lse.shape) == (4, 32)

    # Unsupported dim=512 or indexer_topk>0 cleanly returns None (falls back to mudnn)
    assert dsa_mp31.run_mate_sparse_mla_fwd(
        torch.ones((4, 32, 512), dtype=torch.bfloat16),
        torch.ones((64, 1, 512), dtype=torch.bfloat16),
        idx,
        0.072,
    ) is None
    assert dsa_mp31.run_mate_sparse_mla_fwd(q, kv, idx, 0.072, indexer_topk=64) is None


def test_target_only_declines_unsupported_shapes():
    torch = pytest.importorskip("torch")
    q = torch.zeros((1, 4, 16, 576), dtype=torch.bfloat16)  # H=16 unsupported
    k = torch.zeros((1, 64, 576), dtype=torch.bfloat16)
    lse = torch.zeros((1, 4, 16), dtype=torch.float32)
    idx = torch.zeros((1, 4, 64), dtype=torch.int32)
    assert dsa_mp31.run_absorbed_target_only_mp31(q, k, lse, idx, 0.072) is None


def test_positive_env_int(monkeypatch):
    monkeypatch.setenv("MCORE_DSA_DENSE_KL_QUERY_CHUNK", "256")
    assert dsa_patch._positive_env_int("MCORE_DSA_DENSE_KL_QUERY_CHUNK") == 256
    monkeypatch.setenv("MCORE_DSA_DENSE_KL_QUERY_CHUNK", "0")
    assert dsa_patch._positive_env_int("MCORE_DSA_DENSE_KL_QUERY_CHUNK") is None
    monkeypatch.delenv("MCORE_DSA_DENSE_KL_QUERY_CHUNK", raising=False)
    assert dsa_patch._positive_env_int("MCORE_DSA_DENSE_KL_QUERY_CHUNK") is None


def test_s18_topk_return_val_uses_fast_nv_and_gathers_exact_values():
    import inspect

    torch = pytest.importorskip("torch")
    seen = {}

    class _FakeS18Dsa:
        accumulate_cli_target_ = object()

        def indexer_top_k_wrapper(self, input_values, seq_lens, **kwargs):
            seen["return_val"] = kwargs["return_val"]
            seen["tie_break"] = kwargs["tie_break"]
            seen["deterministic"] = kwargs["deterministic"]
            # Row 0: 2048 valid cols; Row 1: short row with 3 valid cols + -1 padding; Row 2: empty row (all -1)
            idx = torch.full((3, 2048), -1, dtype=torch.int32)
            idx[0] = torch.arange(2048, dtype=torch.int32)
            idx[1, :3] = torch.tensor([5, 10, 15], dtype=torch.int32)
            return {"indices": idx, "values": None}

    adapter = dsa_patch._MudnnDsaAdapter(_FakeS18Dsa())
    params = inspect.signature(adapter.indexer_top_k_wrapper).parameters
    assert "tie_break" in params and "deterministic" in params

    scores = torch.arange(3 * 4096, dtype=torch.float32).view(3, 4096) * 0.25
    seq_lens = torch.tensor([4096, 3, 0], dtype=torch.int32)
    res = adapter.indexer_top_k_wrapper(
        scores, seq_lens, top_k=2048, next_n=1, return_val=True, tie_break=1, deterministic=True
    )
    assert seen == {"return_val": False, "tie_break": 1, "deterministic": True}
    assert torch.equal(res["values"][0], scores[0, :2048])
    assert torch.equal(res["values"][1, :3], scores[1, torch.tensor([5, 10, 15])])
    assert torch.isneginf(res["values"][1, 3:]).all()
    assert torch.isneginf(res["values"][2]).all()


def test_s21_topk_return_val_passes_through_to_native_kernel():
    torch = pytest.importorskip("torch")
    seen = {}

    class _FakeS21Dsa:
        accumulate_cli_target_ = object()
        finalize_cli_target_ = object()

        def indexer_top_k_wrapper(self, input_values, seq_lens, **kwargs):
            seen["return_val"] = kwargs["return_val"]
            seen["tie_break"] = kwargs["tie_break"]
            seen["deterministic"] = kwargs["deterministic"]
            idx = torch.arange(2048, dtype=torch.int32).unsqueeze(0)
            vals = input_values[:, :2048].clone()
            return {"indices": idx, "values": vals}

    adapter = dsa_patch._MudnnDsaAdapter(_FakeS21Dsa())
    scores = torch.arange(4096, dtype=torch.float32).unsqueeze(0)
    seq_lens = torch.tensor([4096], dtype=torch.int32)
    res = adapter.indexer_top_k_wrapper(
        scores, seq_lens, top_k=2048, next_n=1, return_val=True, tie_break=1, deterministic=True
    )
    assert seen == {"return_val": True, "tie_break": 1, "deterministic": True}
    assert torch.equal(res["values"], scores[:, :2048])


def test_s18_prefers_native_teacher_recompute_over_tma_fallback(monkeypatch):
    called = []

    class _FakeS18Dsa:
        accumulate_cli_target_ = object()

        def sparse_attn_score_recompute_wrapper(self, *args, **kwargs):
            called.append("native")
            return {"target": "ok"}

    monkeypatch.setattr(
        dsa_mp31,
        "run_absorbed_target_only_mp31",
        lambda *a, **kw: called.append("tma_fallback") or {"target": "tma"},
    )
    adapter = dsa_patch._MudnnDsaAdapter(_FakeS18Dsa())
    res = adapter.sparse_attn_score_recompute_wrapper(None, None, None, None, 0.1)
    assert res == {"target": "ok"}
    assert called == ["native"]
