"""CPU contracts for LF v1 variable-length CP and grad norm lifecycle."""

from types import SimpleNamespace

import pytest
import torch

from training_musa_adaptor.patches.llamafactory import cp


def mesh(size=2, rank=1):
    group = SimpleNamespace()
    cpdim = SimpleNamespace(
        size=lambda: size, get_local_rank=lambda: rank, get_group=lambda: group
    )
    return SimpleNamespace(__getitem__=lambda self, key: cpdim)


def test_position_padding_continues_and_empty_starts_at_zero():
    value = torch.tensor([[4, 5]])
    split = torch.zeros((1, 3), dtype=torch.long)
    out = cp._repair_position_ids(split, value, 1)
    assert out.tolist() == [[7, 8, 9]]
    empty = torch.empty((1, 0), dtype=torch.long)
    out = cp._repair_position_ids(torch.zeros((1, 3), dtype=torch.long), empty, 0)
    assert out.tolist() == [[0, 1, 2]]


def test_non_musa_is_a_strict_noop(monkeypatch):
    data = {"input_ids": torch.ones((1, 3), dtype=torch.long)}
    mesh_obj = object()
    monkeypatch.setattr(cp, "_is_musa_tensor", lambda value: False)
    original = data["input_ids"]
    assert (
        cp.replace_padding_and_split_data(lambda data, mesh: data)(data, mesh_obj)
        is data
    )
    assert data["input_ids"] is original


def test_musa_split_reuses_original_and_repairs_returned_positions(monkeypatch):
    data = {"position_ids": torch.tensor([[1, 2, 3]])}
    monkeypatch.setattr(cp, "_is_musa_tensor", lambda value: True)
    cp_obj = SimpleNamespace(size=lambda: 2, get_local_rank=lambda: 1)

    class Mesh:
        def __getitem__(self, key):
            assert key == "cp"
            return cp_obj

    def original(rows, mesh):
        assert rows is data and mesh is not None
        rows["position_ids"] = torch.tensor([[2, 0]], dtype=torch.long)
        return rows

    out = cp.replace_padding_and_split_data(original)(data, Mesh())
    assert out["position_ids"].tolist() == [[2, 4]]


def test_cp_patch_does_not_touch_non_position_fields(monkeypatch):
    data = {"input_ids": torch.tensor([[1, 2, 3]])}
    monkeypatch.setattr(cp, "_is_musa_tensor", lambda value: True)
    cp_obj = SimpleNamespace(size=lambda: 2, get_local_rank=lambda: 0)

    class Mesh:
        def __getitem__(self, key):
            return cp_obj

    seen = {}

    def original(rows, mesh):
        seen["same"] = rows
        return rows

    assert cp.replace_padding_and_split_data(original)(data, Mesh()) is data
    assert seen["same"] is data


def test_ulysses_compacts_padding_and_resets_without_overwriting_live_callback(
    monkeypatch,
):
    monkeypatch.setattr(cp, "_is_musa_tensor", lambda _: True)
    # First half has no pad; HF may produce None here, but rank 1 has a real zero.
    local = torch.arange(2.0).view(1, 2, 1, 1).requires_grad_(True)

    def all_gather(out, source, group):
        out[0].copy_(source)
        out[1].copy_(torch.tensor([[1, 0]]))

    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)

    def attention(q, k, v, mask, **kwargs):
        assert mask is None and q.shape == (1, 3, 1, 1)
        assert (
            kwargs["cu_seq_lens_q"].tolist() == [0, 2, 3]
            and kwargs["max_length_q"] == 2
        )
        return q

    obj = SimpleNamespace(attn_fn=attention, spg=object())

    def upstream(
        self, q, k, v, mask, length, dropout, scale, pos, causal, det, dtype, *rest
    ):
        assert obj.attn_fn is attention and self is not obj
        x = torch.cat((q, q + 2), dim=1)
        return self.attn_fn(
            x, x, x, None, position_ids=torch.tensor([[0, 1, 0, 1]]), query_length=4
        )

    result = cp.replace_ulysses_forward(upstream)(
        obj, local, local, local, None, 4, position_ids=torch.tensor([[0, 1]])
    )
    assert result.flatten().tolist() == [0.0, 1.0, 2.0, 0.0]
    result.sum().backward()
    assert local.grad.flatten().tolist() == [2.0, 1.0]
    assert obj.attn_fn is attention


def test_position_resets_and_batch_offsets_not_rewritten():
    pos = torch.tensor([[0, 1, 0, 1, 2], [9, 10, 11, 12, 13]])
    shard = torch.tensor([[1, 2, 0], [12, 13, 0]])
    assert cp._repair_position_ids(shard, pos, 1).tolist() == [[1, 2, 3], [12, 13, 14]]
    valid, cu, maximum = cp._segment_layout(
        torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 0, 0]]), pos
    )
    assert (
        valid.tolist() == [0, 1, 2, 3, 4, 6, 7]
        and cu.tolist() == [0, 2, 5, 7]
        and maximum == 3
    )


def test_broadcast_position_rows_keep_padding_and_resets():
    mask = torch.tensor([[1, 1, 1, 1], [0, 1, 1, 0]])
    positions = torch.tensor([[0, 1, 0, 1]])
    indices, offsets, longest = cp._segment_layout(mask, positions)
    assert indices.tolist() == [0, 1, 2, 3, 5, 6]
    assert offsets.tolist() == [0, 2, 4, 5, 6] and longest == 2
    for shape in ((3, 4), (2, 1), (4,), (2, 2, 2)):
        with pytest.raises(ValueError, match="position_ids"):
            cp._segment_layout(mask, torch.zeros(shape))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("value", [float("inf"), float("nan"), 65504.0])
@pytest.mark.parametrize("width", [4, 2])
def test_all_padding_keeps_finite_zero_and_three_gradients(
    monkeypatch, dtype, value, width
):
    monkeypatch.setattr(cp, "_is_musa_tensor", lambda _: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)
    monkeypatch.setattr(
        torch.distributed, "all_gather", lambda pieces, x, group: pieces[0].copy_(x)
    )

    def original(self, q, k, v, mask, length, dropout, scale, pos, *unused):
        assert self is not obj and self.attn_fn is not obj.attn_fn
        return self.attn_fn(q, k, v, mask, position_ids=pos)

    obj = SimpleNamespace(
        spg=None, attn_fn=lambda *args: pytest.fail("unexpected attention")
    )
    inputs = [
        torch.full((1, 3, h, d), value, dtype=dtype, requires_grad=True)
        for h, d in ((4, 4), (2, 4), (2, width))
    ]
    out = cp.replace_ulysses_forward(original)(
        obj,
        *inputs,
        torch.zeros(1, 3),
        3,
        position_ids=torch.zeros(1, 3, dtype=torch.long),
    )
    assert (
        out.dtype == dtype and out.shape == (1, 3, 4, width) and not out.count_nonzero()
    )
    out.backward(torch.full_like(out, float("nan")))
    for t in inputs:
        assert (
            t.grad is not None
            and t.grad.shape == t.shape
            and not t.grad.count_nonzero()
        )


def test_module_callback_preserves_ownership_hooks_and_gradients(monkeypatch):
    class Provider(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(3.0))

        def forward(self, q, k, v, mask, **kwargs):
            return v * self.scale

    obj = torch.nn.Module()
    obj.spg = None
    obj.attn_fn = provider = Provider()
    parameters = list(obj.parameters())
    seen = []
    provider.register_forward_hook(lambda *unused: seen.append(True))
    monkeypatch.setattr(cp, "_is_musa_tensor", lambda _: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather",
        lambda *a, **kw: pytest.fail("unexpected extra collective"),
    )

    def upstream(self, q, k, v, mask, length, dropout, scale, positions, *rest):
        assert self is obj and self.attn_fn is provider
        return self.attn_fn(q, k, v, mask, position_ids=positions)

    v = torch.ones((1, 3, 2, 4), requires_grad=True)
    out = cp.replace_ulysses_forward(upstream)(
        obj, v, v, v, None, 3, position_ids=torch.arange(3)[None, :]
    )
    out.sum().backward()
    assert (
        seen == [True]
        and obj._modules["attn_fn"] is provider
        and list(obj.parameters())[0] is parameters[0]
    )
    assert (
        torch.equal(out, 3 * v)
        and torch.equal(v.grad, torch.full_like(v, 3))
        and provider.scale.grad == v.numel()
    )
