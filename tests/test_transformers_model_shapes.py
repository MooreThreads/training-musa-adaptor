"""Configuration planning stays on CPU; projector batches represent windows."""

from types import SimpleNamespace

import pytest
import torch

from training_musa_adaptor.patches.transformers import model_shapes as patch


def test_plan_respects_cpu_device_inside_meta_context(stub_module):
    # Model the device-context contract without inheriting unrelated vendor
    # factory wrappers installed by earlier integration tests in this process.
    contexts = ["meta"]

    class Device:
        def __init__(self, kind):
            self.type = kind

        def __enter__(self):
            contexts.append(self.type)
            return self

        def __exit__(self, *exc):
            contexts.pop()

    stub_module("torch", musa=SimpleNamespace(is_available=lambda: True), device=Device)

    def original(temporal_patch_size, patch_size, n_layers, n_channels, device="cpu"):
        return contexts[-1], device

    wrapped = patch.replace_scale_plan(original)
    assert wrapped(2, 4, 3, 3) == ("cpu", "cpu")
    assert contexts == ["meta"]
    assert wrapped(2, 4, 3, 3, device="meta") == ("meta", "meta")
    assert contexts == ["meta"]


@pytest.mark.parametrize(
    "batch,length,window,queries", [(2, 7, 3, 1), (3, 11, 5, 2), (1, 4, 4, 2)]
)
def test_projector_matches_independent_window_reference_and_gradients(
    batch, length, window, queries
):
    x = (
        torch.arange(batch * length * 2, dtype=torch.float32)
        .reshape(batch, length, 2)
        .requires_grad_()
    )
    query = torch.nn.Parameter(torch.ones(1, queries, 2))

    def qformer(query_embeds, encoder_hidden_states, **kwargs):
        assert query_embeds.shape[0] == encoder_hidden_states.shape[0]
        return SimpleNamespace(
            last_hidden_state=query_embeds + encoder_hidden_states.mean(1, keepdim=True)
        )

    model = SimpleNamespace(
        query=query, window_size=window, qformer=qformer, linear=torch.nn.Identity()
    )
    result = patch.project_windows(model, x)
    expected = []
    for sample in x.detach():
        pieces = []
        for start in range(0, length, window):
            mean = sample[start : start + window].sum(0) / window
            pieces.append((mean + 1).repeat(queries, 1))
        expected.append(torch.cat(pieces))
    torch.testing.assert_close(result, torch.stack(expected))
    result.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, queries / window))
    blocks = (length + window - 1) // window
    torch.testing.assert_close(query.grad, torch.full_like(query, batch * blocks))


def test_projector_cpu_calls_original():
    x = torch.ones(2, 3, 4)
    sentinel = object()
    assert patch.replace_projector(lambda self, t: sentinel)(object(), x) is sentinel


def test_mae_only_moves_explicit_double_noise(stub_module):
    class Tensor:
        def __init__(self, dtype="fp64", device="musa"):
            self.dtype = dtype
            self.device = SimpleNamespace(type=device)
            self.ndim = 2
            self.transfers = 0

        def cpu(self):
            self.transfers += 1
            return "cpu-double"

    capture = [False]
    stub_module(
        "torch",
        Tensor=Tensor,
        float64="fp64",
        musa=SimpleNamespace(is_current_stream_capturing=lambda: capture[0]),
    )
    received = []
    wrapped = patch.replace_mae_noise_sort(
        lambda owner, seq, noise=None: received.append((seq, noise))
    )
    seq, noise = Tensor("fp16"), Tensor()
    wrapped(None, seq, noise)
    assert received[-1] == (seq, "cpu-double") and noise.transfers == 1
    for other in [None, Tensor("fp32"), Tensor(device="cpu")]:
        wrapped(None, seq, other)
        assert received[-1] == (seq, other)
    capture[0] = True
    with pytest.raises(RuntimeError, match="eager"):
        wrapped(None, seq, noise)
    assert noise.transfers == 1


def test_topk_index_promotion_is_local(stub_module):
    class Tensor:
        def __init__(self, dtype="int32", device="musa"):
            self.dtype = dtype
            self.device = SimpleNamespace(type=device)

        def to(self, *, dtype):
            return ("promoted", self, dtype)

    stub_module("torch", Tensor=Tensor, int32="int32", int64="int64")
    query = object()
    owner = object()
    wrapped = patch.replace_topk_mask_indices(lambda *args: args)
    indices = Tensor()
    assert wrapped(owner, indices, query, 9) == (
        owner,
        ("promoted", indices, "int64"),
        query,
        9,
    )
    for untouched in [Tensor("int64"), Tensor(device="cpu")]:
        assert wrapped(owner, untouched, query, 9) == (owner, untouched, query, 9)
