"""Independent router weights and gradients on real MUSA, no model test edits."""

import json
from types import SimpleNamespace

import torch
import torch_musa  # noqa: F401

from training_musa_adaptor.patches.transformers.model_shapes import (
    replace_deepseek_router_topk,
)

if not torch.musa.is_available():
    raise SystemExit(77)

# Match the upstream test harness FP32 reference policy.
torch.backends.mudnn.allow_tf32 = False

from transformers.models.deepseek_v3.modeling_deepseek_v3 import (  # noqa: E402
    DeepseekV3TopkRouter,
)


def check(experts, dtype, all_experts):
    torch.manual_seed(871)
    config = SimpleNamespace(
        num_experts_per_tok=experts if all_experts else experts // 2,
        num_local_experts=experts,
        hidden_size=16,
        routed_scaling_factor=2.5,
        n_group=2,
        topk_group=1,
        norm_topk_prob=True,
    )
    router = DeepseekV3TopkRouter(config).to("musa")
    weight = torch.randn(experts, 16, device="cpu") * 0.1
    with torch.no_grad():
        router.weight.copy_(weight)
    weight.requires_grad_()
    host = torch.randn(2, 3, 16, device="cpu").to(dtype).requires_grad_()
    value = host.detach().to("musa").requires_grad_()
    forward = replace_deepseek_router_topk(DeepseekV3TopkRouter.forward)
    logits, weights, indices = forward(router, value)
    ids = indices.cpu()
    assert ((ids >= 0) & (ids < experts)).all()
    assert all(row.unique().numel() == config.num_experts_per_tok for row in ids)

    # Independent dense expert-weight representation: when k=N every expert
    # must occur once; otherwise one selected group contributes all its members.
    scores = (host.float().reshape(-1, 16) @ weight.T).sigmoid()
    if all_experts:
        selected = torch.ones_like(scores, dtype=torch.bool)
    else:
        groups = scores.reshape(-1, 2, experts // 2)
        group_scores = groups.sort(descending=True).values[..., :2].sum(-1)
        chosen = group_scores.argmax(-1)
        selected = (
            (torch.arange(2)[None, :, None] == chosen[:, None, None])
            .expand_as(groups)
            .reshape_as(scores)
        )
    reference = scores * selected
    reference = reference / (reference.sum(-1, keepdim=True) + 1e-20) * 2.5
    dense = torch.zeros_like(logits).scatter(1, indices, weights)
    torch.testing.assert_close(dense.cpu(), reference, atol=1e-6, rtol=1e-5)
    coefficient = torch.randn_like(reference)
    (dense * coefficient.to("musa")).sum().backward()
    (reference * coefficient).sum().backward()
    torch.testing.assert_close(value.grad.cpu(), host.grad)
    torch.testing.assert_close(
        router.weight.grad.cpu(), weight.grad, atol=1e-6, rtol=1e-5
    )
    with torch.no_grad():
        _, w2, i2 = forward(router, value)
    torch.testing.assert_close(w2, weights, atol=0, rtol=0)
    assert torch.equal(i2, indices)
    print(
        json.dumps(
            dict(
                experts=experts,
                dtype=str(dtype),
                all_experts=all_experts,
                status="passed",
            )
        ),
        flush=True,
    )


def selection_contract():
    def original(owner, value):
        return torch.topk(value, k=owner.top_k, dim=-1, sorted=False)

    owner = SimpleNamespace(num_experts=8, top_k=5)
    value = torch.tensor(
        [
            [1, 2, 3, 4, -float("inf"), -float("inf"), -float("inf"), -float("inf")],
            [-float("inf")] * 8,
            [1.0] * 8,
            [float("nan"), float("inf"), 1, 2, 3, 4, 5, -float("inf")],
        ],
        device="musa",
        requires_grad=True,
    )
    wrapped = replace_deepseek_router_topk(original)
    native_topk = torch.topk
    actual = wrapped(owner, value)
    assert type(actual) is torch.return_types.topk
    assert torch.topk is native_topk
    ids = actual.indices.cpu()
    assert all(row.unique().numel() == 5 for row in ids)
    assert ((ids >= 0) & (ids < 8)).all()
    expected = value.detach().cpu().topk(5).values
    torch.testing.assert_close(actual.values.cpu(), expected, equal_nan=True)
    torch.testing.assert_close(
        actual.values, value.gather(1, actual.indices), equal_nan=True
    )
    actual.values.backward(torch.ones_like(actual.values))
    torch.testing.assert_close(
        value.grad, torch.zeros_like(value).scatter(1, actual.indices, 1)
    )
    print(
        "SELECTION: masked rows/ties/nonfinite/return type/gradient/global ownership passed",
        flush=True,
    )


if __name__ == "__main__":
    selection_contract()
    for experts in (8, 64, 256):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for all_experts in (False, True):
                check(experts, dtype, all_experts)
