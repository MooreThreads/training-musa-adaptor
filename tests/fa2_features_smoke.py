"""FA2 feature loader order, selection boundaries and real dense gradients."""

from unittest.mock import Mock
from unittest.mock import patch as mock_patch

import torch


def reference(inputs, cap, window, causal):
    q, k, v = [x.transpose(1, 2) for x in inputs]
    k, v = (x.repeat_interleave(q.shape[1] // k.shape[1], 1) for x in (k, v))
    scores = q @ k.transpose(-1, -2) * 0.17
    if cap:
        scores = cap * (scores / cap).tanh()
    nq, nk = q.shape[-2], k.shape[-2]
    row, col = torch.arange(nq)[:, None] + nk - nq, torch.arange(nk)[None, :]
    mask = torch.ones(nq, nk, dtype=torch.bool)
    if causal:
        mask &= col <= row
    if window[0] >= 0:
        mask &= col >= row - window[0]
    if window[1] >= 0:
        mask &= col <= row + window[1]
    safe = mask.any(-1, keepdim=True)
    probs = (
        torch.where(safe, scores.masked_fill(~mask, float("-inf")), 0.0).softmax(-1)
        * safe
    )
    return (probs @ v).transpose(1, 2)


def main():
    import flash_attn.flash_attn_interface as native
    from transformers import modeling_flash_attention_utils as fa

    import training_musa_adaptor as adaptor
    from training_musa_adaptor.patches.transformers import fa2_unequal as patch

    installed, _ = fa.lazy_import_flash_attention("flash_attention_2")

    # Public FA functions may already carry the independently selectable
    # dense/window patches. Verify composition as well as each loader order.
    entries = (
        native.flash_attn_func,
        native.flash_attn_varlen_func,
        object(),
        object(),
        object(),
    )
    assert patch.native_provider(*entries[:2])
    base = Mock(return_value=entries)
    for order in (0, 1, "installed"):
        outer, inner = (
            (patch.replace_imports, patch.replace_feature_imports)
            if order == 0
            else (patch.replace_feature_imports, patch.replace_imports)
        )
        dense, packed, *slots = (
            installed
            if order == "installed"
            else outer(inner(base))("flash_attention_2")
        )
        if order != "installed":
            assert tuple(slots) == entries[2:]
        assert patch.native_provider(dense, packed)
        for dtype in (torch.float16, torch.bfloat16):
            tol = 0.005 if dtype == torch.float16 else 0.04
            for nq, nk, width, cap, window in (
                (3, 7, 3, 2.0, (2, 0)),
                (7, 3, 65, 50.0, (-1, -1)),
                (3, 7, 129, 0.0, (2, 1)),
                (1, 7, 12, 0.0, (-1, -1)),
            ):
                torch.manual_seed(883)
                shapes = ((2, nq, 4, width), (2, nk, 2, width), (2, nk, 2, width))
                host = [
                    torch.randn(s).to(dtype).double().requires_grad_() for s in shapes
                ]
                values = [
                    x.detach().to(device="musa", dtype=dtype).requires_grad_()
                    for x in host
                ]
                actual = dense(
                    *values,
                    softmax_scale=0.17,
                    softcap=cap,
                    causal=True,
                    window_size=window,
                )
                expected = reference(host, cap, window, True)
                incoming = torch.randn_like(actual)
                actual.backward(incoming)
                expected.backward(incoming.cpu().double())
                torch.testing.assert_close(
                    actual.cpu().double(), expected, atol=tol, rtol=tol
                )
                for got, want in zip(values, host, strict=True):
                    torch.testing.assert_close(
                        got.grad.cpu().double(), want.grad, atol=tol, rtol=tol
                    )
                print(
                    "PASS order",
                    order,
                    str(dtype),
                    nq,
                    nk,
                    width,
                    cap,
                    window,
                    flush=True,
                )

    raw, apply = Mock(), Mock()
    marker = object()
    raw.return_value = marker
    candidate = patch.replace_feature_dense(raw, apply)
    q, k, v = values
    for options in (
        {"dropout_p": 0.1},
        {"softcap": float("nan")},
        {"window_size": (-2, 0)},
        {"return_attn_probs": True},
        {"alibi_slopes": object()},
        {"deterministic": None},
    ):
        assert candidate(q, k, v, **options) is marker
    assert candidate(q.float(), k.float(), v.float(), softcap=2.0) is marker
    gpu_bool = torch.tensor(True, device="musa")
    with mock_patch.object(
        torch.Tensor, "item", side_effect=AssertionError("selection synchronized")
    ):
        assert candidate(q, k, v, causal=gpu_bool, softcap=2.0) is marker
    apply.assert_not_called()
    raw.reset_mock()
    error = RuntimeError("chosen feature kernel error")
    apply.side_effect = error
    try:
        candidate(q, k, v, softcap=2.0)
    except RuntimeError as caught:
        assert caught is error
    else:
        raise AssertionError("selected error lost")
    raw.assert_not_called()
    print("PASS feature delegation, scalar selection and no retry", flush=True)
    assert adaptor.is_applied("transformers.flash-attention.fa2-features.musa")


if __name__ == "__main__":
    main()
