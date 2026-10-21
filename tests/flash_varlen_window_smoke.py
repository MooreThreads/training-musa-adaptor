"""TE's full causal window through native packed MATE, including recompute."""

import torch
from flash_attn import flash_attn_varlen_func
from flash_gqa_smoke import check
from torch.utils.checkpoint import checkpoint


def packed(q, k, v, **options):
    cu = torch.arange(q.shape[0] + 1, device=q.device, dtype=torch.int32) * q.shape[1]
    result = flash_attn_varlen_func(
        q.flatten(0, 1),
        k.flatten(0, 1),
        v.flatten(0, 1),
        cu,
        cu,
        q.shape[1],
        k.shape[1],
        **options,
    )
    return result.view_as(q)


def recompute(q, k, v, **options):
    with torch.no_grad():
        first = packed(q, k, v, **options)
    result = checkpoint(
        lambda q, k, v: packed(q, k, v, **options), q, k, v, use_reentrant=True
    )
    torch.testing.assert_close(first, result, atol=0, rtol=0)
    return result


def main():
    torch.manual_seed(123)
    source = [torch.randn(2, 129, h, 256, dtype=torch.bfloat16) / 4 for h in (16, 2, 2)]
    dy = torch.randn(source[0].shape, dtype=torch.bfloat16) / 32
    check(source, dy, True, window=(-1, 0), implementation=recompute)
    print(
        "PASS TE causal window, native varlen, no_grad and checkpoint backward",
        flush=True,
    )


if __name__ == "__main__":
    main()
