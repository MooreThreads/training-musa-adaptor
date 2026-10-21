"""Compile the EOMT SDPA transformation, including a finite fully masked row."""

import torch
import torch_musa  # noqa: F401
from torch.nn.attention import SDPBackend, sdpa_kernel

from training_musa_adaptor.patches.transformers.model_shapes import (
    replace_eomt_sdpa_mask_dtype,
)


def original(self, hidden_states, attention_mask=None, **kwargs):
    return (
        torch.nn.functional.scaled_dot_product_attention(
            hidden_states, kwargs["key"], kwargs["value"], attn_mask=attention_mask
        )
        .transpose(1, 2)
        .contiguous()
    )


wrapped = replace_eomt_sdpa_mask_dtype(original)


class AttentionCore(torch.nn.Module):
    def forward(self, query, key, value, mask):
        return wrapped(self, query, mask, key=key, value=value)


def main():
    import training_musa_adaptor as tma

    torch.backends.mudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    for dtype in (torch.float16, torch.bfloat16):
        torch.manual_seed(149)
        model = AttentionCore()
        compiled = torch.compile(model, fullgraph=True)
        inputs = [
            torch.randn(2, 2, 7, 4, device="musa", dtype=dtype, requires_grad=True)
            for _ in range(3)
        ]
        reference = [x.detach().clone().requires_grad_() for x in inputs]
        mask = torch.ones(2, 2, 7, 7, device="musa", dtype=torch.float32)
        mask[..., 0] = -1e9
        mask[0, 0, 0] = -1e9
        saved_mask = mask.clone()
        with sdpa_kernel(SDPBackend.MATH), torch.autocast("musa", dtype=dtype):
            actual = compiled(*inputs, mask)
            expected = model(*reference, mask)
        torch.testing.assert_close(actual, expected)
        actual.float().sum().backward()
        expected.float().sum().backward()
        for value, ref in zip(inputs, reference, strict=True):
            torch.testing.assert_close(value.grad, ref.grad)
        with sdpa_kernel(SDPBackend.MATH), torch.autocast("musa", dtype=dtype):
            torch.testing.assert_close(compiled(*inputs, mask), expected)
        torch.testing.assert_close(mask, saved_mask, rtol=0, atol=0)
        print(
            dtype,
            "EOMT SDPA Inductor fullgraph forward/backward/reuse PASS",
            flush=True,
        )
    assert tma.is_applied("torch.dynamo.native-contiguous-binding")
    assert tma.is_applied("torch.dynamo.sdpa.native-override")


if __name__ == "__main__":
    main()
