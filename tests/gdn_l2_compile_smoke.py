"""FLA L2's rounded-output backward contract under MUSA fullgraph compile."""

import torch

import training_musa_adaptor as tma

tma.install()

from fla.modules.l2norm import l2norm  # noqa: E402

from training_musa_adaptor.ops.qwen35_gdn_compile import native_compile  # noqa: E402


def main():
    from training_musa_adaptor.patches.mcore_bridge import qwen35_gdn_compile as patch

    normalize, _ = patch._native_regions(patch._native_handles(l2norm))
    namespace = torch.ops.training_musa_adaptor
    for operation, shape, dtype in (
        (namespace.qwen35_gdn_l2_fwd.default, (2, 65, 2, 128), torch.bfloat16),
        (namespace.qwen35_gdn_softplus.default, (2, 65, 4), torch.float32),
    ):
        sample = torch.randn(shape, device="musa", dtype=dtype, requires_grad=True)
        results = torch.library.opcheck(operation, (sample,))
        assert all(value == "SUCCESS" for value in results.values()), results
    compiled = native_compile()(
        normalize,
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": False},
    )
    for length in (64, 65, 128):
        torch.manual_seed(20261030)
        x = torch.randn(
            1, length, 2, 128, device="musa", dtype=torch.bfloat16, requires_grad=True
        )
        reference = x.detach().clone().requires_grad_()
        wanted = l2norm(reference)
        actual = compiled(x)
        grad = torch.randn_like(actual)
        wanted.backward(grad)
        actual.backward(grad)
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
        torch.testing.assert_close(x.grad, reference.grad, rtol=0, atol=0)
    print("FLA_L2_COMPILE_PASS", flush=True)


if __name__ == "__main__":
    main()
