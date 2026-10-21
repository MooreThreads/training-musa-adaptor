"""MUSA extern BMM values/gradients, output identity and graph replay."""

import torch
import torch_musa  # noqa: F401

# Load the device backend before Inductor captures its runtime interfaces.
# isort: split
import torch._inductor.kernel.bmm  # noqa: F401
from torch._inductor.select_algorithm import extern_kernels


def main():
    import training_musa_adaptor as tma

    assert tma.is_applied("torch.inductor.bmm.musa-singleton-strides")
    torch.backends.mudnn.allow_tf32 = False
    torch.manual_seed(193)
    bmm = extern_kernels.bmm
    cases = 0
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for kind in (
            "row",
            "column",
            "batch",
            "both",
            "broadcast",
            "broadcast_right",
            "offset",
        ):
            if kind == "row":
                a = torch.randn(8, 16, device="musa", dtype=dtype).as_strided(
                    (8, 1, 16), (16, 0, 1)
                )
                b = torch.randn(8, 9, 16, device="musa", dtype=dtype).transpose(1, 2)
            elif kind == "column":
                a = torch.randn(8, 9, 16, device="musa", dtype=dtype)
                b = torch.randn(8, 16, device="musa", dtype=dtype).as_strided(
                    (8, 16, 1), (16, 1, 0)
                )
            elif kind == "batch":
                a = torch.randn(9, 16, device="musa", dtype=dtype).as_strided(
                    (1, 9, 16), (0, 16, 1)
                )
                b = torch.randn(16, 7, device="musa", dtype=dtype).as_strided(
                    (1, 16, 7), (0, 7, 1)
                )
            elif kind == "both":
                a = torch.randn(8, 9, device="musa", dtype=dtype).as_strided(
                    (8, 9, 1), (9, 1, 0)
                )
                b = torch.randn(8, 7, device="musa", dtype=dtype).as_strided(
                    (8, 1, 7), (7, 0, 1)
                )
            elif kind == "broadcast":
                a = torch.randn(16, device="musa", dtype=dtype).as_strided(
                    (8, 1, 16), (0, 0, 1)
                )
                b = torch.randn(8, 16, 9, device="musa", dtype=dtype)
            elif kind == "broadcast_right":
                a = torch.randn(8, 16, device="musa", dtype=dtype).as_strided(
                    (8, 1, 16), (16, 0, 1)
                )
                b = (
                    torch.randn(9, 16, device="musa", dtype=dtype)
                    .transpose(0, 1)
                    .unsqueeze(0)
                    .expand(8, -1, -1)
                )
            else:
                a = torch.randn(260, device="musa", dtype=dtype).as_strided(
                    (8, 1, 16), (32, 0, 1), 3
                )
                b = torch.randn(8, 16, 9, device="musa", dtype=dtype)
            a.requires_grad_()
            b.requires_grad_()
            ac = a.detach().cpu().clone().requires_grad_()
            bc = b.detach().cpu().clone().requires_grad_()
            expected = torch.bmm(ac, bc)
            actual = bmm(a, b)
            torch.testing.assert_close(actual.cpu(), expected)
            grad = torch.randn(actual.shape, dtype=dtype)
            actual.backward(grad.to("musa"))
            expected.backward(grad)
            torch.testing.assert_close(a.grad.cpu(), ac.grad)
            torch.testing.assert_close(b.grad.cpu(), bc.grad)
            with torch.no_grad():
                shape = actual.shape
                stride = (shape[1] * shape[2], shape[2], 1)
                stride = tuple(
                    0 if n == 1 else s for n, s in zip(shape, stride, strict=True)
                )
                storage = torch.empty(actual.numel() + 5, device="musa", dtype=dtype)
                out = storage.as_strided(shape, stride, 2)
                before = out.stride(), out.storage_offset(), out.data_ptr()
                assert bmm(input=a, mat2=b, out=out) is out
                assert before == (out.stride(), out.storage_offset(), out.data_ptr())
                torch.testing.assert_close(out.cpu(), expected.detach())
            cases += 1
    # Real capture uses only metadata views; no device allocation for this layout.
    a = torch.randn(8, 16, device="musa").as_strided((8, 1, 16), (16, 0, 1))
    b = torch.randn(8, 9, 16, device="musa").transpose(1, 2)
    out = torch.empty(8, 1, 9, device="musa")
    for _ in range(3):
        bmm(a, b, out=out)
    torch.musa.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        bmm(a, b, out=out)
    a.add_(1)
    graph.replay()
    torch.testing.assert_close(out.cpu(), torch.bmm(a.cpu(), b.cpu()))
    for shape in ((0, 1, 16), (8, 0, 16)):
        x = torch.empty(shape, device="musa")
        y = torch.empty(shape[0], 16, 9, device="musa")
        torch.testing.assert_close(bmm(x, y).cpu(), torch.bmm(x.cpu(), y.cpu()))
    print(
        cases,
        "BMM CPU-reference forward/backward/out cases plus graph replay and empty inputs PASS",
        flush=True,
    )


if __name__ == "__main__":
    main()
