"""Real fullgraph must guard native MUSA autocast state and dtype switches."""

import sys

import torch
import torch_musa  # noqa: F401
import transformer_engine  # noqa: F401


def main():
    from torch._inductor import compile as inductor_compile

    import training_musa_adaptor as tma

    graphs = []

    def backend(gm, inputs):
        graphs.append(gm)
        return inductor_compile(gm, inputs)

    def function(x):
        enabled = torch.is_autocast_enabled("musa")
        return (x @ x.T) + (2.0 if enabled else -2.0)

    compiled = torch.compile(function, backend=backend, fullgraph=True)
    torch.manual_seed(37)
    base = torch.randn(8, 8, device="musa")
    counts = []
    for enabled, dtype in (
        (False, torch.bfloat16),
        (True, torch.bfloat16),
        (False, torch.bfloat16),
        (True, torch.float16),
    ):
        x = base.detach().clone().requires_grad_()
        ref = base.detach().clone().requires_grad_()
        with torch.autocast("musa", enabled=enabled, dtype=dtype):
            actual = compiled(x)
            expected = function(ref)
        print(
            "state",
            enabled,
            str(dtype),
            "graphs",
            len(graphs),
            "actual",
            actual.dtype,
            "expected",
            expected.dtype,
            flush=True,
        )
        torch.testing.assert_close(actual, expected)
        assert actual.dtype == (dtype if enabled else torch.float32)
        actual.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(x.grad, ref.grad)
        counts.append(len(graphs))
    assert (
        counts[1] > counts[0] and counts[2] == counts[1] and counts[3] > counts[2]
    ), counts
    assert tma.is_applied("torch.dynamo.autocast.native-probe")
    assert tma.is_applied("torch.aot-autograd.musa-autocast-cache-key")
    from torch._dynamo.utils import counters

    hits = counters["aot_autograd"]["autograd_cache_hit"]
    print("AOT cache hits", hits, flush=True)
    if "--expect-cache-hit" in sys.argv:
        assert hits >= 3, hits
    print(
        "MUSA autocast fullgraph/Inductor forward-backward and state/dtype guards PASS",
        counts,
        flush=True,
    )


if __name__ == "__main__":
    main()
