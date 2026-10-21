"""Measure actual Inductor and debug-backend placement, without hiding copies."""

import torch


def main():
    from torch._dynamo.utils import counters
    from transformers import ZayaConfig
    from transformers.models.zaya.modeling_zaya import ZayaQKNorm

    import training_musa_adaptor as adaptor

    assert adaptor.is_applied("transformers.zaya.qk-norm.precise-musa.torch29")
    for backend in ("inductor", "eager"):
        model = ZayaQKNorm(ZayaConfig(head_dim=16, num_key_value_heads=2)).to("musa")
        q = torch.randn(2, 3, 2, 16, device="musa", requires_grad=True)
        k = torch.randn_like(q, requires_grad=True)
        fn = torch.compile(model, fullgraph=True, backend=backend)

        def step(fn=fn, q=q, k=k, model=model):
            out = fn(q, k)
            return torch.autograd.grad(
                out, (q, k, model.temp), tuple(torch.ones_like(x) for x in out)
            )

        for _ in range(2):
            step()
        before = counters["stats"]["unique_graphs"]
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True
        ) as profiler:
            step()
        assert counters["stats"]["unique_graphs"] == before
        copies = []

        def walk(event, copies=copies):
            if event.name == "aten::copy_":
                inputs = getattr(event.extra_fields, "inputs", ())
                if len(inputs) >= 2 and all(hasattr(x, "device") for x in inputs[:2]):
                    dst, src = (str(x.device) for x in inputs[:2])
                    if dst.startswith("cpu") and src.startswith("musa"):
                        copies.append(list(inputs[0].sizes))
            for child in event.children:
                walk(child)

        for event in profiler.profiler.kineto_results.experimental_event_tree():
            walk(event)
        if backend == "inductor":
            assert not copies, copies
        else:
            # Explicit debug-backend limit: its native FP64 ATen operators
            # currently copy to CPU. Do not describe this as device execution.
            assert copies
        print(
            f"PROFILE backend={backend} D2H={len(copies)} shapes={copies[:3]}",
            flush=True,
        )
        torch.compiler.reset()


if __name__ == "__main__":
    main()
