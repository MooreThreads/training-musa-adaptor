"""Capture and replay fresh allocations in every requested mode on a real device."""

import json

import torch

import training_musa_adaptor as adaptor

PATCH_ID = "torch.musa-graph.relaxed-capture-allocation"


def main():
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    (record,) = [r for r in adaptor.report()["patches"] if r["id"] == PATCH_ID]
    assert record["status"] == "applied", record
    ops = {
        # A new block of a different size, the same size, and a fresh segment.
        "float_cast": lambda x: x.float() * 2,
        "add_new": lambda x: x + 1,
        "fresh_segment": lambda x: torch.zeros(64 << 20, device=x.device)[: x.numel()]
        + x.float(),
    }
    for mode in (None, "global", "thread_local", "relaxed"):
        for name, op in ops.items():
            static = torch.randn(1024, device="musa", dtype=torch.float16)
            torch.musa.synchronize()
            graph = torch.musa.MUSAGraph()
            kwargs = {} if mode is None else {"capture_error_mode": mode}
            with torch.musa.graph(graph, **kwargs):
                captured = op(static)
            static.copy_(torch.randn_like(static))
            graph.replay()
            torch.musa.synchronize()
            torch.testing.assert_close(captured, op(static), rtol=0, atol=0)
            print(
                json.dumps(dict(mode=mode or "default", op=name, status="passed")),
                flush=True,
            )


if __name__ == "__main__":
    main()
