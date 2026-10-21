"""Default stream FX identity and real MUSA cross-stream execution."""

import torch


def main():
    torch.manual_seed(19)
    device = torch.device("musa:0")
    producer = torch.Stream(device=device)
    caller = torch.musa.Stream(device=device)
    graph_targets = []

    def fn(x):
        default = torch.musa.default_stream(x.device)
        current = torch.musa.current_stream(x.device)
        producer.wait_stream(current)
        with torch.musa.stream(producer):
            value = x.square() + 3
        default.wait_stream(producer)
        current.wait_stream(default)
        return value * 2

    def backend(graph, inputs):
        graph_targets.extend((node.op, node.target) for node in graph.graph.nodes)
        return graph.forward

    for selected in (backend, "inductor"):
        torch.compiler.reset()
        compiled = torch.compile(fn, backend=selected, fullgraph=True)
        for context in (torch.musa.stream(None), torch.musa.stream(caller)):
            with context:
                previous = torch.musa.current_stream(device).stream_id
                for step in range(3):
                    torch.compiler.cudagraph_mark_step_begin()
                    x = torch.arange(32, device=device, dtype=torch.float32) + step
                    actual = compiled(x)
                    torch.testing.assert_close(
                        actual.cpu(),
                        ((torch.arange(32).float() + step).square() + 3) * 2,
                    )
                    assert torch.musa.current_stream(device).stream_id == previous
        value = torch.arange(8, device=device, dtype=torch.float32, requires_grad=True)
        output = compiled(value)
        output.sum().backward()
        torch.testing.assert_close(value.grad.cpu(), 4 * torch.arange(8).float())
    assert ("call_function", torch.musa.default_stream) in graph_targets
    assert (
        sum(op == "call_method" and name == "wait_stream" for op, name in graph_targets)
        >= 3
    )
    print(
        "PASS: default stream identity/waits in FX, native execution and Inductor values/gradients, caller stream restored"
    )


if __name__ == "__main__":
    main()
