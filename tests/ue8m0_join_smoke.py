"""UE8M0 stack/cat byte, shape-error and graph contracts."""

import json

import torch

import training_musa_adaptor as adaptor


def main():
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    native_stack, native_cat = torch.stack.__wrapped__, torch.cat.__wrapped__
    raw = torch.arange(256, dtype=torch.int16).to(torch.uint8).reshape(16, 16)
    cases = 0
    for payload in (raw, raw.t(), raw[:, ::2], raw[:0], raw[0, 0]):
        inputs = [payload.to("musa").view(torch.float8_e8m0fnu) for _ in range(2)]
        before = [x._version for x in inputs]
        rng = torch.musa.get_rng_state()
        for fn in (torch.stack, torch.cat):
            for dim in (0, -1, payload.ndim + 1):
                try:
                    expected = fn([payload, payload], dim=dim)
                except (RuntimeError, IndexError) as error:
                    try:
                        fn(inputs, dim=dim)
                    except type(error) as actual_error:
                        assert str(actual_error) == str(error)
                    else:
                        raise AssertionError("invalid shape/dimension accepted")
                    continue
                output = fn(inputs, dim=dim)
                assert output.dtype == torch.float8_e8m0fnu
                assert output.device == inputs[0].device
                assert torch.equal(output.view(torch.uint8).cpu(), expected)
                assert output.stride() == expected.stride()
                alias_output = fn(tensors=inputs, axis=dim)
                assert torch.equal(alias_output.view(torch.uint8).cpu(), expected)
                if output.numel():
                    assert all(output.data_ptr() != x.data_ptr() for x in inputs)
                cases += 1
        assert before == [x._version for x in inputs]
        assert torch.equal(rng, torch.musa.get_rng_state())
    x = raw.to("musa").t().view(torch.float8_e8m0fnu)
    stream = torch.musa.Stream()
    stream.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(stream):
        for _ in range(3):
            torch.stack([x, x])
            torch.cat([x, x])
    torch.musa.current_stream().wait_stream(stream)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        stacked = torch.stack([x, x])
        joined = torch.cat([x, x])
    x.view(torch.uint8).fill_(255)
    graph.replay()
    for value in (stacked, joined):
        assert torch.all(value.view(torch.uint8).cpu() == 255)
    adaptor.uninstall()
    assert torch.stack is native_stack and torch.cat is native_cat
    adaptor.install()
    assert hasattr(torch.stack, "__wrapped__") and hasattr(torch.cat, "__wrapped__")

    def external_stack(*args, **kwargs):
        return None

    torch.stack = external_stack
    adaptor.uninstall()
    assert torch.stack is external_stack and torch.cat is native_cat
    torch.stack = native_stack
    print(json.dumps({"byte_cases": cases, "graph_replay": True}))


if __name__ == "__main__":
    main()
