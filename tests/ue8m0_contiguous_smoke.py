"""Real UE8M0 contiguous payload/layout/alias and graph contracts."""

import json

import torch

import training_musa_adaptor as adaptor


def main():
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    native = torch.Tensor.contiguous.__wrapped__
    raw = torch.arange(256, dtype=torch.int16).to(torch.uint8)
    layouts = [
        raw,
        raw.reshape(16, 16).t(),
        raw[3:201:3],
        raw[7:39],
        raw[0],
        raw[:0],
        raw[:16].reshape(1, 16).expand(4, 16),
        raw.reshape(4, 8, 8)[:, :4],
        raw.reshape(2, 2, 8, 8).contiguous(memory_format=torch.channels_last),
        raw.reshape(2, 2, 2, 4, 8).contiguous(memory_format=torch.channels_last_3d),
    ]
    cases = failures = 0
    for payload in layouts:
        storage_size = payload.untyped_storage().nbytes()
        flat_cpu = torch.empty(0, dtype=torch.uint8).set_(
            payload.untyped_storage(), 0, (storage_size,), (1,)
        )
        flat_device = flat_cpu.to("musa")
        source = flat_device.as_strided(
            payload.shape, payload.stride(), payload.storage_offset()
        ).view(torch.float8_e8m0fnu)
        before = source.view(torch.uint8).cpu().clone()
        version = source._version
        rng = torch.musa.get_rng_state()
        for fmt in (
            torch.contiguous_format,
            torch.channels_last,
            torch.channels_last_3d,
            torch.preserve_format,
        ):
            try:
                expected = payload.contiguous(memory_format=fmt)
            except RuntimeError:
                try:
                    original_result = native(source, memory_format=fmt)
                except RuntimeError as expected_error:
                    try:
                        source.contiguous(memory_format=fmt)
                    except RuntimeError as actual_error:
                        assert str(actual_error) == str(expected_error)
                    else:
                        raise AssertionError("native rejection was lost")
                else:
                    actual_result = source.contiguous(memory_format=fmt)
                    assert (actual_result is source) == (original_result is source)
                    assert actual_result.dtype == original_result.dtype
                    assert actual_result.stride() == original_result.stride()
                    assert torch.equal(
                        actual_result.view(torch.uint8).cpu(),
                        original_result.view(torch.uint8).cpu(),
                    )
                failures += 1
                continue
            output = source.contiguous(memory_format=fmt)
            assert torch.equal(output.view(torch.uint8).cpu(), expected)
            assert output.dtype == source.dtype and output.device == source.device
            assert output.stride() == expected.stride()
            assert output.storage_offset() == expected.storage_offset()
            assert (output is source) == source.is_contiguous(memory_format=fmt)
            if output is not source and output.numel():
                assert output.data_ptr() != source.data_ptr()
            cases += 1
        assert torch.equal(source.view(torch.uint8).cpu(), before)
        assert source._version == version
        assert torch.equal(rng, torch.musa.get_rng_state())
    source = raw.to("musa").reshape(16, 16).t().view(torch.float8_e8m0fnu)
    stream = torch.musa.Stream()
    stream.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(stream):
        for _ in range(3):
            source.contiguous()
    torch.musa.current_stream().wait_stream(stream)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        replayed = source.contiguous()
    source.view(torch.uint8).fill_(255)
    graph.replay()
    assert torch.equal(
        replayed.view(torch.uint8).cpu(), torch.full((16, 16), 255, dtype=torch.uint8)
    )
    assert source.contiguous().contiguous() is not source
    print(
        json.dumps(
            {
                "layouts": len(layouts),
                "success_cases": cases,
                "invalid_formats": failures,
                "graph_replay": True,
            }
        )
    )


if __name__ == "__main__":
    main()
