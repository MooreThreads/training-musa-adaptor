"""Independent dtype-only UE8M0 decoding, without encoder/float patch IDs."""

import json

import torch

import training_musa_adaptor as adaptor


def main():
    adaptor.install()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise SystemExit(77)
    dtype = torch.float8_e8m0fnu
    raw = torch.arange(256, dtype=torch.int16).to(torch.uint8)
    layouts = [
        raw,
        raw.reshape(16, 16).t(),
        raw[::2],
        raw[0],
        raw[:0],
        raw[:120].reshape(2, 3, 4, 5).contiguous(memory_format=torch.channels_last),
    ]
    cases = 0
    for payload in layouts:
        source = payload.to("musa").view(dtype)
        before = source.view(torch.uint8).cpu().clone()
        version = source._version
        rng = torch.musa.get_rng_state()
        for fmt in (torch.preserve_format, torch.contiguous_format):
            expected = payload.view(dtype).to(torch.float32, memory_format=fmt)
            actual = source.to(dtype=torch.float32, copy=True, memory_format=fmt)
            assert actual.dtype == torch.float32 and actual.device == source.device
            assert actual.stride() == expected.stride()
            assert torch.equal(
                actual.cpu().view(torch.int32), expected.view(torch.int32)
            )
            if actual.numel():
                assert actual.data_ptr() != source.data_ptr()
            cases += 1
        if payload.ndim == 4:
            actual = source.to(
                torch.float32, False, False, memory_format=torch.channels_last
            )
            expected = payload.view(dtype).to(
                torch.float32, memory_format=torch.channels_last
            )
            assert actual.stride() == expected.stride()
            assert torch.equal(
                actual.cpu().view(torch.int32), expected.view(torch.int32)
            )
            cases += 1
        assert torch.equal(source.view(torch.uint8).cpu(), before)
        assert source._version == version and torch.equal(
            torch.musa.get_rng_state(), rng
        )
    state = {r["id"]: r["status"] for r in adaptor.report()["patches"]}
    assert state["torch.ops.ue8m0.to-fp32-conversion"] == "applied"
    print(
        json.dumps(
            {
                "status": "passed",
                "all_codes": 256,
                "layout_overload_cases": cases,
                "rng_and_source_unchanged": True,
            }
        )
    )


if __name__ == "__main__":
    main()
