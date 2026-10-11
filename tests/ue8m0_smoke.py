"""Explicit real-device UE8M0 byte, layout and in-place ownership checks."""

import json

import torch

import training_musa_adaptor as adaptor


def main():
    adaptor.install()
    dtype = torch.float8_e8m0fnu
    rows = []
    values = torch.tensor(
        [
            0.0,
            -0.0,
            0.25,
            0.5,
            1.0,
            1.25,
            1.5,
            2.0,
            3.0,
            -1.0,
            float("nan"),
            float("inf"),
            -float("inf"),
            2.0**-127,
            2.0**127,
        ]
    )
    layouts = [
        values,
        torch.arange(24, dtype=torch.float32).reshape(4, 6).t(),
        torch.arange(48, dtype=torch.float32)
        .reshape(2, 3, 2, 4)
        .to(memory_format=torch.channels_last),
    ]
    for index, host in enumerate(layouts):
        expected = host.to(dtype)
        source = host.to("musa")
        rng = torch.musa.get_rng_state().clone()
        actual = source.to(dtype=dtype)
        assert actual.device == source.device and actual.dtype == dtype
        assert actual.stride() == expected.stride()
        assert actual.data_ptr() != source.data_ptr()
        assert torch.equal(actual.view(torch.uint8).cpu(), expected.view(torch.uint8))
        decoded = actual.float()
        reference = expected.float()
        assert decoded.stride() == reference.stride()
        assert torch.equal(decoded.cpu().view(torch.int32), reference.view(torch.int32))
        assert torch.equal(torch.musa.get_rng_state(), rng)
        rows.append(
            dict(
                case="encode-decode",
                layout=index,
                shape=list(host.shape),
                stride=list(actual.stride()),
            )
        )
    raw = torch.arange(256, dtype=torch.uint8)
    encoded = raw.to("musa").view(dtype)
    actual = encoded.float().cpu()
    expected = raw.view(dtype).float()
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    powers = torch.pow(
        torch.tensor(2.0, dtype=torch.float64),
        torch.arange(-127, 128, dtype=torch.float64),
    ).float()
    torch.testing.assert_close(actual[:255], powers, atol=0, rtol=0)
    assert torch.isnan(actual[-1])
    destination = torch.empty(256, device="musa", dtype=torch.float32)
    assert destination.copy_(encoded) is destination
    assert torch.equal(destination.cpu().view(torch.int32), expected.view(torch.int32))
    rows.append(dict(case="all-byte-decoding-and-copy", patterns=256))
    src = (
        torch.tensor([1.0, 2.0, 4.0]).to(dtype).view(torch.uint8).to("musa").view(dtype)
    )
    storage = torch.zeros(3, 4, device="musa")
    dest = storage.t()
    pointer, version = dest.data_ptr(), dest._version
    before = src.view(torch.uint8).cpu().clone()
    result = dest.copy_(src)
    assert (
        result is dest and dest.data_ptr() == pointer and dest._version == version + 1
    )
    assert torch.equal(dest.cpu(), torch.tensor([1.0, 2.0, 4.0]).expand(4, 3))
    assert torch.equal(src.view(torch.uint8).cpu(), before)
    rows.append(
        dict(case="strided-broadcast-copy", identity_storage_version_preserved=True)
    )
    try:
        dest.copy_(src.reshape(3, 1))
    except RuntimeError:
        pass
    else:
        raise AssertionError("invalid broadcast accepted")
    records = {r["id"]: r["status"] for r in adaptor.report()["patches"]}
    for name in ["to-cpu-conversion", "float-cpu-conversion", "copy-fp32-conversion"]:
        assert records["torch.ops.ue8m0." + name] == "applied"
    print(json.dumps(dict(status="passed", cases=rows), indent=2))


if __name__ == "__main__":
    main()
