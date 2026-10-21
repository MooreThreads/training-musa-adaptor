"""Fresh-process TE import orders, device contexts, autocast and real capture."""

import sys


def main():
    order = sys.argv[1]
    # Import order is part of this fresh-process acceptance test.
    # isort: off
    if order == "te":
        import transformer_engine  # noqa: F401
        import torch
    elif order == "transformers":
        from transformers import Trainer  # noqa: F401
        import torch
        import transformer_engine  # noqa: F401
    else:
        import torch
        import torch_musa  # noqa: F401
        import transformer_engine  # noqa: F401
    import training_musa_adaptor as tma

    # isort: on

    assert tma.is_applied("te.musa.runtime-state-probes")
    assert torch.get_default_device().type == "cpu"
    for kind in ("cpu", "musa", "meta"):
        with torch.device(kind):
            assert torch.get_default_device().type == kind
            assert torch.empty(0).device.type == kind
        torch.set_default_device(kind)
        assert torch.get_default_device().type == kind
        with torch.device("cpu"):
            assert torch.get_default_device().type == "cpu"
        assert torch.get_default_device().type == kind
        torch.set_default_device(None)
    assert torch.get_default_device().type == "cpu"
    assert not torch.is_autocast_enabled()
    assert not torch.is_autocast_enabled("cpu")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.is_autocast_enabled("cpu")
        assert not torch.is_autocast_enabled("musa")
    x = torch.ones(8, 8, device="musa")
    for dtype in (torch.float16, torch.bfloat16):
        with torch.autocast("musa", dtype=dtype):
            assert torch.is_autocast_enabled()
            assert torch.is_autocast_enabled("musa")
            assert (x @ x).dtype == dtype
            with torch.autocast("musa", enabled=False):
                assert not torch.is_autocast_enabled()
                assert (x @ x).dtype == torch.float32
        assert not torch.is_autocast_enabled()
    graph = torch.musa.MUSAGraph()
    assert not torch.cuda.is_current_stream_capturing()
    for _ in range(3):
        x * 2
    torch.musa.synchronize()
    with torch.musa.graph(graph):
        assert torch.cuda.is_current_stream_capturing()
        assert torch.musa.is_current_stream_capturing()
        y = x * 2
    assert not torch.cuda.is_current_stream_capturing()
    graph.replay()
    torch.testing.assert_close(y, x * 2)
    print(
        order,
        "device contexts, autocast dtype/nesting, capture/replay PASS",
        flush=True,
    )


if __name__ == "__main__":
    main()
