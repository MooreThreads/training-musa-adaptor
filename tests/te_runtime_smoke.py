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

    from importlib.metadata import version

    suffix = ".te2134d33" if version("transformer-engine") == "2.13.0+4d33acc2" else ""
    assert tma.is_applied("te.musa.runtime-state-probes" + suffix)
    from transformer_engine.pytorch import utils as te_utils
    from transformer_engine.pytorch.module import base as te_base

    if suffix:
        assert tma.is_applied("te.musa.autocast-dtype.te2134d33")
        assert (
            te_base.torch_get_autocast_gpu_dtype
            is te_utils.torch_get_autocast_gpu_dtype
        )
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
            if suffix:
                assert te_utils.torch_get_autocast_gpu_dtype() == dtype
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
