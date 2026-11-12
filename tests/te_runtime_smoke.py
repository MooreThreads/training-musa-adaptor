"""Fresh-process TE import orders, device contexts, autocast and real capture."""

import sys


def main():
    order = sys.argv[1]
    # Import order is part of this fresh-process acceptance test.  Since
    # a355629 auto-activation fires only for allowlisted training frameworks
    # (megatron.bridge, ms_swift), a TE-only process applies patches through
    # the documented explicit entry: tma.install() late-patches
    # already-imported attr targets, while hook boundaries that ran before
    # the install report phase_missed.  The tma order installs before any
    # framework import and is the only order that can catch vendor hook
    # boundaries on builds whose root init clobbers torch queries.
    # isort: off
    if order == "tma":
        import training_musa_adaptor as tma

        tma.install()
        import torch
        import transformer_engine  # noqa: F401
    elif order == "te":
        import transformer_engine  # noqa: F401
        import torch
        import training_musa_adaptor as tma

        tma.install()
    elif order == "transformers":
        from transformers import Trainer  # noqa: F401
        import torch
        import transformer_engine  # noqa: F401
        import training_musa_adaptor as tma

        tma.install()
    else:
        import torch
        import torch_musa  # noqa: F401
        import transformer_engine  # noqa: F401
        import training_musa_adaptor as tma

        tma.install()
    # isort: on

    from importlib.metadata import version

    build = version("transformer-engine")
    probes = {
        "2.13.0+213a232e": "te.musa.runtime-state-probes",
        "2.13.0+4d33acc2": "te.musa.runtime-state-probes.te2134d33",
    }.get(build)
    # Vendor builds past 4d33acc2 (installed: 2.13.0+2f2df9fb) removed the
    # root-init default-device/autocast/capture clobbers, keeping only the
    # is_available/_get_available_device_type getters; both probes variants
    # stay gated out there while the native queries answer truthfully.  On
    # gated-in builds the probes apply only in the tma order — installs that
    # start after the TE root import have already missed the hook boundary.
    if probes is None:
        assert not tma.is_applied("te.musa.runtime-state-probes")
        assert not tma.is_applied("te.musa.runtime-state-probes.te2134d33")
    elif order == "tma":
        assert tma.is_applied(probes)
    else:
        assert not tma.is_applied(probes)
    from transformer_engine.pytorch import utils as te_utils
    from transformer_engine.pytorch.module import base as te_base

    # The MUSA dtype helper replacement covers the whole audited 2.13 line;
    # explicit install late-patches the already-imported utils module in
    # every order.
    assert tma.is_applied("te.musa.autocast-dtype.te2134d33")
    assert te_base.torch_get_autocast_gpu_dtype is te_utils.torch_get_autocast_gpu_dtype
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
            # The replaced TE helper reads the live MUSA autocast state.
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
