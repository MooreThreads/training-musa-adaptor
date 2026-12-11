"""Batched threshold backward for ZeRO linear derivatives."""

from __future__ import annotations

from typing import Any

from ..._engine import HookPatch

_threshold_library: Any = None


def install_batched_threshold() -> bool:
    """Broadcast the unbatched activation through the active vmap level."""
    import torch

    global _threshold_library
    if _threshold_library is not None:
        return True
    op = "aten::threshold_backward"
    key = "FuncTorchBatched"
    # Avoid replacing third-party batching or MUSA implementations. These
    # dispatcher registrations come from the audited generated source files.
    dump = torch._C._dispatch_dump(op).splitlines()
    if (
        not hasattr(torch, "musa")
        or not hasattr(torch.library, "get_kernel")
        or not any(
            line.startswith(key + ": registered at ")
            and "/functorch/BatchRulesBinaryOps.cpp:" in line
            for line in dump
        )
        or not any(
            line.startswith("PrivateUse1: registered at ")
            and "/ATen/RegisterMUSA.cpp:" in line
            for line in dump
        )
    ):
        return False
    native = torch.library.get_kernel(op, key)
    ft = torch._C._functorch

    def threshold_backward(keys, grad_output, self, threshold):
        if (
            type(self) is torch.Tensor
            and type(grad_output) is torch.Tensor
            and self.device.type == "musa"
            and grad_output.device == self.device
            and self.layout == grad_output.layout == torch.strided
            and not self.is_nested
            and not grad_output.is_nested
            and self.dtype == grad_output.dtype == torch.float32
            and ft.is_batchedtensor(grad_output)
            and not ft.is_batchedtensor(self)
            and self.shape == grad_output.shape
        ):
            level = ft.maybe_current_level()
            if level is not None:
                grad, dim = ft._unwrap_batched(grad_output, level)
                if dim is not None:
                    self = ft._add_batch_dim(
                        self.expand(grad.size(dim), *self.shape), 0, level
                    )
        return native.call_boxed(keys, grad_output, self, threshold)

    lib = torch.library.Library("aten", "IMPL")
    try:
        lib.impl(
            "threshold_backward",
            threshold_backward,
            key,
            with_keyset=True,
            allow_override=False,
        )
    except BaseException:
        lib._destroy()
        raise
    _threshold_library = lib
    return True


def uninstall_batched_threshold() -> None:
    global _threshold_library
    if _threshold_library is not None:
        import torch

        # Library._destroy removes the Python registration tracking key.
        # Defer cleanup while a later writer owns that key.
        dump = torch._C._dispatch_dump("aten::threshold_backward")
        if not any(
            line.startswith(f"FuncTorchBatched: registered at {__file__}:")
            for line in dump.splitlines()
        ):
            raise RuntimeError(
                "another registration owns the threshold_backward batching rule"
            )
        _threshold_library._destroy()
        _threshold_library = None


PATCHES = (
    HookPatch(
        id="deepspeed.func.musa-batched-threshold-backward",
        trigger="deepspeed.runtime.zero.linear",
        run=install_batched_threshold,
        undo=uninstall_batched_threshold,
        version_gates=("torch_musa >=2.13,<2.14",),
        rationale="Jacrev over ReLU supplies a batched cotangent and an unbatched activation, but MUSA allocates the gradient using only the activation shape.",
        strategy="For the equal-logical-shape FP32 MUSA vmap case give the activation a matching batch dimension via expand, then call the captured native batching rule. Keep ordinary backward outside the Python dispatcher.",
        upstream="PyTorch v2.13.0 BatchRulesBinaryOps.cpp and torch.library.get_kernel; torch_musa Binary.cpp ThresholdBwd at be2118c4 and ea6d1acc.",
        remove_when="The native MUSA batching path passes jacrev and the non-leading vmap/cotangent cases without adaptation.",
    ),
)
