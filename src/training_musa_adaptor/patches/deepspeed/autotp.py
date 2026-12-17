"""AutoTP first-batch input consistency."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def replace_autotp_input_check(original: Any) -> Any:
    import torch

    from ..._engine.compat import has_positional_signature

    if (
        not hasattr(torch, "musa")
        or getattr(torch._C, "_has_cuda", False)
        or not has_positional_signature(original, ("self", "model"))
    ):
        return None

    from deepspeed.accelerator import get_accelerator

    def host_snapshot(value):
        if (
            type(value) in (torch.Tensor, torch.nn.Parameter)
            and value.device.type == "musa"
        ):
            return value.detach().cpu()
        return value

    @functools.wraps(original)
    def _configure_tensor_parallel_states(self, model):
        previous_handle = getattr(self, "first_dataloader_check", None)
        result = original(self, model)
        if torch.device(get_accelerator().device_name()).type != "musa":
            return result
        # Keep the original handle, position, with_kwargs flag and removal on
        # success. Only change what the checker serializes, never model inputs.
        handle = getattr(self, "first_dataloader_check", None)
        if handle is None or handle is previous_handle:
            return result
        hooks = self.module._forward_pre_hooks
        hook_id = handle.id
        check = hooks.get(hook_id)
        if (
            hook_id not in self.module._forward_pre_hooks_with_kwargs
            or getattr(check, "__module__", None) != original.__module__
            or not has_positional_signature(check, ("module", "args", "kwargs"))
        ):
            return result

        @functools.wraps(check)
        def check_dataloader_inputs_same_across_ranks(module, args, kwargs):
            if self.mpu.get_tensor_model_parallel_rank() == 0:
                args = tuple(host_snapshot(value) for value in args)
                kwargs = {key: host_snapshot(value) for key, value in kwargs.items()}
            return check(module, args, kwargs)

        hooks[hook_id] = check_dataloader_inputs_same_across_ranks
        return result

    return _configure_tensor_parallel_states


PATCHES = (
    AttrPatch(
        id="deepspeed.autotp.musa-input-consistency",
        target="deepspeed.runtime.engine:DeepSpeedEngine._configure_tensor_parallel_states",
        replace=replace_autotp_input_check,
        version_gates=("deepspeed >=0.19.3,<0.20.3",),
        rationale="AutoTP pickles the TP source's MUSA input device into the first-batch broadcast. Peers reconstruct tensors on that device and can hang copying/comparing them while the source waits in the equality all-reduce.",
        strategy="Stage top-level plain MUSA tensors in the source rank's one-shot diagnostic args/kwargs on CPU. Run the native comparison, object broadcast and equality reduction on the original TP group. Keep the training tensors, existing setup restrictions and hook handle. No per-step copy after the native check succeeds.",
        upstream="DeepSpeed 0.19.3-0.20.2 broadcasts device tensors in the TP input hook. In v0.20.3 (9ffa2e8), _configure_tensor_parallel_states calls _to_check_payload on every rank before broadcast and comparison. The native hook passed matching and mismatched inputs on two S5000s with this patch disabled. See PATCH_LEDGER.",
        remove_when="The original input check completes for matching and rejects differing TP inputs on S5000, including TP=2/EP=2 ZeRO training with this repair disabled.",
    ),
)
