"""Ulysses parameter prefetch and stage-zero FusedAdam backward semantics."""

from __future__ import annotations

import functools

from ..._engine import AttrPatch


def _nvtx_body(original, names, defaults=()):
    import inspect

    from ..._engine.compat import has_positional_signature

    if (
        not inspect.isfunction(original)
        or original.__module__ != "deepspeed.utils.nvtx"
        or original.__qualname__ != "instrument_w_nvtx.<locals>.wrapped_fn"
    ):
        return None
    fn = inspect.getclosurevars(original).nonlocals.get("func")
    return fn if has_positional_signature(fn, names, defaults) else None


def replace_ulysses_fetch_order(original):
    import torch

    inner = _nvtx_body(original, ("self", "params", "forward"))
    if (
        inner is None
        or not hasattr(torch, "musa")
        or getattr(torch._C, "_has_cuda", False)
    ):
        return None
    from deepspeed.utils import groups

    @functools.wraps(inner)
    def all_gather_params(self, params, forward):
        stream = getattr(
            self, "_PartitionedParameterCoordinator__allgather_stream", None
        )
        if (
            bool(params)
            and isinstance(stream, torch.musa.Stream)
            and getattr(groups.mpu, "__name__", None)
            == "deepspeed.runtime.sequence_parallel.parallel_state_sp"
            and groups._get_sequence_parallel_world_size() > 1
        ):
            current = torch.musa.current_stream(stream.device)
            if stream != current:
                stream.wait_stream(current)
        return original(self, params, forward)

    return all_gather_params


def replace_fused_adam_initial_state(original):
    import torch

    from ..._engine.compat import has_positional_signature

    if (
        not hasattr(torch, "musa")
        or not has_positional_signature(original, ("self",))
        # Only replace initializers that advance the optimizer before training.
        or "step" not in original.__code__.co_names
    ):
        return None
    from deepspeed.ops.adam import FusedAdam

    @functools.wraps(original)
    def initialize_optimizer_states(self):
        opt = self.optimizer
        if (
            type(opt) is not FusedAdam
            or self.fused_adam_legacy
            or self.low_precision_dtype != torch.float16
            or not self.fp32_groups_flat
            or len(opt.param_groups) != len(self.fp32_groups_flat)
            or not all(
                len(group["params"]) == 1
                and group["params"][0] is p
                and p.device.type == "musa"
                and p.dtype == torch.float32
                and not opt.state.get(p)
                and p.grad is None
                for group, p in zip(
                    opt.param_groups, self.fp32_groups_flat, strict=True
                )
            )
        ):
            return original(self)
        # Match FusedAdam's first-use allocation. A dummy step also applies
        # decoupled weight decay and advances bias correction before any data.
        for group, p in zip(opt.param_groups, self.fp32_groups_flat, strict=True):
            opt.state[p].update(
                step=group.setdefault("step", 0),
                exp_avg=torch.zeros_like(p),
                exp_avg_sq=torch.zeros_like(p),
            )

    return initialize_optimizer_states


def replace_fused_adam_backward_scale(original):
    import torch

    inner = _nvtx_body(
        original, ("self", "loss", "retain_graph", "scale_wrt_gas"), (False, True)
    )
    if (
        inner is None
        or not hasattr(torch, "musa")
        or not {
            "torch_autocast_z0_gradscaler",
            "scale_if_loss",
            "ZeROOptimizer",
        }.issubset(inner.__code__.co_names)
        or {"loss_scale", "FP16_Optimizer"}.intersection(inner.__code__.co_names)
    ):
        return None
    from deepspeed.ops.adam import FusedAdam
    from deepspeed.runtime.fp16.fused_optimizer import FP16_Optimizer
    from deepspeed.runtime.utils import maybe_loss_for_backward

    @functools.wraps(inner)
    def backward(self, loss, retain_graph=False, scale_wrt_gas=True):
        opt = self.optimizer
        if (
            type(opt) is not FP16_Optimizer
            or type(opt.optimizer) is not FusedAdam
            or opt.fused_adam_legacy
            or opt.low_precision_dtype != torch.float16
            or self.torch_autocast_z0_gradscaler
            or opt.custom_loss_scaler
            or type(loss) is not torch.Tensor
            or loss.device.type != "musa"
            or loss.is_complex()
            or not maybe_loss_for_backward(loss)
            or opt.loss_scale == 1
        ):
            return original(
                self, loss, retain_graph=retain_graph, scale_wrt_gas=scale_wrt_gas
            )
        # The engine also reads the forward value to log train_loss. Scale
        # only the gradient on a private edge for this backward. FP32 keeps
        # GAS division and scaling out of the low-precision gradient path.
        backward_dtype = (
            torch.float32
            if loss.dtype in (torch.float16, torch.bfloat16)
            else loss.dtype
        )
        # A caller may enter no_grad after constructing the loss graph. Build
        # only this private edge with grad enabled and let the engine run in
        # the caller's grad mode (including its own GAS division).
        with torch.enable_grad():
            backward_loss = loss.to(dtype=backward_dtype).view_as(loss)
        scale = opt.loss_scale
        with backward_loss.register_hook(lambda grad: grad * scale):
            result = original(
                self,
                backward_loss,
                retain_graph=retain_graph,
                scale_wrt_gas=scale_wrt_gas,
            )
        if not scale_wrt_gas:
            return loss
        if backward_dtype == loss.dtype:
            return result
        return loss / self.gradient_accumulation_steps()

    return backward


PATCHES = (
    AttrPatch(
        id="deepspeed.zero3.ulysses-fetch-stream",
        target="deepspeed.runtime.zero.partitioned_param_coordinator:PartitionedParameterCoordinator._PartitionedParameterCoordinator__all_gather_params",
        replace=replace_ulysses_fetch_order,
        version_gates=("deepspeed >=0.19.3,<0.21", "torch_musa >=2.13,<2.14"),
        rationale="Under sequence parallelism an overlapping ZeRO-3 fetch can issue on a separate MUSA stream before the current stream completes the preceding SP exchange.",
        strategy="Insert a device-side wait on the current stream before issuing fetches on a different MUSA all-gather stream. Preserve prefetch, the original process groups, async work and native errors.",
        upstream="DS 0.19.2-0.19.9 __all_gather_params and its forward/backward callers; torch_musa 2.13.0.post1. See PATCH_LEDGER. Upper bound widened to <0.21 on 2026-12-15: the wrapped entry points and the __allgather_stream call stay contract-identical across the five audited sources; the 0.20.x coordinator changes sit in the delegation path.",
        remove_when="Native overlapping fetch completes long-context Ulysses backward and produces the reference updates on two hosts.",
    ),
    AttrPatch(
        id="deepspeed.fp16.fused-adam-initial-state",
        target="deepspeed.runtime.fp16.fused_optimizer:FP16_Optimizer.initialize_optimizer_states",
        replace=replace_fused_adam_initial_state,
        version_gates=("deepspeed >=0.19.8,<0.21",),
        rationale="A zero-gradient initialization step updates MUSA FP32 master weights with weight decay and consumes the first Adam bias-correction step.",
        strategy="Initialize fresh non-legacy FusedAdam FP32 flat states at the caller's initial group step. Preserve existing optimizer state, unsupported optimizers and other devices on the native path.",
        upstream="DeepSpeed 0.19.8/9 FP16_Optimizer construction, initialization and FusedAdam.step; see the FP8 training audit. Upper bound widened to <0.21 on 2026-12-15: fused_optimizer.py is byte-identical across the five audited sources and the wrapped state contracts are unchanged.",
        remove_when="The first real MUSA AdamW update uses the initial weights and step-one bias correction with the native constructor.",
    ),
    AttrPatch(
        id="deepspeed.fp16.fused-adam-backward-scale",
        target="deepspeed.runtime.engine:DeepSpeedEngine.backward",
        replace=replace_fused_adam_backward_scale,
        version_gates=("deepspeed >=0.19.8,<0.21",),
        rationale="Engine.backward on the stage-zero FP16 fused optimizer omits the loss scaling that its step later divides out.",
        strategy="Scale the backward gradient on a private loss view (FP32 for half and bfloat16, input precision otherwise) during regular engine.backward on MUSA FusedAdam. Preserve native GAS division, unscaled loss monitoring, graph tracking and the returned loss dtype.",
        upstream="DS 0.19.8/9 engine.backward has an NVTX-wrapped body that only scales ZeRO or torch-autocast gradients; the stage-zero optimizer unscales before Adam. Upper bound widened to <0.21 on 2026-12-15: engine.backward keeps the wrapped call contract across the five audited sources (0.20.2+ also reads the unscaled input for its FP32 monitor accumulator) and fused_optimizer.py is byte-identical.",
        remove_when="Native stage-zero backward/step and delayed-scaling gradients and updates match the independent scaled-loss and Adam references.",
    ),
)
