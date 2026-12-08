"""Keep resident TE weights out of activation-only offloading."""

from __future__ import annotations

import functools

from ..._engine import AttrPatch
from ...backends import musa_available

__all__ = ["PATCHES"]


def _activation_only(original):
    if not musa_available():
        return None

    @functools.wraps(original)
    def checker(self, tensor):
        import torch

        # MT-TE saves Parameters (and marks detached weight tensors using
        # weight_offloading), whereas this mcore handler only understands
        # offloading_activation. Copying resident weights cannot free them.
        if (
            tensor.device.type == "cpu"
            or isinstance(tensor, torch.nn.Parameter)
            or getattr(tensor, "weight_offloading", False)
        ):
            return False
        return original(self, tensor)

    return checker


def _preserve_offload_markers(original):
    if not musa_available():
        return None

    @functools.wraps(original)
    def prepare(*tensors):
        import torch

        saved, objects = original(*tensors)
        # Quantized tensors expand into multiple storages; their native
        # protocol is intentionally outside this ordinary-tensor adapter.
        if len(saved) == len(tensors) and all(
            t is None or type(t) in (torch.Tensor, torch.nn.Parameter) for t in tensors
        ):
            for source, detached in zip(tensors, saved, strict=True):
                if source is None or detached is None:
                    continue
                if (
                    isinstance(source, torch.nn.Parameter)
                    or getattr(source, "weight_offloading", False)
                    or getattr(source, "offloading_activation", None) is False
                ):
                    detached.offloading_activation = False
        return saved, objects

    return prepare


def _offloadable_device_core20(original):
    import torch

    @functools.wraps(original)
    def can_manage(tensor):
        if getattr(getattr(tensor, "device", None), "type", None) != "musa":
            return original(tensor)
        return not isinstance(
            tensor,
            (
                torch.nn.Parameter,
                torch._subclasses.fake_tensor.FakeTensor,
                torch._subclasses.functional_tensor.FunctionalTensor,
            ),
        ) and not getattr(tensor, "weight_offloading", False)

    return can_manage


class _EagerOffloadEvent:
    """Synchronize eager offload streams and reject unavailable graph semantics."""

    def __init__(self, musa):
        self._musa = musa
        self._event = musa.Event()

    def _on_stream(self, operation, stream):
        stream = self._musa.current_stream() if stream is None else stream
        with self._musa.stream(stream):
            if self._musa.is_current_stream_capturing():
                raise NotImplementedError(
                    "Core activation offload under graph capture needs external "
                    "event record/wait support from torch_musa. Use eager activation "
                    "offloading with this vendor build."
                )
            return operation(stream)

    def record(self, stream=None):
        return self._on_stream(self._event.record, stream)

    def wait(self, stream=None):
        return self._on_stream(self._event.wait, stream)

    def query(self):
        return self._event.query()

    def synchronize(self):
        return self._event.synchronize()

    @property
    def device(self):
        return self._event.device


class _OffloadCuda:
    def __init__(self, torch):
        self._torch = torch

    def __getattr__(self, name):
        return getattr(self._torch.cuda, name)

    def Event(self, *args, **kwargs):
        if not args and kwargs == {"external": True}:
            return _EagerOffloadEvent(self._torch.musa)
        return self._torch.cuda.Event(*args, **kwargs)


class _OffloadTorch:
    def __init__(self, torch):
        self._torch = torch
        self.cuda = _OffloadCuda(torch)

    def __getattr__(self, name):
        return getattr(self._torch, name)


def _external_offload_event(torch):
    import inspect

    if not musa_available() or torch.cuda.Event is not torch.musa.Event:
        return None
    if "external" in inspect.signature(torch.musa.Event.__new__).parameters:
        return None
    return _OffloadTorch(torch)


PATCHES = (
    AttrPatch(
        id="transformer_engine.saved-tensors.offload-markers",
        target="transformer_engine.pytorch.tensor.quantized_tensor:prepare_for_saving",
        rebind_prefixes=("transformer_engine",),
        # TE-side target; its megatron-side consumer (fine-grained activation
        # offloading) exists from core_v0.16.0, unchanged through core_v0.19.0,
        # the newest release line in the checkout. MT-TE 2.0 is the fork
        # losing the offload markers.
        version_gates=(
            "megatron-core >=0.16,<0.20",
            "transformer_engine >=2.0,<2.1",
        ),
        replace=_preserve_offload_markers,
        rationale="MT-TE prepare_for_saving uses tensor.data, losing Parameter identity and offload markers.",
        strategy=(
            "Propagate the activation-offload exclusion onto detached ordinary saved tensors "
            "for Parameters, weight_offloading tensors and explicit non-offloadable activations. "
            "Keep native storage, order and restoration metadata; quantized protocols stay native."
        ),
        upstream="MT-TE pytorch/tensor/quantized_tensor.py:prepare_for_saving",
        remove_when="Remove when native saved tensors retain activation-offload exclusions and memory tests pass.",
    ),
    AttrPatch(
        id="megatron.offloading.musa-activation-device",
        target="megatron.core.pipeline_parallel.fine_grained_activation_offload:ChunkOffloadHandler._can_manage_tensor_for_offload",
        version_gates=("megatron-core >=0.20,<0.21",),
        replace=_offloadable_device_core20,
        rationale="Core 0.20 only accepts tensors with device.type equal to cuda in its shared offload type predicate.",
        strategy="Accept real MUSA activations while excluding parameters, resident weights, fake and functional tensors. Upstream still applies storage, size and opt-out rules.",
        upstream="Core 0.20.0/.1 fine_grained_activation_offload.py:_can_manage_tensor_for_offload.",
        remove_when="Core's native offload checker accepts MUSA activations and excludes resident tensors.",
    ),
    AttrPatch(
        id="megatron.offloading.external-musa-event",
        target="megatron.core.pipeline_parallel.fine_grained_activation_offload:torch",
        version_gates=("megatron-core >=0.20,<0.21", "torch_musa >=2.9,<2.10"),
        replace=_external_offload_event,
        rationale="The Core offload manager always creates an external event, including eager runs. The MUSA runtime exposes external graph nodes, but torch_musa's Python Event lacks the external keyword.",
        strategy="Serve eager record/wait with the native MUSA event. Refuse external operations on a capturing stream because repeated cross-stream graph replays consumed stale data on S5000. Other event constructors remain native.",
        upstream="Core pipeline_parallel/fine_grained_activation_offload.py:PipelineOffloadManager and torch_musa 2.9.0 MUSAEvent.h / Event.cpp.",
        remove_when="Remove when the native MUSA Event supports external=True and passes cross-stream capture and replay.",
    ),
    AttrPatch(
        id="megatron.offloading.resident-parameters",
        rebind_prefixes=("megatron",),
        target="megatron.core.pipeline_parallel.fine_grained_activation_offload:ChunkOffloadHandler.tensor_need_offloading_checker",
        # ChunkOffloadHandler (fine_grained_activation_offload) exists from
        # core_v0.16.0 with the same checker signature through core_v0.19.0,
        # the newest release line in the checkout.
        version_gates=("megatron-core >=0.16,<0.20",),
        replace=_activation_only,
        rationale=(
            "MT-TE saves resident Parameters and weight_offloading-tagged tensors inside "
            "activation contexts. Mcore copies and counts them as releasable activations; "
            "expert_fc1 reports 280 MiB while only 56 MiB can be released."
        ),
        strategy=(
            "Exclude Parameters, vendor-tagged weights and CPU tensors from activation-only "
            "offloading. Keep them in the saved-tensor group for backward, retaining original "
            "activation filtering and statistics for tensors actually transferred."
        ),
        upstream="Megatron-LM fine_grained_activation_offload.py:ChunkOffloadHandler; MT-TE Linear/GroupedLinear",
        remove_when="Remove when TE/mcore activation offload excludes resident weights and memory tests pass.",
    ),
)
