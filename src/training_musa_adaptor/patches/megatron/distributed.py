"""Best-effort process-group teardown and collective-shape adapters.

Runs that leave MCCL groups live during Python finalization have exhibited
watchdog errors and, on some stacks, aborts. An atexit callback improves the
normal-exit path; it cannot make teardown deterministic across ranks, handle
SIGKILL, or replace a launcher's explicit coordinated cleanup.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from types import FunctionType, SimpleNamespace
from typing import Any
from weakref import WeakKeyDictionary, ref

from ..._engine import AttrPatch, HookPatch
from ...backends import musa_available as _musa_live

__all__ = ["PATCHES"]

logger = logging.getLogger("training_musa_adaptor")

_teardown_callback: Callable[[], None] | None = None


def _install_clean_teardown() -> bool | None:
    if not _musa_live():
        return False

    global _teardown_callback
    if _teardown_callback is not None:
        return False

    import atexit

    import torch.distributed as dist

    def _teardown() -> None:
        try:
            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()
        except Exception:  # noqa: BLE001 - best effort during interpreter exit
            pass

    atexit.register(_teardown)
    _teardown_callback = _teardown
    return True  # applied


def _uninstall_clean_teardown() -> None:
    global _teardown_callback
    if _teardown_callback is None:
        return
    import atexit

    atexit.unregister(_teardown_callback)
    _teardown_callback = None


class _FsdpShardGrad:
    """Backport grad_dtype on Core-managed optimizer DTensors with a distinct gradient dtype."""

    _slot = "_tma_fsdp_optimizer_grad"

    def __init__(self, tensor_class, inherited, owns):
        self.tensor_class = tensor_class
        self.inherited = inherited
        self.owns = owns
        self.enabled = True
        self.live = {}

    def __get__(self, parameter, owner=None):
        if parameter is None:
            return self.inherited
        grad = parameter.__dict__.get(self._slot)
        if grad is None:
            return self.inherited.__get__(parameter, owner)
        return grad

    def _release(self, key):
        self.live.pop(key, None)
        if (
            not self.enabled
            and not self.live
            and vars(self.tensor_class).get("grad") is self
        ):
            del self.tensor_class.grad

    def __set__(self, parameter, value):
        key = id(parameter)
        if (
            (self.enabled or key in self.live)
            and isinstance(value, self.tensor_class)
            and self.owns(parameter)
        ):
            if value.dtype != parameter.grad_dtype:
                raise RuntimeError(
                    f"Expected sharded gradient dtype {parameter.grad_dtype}, got {value.dtype}"
                )
            if value.dtype != parameter.dtype:
                if (
                    value.shape != parameter.shape
                    or value.device != parameter.device
                    or value.layout != parameter.layout
                ):
                    raise RuntimeError(
                        "Incompatible sharded gradient shape, device or layout"
                    )
                # Core's post-backward reducer assigns this view explicitly. Preserve
                # the BF16 buffer identity so that zero_grad and accumulation share it.
                self.inherited.__set__(parameter, None)
                parameter.__dict__[self._slot] = value
                if key not in self.live:
                    self.live[key] = ref(parameter, lambda unused: self._release(key))
                return
        self.inherited.__set__(parameter, value)
        if parameter.__dict__.pop(self._slot, None) is not None:
            self._release(key)

    def __delete__(self, parameter):
        self.__set__(parameter, None)

    def disable(self):
        # Existing optimizer views must remain readable until zero_grad or object
        # destruction releases them. New parameters immediately use native PyTorch.
        self.enabled = False
        if not self.live and vars(self.tensor_class).get("grad") is self:
            del self.tensor_class.grad


_FSDP_PARAMETER_GROUP = (
    "megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.parameter_group"
)


def _install_fsdp_shard_grad():
    if not _musa_live():
        return False
    import torch
    from torch.distributed.tensor import DTensor

    current = vars(DTensor).get("grad")
    if isinstance(current, _FsdpShardGrad):
        was_disabled = not current.enabled
        current.enabled = True
        return was_disabled
    if (
        current is not None
        or hasattr(torch.Tensor, "grad_dtype")
        or DTensor.grad is not torch.Tensor.grad
    ):
        return False

    def owns(parameter):
        owner = getattr(parameter, "_mfsdp_parameter_group", None)
        return (
            parameter.device.type == "musa"
            and hasattr(parameter, "grad_dtype")
            and isinstance(owner, ref)
            and owner() is not None
        )

    DTensor.grad = _FsdpShardGrad(DTensor, torch.Tensor.grad, owns)
    return True


def _uninstall_fsdp_shard_grad():
    from torch.distributed.tensor import DTensor

    descriptor = vars(DTensor).get("grad")
    if isinstance(descriptor, _FsdpShardGrad):
        descriptor.disable()


def _new_reduction_needs_wait(original):
    if not _musa_live():
        return None
    if not callable(
        getattr(
            original.__globals__.get("_ParamAndGradBucketGroup"),
            "finish_grad_sync",
            None,
        )
    ):
        return None

    @functools.wraps(original)
    def start(self, force_all_reduce=False):
        result = original(self, force_all_reduce=force_all_reduce)
        if (
            self.grad_reduce_finished
            and not self.is_first_batch
            and self.ddp_config.overlap_grad_reduce
            and self.ddp_config.num_distributed_optimizer_instances > 1
            and getattr(
                getattr(self.communication_stream, "device", None), "type", None
            )
            == "musa"
        ):
            # An early finish may have waited on an empty stream. A successful
            # new launch needs its own wait before consumers read the buffer.
            self.grad_reduce_finished = False
        return result

    return start


def _straggler_control_device(original):
    if not _musa_live():
        return None

    import torch

    @functools.wraps(original)
    def configure(
        self, world, rank, mmcnt=1, amp=3.0, port=65535, prefill=1024, enabled=False
    ):
        was_configured = self._configured
        result = original(self, world, rank, mmcnt, amp, port, prefill, enabled)
        if (
            not was_configured
            and getattr(self.dev, "type", None) == "cpu"
            and torch.distributed.get_backend() == "mccl"
        ):
            self.dev = torch.device("musa", torch.musa.current_device())
        return result

    return configure


def _tensor_coefficient_clipping(original):
    if not _musa_live():
        return None
    if original.__globals__["multi_tensor_scale_tensor_impl"] is not None:
        return None
    import torch
    from megatron.core.utils import local_multi_tensor_scale

    def scale(chunk_size, noop_flag, tensor_lists, coefficient):
        return local_multi_tensor_scale(
            chunk_size, noop_flag, tensor_lists, coefficient.reshape(())
        )

    local = FunctionType(
        original.__code__,
        {**original.__globals__, "multi_tensor_scale_tensor_impl": scale},
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )

    @functools.wraps(original)
    def clip(parameters, max_norm, total_norm, use_decoupled_grad=False):
        if isinstance(total_norm, torch.Tensor) and total_norm.device.type == "musa":
            return local(parameters, max_norm, total_norm, use_decoupled_grad)
        return original(parameters, max_norm, total_norm, use_decoupled_grad)

    return clip


def _straggler_telemetry(original):
    if not _musa_live():
        return None
    import ctypes
    import importlib.util

    import torch

    metrics = ("temperature", "power_draw", "utilization", "clock_rate")
    if (
        all(hasattr(torch.musa, name) for name in metrics)
        or importlib.util.find_spec("pymtml") is None
    ):
        return None
    import pymtml

    @functools.lru_cache(maxsize=1)
    def bus_id_query():
        fn = ctypes.CDLL("libmusart.so").musaDeviceGetPCIBusId
        fn.argtypes = [ctypes.POINTER(ctypes.c_char), ctypes.c_int, ctypes.c_int]
        fn.restype = ctypes.c_int
        pymtml.mtmlLibraryInit()
        return fn

    @functools.lru_cache(maxsize=32)
    def handles(index):
        # Runtime ordinals are reordered by MUSA_VISIBLE_DEVICES. MTML addresses
        # the physical board by its PCI segment, bus, device and function.
        buf = ctypes.create_string_buffer(32)
        rc = bus_id_query()(buf, len(buf), index)
        if rc:
            raise RuntimeError(
                f"musaDeviceGetPCIBusId({index}) failed with status {rc}"
            )
        domain, rest = buf.value.decode("ascii").split(":", 1)
        device = pymtml.mtmlLibraryInitDeviceByPciSbdf(f"{int(domain, 16):08x}:{rest}")
        return device, pymtml.mtmlDeviceInitGpu(device)

    def sensor(name, query, handle):
        native = getattr(torch.musa, name, None)
        if native is not None:
            return native
        return lambda: query(handles(torch.musa.current_device())[handle])

    cuda = SimpleNamespace(
        temperature=sensor("temperature", pymtml.mtmlGpuGetTemperature, 1),
        power_draw=sensor("power_draw", pymtml.mtmlDeviceGetPowerUsage, 0),
        utilization=sensor("utilization", pymtml.mtmlGpuGetUtilization, 1),
        clock_rate=sensor("clock_rate", pymtml.mtmlGpuGetClock, 1),
        synchronize=torch.cuda.synchronize,
    )
    # Only this audited method sees the four MTML calls. Its native event
    # timings, reset, exception behavior and disabled fast path stay in place.
    local = FunctionType(
        original.__code__,
        {**original.__globals__, "torch": SimpleNamespace(cuda=cuda)},
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    return functools.update_wrapper(local, original)


def _fsdp_gradient_reduce_prescale(original: Any) -> Any:
    """Prescale gradients on device and reduce with SUM instead of PREMUL_SUM.

    torch_musa's ``ProcessGroupMCCL`` has no ``PreMulSum`` implementation: the
    op Megatron builds with ``torch.distributed._make_nccl_premul_sum`` reaches
    MCCL as an unmapped enum value and every FSDP gradient reduction fails with
    ``RuntimeError: Unexpected ReduceOp: \\x08``. Multiplying the buffer in
    place on the same stream keeps the reduction math (and its rounding) on the
    device and preserves the async collective contract.
    """

    @functools.wraps(original)
    def gradient_reduce_preprocessing(grad_data, scaling_factor, ddp_config):
        op = _device_prescale(grad_data, scaling_factor, ddp_config)
        if op is not None:
            return op
        return original(grad_data, scaling_factor, ddp_config)

    return gradient_reduce_preprocessing


def _fsdp_context_musa(original):
    if not _musa_live():
        return None

    import torch
    from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.indexed_order import (
        IndexedOrder,
    )

    @functools.wraps(original)
    def init(
        self,
        device=None,
        use_symmetric_memory=False,
        unify_communication_stream=False,
        parameter_to_owner=None,
        caller_managed_grad_sync=False,
    ):
        if device is None:
            device = torch.device("musa", torch.musa.current_device())
        if device.type != "musa":
            return original(
                self,
                device,
                use_symmetric_memory,
                unify_communication_stream,
                parameter_to_owner,
                caller_managed_grad_sync,
            )
        self.is_last_microbatch = True
        self.use_symmetric_memory = use_symmetric_memory
        self.unify_communication_stream = unify_communication_stream
        self.caller_managed_grad_sync = caller_managed_grad_sync
        self.forward_order = IndexedOrder()
        self.backward_order = IndexedOrder()
        self._post_backward_hook_registered = False
        self._registered_modules = []
        self._roots = IndexedOrder()
        self._module_names = WeakKeyDictionary()
        self.parameter_to_owner = parameter_to_owner
        self._is_finalized = False
        self._context_token = None
        self.allgather_stream = torch.musa.Stream(device)
        self.reduce_scatter_stream = (
            self.allgather_stream
            if unify_communication_stream
            else torch.musa.Stream(device)
        )

    return init


def _device_prescale(grad_data, scaling_factor, ddp_config):
    import torch

    if (
        grad_data.device.type == "musa"
        and scaling_factor is not None
        and not ddp_config.average_in_collective
        and ddp_config.gradient_reduce_div_fusion
        and grad_data.dtype != torch.bfloat16
    ):
        logger.debug(
            "FSDP gradient prescale: dtype=%s factor=%r (PREMUL_SUM unavailable)",
            grad_data.dtype,
            scaling_factor,
        )
        with torch.no_grad():
            grad_data.mul_(scaling_factor)
        return torch.distributed.ReduceOp.SUM
    return None


def _fsdp_gradient_reduce_prescale_core20(original):
    @functools.wraps(original)
    def gradient_reduce_preprocessing(
        grad_data, scaling_factor, ddp_config, group_size=None
    ):
        if group_size != 1:
            op = _device_prescale(grad_data, scaling_factor, ddp_config)
            if op is not None:
                return op
        return original(grad_data, scaling_factor, ddp_config, group_size=group_size)

    return gradient_reduce_preprocessing


class _SubgroupsDistributedProxy:
    """Forwards ``torch.distributed`` for callers that create subgroups.

    torchada already translates ``init_process_group`` and ``new_group``, but
    ``new_subgroups_by_enumeration`` resolves ``new_group`` as a global inside
    ``torch.distributed.distributed_c10d``, bypassing those wrappers. Megatron's
    bridge communicator and hyper_comm_grid therefore still hand an explicit
    ``backend='nccl'`` to process-group creation, which dies with "Distributed
    package doesn't have NCCL built in". This proxy translates exactly that
    request and forwards everything else untouched.
    """

    def __init__(self, dist):
        self._dist = dist

    def __getattr__(self, name):
        return getattr(self._dist, name)

    # Namespace proxy: preserve the installed c10d constructor's native call
    # vector, including the group_desc option absent in older Torch releases.
    def new_subgroups_by_enumeration(self, *args, **kwargs):
        backend = kwargs.get("backend")
        positional = None
        if backend is None and len(args) >= 3:  # (ranks, timeout, backend, ...)
            positional = 2
            backend = args[2]
        if isinstance(backend, str) and backend.lower() == "nccl" and _musa_live():
            backend = "mccl"
            if positional is not None:
                args = args[:positional] + (backend,) + args[positional + 1 :]
            else:
                kwargs["backend"] = backend
        return self._dist.new_subgroups_by_enumeration(*args, **kwargs)


def _subgroups_distributed_proxy(original: Any) -> Any:
    return _SubgroupsDistributedProxy(original)


def _connect_resharding_group(original):
    if not _musa_live():
        return None

    import torch
    import torch.distributed as dist

    mccl_type = getattr(dist, "ProcessGroupMCCL", None)
    if mccl_type is None:
        return None

    @functools.wraps(original)
    def connect(self):
        if self._nccl_connected:
            return
        group = self.group if self.group is not None else dist.group.WORLD
        if not isinstance(group, dist.ProcessGroup):
            return original(self)
        device = torch.device("musa", torch.musa.current_device())
        if not isinstance(group._get_backend(device), mccl_type):
            return original(self)
        # Every rank enters run(), including those with an empty P2P queue.
        # MCCL collectives reuse the group communicator for this device.
        dist.barrier(group=group, device_ids=[device.index])
        self._nccl_connected = True

    return connect


def _prepare_reduce_scatter_sum(original):
    if not _musa_live():
        return None
    import inspect

    import torch

    dist = torch.distributed
    signature = inspect.signature(original)
    prepared = False

    @functools.wraps(original)
    def initialize(*args, **kwargs):
        nonlocal prepared
        if not prepared:
            signature.bind(*args, **kwargs)
            if torch.musa.get_device_capability() == (3, 1):
                # c10d lazily initializes pybind's native conversion. On S5000
                # each newly loaded kernel image can also consume pthread keys.
                options = dist.distributed_c10d.ReduceScatterOptions()
                options.reduceOp = dist.ReduceOp.SUM
                prepared = True
        return original(*args, **kwargs)

    return initialize


PATCHES = (
    HookPatch(
        id="torch.distributed.clean-teardown",
        trigger="megatron.core.parallel_state",
        run=_install_clean_teardown,
        undo=_uninstall_clean_teardown,
        # torch-level teardown policy; baseline is the current megatron
        # package layout (core_v0.6.0). Verified through core_v0.20.1, the
        # newest release line in the checkout. Core 0.20.1 pretrain_gpt can
        # still return with the MCCL world alive.
        version_gates=("megatron-core >=0.6,<0.21",),
        rationale=(
            "MUSA bring-up runs that left process groups alive at interpreter exit "
            "showed MCCL watchdog/finalization errors. The affected entry points "
            "did not explicitly destroy the default group."
        ),
        strategy=(
            "Register one best-effort atexit callback to destroy an initialized "
            "process group, without adding a barrier. Disable this patch ID to skip registration; "
            "undo unregisters only this callback and does not destroy a live group."
        ),
        upstream="pytorch/pytorch torch/distributed/distributed_c10d.py; MCCL shutdown",
        remove_when=(
            "Review on torch_musa/MCCL and launcher/Megatron upgrades; remove when "
            "the entry point owns explicit cleanup or repeated multi-rank normal "
            "exit tests pass with this patch disabled. Test failure/interrupt paths separately."
        ),
    ),
    AttrPatch(
        id="megatron.resharding.mccl-group-connect",
        target="megatron.core.resharding.copy_services.nccl_copy_service:NCCLCopyService._ensure_nccl_connected",
        # Audited on torch_musa 2.9.0.post1 and 2.13.0.post1+ea6d1ac:
        # ProcessGroupMCCL::eagerConnectSingleDevice still unconditionally
        # calls initMCCLComm.
        version_gates=("megatron-core >=0.20,<0.21", "torch_musa >=2.9,<2.14"),
        replace=_connect_resharding_group,
        rationale="MCCL eager connection can create an extra communicator for an already connected device. The extra communicator can abort during process exit after a successful model swap.",
        strategy="Initialize the group's device communicator with an MCCL barrier before processing P2P queues. Empty ranks participate and each service connects once.",
        upstream="Core 0.20.1 NCCLCopyService._ensure_nccl_connected and torch_musa 2.9/2.13 ProcessGroupMCCL::eagerConnectSingleDevice.",
        remove_when="Repeated copy and model swap services can eagerly connect the same MCCL device and exit cleanly on every rank.",
    ),
    AttrPatch(
        id="megatron.distributed.initialize-reduce-scatter-sum",
        target="megatron.core.parallel_state:initialize_model_parallel",
        rebind_prefixes=("megatron",),
        # Audited on torch_musa 2.9.0.post1 and 2.13.0.post1+ea6d1ac:
        # ReduceScatterOptions().reduceOp = ReduceOp.SUM stays identical.
        version_gates=("megatron-core >=0.20,<0.21", "torch_musa >=2.9,<2.14"),
        replace=_prepare_reduce_scatter_sum,
        rationale="After many Triton module loads the S5000 driver's live pthread keys can prevent the first c10d reduce-scatter SUM conversion.",
        strategy="Construct the native options and assign SUM at the first Core parallel initialization on S5000. All collective operations continue through c10d.",
        upstream="Core 0.20.1 parallel_state.initialize_model_parallel and torch 2.9/2.13 distributed_c10d.reduce_scatter_tensor.",
        remove_when="The driver or c10d handles late SUM initialization and the original full GDN fusion file passes on eight S5000 ranks with the patch disabled.",
    ),
    AttrPatch(
        id="megatron.fsdp.premul-sum.device-prescale",
        rebind_prefixes=("megatron",),
        target=(
            "megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer:"
            "gradient_reduce_preprocessing"
        ),
        # megatron/core/distributed/fsdp/src/megatron_fsdp (with its
        # _make_nccl_premul_sum branch, the same signature and DDP-config
        # fields) exists from core_v0.14.0 through core_v0.19.0, the newest
        # release line in the checkout.
        version_gates=("megatron-core >=0.14,<0.20",),
        replace=_fsdp_gradient_reduce_prescale,
        rationale=(
            "FSDP gradient averaging with gradient_reduce_div_fusion builds a "
            "PREMUL_SUM reduce op via torch.distributed._make_nccl_premul_sum. "
            "torch_musa's ProcessGroupMCCL does not implement PreMulSum, so the op "
            "reaches MCCL as an unmapped enum value and every gradient reduction "
            "fails with 'RuntimeError: Unexpected ReduceOp: \\x08' before any "
            "training step. Observed on torch_musa 2.7.1 with Megatron "
            "core_v0.16.1 in distributed/megatron_fsdp tests."
        ),
        strategy=(
            "For MUSA gradients intercept exactly the PREMUL_SUM branch (scaling_factor is not None, "
            "average_in_collective off, gradient_reduce_div_fusion on, dtype not "
            "bf16): multiply the gradient buffer in place on the current stream -- "
            "the caller issues its reduce-scatter/all-reduce on the same buffer "
            "next -- and return ReduceOp.SUM. Every other branch, including AVG "
            "and the bf16 path, calls the original function unchanged, so no "
            "scaling is applied twice and the async Work contract is untouched."
        ),
        upstream=(
            "NVIDIA/Megatron-LM megatron/core/distributed/fsdp/src/megatron_fsdp/"
            "param_and_grad_buffer.py:gradient_reduce_preprocessing"
        ),
        remove_when=(
            "Remove when torch_musa/MCCL supports PreMulSum: disable this patch id "
            "and re-run the megatron_fsdp unit tests plus one multi-rank training "
            "step with gradient_reduce_div_fusion enabled; delete only if the "
            "unpatched path passes."
        ),
    ),
    AttrPatch(
        id="megatron.fsdp.premul-sum.device-prescale.core20",
        rebind_prefixes=("megatron",),
        target="megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer:gradient_reduce_preprocessing",
        version_gates=("megatron-core >=0.20,<0.21",),
        replace=_fsdp_gradient_reduce_prescale_core20,
        rationale="MCCL lacks PREMUL_SUM. Core 0.20 adds a group_size argument and scales singleton groups directly.",
        strategy="Keep Core's single-rank, AVG and BF16 branches. For a multi-rank MUSA PREMUL_SUM, scale the original gradient buffer once on-device and return SUM.",
        upstream="Megatron-Core 0.20.0/.1 megatron_fsdp/param_and_grad_buffer.py:gradient_reduce_preprocessing.",
        remove_when="Native PREMUL_SUM must produce matching gradients on singleton and multi-rank MCCL groups.",
    ),
    AttrPatch(
        id="megatron.straggler.mccl-control-device",
        target="megatron.core.utils:StragglerDetector.configure",
        version_gates=("megatron-core >=0.20,<0.21",),
        replace=_straggler_control_device,
        rationale="The straggler detector chooses a CPU control tensor when the default group backend is MCCL, which cannot broadcast CPU tensors.",
        strategy="After initial MCCL configuration select the current MUSA device for the detector's toggle tensor. Preserve the native control protocol, event queues, and Gloo behavior.",
        upstream="Core 0.20.0/.1 core/utils.py:StragglerDetector.configure and _check_toggle.",
        remove_when="Upstream selects a control tensor device supported by the active process group.",
    ),
    AttrPatch(
        id="megatron.straggler.mtml-telemetry",
        target="megatron.core.utils:StragglerDetector.elapsed",
        version_gates=("megatron-core >=0.20,<0.21", "mthreads-ml-py >=2.4,<2.5"),
        replace=_straggler_telemetry,
        rationale="Core reads temperature, power, GPU utilization and clock through torch.cuda, but the MUSA proxy lacks these sensors.",
        strategy="Bind the reviewed elapsed method to per-device MTML telemetry in degrees Celsius, milliwatts, percent and MHz. Resolve the logical MUSA ordinal to the physical PCI address on first use per card.",
        upstream="Core 0.20.0/.1 utils.py:StragglerDetector.elapsed, MUSA musaDeviceGetPCIBusId and MTML 2.4 device/GPU telemetry.",
        remove_when="The four torch_musa telemetry methods support real and remapped physical devices with matching units.",
    ),
    AttrPatch(
        id="megatron.optimizer.tensor-clip-coefficient",
        target="megatron.core.optimizer.clip_grads:clip_grad_by_total_norm_fp32",
        rebind_prefixes=("megatron.core.optimizer",),
        version_gates=("megatron-core >=0.20,<0.21",),
        replace=_tensor_coefficient_clipping,
        rationale="MFSDP v2 supplies a device tensor norm to clipping, while this TE/Apex build only exposes multi_tensor_scale with a host scalar.",
        strategy="Keep Core's gradient collection, norm epsilon, clamp and DTensor localization. For a missing tensor-scale extension use the native Python multi-tensor scaling operator with a zero-dimensional device coefficient. Host and other-device norms keep the original function.",
        upstream="Core 0.20.0/.1 optimizer/clip_grads.py and utils.py:local_multi_tensor_scale.",
        remove_when="The vendor optimizer extension accepts device tensor scaling coefficients and the MFSDP global-norm clipping test passes with the patch disabled.",
    ),
    AttrPatch(
        id="megatron.ddp.multiple-optimizer-reduction-wait",
        target="megatron.core.distributed.param_and_grad_buffer:_ParamAndGradBucketGroup.start_grad_sync",
        replace=_new_reduction_needs_wait,
        version_gates=("megatron-core >=0.20,<0.21",),
        rationale="An early finish on an idle multi-optimizer communication stream marks the bucket complete. A later dispatch can then return stale gradients to the consumer.",
        strategy="Invalidate the old completion flag only after Core issues a new reduction in the audited post-warmup multi-instance overlap path on MUSA.",
        upstream="Core 0.20.1 param_and_grad_buffer.py:_ParamAndGradBucketGroup.start_grad_sync and finish_grad_sync.",
        remove_when="Core distinguishes each new reduction from a previous empty-stream wait and the eight-rank multi-optimizer synchronization test passes with the patch disabled.",
    ),
    HookPatch(
        id="megatron.fsdp.v2-sharded-grad-dtype",
        trigger=_FSDP_PARAMETER_GROUP,
        run=_install_fsdp_shard_grad,
        undo=_uninstall_fsdp_shard_grad,
        version_gates=("megatron-core >=0.20,<0.21", "torch_musa >=2.9,<2.10"),
        rationale="Core MFSDP v2 gives FP32 optimizer shards persistent BF16 gradient views. PyTorch 2.9 rejects that assignment even after Core sets the shard's grad_dtype.",
        strategy="Keep Core-owned MUSA DTensors and their exact reduced gradient views in Python for mixed-dtype assignments. Native tensor gradients, ordinary DTensors, same-dtype storage and optimizer dtype changes retain their original handlers.",
        upstream="Megatron-Core 0.20.1 experimental/parameter_group.py and experimental/optimizer.py grad_dtype protocol.",
        remove_when="The installed torch supports an independent native Tensor.grad_dtype and the original MFSDP mixed-precision optimizer and hybrid accumulation tests pass.",
    ),
    AttrPatch(
        id="megatron.fsdp.v2-context.musa",
        target="megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.context:FsdpContext.__init__",
        version_gates=("megatron-core >=0.20,<0.21",),
        replace=_fsdp_context_musa,
        rationale="FSDP v2 rejects the real MUSA device before constructing its all-gather and reduce-scatter streams.",
        strategy="Initialize the audited 0.20 context state and native MUSA streams. Preserve caller-managed synchronization, stream sharing, symmetric-memory requests and registered-module lifetime.",
        upstream="Core 0.20.0/.1 megatron_fsdp/experimental/context.py (SHA256 2d421c5d4dd323c26aa46c09f12d42f913f8791eaa78bca98d3046cce04f44d0).",
        remove_when="Upstream FsdpContext accepts a MUSA device and creates MUSA communication streams.",
    ),
    AttrPatch(
        id="megatron.bridge-communicator.subgroups-backend",
        rebind_prefixes=("megatron",),
        target="megatron.core.pipeline_parallel.bridge_communicator:dist",
        # megatron/core/pipeline_parallel/bridge_communicator.py (with its
        # new_subgroups_by_enumeration call and module-level dist global)
        # exists from core_v0.15.0, unchanged through core_v0.20.1 (call
        # site :241), the newest release line in the checkout.
        version_gates=("megatron-core >=0.15,<0.21",),
        replace=_subgroups_distributed_proxy,
        rationale=(
            "The bridge communicator creates its boundary broadcast subgroups "
            "with dist.new_subgroups_by_enumeration(backend='nccl'). torchada "
            "translates nccl->mccl for init_process_group and new_group, but "
            "new_subgroups_by_enumeration resolves new_group as a global inside "
            "torch.distributed.distributed_c10d and bypasses those wrappers, so "
            "every pipeline-bridge setup fails with 'Distributed package doesn't "
            "have NCCL built in'. Observed on torch 2.7.1/torch_musa 2.7.1 with "
            "Megatron core_v0.16.1."
        ),
        strategy=(
            "Bind the module's torch.distributed global to a forwarding proxy "
            "that translates only an exact 'nccl' backend string (Backend.NCCL "
            "is a str subclass, so it is covered) to 'mccl' while a live MUSA "
            "runtime is present, whether it arrives positionally or by keyword. "
            "None, gloo, mccl and every other value pass through untouched, as "
            "do ranks enumeration, timeout, pg_options, group_desc and the "
            "(current_subgroup, subgroups) return contract."
        ),
        upstream=(
            "NVIDIA/Megatron-LM megatron/core/pipeline_parallel/"
            "bridge_communicator.py; pytorch torch/distributed/"
            "distributed_c10d.py:new_subgroups_by_enumeration"
        ),
        remove_when=(
            "Remove when torchada or c10d translates this entry natively: disable "
            "this patch id and re-run pipeline_parallel/test_bridge_communicator "
            "on MUSA; delete only if the unpatched path passes."
        ),
    ),
    AttrPatch(
        id="megatron.hyper-comm-grid.subgroups-backend",
        rebind_prefixes=("megatron",),
        target="megatron.core.hyper_comm_grid:dist",
        # megatron/core/hyper_comm_grid.py (with its
        # new_subgroups_by_enumeration call and module-level dist global)
        # exists from core_v0.14.0, unchanged through core_v0.20.1 (call
        # site :259 passes backend by keyword), the newest release line in
        # the checkout.
        version_gates=("megatron-core >=0.14,<0.21",),
        replace=_subgroups_distributed_proxy,
        rationale=(
            "HyperCommGrid creates its process groups with "
            "dist.new_subgroups_by_enumeration(rank_enum, backend=self.backend) "
            "and the same c10d-internal new_group bypass as the bridge "
            "communicator, so an 'nccl' grid backend fails identically."
        ),
        strategy=(
            "Bind the module's torch.distributed global to the same forwarding "
            "proxy used for the bridge communicator; only the exact 'nccl' "
            "request is translated and every other attribute forwards to the "
            "real namespace."
        ),
        upstream="NVIDIA/Megatron-LM megatron/core/hyper_comm_grid.py",
        remove_when=(
            "Remove together with the bridge-communicator patch when torchada or "
            "c10d translates this entry natively; re-run test_hyper_comm_grid "
            "subgroup cases with the patch disabled before deleting."
        ),
    ),
    AttrPatch(
        id="megatron.mimo-colocated-communicator.subgroups-backend",
        rebind_prefixes=("megatron",),
        target="megatron.core.models.mimo.comm.colocated_communicator:dist",
        # megatron/core/models/mimo/comm/colocated_communicator.py (module-level
        # dist global; new_subgroups_by_enumeration(..., backend='nccl') at
        # lines 92 and 104) first appears in core_v0.18.0 (absent in
        # core_v0.17.0) and is unchanged in core_v0.20.1, the newest release
        # line in the checkout.
        version_gates=("megatron-core >=0.18,<0.21",),
        replace=_subgroups_distributed_proxy,
        rationale=(
            "ColocatedBridgeCommunicator builds its gather groups with "
            "dist.new_subgroups_by_enumeration(ranks, backend='nccl'), the same "
            "c10d-internal new_group bypass as the bridge communicator and "
            "HyperCommGrid; its own module global was not bound, so the MIMO "
            "colocated cases died with \"Distributed package doesn't have NCCL "
            'built in" on MUSA.'
        ),
        strategy=(
            "Bind this third module's torch.distributed global to the same "
            "forwarding proxy; only the exact 'nccl' request is translated and "
            "every other attribute forwards to the real namespace."
        ),
        upstream=(
            "NVIDIA/Megatron-LM megatron/core/models/mimo/comm/"
            "colocated_communicator.py (core_v0.18.0+)"
        ),
        remove_when=(
            "Remove together with the bridge-communicator patch when torchada or "
            "c10d translates this entry natively; re-run the MIMO colocated "
            "communicator cases with the patch disabled before deleting."
        ),
    ),
)
