"""The teardown hook owns only its callback, independently of device adaptation."""

import atexit
import ctypes
import sys
from contextlib import nullcontext
from importlib.machinery import ModuleSpec
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches.megatron import distributed as _distributed


def test_resharding_mccl_connect_uses_the_group_and_retries_failure(monkeypatch):
    import torch.distributed as dist

    class Group:
        def __init__(self, backend):
            self._get_backend = Mock(return_value=backend)

    class Backend:
        pass

    original = Mock()
    actual = Group(Backend())
    device = SimpleNamespace(index=3)
    barrier = Mock(side_effect=[RuntimeError("connect failed"), None, None])
    monkeypatch.setattr(_distributed, "_musa_live", lambda: True)
    monkeypatch.setattr(dist, "ProcessGroup", Group)
    monkeypatch.setattr(dist, "ProcessGroupMCCL", Backend, raising=False)
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=actual))
    monkeypatch.setattr(dist, "barrier", barrier)
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(current_device=lambda: 3), raising=False
    )
    monkeypatch.setattr(torch, "device", lambda kind, ordinal: device)
    connect = _distributed._connect_resharding_group(original)
    default = SimpleNamespace(group=None, _nccl_connected=False)
    with pytest.raises(RuntimeError, match="connect failed"):
        connect(default)
    assert not default._nccl_connected
    connect(default)
    connect(default)
    assert default._nccl_connected and barrier.call_count == 2
    barrier.assert_called_with(group=actual, device_ids=[3])
    subgroup = Group(Backend())
    direct = SimpleNamespace(group=subgroup, _nccl_connected=False)
    connect(direct)
    subgroup._get_backend.assert_called_once_with(device)
    barrier.assert_called_with(group=subgroup, device_ids=[3])
    original.assert_not_called()
    for other in (object(), Group(object())):
        service = SimpleNamespace(group=other, _nccl_connected=False)
        assert connect(service) is original.return_value
        original.assert_called_with(service)
    assert barrier.call_count == 3


def test_prepare_reduce_scatter_sum_on_first_s5000_parallel_init(monkeypatch):
    native_options = []

    def create_options():
        opts = SimpleNamespace()
        native_options.append(opts)
        return opts

    capability = Mock(return_value=(3, 0))
    sum_op = object()
    dist = SimpleNamespace(
        reduce_scatter_tensor=Mock(),
        distributed_c10d=SimpleNamespace(ReduceScatterOptions=create_options),
        ReduceOp=SimpleNamespace(SUM=sum_op),
    )
    monkeypatch.setattr(torch, "distributed", dist)
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(get_device_capability=capability), raising=False
    )
    monkeypatch.setattr(_distributed, "_musa_live", lambda: True)
    calls = []

    def original(size, *, group=None):
        calls.append((size, group, tuple(o.reduceOp for o in native_options)))
        return group

    initialize = _distributed._prepare_reduce_scatter_sum(original)
    with pytest.raises(TypeError):
        initialize(2, unused=True)
    assert not native_options and not calls
    assert initialize(1) is None
    capability.return_value = (3, 1)
    group = object()
    assert initialize(4, group=group) is group
    assert initialize(size=8) is None
    assert calls == [(1, None, ()), (4, group, (sum_op,)), (8, None, (sum_op,))]
    dist.reduce_scatter_tensor.assert_not_called()


def _elapsed_sensor_read(off):
    if off:
        return ()
    return (
        torch.cuda.temperature(),
        torch.cuda.power_draw(),
        torch.cuda.utilization(),
        torch.cuda.clock_rate(),
    )


def test_tensor_norm_clipping_uses_single_device_scalar_only_for_musa(
    monkeypatch, stub_module
):
    def original(parameters, max_norm, total_norm, use_decoupled_grad=False):
        op = globals()["multi_tensor_scale_tensor_impl"]
        if op is None:
            return "native"
        return op(32, None, parameters, total_norm)

    class TensorNorm:
        def __init__(self, device):
            self.device = SimpleNamespace(type=device)
            self.reshape = Mock(return_value=object())

    monkeypatch.setattr(_distributed, "_musa_live", lambda: True)
    monkeypatch.setitem(original.__globals__, "multi_tensor_scale_tensor_impl", None)
    native_scale = Mock()
    stub_module("megatron.core.utils", local_multi_tensor_scale=native_scale)
    stub_module("torch", Tensor=TensorNorm)
    clip = _distributed._tensor_coefficient_clipping(original)
    params = object()
    assert clip(params, 1.0, 2.0) == clip(params, 1.0, TensorNorm("cpu")) == "native"
    coefficient = TensorNorm("musa")
    assert clip(params, 1.0, coefficient) is native_scale.return_value
    coefficient.reshape.assert_called_once_with(())
    native_scale.assert_called_once_with(
        32, None, params, coefficient.reshape.return_value
    )
    monkeypatch.setitem(
        original.__globals__, "multi_tensor_scale_tensor_impl", native_scale
    )
    assert _distributed._tensor_coefficient_clipping(original) is None


def test_straggler_sensors_follow_runtime_pci_mapping_and_query_lazily(
    stub_module, monkeypatch
):
    monkeypatch.setattr(_distributed, "_musa_live", lambda: True)
    runtime = stub_module(
        "torch",
        musa=SimpleNamespace(current_device=lambda: 1),
        cuda=SimpleNamespace(synchronize=Mock()),
    )
    lib = stub_module(
        "pymtml",
        __spec__=ModuleSpec("pymtml", None),
        mtmlLibraryInit=Mock(),
        mtmlLibraryInitDeviceByPciSbdf=Mock(return_value="board"),
        mtmlDeviceInitGpu=Mock(return_value="gpu"),
        mtmlGpuGetTemperature=Mock(return_value=54),
        mtmlDeviceGetPowerUsage=Mock(return_value=500200),
        mtmlGpuGetUtilization=Mock(return_value=31),
        mtmlGpuGetClock=Mock(return_value=1800),
    )

    def pci(buf, length, index):
        assert index == 1
        buf.value = b"0000:82:00.0"
        return 0

    get_pci = Mock(side_effect=pci)
    load = Mock(return_value=SimpleNamespace(musaDeviceGetPCIBusId=get_pci))
    monkeypatch.setattr(ctypes, "CDLL", load)
    elapsed = _distributed._straggler_telemetry(_elapsed_sensor_read)
    assert elapsed(True) == ()
    load.assert_not_called()
    for _ in range(2):
        assert elapsed(False) == (54, 500200, 31, 1800)
    lib.mtmlLibraryInitDeviceByPciSbdf.assert_called_once_with("00000000:82:00.0")
    lib.mtmlDeviceGetPowerUsage.assert_called_with("board")
    lib.mtmlGpuGetTemperature.assert_called_with("gpu")
    assert get_pci.call_count == 1
    assert not hasattr(runtime.cuda, "temperature")


@pytest.mark.parametrize("initialized", [False, True])
def test_teardown_is_independent_and_uninstall_does_not_destroy_groups(
    engine, stub_module, monkeypatch, initialized, tmp_path, tracked_modules
):
    """the teardown hook fires at its trigger's real exec boundary."""
    monkeypatch.setattr(_distributed, "_musa_live", lambda: True)
    from training_musa_adaptor._engine import compat as engine_compat

    monkeypatch.setattr(engine_compat, "distribution_version", lambda name: "0.20.1")
    callbacks = []
    dist = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: initialized,
        destroy_process_group=Mock(),
    )
    pkg = tmp_path / "megatron" / "core"
    pkg.mkdir(parents=True)
    (tmp_path / "megatron" / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / "parallel_state.py").write_text("X = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    tracked_modules.update(
        ("megatron", "megatron.core", "megatron.core.parallel_state")
    )
    stub_module("torch", distributed=dist)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    monkeypatch.setattr(atexit, "register", callbacks.append)
    monkeypatch.setattr(atexit, "unregister", callbacks.remove)
    patch = next(
        p for p in _distributed.PATCHES if p.id == "torch.distributed.clean-teardown"
    )
    engine.register([patch])
    engine.install()
    engine.install()
    import megatron.core.parallel_state  # noqa: F401 - fires the boundary

    assert len(callbacks) == 1
    callbacks[0]()
    assert dist.destroy_process_group.call_count == int(initialized)
    engine.uninstall()
    assert callbacks == []
    assert dist.destroy_process_group.call_count == int(initialized)
    assert _distributed._teardown_callback is None


@pytest.mark.parametrize("unified", [False, True])
def test_fsdp_context_uses_the_rank_device_and_preserves_runtime_state(
    stub_module, monkeypatch, unified
):
    monkeypatch.setattr(_distributed, "_musa_live", lambda: True)
    device = SimpleNamespace(type="musa", index=3)
    streams = Mock(side_effect=lambda d: object())
    stub_module(
        "torch",
        device=Mock(return_value=device),
        musa=SimpleNamespace(current_device=lambda: 3, Stream=streams),
    )
    stub_module(
        "megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.indexed_order",
        IndexedOrder=list,
    )
    native = Mock()
    init = _distributed._fsdp_context_musa(native)
    ctx = SimpleNamespace()
    owners = {}
    init(ctx, None, True, unified, owners, True)
    assert (
        ctx.parameter_to_owner is owners
        and ctx.caller_managed_grad_sync
        and ctx.use_symmetric_memory
    )
    assert (ctx.allgather_stream is ctx.reduce_scatter_stream) == unified
    assert ctx.forward_order is not ctx.backward_order and not ctx._is_finalized
    assert all(args.args == (device,) for args in streams.call_args_list)
    assert streams.call_count == (1 if unified else 2)
    cpu = SimpleNamespace(type="cpu")
    init(ctx, cpu, False, False, None, False)
    native.assert_called_once_with(ctx, cpu, False, False, None, False)


@pytest.mark.parametrize(
    "backend,configured,changes",
    [("mccl", False, True), ("gloo", False, False), ("mccl", True, False)],
)
def test_straggler_control_tensor_uses_the_initial_mccl_rank_device(
    stub_module, monkeypatch, backend, configured, changes
):
    monkeypatch.setattr(_distributed, "_musa_live", lambda: True)
    probe = Mock(return_value=backend)
    cpu = SimpleNamespace(type="cpu")
    native = Mock()
    torch = stub_module(
        "torch",
        distributed=SimpleNamespace(get_backend=probe),
        musa=SimpleNamespace(current_device=lambda: 5),
        device=Mock(return_value=object()),
    )
    detector = SimpleNamespace(dev=cpu, _configured=configured)
    configure = _distributed._straggler_control_device(native)
    assert configure(detector, 8, 5, enabled=True) is native.return_value
    native.assert_called_once_with(detector, 8, 5, 1, 3.0, 65535, 1024, True)
    if changes:
        torch.device.assert_called_once_with("musa", 5)
        assert detector.dev is torch.device.return_value
    else:
        assert detector.dev is cpu
        torch.device.assert_not_called()


def _premul_patch():
    return next(
        p
        for p in _distributed.PATCHES
        if p.id == "megatron.fsdp.premul-sum.device-prescale"
    )


def test_fsdp_premul_sum_branch_prescales_and_uses_sum(stub_module):
    """The PREMUL_SUM branch becomes an in-place device prescale + SUM."""
    calls = []

    class Buffer:
        device = SimpleNamespace(type="musa")
        dtype = float  # not bfloat16

        def mul_(self, factor):
            calls.append(factor)

    recorded = {}

    def original(grad_data, scaling_factor, ddp_config):
        recorded["called"] = True
        return "ORIGINAL_OP"

    reduce_op = SimpleNamespace(SUM="SUM")
    stub_module(
        "torch",
        bfloat16="bf16-marker",
        no_grad=nullcontext,
        distributed=SimpleNamespace(ReduceOp=reduce_op),
    )
    stub_module("torch.distributed", ReduceOp=reduce_op)

    patch = _premul_patch()
    wrapped = patch.replace(original)
    config = SimpleNamespace(
        average_in_collective=False, gradient_reduce_div_fusion=True
    )
    buffer = Buffer()
    assert wrapped(buffer, 0.5, config) == "SUM"
    assert calls == [0.5]
    assert "called" not in recorded
    # bf16 keeps the upstream prescale-in-else branch, other branches delegate.
    buffer.dtype = "bf16-marker"
    assert wrapped(buffer, 0.5, config) == "ORIGINAL_OP"
    assert calls == [0.5]  # the original branch owns its own scaling
    config.average_in_collective = True
    buffer.dtype = float
    assert wrapped(buffer, 0.5, config) == "ORIGINAL_OP"
    config.average_in_collective = False
    config.gradient_reduce_div_fusion = False
    assert wrapped(buffer, 0.5, config) == "ORIGINAL_OP"
    assert wrapped(buffer, None, config) == "ORIGINAL_OP"
    assert calls == [0.5]


def test_fsdp_premul_patch_registered_target():
    patch = _premul_patch()
    assert patch.target.endswith("param_and_grad_buffer:gradient_reduce_preprocessing")
    assert "PREMUL_SUM" in patch.rationale
    assert "PreMulSum" in patch.strategy or "SUM" in patch.strategy


def _subgroups_patch():
    return next(
        p
        for p in _distributed.PATCHES
        if p.id == "megatron.bridge-communicator.subgroups-backend"
    )


def _subgroups_env(musa_available=True):
    import types

    recorded = {}

    class Dist:
        def __getattr__(self, name):
            raise AttributeError(name)

        def new_subgroups_by_enumeration(self, *args, **kwargs):
            recorded["args"], recorded["kwargs"] = args, kwargs
            return "current", ["subgroups"]

    types.SimpleNamespace(
        musa=types.SimpleNamespace(is_available=lambda: musa_available)
    )
    import torch  # the runtime musa probe reads the real namespace

    monkey_musa = types.SimpleNamespace(is_available=lambda: musa_available)
    original_musa = getattr(torch, "musa", None)
    torch.musa = monkey_musa
    proxy = _subgroups_patch().replace(Dist())
    return proxy, recorded, torch, original_musa


def _restore_musa(torch_mod, original_musa):
    if original_musa is None:
        if hasattr(torch_mod, "musa"):
            delattr(torch_mod, "musa")
    else:
        torch_mod.musa = original_musa


def test_subgroups_keyword_nccl_is_translated():
    proxy, seen, torch, original_musa = _subgroups_env()
    try:
        out = proxy.new_subgroups_by_enumeration(
            [[0, 1]], backend="nccl", group_desc="bridge"
        )
        assert out == ("current", ["subgroups"])
        assert seen["kwargs"]["backend"] == "mccl"
        assert seen["kwargs"]["group_desc"] == "bridge"
    finally:
        _restore_musa(torch, original_musa)


def test_subgroups_positional_nccl_is_translated():
    proxy, seen, torch, original_musa = _subgroups_env()
    try:
        proxy.new_subgroups_by_enumeration([[0, 1]], None, "nccl")
        assert seen["args"] == ([[0, 1]], None, "mccl")
        assert "backend" not in seen["kwargs"]
    finally:
        _restore_musa(torch, original_musa)


def test_subgroups_backend_enum_and_passthrough():
    proxy, seen, torch, original_musa = _subgroups_env()

    class Backend(str):
        NCCL = "nccl"

    try:
        proxy.new_subgroups_by_enumeration([[0, 1]], backend=Backend.NCCL)
        assert seen["kwargs"]["backend"] == "mccl"
        proxy.new_subgroups_by_enumeration([[0, 1]], backend="gloo")
        assert seen["kwargs"]["backend"] == "gloo"
        proxy.new_subgroups_by_enumeration([[0, 1]], backend="mccl")
        assert seen["kwargs"]["backend"] == "mccl"
        proxy.new_subgroups_by_enumeration([[0, 1]], backend=None)
        assert seen["kwargs"]["backend"] is None
        proxy.new_subgroups_by_enumeration([[0, 1]])
        assert "backend" not in seen["kwargs"]
    finally:
        _restore_musa(torch, original_musa)


def test_subgroups_untouched_without_musa_runtime():
    proxy, seen, torch, original_musa = _subgroups_env(musa_available=False)
    try:
        proxy.new_subgroups_by_enumeration([[0, 1]], backend="nccl")
        assert seen["kwargs"]["backend"] == "nccl"
    finally:
        _restore_musa(torch, original_musa)


def test_subgroups_proxy_forwards_everything_else():
    import types

    dist = types.SimpleNamespace(get_rank=lambda: 3, is_initialized=lambda: True)
    proxy = _subgroups_patch().replace(dist)
    assert proxy.get_rank() == 3
    assert proxy.is_initialized() is True
    with pytest.raises(AttributeError):
        proxy.nonexistent  # noqa: B018 -- deliberate missing-attribute probe


def test_subgroups_patches_target_the_megatron_callers():
    ids = {p.id: p for p in _distributed.PATCHES}
    bridge = ids["megatron.bridge-communicator.subgroups-backend"]
    grid = ids["megatron.hyper-comm-grid.subgroups-backend"]
    assert bridge.target == "megatron.core.pipeline_parallel.bridge_communicator:dist"
    assert grid.target == "megatron.core.hyper_comm_grid:dist"
    assert bridge.rebind_prefixes == ("megatron",)
    assert grid.rebind_prefixes == ("megatron",)


def test_mimo_colocated_communicator_uses_the_same_proxy_from_core_0_18():
    """core_v0.18.0 adds a third subgroup caller with its own dist global."""
    from packaging.specifiers import SpecifierSet

    mimo = {p.id: p for p in _distributed.PATCHES}[
        "megatron.mimo-colocated-communicator.subgroups-backend"
    ]
    assert mimo.target == "megatron.core.models.mimo.comm.colocated_communicator:dist"
    assert mimo.replace is _distributed._subgroups_distributed_proxy
    assert mimo.rebind_prefixes == ("megatron",)
    (gate,) = mimo.version_gates
    spec = SpecifierSet(gate.split(" ", 1)[1], prereleases=True)
    assert [
        v
        for v in ("0.16.1", "0.17.0", "0.18.0", "0.19.1", "0.20.1", "0.21.0")
        if spec.contains(v)
    ] == [
        "0.18.0",
        "0.19.1",
        "0.20.1",
    ]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fsdp_prescale_preserves_non_musa_gradients(stub_module, device):
    original = Mock(return_value="PREMUL_SUM")
    buffer = SimpleNamespace(
        device=SimpleNamespace(type=device), dtype="fp32", mul_=Mock()
    )
    stub_module(
        "torch",
        bfloat16="bf16",
        distributed=SimpleNamespace(ReduceOp=SimpleNamespace(SUM="SUM")),
    )
    config = SimpleNamespace(
        average_in_collective=False, gradient_reduce_div_fusion=True
    )
    assert _premul_patch().replace(original)(buffer, 0.5, config) == "PREMUL_SUM"
    original.assert_called_once_with(buffer, 0.5, config)
    buffer.mul_.assert_not_called()


def test_fsdp_prescale_preserves_upstream_no_grad_contract():
    torch = pytest.importorskip("torch")

    class MusaGradient(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="musa")

    gradient = torch.tensor([2.0, 4.0]).as_subclass(MusaGradient).requires_grad_()
    config = SimpleNamespace(
        average_in_collective=False, gradient_reduce_div_fusion=True
    )
    original = Mock()
    with torch.enable_grad():
        assert (
            _premul_patch().replace(original)(gradient, 0.5, config)
            == torch.distributed.ReduceOp.SUM
        )
        assert torch.is_grad_enabled()
    assert gradient.tolist() == [1.0, 2.0]
    assert gradient.grad_fn is None
    original.assert_not_called()


@pytest.mark.parametrize("size,expected", [(1, "native"), (2, "sum"), (None, "sum")])
def test_core20_fsdp_prescale_respects_reduction_group(stub_module, size, expected):
    calls = []
    buffer = SimpleNamespace(
        device=SimpleNamespace(type="musa"), dtype="float", mul_=calls.append
    )
    op = SimpleNamespace(SUM="sum")
    stub_module(
        "torch",
        bfloat16="bf16",
        no_grad=nullcontext,
        distributed=SimpleNamespace(ReduceOp=op),
    )
    config = SimpleNamespace(
        average_in_collective=False, gradient_reduce_div_fusion=True
    )
    native = Mock(return_value="native")
    wrapped = _distributed._fsdp_gradient_reduce_prescale_core20(native)
    assert wrapped(buffer, 0.25, config, size) == expected
    if size == 1:
        native.assert_called_once_with(buffer, 0.25, config, group_size=1)
        assert calls == []
    else:
        native.assert_not_called()
        assert calls == [0.25]


def test_new_multi_optimizer_dispatch_invalidates_only_its_own_previous_wait(
    monkeypatch,
):
    events = []

    def dispatch(group, force_all_reduce=False):
        events.append((group.grad_reduce_finished, force_all_reduce))
        return "launched"

    monkeypatch.setitem(
        dispatch.__globals__,
        "_ParamAndGradBucketGroup",
        SimpleNamespace(finish_grad_sync=lambda self: None),
    )
    monkeypatch.setattr(_distributed, "_musa_live", lambda: True)
    call = _distributed._new_reduction_needs_wait(dispatch)
    for instances, first, device, overlap, finished in (
        (2, False, "musa", True, False),
        (1, False, "musa", True, True),
        (2, True, "musa", True, True),
        (2, False, "cuda", True, True),
        (2, False, "musa", False, True),
    ):
        group = SimpleNamespace(
            grad_reduce_finished=True,
            is_first_batch=first,
            ddp_config=SimpleNamespace(
                overlap_grad_reduce=overlap,
                num_distributed_optimizer_instances=instances,
            ),
            communication_stream=SimpleNamespace(device=SimpleNamespace(type=device)),
        )
        assert call(group, force_all_reduce=True) == "launched"
        assert events[-1] == (True, True)
        assert group.grad_reduce_finished is finished


def test_fsdp_grad_hook_checks_the_source_before_the_trigger_body_runs(
    monkeypatch, tmp_path
):
    from types import ModuleType
    from weakref import ref

    from torch.distributed.tensor import DTensor

    target = _distributed._FSDP_PARAMETER_GROUP
    trigger = ModuleType(target)
    source = tmp_path / "parameter_group.py"
    source.write_bytes(b"raise AssertionError('trigger must not be executed')\n")
    trigger.__file__ = str(source)
    monkeypatch.setitem(sys.modules, target, trigger)
    monkeypatch.setattr(_distributed, "_musa_live", lambda: True)
    if hasattr(torch.Tensor, "grad_dtype") or DTensor.grad is not torch.Tensor.grad:
        pytest.skip("requires the native torch grad descriptor without grad_dtype")
    try:
        assert _distributed._install_fsdp_shard_grad() is True
        descriptor = vars(DTensor)["grad"]
        owner = ModuleType("group")
        shard = SimpleNamespace(
            device=SimpleNamespace(type="musa"), grad_dtype=torch.bfloat16
        )
        assert not descriptor.owns(shard)
        shard._mfsdp_parameter_group = ref(owner)
        assert descriptor.owns(shard)
        del owner
        assert not descriptor.owns(shard)
    finally:
        _distributed._uninstall_fsdp_shard_grad()
    assert DTensor.grad is torch.Tensor.grad


def test_fsdp_mixed_shard_grad_keeps_native_dtensor_type_and_buffer(tmp_path):
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Replicate

    if (
        dist.is_initialized()
        or "grad" in vars(DTensor)
        or hasattr(torch.Tensor, "grad_dtype")
    ):
        pytest.skip("requires an isolated pre-grad_dtype PyTorch process")
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "rdzv").as_uri(), rank=0, world_size=1
    )
    try:
        mesh = DeviceMesh("cpu", [0])

        def distribute(x):
            return DTensor.from_local(x, mesh, [Replicate()])

        weight = torch.nn.Parameter(distribute(torch.ones(4)))
        ordinary = torch.nn.Parameter(distribute(torch.ones(4)))
        weight.grad_dtype = torch.bfloat16
        grad = distribute(torch.arange(4, dtype=torch.bfloat16))
        descriptor = _distributed._FsdpShardGrad(
            DTensor, torch.Tensor.grad, lambda p: p is weight
        )
        DTensor.grad = descriptor
        try:
            with pytest.raises(RuntimeError):
                ordinary.grad = grad
            with pytest.raises(RuntimeError, match="sharded gradient dtype"):
                weight.grad = distribute(torch.ones(4))
            with pytest.raises(RuntimeError, match="shape"):
                weight.grad = distribute(torch.zeros(3, dtype=torch.bfloat16))
            weight.grad = grad
            assert type(weight.detach()) is DTensor and weight.grad is grad
            opt = torch.optim.SGD([weight], lr=0.25)
            opt.step()
            torch.testing.assert_close(
                weight.to_local(), torch.tensor([1.0, 0.75, 0.5, 0.25])
            )
            opt.zero_grad(set_to_none=False)
            assert weight.grad is grad and grad.to_local().count_nonzero().item() == 0
            descriptor.disable()
            assert weight.grad is grad
            opt.zero_grad(set_to_none=True)
            assert weight.grad is None and "grad" not in vars(DTensor)
        finally:
            if vars(DTensor).get("grad") is descriptor:
                del DTensor.grad
    finally:
        dist.destroy_process_group()
