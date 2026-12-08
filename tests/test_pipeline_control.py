"""Host shape metadata retains the pipeline protocol and topology boundary."""

from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from training_musa_adaptor._engine import compat
from training_musa_adaptor.patches.megatron import pipeline_control as patch


@pytest.fixture
def environment(stub_module, monkeypatch):
    versions = {
        "megatron-core": "0.16.1",
        "torch": "2.9.0.post1",
        "torch-musa": "2.9.0.post1",
    }
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    monkeypatch.setattr(patch, "distribution_version", versions.get)

    class Group:
        def size(self):
            return 8

        def _get_backend(self, device):
            assert device == "musa"
            return SimpleNamespace(
                options=SimpleNamespace(_timeout=timedelta(seconds=90))
            )

    events = []
    world = Group()
    send, recv = Mock(), Mock()

    def operations(ops):
        events.extend(ops)
        requests = []
        for operation in ops:
            effect = None
            if operation.op is recv:
                effect = lambda op=operation: op.tensor.copy_(
                    torch.tensor([op.peer + 1, 2, 8])
                )
            requests.append(Mock(wait=Mock(side_effect=effect)))
        return requests

    dist = stub_module(
        "torch.distributed",
        group=SimpleNamespace(WORLD=world),
        is_initialized=lambda: True,
        get_backend=lambda group: "mccl",
        get_world_size=lambda: 8,
        new_group=Mock(side_effect=[object(), object()]),
        barrier=Mock(),
        isend=send,
        irecv=recv,
        P2POp=lambda op, tensor, peer, group: SimpleNamespace(
            op=op, tensor=tensor, peer=peer, group=group
        ),
        batch_isend_irecv=Mock(side_effect=operations),
    )
    stub_module(
        "torch",
        distributed=dist,
        tensor=torch.tensor,
        empty=torch.empty,
        int64=torch.int64,
        device=lambda name: name,
        musa=SimpleNamespace(current_device=lambda: 3),
        __getattr__=lambda name: getattr(torch, name),
    )
    config = SimpleNamespace(
        batch_p2p_comm=True,
        overlap_p2p_comm=False,
        use_ring_exchange_p2p=False,
        virtual_pipeline_model_parallel_size=None,
        mtp_standalone=False,
    )
    return dist, config, world, events, versions, Group


def initialize(self, pp_group, config):
    self.pp_group, self.config = pp_group, config
    self.prev_rank, self.next_rank = 2, 4


def test_world_cache_timeout_protocol_and_stale_instance(environment):
    dist, config, world, events, _, Group = environment
    init = patch.replace_initializer(initialize)
    first, second = SimpleNamespace(), SimpleNamespace()
    init(first, world, config)
    init(second, world, config)
    dist.new_group.assert_called_once_with(
        backend="gloo", timeout=timedelta(seconds=90)
    )
    assert (
        first._training_musa_adaptor_host_shapes
        == second._training_musa_adaptor_host_shapes
    )
    assert dist.barrier.call_args_list == [
        call(group=first._training_musa_adaptor_host_shapes[2]),
        call(group=world, device_ids=[3]),
    ]
    native = Mock(return_value=object())
    shapes = patch.replace_shape_exchange(native)
    prev = SimpleNamespace(size=lambda: (7, 2, 8))
    next_ = SimpleNamespace(size=lambda: (5, 1, 8))
    assert shapes(first, next_, prev, True, True) == ([3, 2, 8], [5, 2, 8])
    assert [op.op for op in events] == [dist.isend, dist.irecv, dist.isend, dist.irecv]
    # Forward (send_next, recv_prev) precedes backward (send_prev, recv_next)
    # to match Core _batched_p2p_ops when PP=2 shares a single peer.
    assert [op.peer for op in events] == [4, 2, 2, 4]
    assert all(op.group is first._training_musa_adaptor_host_shapes[2] for op in events)
    assert events[0].tensor.tolist() == [5, 1, 8]
    assert events[2].tensor.tolist() == [7, 2, 8]
    assert all(
        op.tensor.device.type == "cpu" and op.tensor.dtype == torch.int64
        for op in events
    )
    assert shapes(first, None, None, False, False) == ([0, 0, 0], [0, 0, 0])
    dist.batch_isend_irecv.assert_called_once()
    config.cuda_graph_impl = "local"
    assert shapes(first, next_, prev, True, True) is native.return_value
    dist.batch_isend_irecv.assert_called_once()
    config.cuda_graph_impl = "none"
    dist.group.WORLD = Group()
    assert shapes(first, next_, prev, True, True) is native.return_value
    init(second, dist.group.WORLD, config)
    assert dist.new_group.call_count == 2
    assert shapes(first, None, None, False, False) is native.return_value


@pytest.mark.parametrize(
    "mode",
    ["single_stage", "cpu", "overlap", "ring", "virtual", "unbatched", "mtp", "graph"],
)
def test_unsupported_topology_keeps_original(environment, mode):
    dist, config, world, _, _, _ = environment
    if mode == "single_stage":
        world.size = lambda: 1
    elif mode == "cpu":
        dist.get_backend = lambda group: "gloo"
    else:
        name, value = {
            "overlap": ("overlap_p2p_comm", True),
            "ring": ("use_ring_exchange_p2p", True),
            "virtual": ("virtual_pipeline_model_parallel_size", 2),
            "unbatched": ("batch_p2p_comm", False),
            "mtp": ("mtp_standalone", True),
            "graph": ("cuda_graph_impl", "local"),
        }[mode]
        setattr(config, name, value)
    obj = SimpleNamespace()
    patch.replace_initializer(initialize)(obj, world, config)
    dist.new_group.assert_not_called()
    original = Mock(return_value=object())
    assert (
        patch.replace_shape_exchange(original)(obj, None, None, True, False)
        is original.return_value
    )
    original.assert_called_once_with(obj, None, None, True, False)


def test_creation_failure_and_native_errors_are_not_hidden(environment):
    dist, config, world, _, versions, _ = environment
    dist.new_group.side_effect = RuntimeError("gloo setup failed")
    obj = SimpleNamespace()
    init = patch.replace_initializer(initialize)
    with pytest.raises(RuntimeError, match="gloo setup failed"):
        init(obj, world, config)
    assert obj._training_musa_adaptor_host_shapes is None
    dist.new_group.side_effect = [object()]
    init(obj, world, config)
    dist.batch_isend_irecv.side_effect = RuntimeError("peer failed")
    fn = patch.replace_shape_exchange(Mock())
    with pytest.raises(RuntimeError, match="peer failed"):
        fn(obj, None, None, True, False)
    with pytest.raises(TypeError):
        fn(obj, None, None, True, False, unexpected=True)
    versions.pop("torch-musa")
    assert patch.replace_initializer(initialize) is None


def test_pipeline_timeout_can_differ_from_world(environment):
    dist, config, _, _, _, Group = environment
    pipeline = Group()
    pipeline._get_backend = lambda device: SimpleNamespace(
        options=SimpleNamespace(_timeout=timedelta(seconds=45))
    )
    obj = SimpleNamespace()
    patch.replace_initializer(initialize)(obj, pipeline, config)
    dist.new_group.assert_called_once_with(
        backend="gloo", timeout=timedelta(seconds=45)
    )
    assert dist.barrier.call_args == call(group=pipeline, device_ids=[3])


def test_pipeline_subgroup_keeps_global_peers_on_world_control_group(environment):
    dist, config, _, events, _, Group = environment
    # PP=2 over WORLD=8: the pipeline group is a subset of the default group.
    pipeline = Group()
    pipeline.size = lambda: 2
    obj = SimpleNamespace()
    patch.replace_initializer(initialize)(obj, pipeline, config)
    dist.new_group.assert_called_once_with(
        backend="gloo", timeout=timedelta(seconds=90)
    )
    host_group = obj._training_musa_adaptor_host_shapes[2]
    assert dist.barrier.call_args_list == [
        call(group=host_group),
        call(group=pipeline, device_ids=[3]),
    ]
    native = Mock(return_value=object())
    shapes = patch.replace_shape_exchange(native)
    prev = SimpleNamespace(size=lambda: (7, 2, 8))
    next_ = SimpleNamespace(size=lambda: (5, 1, 8))
    assert shapes(obj, next_, prev, True, True) == ([3, 2, 8], [5, 2, 8])
    native.assert_not_called()
    # Peers stay global ranks (2/4), carried by the WORLD-wide control group,
    # with forward (next=4, prev=2) enqueued before backward (prev=2, next=4).
    assert [op.peer for op in events] == [4, 2, 2, 4]
    assert all(op.group is host_group for op in events)
    dist.batch_isend_irecv.assert_called_once()


def test_pp2_same_peer_variable_shapes_match_forward_before_backward(environment):
    """With PP=2 (prev_rank == next_rank), forward shapes must precede backward."""
    dist, config, _, events, _, Group = environment
    pipeline = Group()
    pipeline.size = lambda: 2

    def init_pp2(self, pp_group, cfg):
        self.pp_group, self.config = pp_group, cfg
        self.prev_rank, self.next_rank = 1, 1

    # Simulate FIFO peer-matched exchange: rank 1 sends [16, 1, 128] (forward)
    # then [32, 1, 128] (backward), so recv #1 must get forward and recv #2 backward.
    peer_sends = iter([[16, 1, 128], [32, 1, 128]])

    def fifo_exchange(ops):
        events.extend(ops)
        requests = []
        for op in ops:
            effect = None
            if op.op is dist.irecv:
                payload = next(peer_sends)
                effect = lambda target=op.tensor, vals=payload: target.copy_(
                    torch.tensor(vals, dtype=torch.int64)
                )
            requests.append(Mock(wait=Mock(side_effect=effect)))
        return requests

    dist.batch_isend_irecv.side_effect = fifo_exchange
    obj = SimpleNamespace()
    patch.replace_initializer(init_pp2)(obj, pipeline, config)
    shapes = patch.replace_shape_exchange(Mock())
    fwd = SimpleNamespace(size=lambda: (16, 1, 128))
    bwd = SimpleNamespace(size=lambda: (32, 1, 128))
    recv_prev, recv_next = shapes(obj, fwd, bwd, True, True)
    assert recv_prev == [16, 1, 128]
    assert recv_next == [32, 1, 128]
    sent = [op.tensor.tolist() for op in events if op.op is dist.isend]
    assert sent == [[16, 1, 128], [32, 1, 128]]


@pytest.mark.parametrize(
    "version,allowed",
    [
        ("0.15.3", False),
        ("0.16.0rc1", False),
        ("0.16.0", True),
        ("0.16.1", True),
        ("0.17.0rc0", True),
        ("0.17.1", True),
        ("0.18.0", True),
        ("0.18.2", True),
        ("0.19.0", True),
        ("0.19.1+5be962670", True),
        ("0.19.2", True),
        ("0.19.2.post1", True),
        ("0.19.3rc0", True),
        ("0.19.3", True),
        ("0.20.0", True),
        ("0.20.1", True),
        ("0.20.1+f7aa73b", True),
        ("0.21.0rc0", False),
        ("0.21.0", False),
    ],
)
def test_exact_core_boundary(environment, engine, stub_module, version, allowed):
    environment[4]["megatron-core"] = version
    originals = [object(), object()]
    module = stub_module("pipeline_gate", init=originals[0], shapes=originals[1])
    factories = [Mock(return_value=object()), Mock(return_value=object())]
    engine.register(
        [
            replace(spec, target=f"pipeline_gate:{name}", replace=factory)
            for spec, name, factory in zip(
                patch.PATCHES, ("init", "shapes"), factories, strict=True
            )
        ]
    )
    engine.install()
    for record, factory, name, original in zip(
        engine.report()["patches"],
        factories,
        ("init", "shapes"),
        originals,
        strict=True,
    ):
        assert record["status"] == ("applied" if allowed else "skipped")
        assert factory.call_count == int(allowed)
        if not allowed:
            assert record["detail"].startswith(f"version gate: megatron-core {version}")
            assert "does not match" in record["detail"]
            assert getattr(module, name) is original
    assert patch.PATCHES[0].version_gates == patch.PATCHES[1].version_gates
