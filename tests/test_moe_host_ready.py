"""EP ranks rendezvous on the host before submitting device metadata traffic."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.megatron import moe_host_ready as patch


@pytest.fixture
def environment(stub_module, monkeypatch):
    events = []
    timeout = timedelta(seconds=360)
    # ProcessGroup is hashable; a tiny stand-in only needs this backend API.
    group = type(
        "Group",
        (),
        {
            "_get_backend": lambda self, device: SimpleNamespace(
                options=SimpleNamespace(_timeout=timeout)
            )
        },
    )()
    dist = stub_module(
        "torch.distributed",
        is_initialized=lambda: True,
        group=SimpleNamespace(WORLD=object()),
        get_backend=lambda pg: "mccl",
        get_process_group_ranks=lambda pg: [4, 5, 6, 7],
        new_group=Mock(
            side_effect=lambda **kw: events.append(("group", kw)) or object()
        ),
        barrier=Mock(side_effect=lambda **kw: events.append(("ready", kw))),
    )
    tensor = SimpleNamespace(device=SimpleNamespace(type="musa"))
    stub_module(
        "torch",
        distributed=dist,
        device=lambda name: name,
        is_tensor=lambda x: x is tensor,
    )
    monkeypatch.setattr(patch, "distribution_version", lambda name: "known")
    owner = SimpleNamespace(
        tp_size=1,
        ep_size=4,
        tp_ep_group=group,
        drop_and_pad=False,
        config=SimpleNamespace(cuda_graph_impl="none"),
    )

    def original(self, routing_map):
        events.append(("native", routing_map))
        return routing_map

    original.__module__ = "megatron.core.transformer.moe.token_dispatcher"
    return patch.replace_preprocess(original), owner, tensor, dist, events, timeout


def test_ep_subgroup_order_reuse_and_world_reset(environment):
    wrapped, owner, tensor, dist, events, timeout = environment
    assert wrapped(owner, tensor) is tensor
    assert wrapped(owner, tensor) is tensor
    assert [e[0] for e in events] == ["group", "ready", "native", "ready", "native"]
    assert events[0][1] == dict(
        ranks=[4, 5, 6, 7],
        backend="gloo",
        timeout=timeout,
        use_local_synchronization=True,
    )
    dist.group.WORLD = object()
    wrapped(owner, tensor)
    assert dist.new_group.call_count == 2


@pytest.mark.parametrize("mode", ["cpu", "tp", "ep1", "capacity", "graph", "backend"])
def test_unsupported_paths_keep_original(environment, mode):
    wrapped, owner, tensor, dist, events, _ = environment
    if mode == "cpu":
        tensor.device.type = "cpu"
    elif mode == "tp":
        owner.tp_size = 2
    elif mode == "ep1":
        owner.ep_size = 1
    elif mode == "capacity":
        owner.drop_and_pad = True
    elif mode == "graph":
        owner.config.cuda_graph_impl = "local"
    else:
        dist.get_backend = lambda pg: "nccl"
    assert wrapped(owner, tensor) is tensor
    assert events == [("native", tensor)]


@pytest.mark.parametrize("operation", ["new_group", "barrier"])
def test_control_failure_does_not_submit_native_collective(environment, operation):
    wrapped, owner, tensor, dist, events, _ = environment
    getattr(dist, operation).side_effect = RuntimeError("control failed")
    with pytest.raises(RuntimeError, match="control failed"):
        wrapped(owner, tensor)
    assert all(event[0] != "native" for event in events)


def test_missing_metadata_signature_and_native_error(environment, monkeypatch):
    wrapped, owner, tensor, _, _, _ = environment
    original = wrapped.__wrapped__
    monkeypatch.setattr(patch, "distribution_version", lambda name: None)
    assert patch.replace_preprocess(original) is None
    monkeypatch.setattr(patch, "distribution_version", lambda name: "known")

    def changed(self, routing_map, extra):
        pass

    changed.__module__ = patch._MODULE
    assert patch.replace_preprocess(changed) is None

    def failing(self, routing_map):
        raise RuntimeError("native failed")

    failing.__module__ = patch._MODULE
    with pytest.raises(RuntimeError, match="native failed"):
        patch.replace_preprocess(failing)(owner, tensor)


@pytest.mark.parametrize(
    "core,musa,allowed",
    [
        ("0.18.0", "2.9.0.post1", False),
        ("0.19.0", "2.9.0.post1", True),
        ("0.19.2rc1", "2.9.0.post1", True),
        ("0.19.2", "2.9.0.post1", True),
        ("0.19.2+vendor", "2.9.0.post1", True),
        ("0.19.3", "2.9.0.post1", True),
        ("0.20.0", "2.9.0.post1", False),
        ("0.19.2", "2.8.0", False),
        ("0.19.2", "2.9.0", True),
        ("0.19.2", "2.9.1", True),
        ("0.19.2", "2.10.0", False),
    ],
)
def test_gate_and_undo(
    environment, engine, stub_module, monkeypatch, core, musa, allowed
):
    from training_musa_adaptor._engine import compat

    monkeypatch.setattr(
        compat, "distribution_version", {"megatron-core": core, "torch-musa": musa}.get
    )
    original = environment[0].__wrapped__
    cls = type("MoEAlltoAllTokenDispatcher", (), {"preprocess": original})
    stub_module(patch._MODULE, MoEAlltoAllTokenDispatcher=cls)
    engine.register(patch.PATCHES)
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied"
        assert cls.preprocess is not original
        engine.uninstall()
        assert cls.preprocess is original
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert cls.preprocess is original


@pytest.mark.musa
@pytest.mark.integration
def test_delayed_ep_metadata():
    import os
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if os.environ.get("TMA_RUN_INTEGRATION") != "1":
        pytest.skip(
            "set TMA_RUN_INTEGRATION=1 with eight MUSA devices; includes a 210s host delay"
        )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=8",
            str(Path(__file__).with_name("moe_host_ready_smoke.py")),
        ],
        env=integration_env(),
        capture_output=True,
        text=True,
        timeout=420,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for rank in range(8):
        assert f"EP_READY_PASS {rank}" in result.stdout
