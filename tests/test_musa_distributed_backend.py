"""Backend routing must keep CPU groups and keyword/positional contracts."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_musa_adaptor.patches import distributed_backend as patch


@pytest.fixture
def musa(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    monkeypatch.setattr(torch._C, "_has_cuda", False)


@pytest.mark.parametrize(
    "backend,expected",
    [
        ("nccl", "mccl"),
        ("NCCL", "mccl"),
        ("mccl", "mccl"),
        ("gloo", "gloo"),
        (None, None),
        ("cpu:gloo,cuda:nccl", "cpu:gloo,musa:mccl"),
        ("cpu:gloo,musa:nccl", "cpu:gloo,musa:mccl"),
        ("cpu:gloo,cuda:custom", "cpu:gloo,cuda:custom"),
    ],
)
def test_backend_mapping(musa, backend, expected):
    assert patch.map_backend(backend) == expected


def test_positional_and_keyword_preserve_remaining_arguments(musa):
    calls = []

    def original(ranks=None, timeout=None, backend=None, **kwargs):
        calls.append((ranks, timeout, backend, kwargs))
        return "group"

    wrapped = patch.replace_group_creation(original)
    assert wrapped([0, 1], 7, "nccl", group_desc="test") == "group"
    assert calls[-1] == ([0, 1], 7, "mccl", {"group_desc": "test"})
    wrapped(backend="cpu:gloo,cuda:nccl", pg_options="options")
    assert calls[-1] == (None, None, "cpu:gloo,musa:mccl", {"pg_options": "options"})


def test_non_musa_factory_declines(monkeypatch):
    monkeypatch.delattr(torch, "musa", raising=False)
    assert patch.replace_group_creation(Mock()) is None


def test_cpu_mesh_keeps_existing_gloo_group(musa):
    namespace = {
        "get_world_size": lambda: 2,
        "get_backend": lambda g: "gloo",
        "_get_default_group": lambda: SimpleNamespace(group_name="world"),
        "_get_group_tag": lambda g: "tag",
    }
    exec(
        'def init(self):\n    raise AssertionError("must not create accelerator group")',
        namespace,
    )
    mesh = SimpleNamespace(
        device_type="cpu", mesh=SimpleNamespace(ndim=1, numel=lambda: 2)
    )
    patch.replace_mesh_init(namespace["init"])(mesh)
    assert mesh._dim_group_infos == [("tag", [0, 1], "world")]


def test_other_meshes_delegate(musa):
    original = Mock()
    wrapped = patch.replace_mesh_init(original)
    for device in ["musa", "cuda"]:
        mesh = SimpleNamespace(device_type=device)
        wrapped(mesh)
        original.assert_called_with(mesh)
