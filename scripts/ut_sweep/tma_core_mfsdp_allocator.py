"""Keep Core 0.20.1's ordinary MFSDP tests on the local MUSA allocator."""

import hashlib
import inspect
import json
import os
from importlib import metadata
from pathlib import Path
from types import FunctionType, SimpleNamespace

import pytest
from tma_core_mfsdp_files import (
    DBUFFER_FILE,
    DBUFFER_HASH,
    GRAPH_FILE,
    GRAPH_HASH,
    MCORE_FILE,
    MCORE_HASH,
    ORDINARY_FILES,
    OVERLAP_FILE,
    OVERLAP_HASH,
)

_FIXTURE_HASH = "7332431cba94193d69133eada690e94fc2ca90bfd3cc78777ddc2e9b0bb5c49b"


def _ordinary_fixture(original):
    namespace = original.__globals__
    torch = namespace["torch"]
    symmetric_memory = namespace["symm_mem"]

    def select_allocator(name):
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        if name != "NCCL" or device.type != "musa":
            return symmetric_memory.set_backend(name)
        # These tests construct ordinary parameter shards. Only the conftest's
        # CUDA allocator selection needs adapting; the production API stays live.
        error_file = os.environ.get("TORCHELASTIC_ERROR_FILE")
        if error_file:
            with (Path(error_file).parent / "mfsdp-ordinary-allocator.jsonl").open(
                "a"
            ) as f:
                print(
                    json.dumps({"device": str(device), "ordinary_allocations": True}),
                    file=f,
                )

    return FunctionType(
        original.__code__,
        {**namespace, "symm_mem": SimpleNamespace(set_backend=select_allocator)},
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )


def _ordinary_file_digest(item):
    rel = item.nodeid.partition("::")[0]
    if not item.path.as_posix().endswith("/" + rel):
        return None
    name = getattr(item, "originalname", None)
    params = getattr(getattr(item, "callspec", None), "params", {})
    if rel == GRAPH_FILE:
        if (
            name == "test_captures_full_iteration"
            and params.get("use_symmetric_memory") is False
        ):
            return GRAPH_HASH
        return None
    if rel == DBUFFER_FILE:
        if not name or name.startswith("test_symmetric_memory_"):
            return None
        if (
            name == "test_multi_axis_allgather_on_3d_mesh"
            and params.get("symmetric_memory") is not False
        ):
            return None
        return DBUFFER_HASH
    if rel == OVERLAP_FILE:
        if name == "test_prefetch_size_zero_disables_allgather_overlap" or (
            name == "test_overlaps_communication_and_compute"
            and params.get("use_symmetric_memory") is False
        ):
            return OVERLAP_HASH
        return None
    if rel == MCORE_FILE:
        if name in {
            "test_mxfp8_parameters",
            "test_rejects_shared_context_without_caller_managed_grad_sync",
            "test_finish_grad_sync_waits_for_delayed_wgrad",
            "test_delayed_wgrad_matches_immediate",
        }:
            return MCORE_HASH
        return None
    return ORDINARY_FILES.get(rel)


def _fixture_for_item(item):
    digest = _ordinary_file_digest(item)
    if digest is None or hashlib.sha256(item.path.read_bytes()).hexdigest() != digest:
        return None
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    for name, spec in (
        ("megatron-core", ">=0.20.1,<0.20.2"),
        ("torch-musa", ">=2.9,<2.14"),
    ):
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            return None
        if not SpecifierSet(spec, prereleases=True).contains(
            Version(actual), prereleases=True
        ):
            return None
    definitions = item._fixtureinfo.name2fixturedefs.get("distributed_setup")
    if definitions:
        fixture = definitions[-1]
        if (
            hashlib.sha256(inspect.getsource(fixture.func).encode()).hexdigest()
            == _FIXTURE_HASH
        ):
            return fixture
    return None


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_setup(item):
    # A single upstream file can exercise ordinary and symmetric allocators.
    # Its function-scoped fixture must see the allocator for the selected case.
    fixture = _fixture_for_item(item)
    if fixture is None:
        yield
        return
    original = fixture.func
    adapted = _ordinary_fixture(original)
    fixture.func = adapted
    try:
        yield
    finally:
        if fixture.func is adapted:
            fixture.func = original
