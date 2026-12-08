"""Provide the distributed context used by Core's checkpoint directory fixture."""

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    # The isolated hash-router file enters a synchronized TempNamedDir before
    # it chooses either of its two model-parallel topologies.
    if "tmp_path_dist_ckpt" not in item.fixturenames:
        return
    import torch.distributed as dist

    from tests.unit_tests.test_utilities import Utils

    if not dist.is_initialized():
        Utils.initialize_distributed()
    # Core's own session-scoped cleanup performs the final barrier and destroy.
