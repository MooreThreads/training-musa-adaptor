"""Pytest bootstrap for the multi_modal_hetero test suite.

Importing this conftest during root ``pytest tests`` collection has zero global
side effects (no ``os.environ`` mutation, no ``torch`` import, no eager patch
activation). Individual tests declare their optional framework dependencies via
``pytest.importorskip(...)`` and mark hardware/distributed tests with
``@pytest.mark.musa`` so pure-CPU tests (including WinPlan and schedule IR/planner
tests) always run under root ``scripts/ci/unit-tests.sh`` and CPU-only CI.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def enable_multi_modal_hetero():
    """Install multi_modal_hetero patches for the duration of a single test."""
    from tests.conftest import _clean_process_engine
    from training_musa_adaptor.integrations import multi_modal_hetero

    multi_modal_hetero.enable()
    try:
        yield
    finally:
        _clean_process_engine()


@pytest.fixture(autouse=True)
def _cleanup_engine_after_test():
    """Ensure process-wide adaptor engine state is restored after every test."""
    import sys

    from tests.conftest import _clean_process_engine

    yield
    if sys.modules.get("training_musa_adaptor") is not None:
        _clean_process_engine()


@pytest.fixture
def run_config(monkeypatch: pytest.MonkeyPatch):
    """Provide a Megatron-LM PretrainConfigContainer for MIMO unit tests."""
    pytest.importorskip("megatron.core")
    pytest.importorskip("megatron.training")
    from megatron.core.optimizer import OptimizerConfig
    from megatron.training import global_vars
    from megatron.training.config import (
        CheckpointConfig,
        LoggerConfig,
        PretrainConfigContainer,
        SchedulerConfig,
        TrainingConfig,
    )

    cfg = PretrainConfigContainer(
        train=TrainingConfig(),
        model=None,
        optimizer=OptimizerConfig(),
        scheduler=SchedulerConfig(),
        checkpoint=CheckpointConfig(),
        logger=LoggerConfig(),
    )
    monkeypatch.setattr(global_vars, "_GLOBAL_RUN_CONFIG", cfg)
    return cfg
