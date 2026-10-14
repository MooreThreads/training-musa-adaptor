"""Explicit boundary expectations for this round's newly declared contracts."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.transformers import position_embeddings


@pytest.mark.parametrize(
    "gate,version,accepted",
    [
        ("transformers >=5.9,<5.20", "5.8.1", False),
        ("transformers >=5.9,<5.20", "5.9.0", True),
        ("transformers >=5.9,<5.20", "5.19.0", True),
        ("transformers >=5.9,<5.20", "5.20.0rc1", False),
        ("transformers >=5.14,<5.20", "5.13.1", False),
        ("transformers >=5.14,<5.20", "5.14.0", True),
        ("transformers >=5.14,<5.20", "5.19.0", True),
        ("transformers >=5.14,<5.20", "5.20.0", False),
        ("transformers >=5.16.1,<5.20", "5.16.0", False),
        ("transformers >=5.16.1,<5.20", "5.16.1rc1", False),
        ("transformers >=5.16.1,<5.20", "5.16.1", True),
        ("transformers >=5.16.1,<5.20", "5.19.0", True),
        ("transformers >=5.16.1,<5.20", "5.20.0rc1", False),
        ("transformers >=5.16.1,<5.20", "5.20.0", False),
        ("transformers >=5.16.1,<5.19", "5.18.0", True),
        ("transformers >=5.16.1,<5.19", "5.19.0", False),
        ("transformers >=5.16.1,<5.18", "5.17.0", True),
        ("transformers >=5.16.1,<5.18", "5.18.0", False),
        ("transformers >=5.16.1,<5.17", "5.16.1", True),
        ("transformers >=5.16.1,<5.17", "5.17.0", False),
        ("transformers >=4.57", "4.57.0", True),
        ("transformers >=4.57", "5.19.0", True),
        ("torch >=2.7,<2.8", "2.6.0", False),
        ("torch >=2.7,<2.8", "2.7.1", True),
        ("torch >=2.7,<2.8", "2.8.0", False),
        ("torch >=2.7.1,<2.7.2", "2.7.0", False),
        ("torch >=2.7.1,<2.7.2", "2.7.1+vendor", True),
        ("torch >=2.7.1,<2.7.2", "2.7.1.post1", True),
        ("torch >=2.7.1,<2.7.2", "2.7.2", False),
        ("torch_musa >=2.7.1,<2.7.2", "2.7.1", True),
        ("torch_musa >=2.7.1,<2.7.2", "2.7.1+musa", True),
        ("torch_musa >=2.7.1,<2.7.2", "2.7.1.post1", True),
        ("torch_musa >=2.7.1,<2.7.2", "2.7.2", False),
        ("deepspeed >=0.19.3,<0.20", "0.19.2", False),
        ("deepspeed >=0.19.3,<0.20", "0.19.3", True),
        ("deepspeed >=0.19.3,<0.20", "0.19.3+3791c4da", True),
        ("deepspeed >=0.19.3,<0.20", "0.19.7", True),
        ("deepspeed >=0.19.3,<0.20", "0.20.0", False),
        ("deepspeed >=0.19.6,<0.20", "0.19.5", False),
        ("deepspeed >=0.19.6,<0.20", "0.19.6", True),
        ("kernels ==0.16.2", "0.16.1", False),
        ("kernels ==0.16.2", "0.16.2", True),
        ("kernels ==0.16.2", "0.17.0", False),
        ("huggingface_hub >=1.31,<2.3", "1.30.0", False),
        ("huggingface_hub >=1.31,<2.3", "1.31.0", True),
        ("huggingface_hub >=1.31,<2.3", "2.2.0", True),
        ("huggingface_hub >=1.31,<2.3", "2.3.0", False),
    ],
)
def test_boundary(gate, version, accepted, monkeypatch):
    monkeypatch.setattr(_compat, "distribution_version", lambda name: version)
    blocked, _ = _compat.check_version_gate(gate)
    assert blocked is (not accepted)


def test_outside_gate_cannot_run_factory_or_mutate_target(
    engine, stub_module, monkeypatch
):
    versions = {"transformers": "5.20.0", "torch-musa": "2.7.1"}
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    original = object()
    module = stub_module("round_rejected_target", value=original)
    factory = Mock(side_effect=AssertionError("factory must not execute"))
    engine.register(
        [
            replace(
                position_embeddings.PATCHES[0],
                target="round_rejected_target:value",
                replace=factory,
            )
        ]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped" and "does not match" in record["detail"]
    factory.assert_not_called()
    assert module.value is original
