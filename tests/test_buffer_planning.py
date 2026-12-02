"""Native work queues must account for registered buffers without model mutation."""

import pytest
import torch

from training_musa_adaptor.patches.transformers import buffer_planning as patch


class Block(torch.nn.Module):
    def __init__(self, persistent=False):
        super().__init__()
        self.proj = torch.nn.Linear(8, 8, bias=False)
        self.register_buffer("state", torch.ones(1024), persistent=persistent)


def fixture_model(persistent=False):
    model = torch.nn.Module()
    model.block = Block(persistent)
    sizes = {
        "": 4352,
        "block": 4352,
        "block.proj": 256,
        "block.proj.weight": 256,
        "block.state": 4096,
    }
    result = (
        [0, "cpu", "disk"],
        {0: 512, "cpu": 100000},
        [0, "cpu"],
        [0],
        sizes,
        [],
        [],
        [("block", model.block)],
    )
    return model, result


def test_buffer_queue_preserves_model_and_metadata():
    model, result = fixture_model()
    original = {name: id(value) for name, value in model.named_buffers()}
    completed = patch._complete_queue(model, result)
    assert [name for name, _ in completed[-1]] == ["block.proj", "block.state"]
    assert completed[-1][1][1] is model.block.state
    assert all(a is b for a, b in zip(result[:-1], completed[:-1], strict=True))
    assert {name: id(value) for name, value in model.named_buffers()} == original
    assert "named_children" not in vars(model.block)
    assert result[-1] == [("block", model.block)]


def test_no_split_and_no_buffer_paths_keep_original_queue():
    model, result = fixture_model()
    result[-2].append("Block")
    assert patch._complete_queue(model, result) is result
    model.block._buffers.clear()
    assert patch._complete_queue(model, result) is result


def test_nonpersistent_buffer_must_fit_an_execution_device():
    model, result = fixture_model()
    result[1]["cpu"] = 512
    with pytest.raises(ValueError, match="Non-persistent buffer 'block.state'"):
        patch._complete_queue(model, result)
    model.block._non_persistent_buffers_set.clear()
    assert patch._complete_queue(model, result)[-1][1][0] == "block.state"


@pytest.mark.parametrize(
    "case",
    [
        "quantized",
        "hooks",
        "enumeration",
        "shared_buffer",
        "shared_module",
        "no_placement",
    ],
)
def test_unsupported_model_keeps_native_metadata(case):
    model, result = fixture_model()
    if case == "quantized":
        model.is_quantized = True
    elif case == "hooks":
        model.block._hf_hook = object()
    elif case == "enumeration":
        model.block.named_children = lambda: iter(())
    elif case == "shared_buffer":
        model.register_buffer("other", model.block.state)
    elif case == "shared_module":
        model.other = model.block
    else:
        model._no_placement_params = {"state"}
    assert patch._complete_queue(model, result) is result


def test_bool_size_and_other_dtype_errors_are_owned_by_native():
    calls = []
    error = ValueError("unknown dtype")

    def dtype_byte_size(dtype):
        calls.append(dtype)
        if dtype is None:
            raise error
        return 4

    dtype_byte_size.__module__ = "accelerate.utils.modeling"
    wrapped = patch.replace_bool_size(dtype_byte_size)
    assert wrapped(torch.bool) == torch.empty(0, dtype=torch.bool).element_size() == 1
    assert not calls
    assert wrapped(torch.float32) == 4
    with pytest.raises(ValueError) as caught:
        wrapped(None)
    assert caught.value is error


@pytest.mark.parametrize(
    "index,package,version",
    [
        # Gates constrain only the framework packages; the vendor-stack
        # clauses are not declared.
        (0, "transformers", "5.20.0"),
        (0, "transformers", "5.16.0"),
        (1, "accelerate", "1.11.0"),
        (2, "accelerate", "1.17.0"),
    ],
)
def test_version_rejection(engine, stub_module, monkeypatch, index, package, version):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat

    versions = {
        "transformers": "5.16.1",
        "accelerate": "1.12.0",
        "torch": "2.7.1",
        "torch-musa": "2.7.1",
    }
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", lambda name: versions[name])
    target = stub_module("buffer_gate", fn=object())
    before = target.fn
    factory = Mock()
    engine.register(
        [replace(patch.PATCHES[index], target="buffer_gate:fn", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped" and "does not match" in record["detail"]
    assert target.fn is before


@pytest.mark.parametrize(
    "index,package,version",
    [
        (0, "accelerate", "1.15.0"),
        (0, "accelerate", "1.16.0"),
        (1, "accelerate", "1.13.0"),
        (1, "accelerate", "1.15.0"),
        (1, "accelerate", "1.16.0"),
        (2, "accelerate", "1.13.0"),
        (2, "accelerate", "1.15.0"),
        (2, "accelerate", "1.16.0"),
    ],
)
def test_accelerate_gate_applies(
    engine, stub_module, monkeypatch, index, package, version
):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor._engine import compat

    versions = {
        "transformers": "5.16.1",
        "accelerate": "1.12.0",
        "torch": "2.7.1",
        "torch-musa": "2.7.1",
    }
    versions[package] = version
    monkeypatch.setattr(compat, "distribution_version", lambda name: versions[name])
    target = stub_module("buffer_gate_ok", fn=object())
    old, new = target.fn, object()
    factory = Mock(return_value=new)
    engine.register(
        [replace(patch.PATCHES[index], target="buffer_gate_ok:fn", replace=factory)]
    )
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "applied"
    assert target.fn is new
    factory.assert_called_once_with(old)


@pytest.mark.musa
def test_real_buffer_accounting():
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("torch_musa unavailable")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("buffer_planning_smoke.py"))],
        env=integration_env(),
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode == 77:
        pytest.skip("no MUSA device")
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"cases": 8' in result.stdout


@pytest.mark.musa
def test_late_bool_alias_ownership(tmp_path):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env, write_patch_config

    if (
        importlib.util.find_spec("torch_musa") is None
        or importlib.util.find_spec("accelerate") is None
    ):
        pytest.skip("vendor stack or accelerate unavailable")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("buffer_bool_alias_smoke.py"))],
        env=integration_env(
            {
                "TRAINING_MUSA_ADAPTOR_AUTOLOAD": "0",
                "TRAINING_MUSA_ADAPTOR_CONFIG": write_patch_config(
                    tmp_path,
                    only=["transformers.loading.accelerate-bool-storage-size"],
                ),
            }
        ),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"aliases_restored": true' in result.stdout
