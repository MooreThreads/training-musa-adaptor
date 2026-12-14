"""CPU-only tests for the LF audit tool; production modules are never imported."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def audit():
    path = Path(__file__).parents[1] / "scripts/llamafactory/compute_audit.py"
    spec = importlib.util.spec_from_file_location("lf_compute_audit", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_audit_activates_lf_before_hf_caches_device(audit, tmp_path, monkeypatch):
    """A premature TrainerCallback import makes NF4 select a CPU device map."""
    import sys
    from types import ModuleType

    probe = {"active": False}

    class Tuner(ModuleType):
        @property
        def run_exp(self):
            probe["active"] = True
            return lambda **kwargs: None

    class Transformers(ModuleType):
        @property
        def TrainerCallback(self):
            assert probe["active"], "HF cached the device before LF activation"
            return object

    monkeypatch.setitem(sys.modules, "llamafactory.train.tuner", Tuner("tuner"))
    monkeypatch.setitem(sys.modules, "transformers", Transformers("transformers"))
    cfg = tmp_path / "config.yaml"
    # JSON is a YAML subset. Only isolate decoding: the test observes the LF
    # activation order and must run without optional recipe dependencies.
    cfg.write_text(json.dumps({"stage": "sft", "quantization_bit": 4}))
    monkeypatch.setitem(sys.modules, "yaml", SimpleNamespace(safe_load=json.loads))
    import importlib.metadata

    from training_musa_adaptor.integrations.llamafactory import trl_api

    monkeypatch.setattr(trl_api, "check_training_stack", lambda: None)
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "1")
    monkeypatch.setattr(audit, "_wheel_digest", lambda _: "d" * 64)
    audit.run_training(cfg, tmp_path / "audit", "nf4", tmp_path / "package.whl")
    assert probe["active"]


def test_summarize_preprocessed_plain_and_neat_boundaries(audit) -> None:
    plain = audit.summarize_preprocessed(
        {
            "input_ids": [[1, 2, 3]],
            "labels": [[-100, 2, 3]],
            "attention_mask": [[1, 1, 1]],
            "position_ids": [[0, 1, 2]],
        }
    )
    assert plain["packing_mode"] == "plain_or_unpacked"
    neat = audit.summarize_preprocessed(
        {
            "input_ids": [[1, 2, 3, 4]],
            "labels": [[-100, 2, 3, 4]],
            "attention_mask": [[1, 1, 2, 2]],
            "position_ids": [[0, 1, 0, 1]],
            "packing_params": [
                {"sequence_boundaries": [0, 2, 4], "right_padding_length": 0}
            ],
        }
    )
    assert neat["packing_mode"] == "neat"
    assert neat["sequence_boundaries"] == [[0, 2, 4]]
    assert neat["samples"][0]["attention_unique"] == [1, 2]


def test_processor_profile_captures_only_lf_preprocessor_return(audit) -> None:
    profile = audit.ProcessorReturnProfile()
    namespace = {}
    source = """\ndef preprocess_dataset(examples):\n    return {'input_ids': [[1, 2]], 'labels': [[-100, 2]]}\n"""
    code = compile(source, "/opt/llamafactory/data/processor/supervised.py", "exec")
    with profile.installed():
        exec(code, namespace)
        namespace["preprocess_dataset"]({})
    assert len(profile.returns) == 1
    assert profile.returns[0]["data"]["rows"] == 1


def test_parameter_snapshot_and_finite(audit) -> None:
    import hashlib
    import struct

    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(4097, 1, bias=False)
    snapshot = audit._parameter_snapshot(model)
    assert snapshot and all(item["finite"] for item in snapshot.values())
    expected = struct.pack("=4096f", *model.weight.detach().flatten()[:4096].tolist())
    assert snapshot["weight"]["sha256"] == hashlib.sha256(expected).hexdigest()
    with torch.no_grad():
        model.weight[0, 4096] = float("nan")
    assert not audit._parameter_snapshot(model)["weight"]["finite"]
    assert audit._finite(1.0)
    assert not audit._finite(float("nan"))
    assert not audit._finite(True)


@pytest.fixture
def row():
    snapshot = dict(
        shape=[8],
        sampled_elements=8,
        dtype="torch.float32",
        sha256="b" * 64,
        finite=True,
    )
    return {
        "schema": 2,
        "wheel_sha256": "f" * 64,
        "versions": {"transformers": "5.16.1"},
        "finite_scope": "trainable_parameters_at_begin_and_end",
        "expected_steps": 1,
        "events": [
            {"event": "train_begin", "step": 0},
            {"event": "step_end", "step": 1},
            {"event": "log", "step": 1, "logs": {"loss": 1.0, "train_loss": 1.0}},
            {"event": "train_end", "step": 1},
        ],
        "raw_losses": [dict(step=1, microstep=1, rank=0, loss=1.0, device="musa:0")],
        "packed_batch": dict(
            boundaries=[0, 3, 5],
            right_padding_length=1,
            width=6,
            position_resets=True,
            mask_block_diagonal=True,
            device="musa:0",
            microstep=1,
        ),
        "rank": {"rank": 0, "world_size": 2},
        "stage": "sft",
        "config_sha256": "a" * 64,
        "packing": True,
        "neat_packing": True,
        "errors": [],
        # Supply valid observations to isolate mismatched expectations across ranks.
        "module_audit": {
            "expect_fp8": False,
            "expect_quant": False,
            "fp8": {"active_forward_calls": {"te": 1}, "te_module_count": 1},
            "quantization": {
                "pass": True,
                "quant_module_count": 1,
                "modules": [
                    dict(
                        name="linear",
                        quant_type="nf4",
                        packed_device="musa:0",
                        scale_device="musa:0",
                        frozen=True,
                        quant_state=True,
                    )
                ],
            },
            "forward_calls": {"te": 1, "linear": 1},
        },
        "all_trainable_finite": True,
        "parameter_updates": [
            dict(
                name="weight",
                changed=True,
                before=snapshot,
                after=dict(snapshot, sha256="c" * 64),
            )
        ],
        "preprocessed": [{"data": {"packing_mode": "neat"}}],
    }


def test_aggregate_rejects_missing_and_accepts_contiguous_ranks(
    audit, tmp_path: Path, row
) -> None:
    (tmp_path / "audit.rank0.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="missing or duplicate"):
        audit.aggregate(tmp_path, tmp_path / "out.json")
    row["rank"] = {"rank": 1, "world_size": 2}
    row["raw_losses"][0]["rank"] = 1
    (tmp_path / "audit.rank1.json").write_text(json.dumps(row))
    result = audit.aggregate(tmp_path, tmp_path / "out.json")
    assert result["packed_ranks"] == [0, 1] and result["packed_rank_count"] == 2
    assert result["world_size"] == 2
    assert result["packing_modes"] == ["neat"]
    assert json.loads((tmp_path / "out.json").read_text())["all_finite"] is True


@pytest.mark.parametrize("side", ["before", "after"])
def test_receipt_does_not_count_failed_snapshot_as_update(audit, tmp_path, row, side):
    callback = audit.AuditCallback(tmp_path, {"stage": "sft"})
    update = row["parameter_updates"][0]
    callback.before = {"weight": update["before"]}
    callback.after = {"weight": update["after"]}
    getattr(callback, side)["weight"] = {"error": "copy failed"}
    receipt = callback.receipt(
        config_path=Path(__file__), preprocess=audit.ProcessorReturnProfile()
    )
    assert not receipt["parameter_updates"][0]["changed"]
    assert not receipt["all_trainable_finite"] and receipt["errors"]


@pytest.mark.parametrize(
    "path,value",
    [
        ("config_sha256", "d" * 64),
        ("stage", "pt"),
        ("schema", 1),
        ("wheel_sha256", "d" * 64),
        ("expected_steps", 0),
        ("events.2.logs.loss", float("nan")),
        ("events.2.logs.train_loss", float("inf")),
        ("raw_losses.0.loss", None),
        ("raw_losses.0.loss", float("nan")),
        ("raw_losses.0.device", "cpu"),
        ("raw_losses.0.step", 0),
        ("raw_losses.0.rank", 0),
        ("raw_losses.0.microstep", 2),
        ("parameter_updates.0.after.sampled_elements", 7),
        ("rank.rank", 0),
        ("rank.rank", True),
        ("rank.world_size", 3),
        ("errors", ["snapshot failed"]),
        ("packing", False),
        ("parameter_updates.0.before", {"error": "read failed"}),
        ("parameter_updates.0.after", {}),
        ("parameter_updates.0.before.finite", False),
        ("parameter_updates.0.after.finite", False),
        ("parameter_updates.0.after.sha256", "b" * 64),
        ("parameter_updates.0.before.sha256", "invalid"),
        ("parameter_updates.0.after.shape", [4]),
        ("parameter_updates.0.after.dtype", "torch.float16"),
        ("parameter_updates.0.changed", False),
        ("parameter_updates.0.name", ""),
        ("module_audit.expect_fp8", True),
        ("module_audit.expect_quant", True),
    ],
)
def test_mixed_or_incomplete_receipts_fail_closed(audit, tmp_path, row, path, value):
    (tmp_path / "audit.rank0.json").write_text(json.dumps(row))
    row["rank"]["rank"] = 1
    row["raw_losses"][0]["rank"] = 1
    target = row
    *fields, key = path.split(".")
    for field in fields:
        target = target[int(field) if field.isdigit() else field]
    target[key] = value
    (tmp_path / "audit.rank1.json").write_text(json.dumps(row))
    out = tmp_path / "result.json"
    with pytest.raises(ValueError):
        audit.aggregate(tmp_path, out)
    assert not out.exists()


@pytest.mark.parametrize(
    "feature,key,value",
    [
        ("fp8", "active_forward_calls", {"te": 0}),
        ("fp8", "active_forward_calls", {"te": 2}),
        ("quantization", "pass", False),
        ("quantization", "quant_module_count", 0),
        ("quantization", "modules", []),
        ("quantization", "scale_device", "cpu"),
    ],
)
def test_expected_feature_needs_real_execution(
    audit, tmp_path, row, feature, key, value
):
    row["rank"]["world_size"] = 1
    module = row["module_audit"]
    module["expect_fp8" if feature == "fp8" else "expect_quant"] = True
    if key == "scale_device":
        module[feature]["modules"][0][key] = value
    else:
        module[feature][key] = value
    (tmp_path / "audit.rank0.json").write_text(json.dumps(row))
    with pytest.raises(ValueError):
        audit.aggregate(tmp_path, tmp_path / "result.json")


@pytest.mark.parametrize("label", ["other.rank1.json", "audit.rank2.json"])
def test_rejects_unrelated_or_mislabeled_rank_files(audit, tmp_path, row, label):
    (tmp_path / "audit.rank0.json").write_text(json.dumps(row))
    row["rank"]["rank"] = 1
    row["raw_losses"][0]["rank"] = 1
    (tmp_path / label).write_text(json.dumps(row))
    with pytest.raises(ValueError, match="label or rank mismatch"):
        audit.aggregate(tmp_path, tmp_path / "result.json")


def test_model_module_classifier(audit) -> None:
    class FP8Layer:
        pass

    FP8Layer.__module__ = "transformer_engine.pytorch.module"
    assert audit._candidate_module(FP8Layer())
    assert not audit._candidate_module(SimpleNamespace())


@pytest.mark.parametrize("edges", [None, [0, 5], [0, 5, 6], [0, 3, 3, 5]])
def test_packing_requires_real_nonempty_segments(audit, row, tmp_path, edges):
    row["rank"]["world_size"] = 1
    if edges is None:
        row["packed_batch"] = None
    else:
        row["packed_batch"]["boundaries"] = edges
    (tmp_path / "audit.rank0.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="pack"):
        audit.aggregate(tmp_path, tmp_path / "out.json")


def test_model_input_evidence_ignores_padding_and_catches_leakage(audit):
    import torch

    pos = torch.tensor([[0, 1, 2, 0, 1, 0]])
    mask = torch.full((1, 1, 6, 6), torch.finfo(torch.float32).min)
    for i in range(5):
        mask[0, 0, i, 0 if i < 3 else 3 : i + 1] = 0
    batch = {"position_ids": pos, "attention_mask": mask}
    assert audit._packed_batch(batch)["boundaries"] == [0, 3, 5]
    mask[0, 0, 4, 0] = 0
    with pytest.raises(ValueError, match="isolate"):
        audit._packed_batch(batch)
    mask[0, 0, 3:, :] = torch.finfo(torch.float32).min
    assert audit._packed_batch(batch) is None


def test_missing_quantized_weight_is_an_audit_error(audit):
    linear = type("Linear4bit", (), {"quant_state": object(), "weight": None})()
    model = SimpleNamespace(named_modules=lambda: [("linear", linear)])
    with pytest.raises(ValueError, match="missing quantized weight"):
        audit._audit_model_modules(model, expect_fp8=False, expect_quant=True)


def test_multirank_packing_records_only_observed_ranks(audit, tmp_path, row):
    (tmp_path / "test.rank0.json").write_text(json.dumps(row))
    row["rank"]["rank"] = row["raw_losses"][0]["rank"] = 1
    row["packed_batch"] = None
    (tmp_path / "test.rank1.json").write_text(json.dumps(row))
    out = audit.aggregate(tmp_path, tmp_path / "ok.json")
    assert out["packed_ranks"] == [0] and out["packed_rank_count"] == 1


def test_nonfinite_log_is_strict_json_with_step_and_failure(audit, tmp_path):
    callback = audit.AuditCallback(tmp_path, {"stage": "sft"})
    callback.on_log(
        None,
        SimpleNamespace(global_step=3),
        None,
        logs={"loss": float("nan"), "grad_norm": float("inf")},
    )
    assert callback.events[0]["logs"]["loss"] is None
    assert callback.errors and "step 3" in callback.errors[0]
    json.dumps(callback.events, allow_nan=False)


@pytest.mark.parametrize(
    "defect",
    [
        None,
        "missing",
        "extra",
        "different",
        "untracked",
        "stale_manifest",
        "duplicate",
        "no_pth",
    ],
)
def test_wheel_and_installed_runtime_are_the_same_set(
    audit, monkeypatch, tmp_path, defect
):
    import hashlib
    from importlib import metadata
    from zipfile import ZipFile

    pkg = "training_musa_adaptor"
    module = f"{pkg}/integrations/llamafactory/ppo.py"
    names = {
        pkg + ".pth",
        pkg + "/config.toml",
        module,
        pkg + "/py.typed",
        pkg + "/_native/kernel.cpp",
    }

    def install(n):
        p = tmp_path / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"data")

    for n in names:
        install(n)
    install(pkg + "/__pycache__/mod.cpython-312.pyc")
    if defect == "untracked":
        install(pkg + "/stale.py")
    installed = list(names) + (
        [pkg + "/absent.py"] if defect == "stale_manifest" else []
    )
    dist = SimpleNamespace(files=installed, locate_file=lambda n: tmp_path / n)
    monkeypatch.setattr(metadata, "distribution", lambda name: dist)
    wheel = tmp_path / "w.whl"
    if defect == "missing":
        names.remove(module)
    if defect == "no_pth":
        names.remove(pkg + ".pth")
    if defect == "extra":
        names.add(pkg + "/another.py")
    with ZipFile(wheel, "w") as z:
        for n in names:
            z.writestr(
                n, b"changed" if defect == "different" and n == module else b"data"
            )
        if defect == "duplicate":
            with pytest.warns(UserWarning, match="Duplicate"):
                z.writestr(module, b"data")
    if defect:
        with pytest.raises(ValueError):
            audit._wheel_digest(wheel)
    else:
        assert (
            audit._wheel_digest(wheel) == hashlib.sha256(wheel.read_bytes()).hexdigest()
        )
