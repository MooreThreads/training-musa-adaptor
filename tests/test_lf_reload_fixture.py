"""Fixed reload inputs use explicit lengths; TRL endpoint scoring needs a distinct PAD."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(scope="module")
def reload_inputs():
    script = (
        Path(__file__).resolve().parents[1] / "scripts/llamafactory/forward_check.py"
    )
    return runpy.run_path(str(script))["fixture"]


@pytest.mark.parametrize("pad", [None, 2, 9])
def test_policy_reload_does_not_infer_attention_mask_from_ids(pad, reload_inputs):
    tokenizer = SimpleNamespace(
        pad_token_id=pad,
        eos_token_id=2,
        encode=lambda s, add_special_tokens: [2, 7] if s.startswith("The") else [7],
    )
    ids, full, mask, context, recorded_pad = reload_inputs(tokenizer, torch, "cpu")
    assert context == 2 and recorded_pad == pad
    assert ids[0].tolist() == [2, 7] and mask[0].tolist() == [True, True]
    assert mask[1].tolist() == [False, True] and full.shape[0] == 3
    if pad != 9:
        with pytest.raises(ValueError, match="distinct tokenizer PAD and EOS"):
            reload_inputs(tokenizer, torch, "cpu", reward_scoring=True)
    else:
        reload_inputs(tokenizer, torch, "cpu", reward_scoring=True)


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "sign_shift",
        "shape",
        "key",
        "dtype",
        "offset",
        "old",
        "frozen",
        "zero",
        "short",
        "missing_digest",
    ],
)
def test_ppo_witness_checks_content_and_change(tmp_path, monkeypatch, fault):
    import json

    tools = Path(__file__).parents[1] / "scripts/llamafactory"
    producer = runpy.run_path(str(tools / "ppo_audit_worker.py"))
    verify = runpy.run_path(str(tools / "forward_check.py"))[
        "verify_training_witnesses"
    ]
    roles = (
        "policy_lora",
        "critic_lora",
        "critic_head",
        "reward_lora",
        "reward_head",
        "reference",
    )
    before = {}
    after = {}
    final = torch.tensor([1.0, 0.0, 0.0, 0.0]) if fault != "zero" else torch.zeros(4)
    for i, role in enumerate(roles):
        name = "weight" if "head" in role else "layer.lora_B.default.weight"
        before[role] = (name, [1, 4], torch.zeros(4))
        after[role] = (
            name,
            [1, 4],
            final if i < 3 or fault == "frozen" else torch.zeros(4),
        )
    producer["_record_deltas"](before, after, tmp_path)
    receipt = tmp_path / "ppo_parameter_witnesses.json"
    data = json.loads(receipt.read_bytes())
    row = data["samples"]["policy_lora"]
    if fault == "old":
        data.pop("schema")
    if fault == "missing_digest":
        row.pop("final_sha256")
    if fault == "offset":
        row["offset"] = 1
    if fault == "key":
        row["saved_key"] = "other"
    if fault == "short":
        row["sampled_elements"] = 2
    receipt.write_text(json.dumps(data))

    def sample(file, key, count, *, allow_bin=False):
        if file.parent == tmp_path / "rm":
            assert allow_bin is (file.name == "adapter_model.safetensors")
            return [1, 4], torch.zeros(4)
        assert not allow_bin
        changed = -final.roll(1) if fault == "sign_shift" else final
        if fault == "dtype":
            changed = changed.half()
        return ([4, 1] if fault == "shape" else [1, 4]), changed

    monkeypatch.setitem(verify.__globals__, "sample_tensor", sample)
    if fault is not None:
        with pytest.raises((AssertionError, ValueError)):
            verify(torch, {"reward_model": str(tmp_path / "rm")}, tmp_path)
    else:
        report = verify(torch, {"reward_model": str(tmp_path / "rm")}, tmp_path)
        assert set(report) == set(roles[:3]) and all(
            v["verified_content"] for v in report.values()
        )


def test_binary_reward_adapter_is_read_safely(tmp_path):
    load = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/llamafactory/forward_check.py")
    )["initial_adapter"]
    key = "layer.lora_B.weight"
    path = tmp_path / "adapter_model.bin"
    torch.save({key: torch.arange(4.0).reshape(1, 4)}, path)
    assert torch.equal(load(tmp_path)[key], torch.arange(4.0).reshape(1, 4))
    torch.save({key: "invalid"}, path)
    with pytest.raises(ValueError, match="tensor"):
        load(tmp_path)


@pytest.mark.parametrize(
    "relative",
    [
        "adapter_model.safetensors",
        "critic/adapter_model.safetensors",
        "critic/value_head.safetensors",
    ],
)
def test_final_ppo_requires_safetensors_without_receipt(tmp_path, relative):
    tools = Path(__file__).parents[1] / "scripts/llamafactory"
    ns = runpy.run_path(str(tools / "forward_check.py"))
    (tmp_path / "critic").mkdir()
    for name in (
        "adapter_model.safetensors",
        "critic/adapter_model.safetensors",
        "critic/value_head.safetensors",
    ):
        file = tmp_path / name
        if name == relative:
            torch.save({"key": torch.ones(1)}, file.with_suffix(".bin"))
        else:
            file.touch()
    with pytest.raises(FileNotFoundError, match="safetensors"):
        ns["check_ppo_outputs"](tmp_path)


def test_only_initial_adapter_can_fall_back_to_bin(tmp_path):
    import sys
    from unittest.mock import Mock

    tools = Path(__file__).parents[1] / "scripts/llamafactory"
    sample = runpy.run_path(str(tools / "forward_check.py"))["sample_tensor"]
    file = tmp_path / "adapter_model.safetensors"
    value = torch.tensor([1.0, 2.0])
    torch.save({"x": value}, file.with_suffix(".bin"))
    from unittest.mock import patch

    with patch.dict(
        sys.modules,
        {
            "safetensors": SimpleNamespace(
                safe_open=Mock(side_effect=FileNotFoundError(str(file)))
            )
        },
    ):
        with pytest.raises(FileNotFoundError, match="safetensors"):
            sample(file, "x", 2)
        shape, actual = sample(file, "x", 2, allow_bin=True)
        assert shape == [2] and torch.equal(actual, value)


@pytest.mark.parametrize(
    "raw",
    [
        ["--stage", "ppo"],
        ["--reward_model=path"],
        {},
        {"stage": "sft"},
        {"stage": "ppo", "reward_model": "bad"},
    ],
)
def test_audit_rejects_unsupported_input_before_hook_or_train(
    monkeypatch, stub_module, raw
):
    from unittest.mock import Mock

    from training_musa_adaptor.integrations.llamafactory import ppo

    main = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/llamafactory/ppo_audit_worker.py")
    )["main"]
    start = Mock()
    stub_module("llamafactory.train.tuner", run_exp=start)
    stub_module("llamafactory.hparams.parser", read_args=lambda _: raw)
    old = ppo._train_native
    check = Mock(side_effect=ValueError("bad initial adapter"))
    monkeypatch.setattr(runpy, "run_path", lambda _: dict(check_initial_adapters=check))
    expected = (
        "YAML"
        if not isinstance(raw, dict)
        else "bad initial" if raw.get("stage") == "ppo" else "stage=ppo"
    )
    with pytest.raises(ValueError, match=expected):
        main()
    assert (
        check.call_count == int(expected == "bad initial") and ppo._train_native is old
    )
    start.assert_not_called()


@pytest.mark.parametrize("suffix", [".yaml", ".json"])
@pytest.mark.parametrize(
    "source,target", [("ppo", "ppo"), ("sft", "ppo"), ("ppo", "sft")]
)
def test_audit_uses_the_preflighted_mapping(
    monkeypatch, stub_module, tmp_path, suffix, source, target
):
    import json
    import sys
    from unittest.mock import Mock

    from training_musa_adaptor.integrations.llamafactory import ppo

    main = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/llamafactory/ppo_audit_worker.py")
    )["main"]
    file = tmp_path / f"train{suffix}"
    file.write_text(json.dumps({"stage": source, "max_steps": 1}))
    monkeypatch.setattr(
        sys, "argv", ["worker", str(file), "max_steps=2", f"stage={target}"]
    )
    expected = {"stage": target, "max_steps": 2}
    old = ppo._train_native
    seen = []

    def start(args):
        assert ppo._train_native is not old and args is seen[0] and args == expected
        raise RuntimeError("trainer boundary")

    stub_module("llamafactory.train.tuner", run_exp=start)
    read = Mock(return_value=expected)
    if suffix == ".json":
        read.side_effect = AttributeError("LF 0.9.5 passes Path to json.load")
    stub_module("llamafactory.hparams.parser", read_args=read)
    omega = SimpleNamespace(
        create=lambda x: x,
        from_cli=lambda a: {
            "max_steps": int(a[0].split("=")[1]),
            "stage": a[1].split("=")[1],
        },
        merge=lambda a, b: {**a, **b},
        to_container=lambda x: x,
    )
    stub_module("omegaconf", OmegaConf=omega)
    monkeypatch.setattr(
        runpy, "run_path", lambda _: dict(check_initial_adapters=seen.append)
    )
    if target != "ppo":
        with pytest.raises(ValueError, match="stage=ppo"):
            main()
        assert seen == [] and ppo._train_native is old
        return
    with pytest.raises(RuntimeError, match="trainer boundary"):
        main()
    assert len(seen) == 1 and ppo._train_native is old
