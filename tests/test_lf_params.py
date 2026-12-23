"""LF release-board version checks and public CLI/dict warmup argument contracts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training_musa_adaptor.patches.llamafactory import params


@pytest.mark.parametrize(
    "raw,expected",
    [
        ({"warmup_ratio": 0.2, "stage": "sft"}, {"warmup_steps": 0.2, "stage": "sft"}),
        ({"warmup_ratio": 0.0}, {"warmup_steps": 0.0}),
        (
            {"warmup_ratio": 1.0, "max_steps": 1000},
            {"warmup_steps": 1000, "max_steps": 1000},
        ),
        (
            ["--warmup_ratio=1", "--max_steps", "1000"],
            ["--max_steps", "1000", "--warmup_steps", "1000"],
        ),
        (
            ["--max-steps=13", "--warmup-ratio", "1"],
            ["--max-steps=13", "--warmup_steps", "13"],
        ),
        ({"warmup_ratio": 1.0, "warmup_steps": 4}, {"warmup_steps": 4}),
        ({"warmup_ratio": 0.2, "warmup_steps": 4}, {"warmup_steps": 4}),
        (
            ["--stage", "ppo", "--warmup_ratio=0.2"],
            ["--stage", "ppo", "--warmup_steps", "0.2"],
        ),
        (["--warmup_ratio", "0.1", "--warmup_steps=3"], ["--warmup_steps", "3"]),
    ],
)
def test_translate_honors_explicit_steps_without_mutating_input(raw, expected):
    original = raw.copy()
    translated, explicit = params._translate(raw, True)
    assert translated == expected and "warmup_ratio" in explicit
    assert raw == original
    assert params._translate(raw, False)[0] is raw


@pytest.mark.parametrize(
    "raw",
    [
        {"warmup_ratio": 1.0},
        ["--warmup_ratio=1", "--max_steps=-1"],
        {"warmup_ratio": -0.2},
        ["--warmup_ratio", "nan"],
        ["--warmup_ratio"],
    ],
)
def test_invalid_ratio_is_not_silently_ignored(raw):
    with pytest.raises(ValueError):
        params._translate(raw, True)


@pytest.mark.parametrize(
    "musa,tf,trl",
    [
        (False, "5.16.1", "0.29.1"),
        (True, "5.6.0", "0.24.0"),
        (True, "5.16.2", "0.29.1"),
        (True, "5.16.1", "0.29.2"),
        (True, "5.17.0", "0.24.0"),
        (True, "5.18.0", "0.29.2"),
        (True, "5.19.0rc1", "0.29.1"),
        (True, "5.20.0", "0.29.1"),
    ],
)
def test_board_retains_upstream_when_outside_scope(monkeypatch, musa, tf, trl):
    monkeypatch.setattr(params, "musa_available", lambda: musa)
    monkeypatch.setattr(
        params.compat,
        "distribution_version",
        {
            "transformers": tf,
            "trl": trl,
            "torch-musa": "2.13.0",
            "llamafactory": "0.9.5",
        }.get,
    )
    original = Mock()
    wrapped = params.replace_check_version(original)
    if musa:
        assert wrapped is None
    else:
        wrapped("transformers>=4.55.0,<=5.6.0")
        original.assert_called_once_with(
            "transformers>=4.55.0,<=5.6.0", mandatory=False
        )


@pytest.mark.parametrize(
    "trl,expected",
    [
        ("0.24.0", "trl>=0.18.0,<=0.24.0"),
        ("0.29.1", "trl==0.29.1"),
    ],
)
def test_only_known_literal_requirements_rewritten(monkeypatch, trl, expected):
    monkeypatch.setattr(params, "musa_available", lambda: True)
    monkeypatch.setattr(
        params.compat,
        "distribution_version",
        {
            "transformers": "5.16.1",
            "trl": trl,
            "torch-musa": "2.13.0",
            "llamafactory": "0.9.5",
        }.get,
    )
    check = Mock()
    wrapped = params.replace_check_version(check)
    wrapped("trl>=0.18.0,<=0.24.0", mandatory=True)
    check.assert_called_with(expected, mandatory=True)
    wrapped("transformers>=4.55.0,<=5.6.0")
    check.assert_called_with("transformers==5.16.1", mandatory=False)
    wrapped("trl>=0.8.6,<=0.9.6")
    check.assert_called_with("trl>=0.8.6,<=0.9.6", mandatory=False)


@pytest.mark.parametrize(
    "overrides,admit",
    [
        ({}, True),
        ({"transformers": "5.17.0"}, True),
        ({"transformers": "5.17.0+local", "trl": "0.29.1+vendor"}, True),
        ({"transformers": "5.18.0"}, False),
        ({"transformers": "5.19.0"}, False),
        ({"trl": "0.24.0"}, False),
        ({"llamafactory": "0.9.5.post1"}, False),
        ({"peft": None}, False),
        ({"peft": "0.17.1"}, False),
        ({"peft": "0.18.1"}, False),
        ({"peft": "0.20.0"}, False),
        ({"peft": "0.21.0rc1"}, False),
        ({"peft": "0.21.0.dev1"}, False),
        ({"peft": "0.21.0.post1"}, False),
        ({"peft": "0.21.0+vendor"}, False),
        ({"peft": "0.21.1"}, False),
    ],
)
def test_peft_requires_its_own_reviewed_stack(monkeypatch, overrides, admit):
    versions = {
        "llamafactory": "0.9.5",
        "torch-musa": "2.13.0",
        "transformers": "5.16.1",
        "trl": "0.29.1",
        "peft": "0.21.0",
        **overrides,
    }
    monkeypatch.setattr(params.compat, "distribution_version", versions.get)
    monkeypatch.setattr(params, "musa_available", lambda: True)
    original = Mock()
    check = params.replace_check_version(original)
    requirement = "peft>=0.18.0,<=0.20.0"
    check(requirement, mandatory=True)
    original.assert_called_once_with(
        "peft==0.21.0" if admit else requirement, mandatory=True
    )
    for other in ("peft>=0.18.0,<=0.18.1", "peft>=0.22.0", "accelerate>=1.0"):
        check(other)
        original.assert_called_with(other, mandatory=False)


def test_parser_marks_explicit_ppo_legacy_options(monkeypatch):
    import sys
    from types import ModuleType

    monkeypatch.setattr(params, "musa_available", lambda: True)
    monkeypatch.setattr(
        params.compat,
        "distribution_version",
        lambda k: "0.29.1" if k == "trl" else "5.16.1",
    )
    tf = ModuleType("transformers")
    tf.TrainingArguments = SimpleNamespace(__dataclass_fields__={})
    monkeypatch.setitem(sys.modules, "transformers", tf)
    ft = SimpleNamespace(stage="ppo")
    upstream = Mock(return_value=(None, None, None, ft, None))
    classes = [str, int, bool, object, float]
    instance = SimpleNamespace(dataclass_types=classes)
    monkeypatch.setitem(
        sys.modules,
        "llamafactory.hparams.parser",
        SimpleNamespace(_TRAIN_ARGS=classes, read_args=lambda x: x),
    )
    observe = params.replace_training_options(
        lambda parser, args, extra: upstream(args)
    )
    wrap = params.replace_parse_train_args(lambda args: observe(instance, args))
    given = {"stage": "ppo", "warmup_ratio": 0.2, "ppo_target": 6.0}
    assert wrap(given)[3] is ft and ft._tma_explicit_ppo_keys == frozenset(
        {"stage", "warmup_steps", "ppo_target"}
    )
    upstream.assert_called_once_with(
        {"stage": "ppo", "warmup_steps": 0.2, "ppo_target": 6.0}
    )


@pytest.mark.parametrize(
    "tf,trl",
    [
        ("5.6.0+local", "0.24.0+vendor"),
        ("5.16.1+local", "0.24.0+vendor"),
        ("5.16.1+local", "0.29.1+vendor"),
        ("5.19.0+local", "0.29.1+vendor"),
    ],
)
def test_local_build_preserves_full_hf_requirement(monkeypatch, tf, trl):
    versions = {
        "transformers": tf,
        "trl": trl,
        "torch-musa": "2.13.0",
        "llamafactory": "0.9.5",
    }
    monkeypatch.setattr(params, "musa_available", lambda: True)
    monkeypatch.setattr(params.compat, "distribution_version", versions.get)
    original = Mock()
    check = params.replace_check_version(original)
    for requirement in ["transformers>=4.55.0,<=5.6.0", "trl>=0.18.0,<=0.24.0"]:
        check(requirement)
        name = requirement.split(">=")[0]
        original.assert_called_with(f"{name}=={versions[name]}", mandatory=False)


def test_warmup_mapping_and_cli_separator():
    from collections import UserDict

    raw = UserDict({"warmup_ratio": 0.2, "warmup_steps": "0"})
    assert params._translate(raw, True)[0] == {"warmup_steps": 0.2}
    assert raw["warmup_steps"] == "0"
    cli = ["--max_steps=bad", "--warmup_ratio=.2", "--", "--ppo_target=6"]
    result, keys = params._translate(cli, True)
    assert result == [
        "--max_steps=bad",
        "--warmup_steps",
        "0.2",
        "--",
        "--ppo_target=6",
    ]
    assert keys == {"max_steps", "warmup_ratio"}


@pytest.mark.parametrize("stage", ["sft", "pt", "ppo", "dpo", "rm"])
def test_explicit_te_scope_only_for_supported_stages(monkeypatch, stage, stub_module):
    classes = [str, int, bool, object, float]
    parser = SimpleNamespace(dataclass_types=classes)
    stub_module(
        "llamafactory.hparams.parser", _TRAIN_ARGS=classes, read_args=lambda x: x
    )
    monkeypatch.setattr(params, "_reviewed", lambda: True)
    monkeypatch.setattr(params, "musa_available", lambda: True)
    args = SimpleNamespace(fp8=True, fp8_backend="te")
    wrapped = params.replace_training_options(
        lambda *a: (None, None, args, SimpleNamespace(stage=stage), None)
    )
    if stage in ("sft", "pt"):
        wrapped(parser, {})
        assert not hasattr(args, "_tma_te_stage")
    else:
        with pytest.raises(ValueError, match="FP8"):
            wrapped(parser, {})


@pytest.mark.parametrize("warmup", [False, True])
@pytest.mark.parametrize(
    "raw,explicit",
    [
        ({"stage": "ppo"}, False),
        ({"stage": "ppo", "ppo_target": 6.0}, True),
        (["--stage", "ppo", "--ppo-target=6.0"], True),
        (["--stage=ppo", "--", "--ppo_target=6.0"], False),
    ],
)
def test_ppo_explicit_keys_do_not_depend_on_warmup(
    engine, stub_module, monkeypatch, warmup, raw, explicit
):
    versions = {
        "transformers": "5.16.1",
        "trl": "0.29.1",
        "llamafactory": "0.9.5",
        "torch-musa": "2.13.0",
    }
    monkeypatch.setattr(params.compat, "distribution_version", versions.get)
    monkeypatch.setattr(params, "musa_available", lambda: True)
    if not warmup:
        monkeypatch.setenv("TRAINING_MUSA_ADAPTOR_DISABLE", params.PATCHES[1].id)
    stub_module(
        "transformers", TrainingArguments=SimpleNamespace(__dataclass_fields__={})
    )

    import argparse

    classes = [str, int, bool, object, float]

    def parse(instance, args, extra=False):
        if isinstance(args, dict):
            target = args.get("ppo_target", 6.0)
        else:
            target = instance.parse_known_args(args)[0].ppo_target
        return (
            None,
            None,
            SimpleNamespace(fp8=False),
            SimpleNamespace(stage="ppo", ppo_target=target),
            None,
        )

    def original(args):
        instance = argparse.ArgumentParser()
        instance.dataclass_types = classes
        instance.add_argument("--ppo_target", "--ppo-target", type=float, default=6.0)
        return parser._parse_args(instance, args)

    parser = stub_module(
        "llamafactory.hparams.parser",
        _parse_train_args=original,
        _parse_args=parse,
        _TRAIN_ARGS=classes,
        read_args=lambda x: x,
    )
    engine.register(params.PATCHES[1:])
    engine.install()
    wrapped = parser._parse_train_args
    assert engine.is_applied(params.PATCHES[1].id) == warmup
    assert engine.is_applied(params.PATCHES[2].id)
    assert ("ppo_target" in wrapped(raw)[3]._tma_explicit_ppo_keys) == explicit
    engine.install()
    assert parser._parse_train_args is wrapped
    engine.uninstall()
    assert parser._parse_train_args is original and parser._parse_args is parse


@pytest.mark.parametrize(
    "version,expected",
    [
        ("5.5.0", False),
        ("5.6.0", True),
        ("5.16.0", False),
        ("5.16.1+local", True),
        ("5.19.0", True),
        ("5.20.0", False),
    ],
)
def test_training_options_gate(engine, stub_module, monkeypatch, version, expected):
    versions = {
        "transformers": version,
        "trl": "0.24.0" if version == "5.6.0" else "0.29.1",
        "llamafactory": "0.9.5",
        "torch-musa": "2.13.0",
    }
    monkeypatch.setattr(params.compat, "distribution_version", versions.get)
    original = Mock()
    parser = stub_module("llamafactory.hparams.parser", _parse_args=original)
    options = params.PATCHES[2]
    engine.register([options])
    engine.install()
    assert engine.is_applied(options.id) is expected
    assert (parser._parse_args is not original) is expected
    engine.uninstall()
    assert parser._parse_args is original


@pytest.mark.parametrize("case", ["omitted", "explicit", "abbrev", "file", "error"])
def test_cli_source_scoped_to_one_parse(monkeypatch, stub_module, tmp_path, case):
    import argparse
    from dataclasses import dataclass

    @dataclass
    class FT:
        stage: str = "ppo"
        ppo_target: float = 6.0

    classes = [str, int, object, FT, dict]
    stub_module(
        "llamafactory.hparams.parser", _TRAIN_ARGS=classes, read_args=lambda x: x
    )
    parser = argparse.ArgumentParser()
    parser.dataclass_types = classes
    parser.add_argument("--ppo_target", "--ppo-target", type=float, default=6.0)
    monkeypatch.setattr(params, "_reviewed", lambda: True)
    monkeypatch.setattr(params, "musa_available", lambda: True)

    def parse(parser, args=None, allow_extra_keys=False):
        assert FT.ppo_target == 6 and type(FT.ppo_target) is float
        if args == ["error"]:
            raise RuntimeError("invalid CLI")
        extra = tmp_path / "run.args"
        prefix = extra.read_text().split() if extra.exists() else []
        return (
            None,
            None,
            SimpleNamespace(fp8=False),
            FT(**vars(parser.parse_args(prefix + args))),
            None,
        )

    check = params.replace_training_options(parse)
    if case == "file":
        (tmp_path / "run.args").write_text("--ppo_target 6.0")
    if case == "error":
        with pytest.raises(RuntimeError, match="invalid CLI"):
            check(parser, ["error"])
    else:
        ft = check(
            parser,
            {"explicit": ["--ppo_target", "6.0"], "abbrev": ["--ppo-targ=6.0"]}.get(
                case, []
            ),
        )[3]
        assert ("ppo_target" in ft._tma_explicit_ppo_keys) == (
            case != "omitted"
        ) and type(ft.ppo_target) is float
    if case == "file":
        (tmp_path / "run.args").write_text("")
    assert type(parser.get_default("ppo_target")) is float and parser._defaults == {}
    assert "ppo_target" not in check(parser, [])[3]._tma_explicit_ppo_keys
