"""Release-board dependency checks and argument bridging for LF 0.9.5 v0."""

from __future__ import annotations

from collections.abc import Mapping
from functools import wraps
from typing import Any

from ..._engine import AttrPatch, compat
from ...backends import musa_available

_LF = "llamafactory >=0.9.5,<0.9.6"
_TORCH_MUSA = "torch-musa>=2.13,<2.14"


def _reviewed() -> bool:
    from ...integrations.llamafactory.trl_api import reviewed_pair

    version = compat.distribution_version
    return bool(version("llamafactory") and version("torch-musa")) and reviewed_pair(
        version("transformers"), version("trl")
    )


def replace_check_version(original: Any) -> Any:
    if not _reviewed():
        return None
    from ...integrations.llamafactory.trl_api import public_version

    version = compat.distribution_version
    # HF compares full Version objects, including local tags at inclusive bounds.
    requirements = {}
    for package, upper, requirement in (
        ("transformers", "5.6.0", "transformers>=4.55.0,<=5.6.0"),
        ("trl", "0.24.0", "trl>=0.18.0,<=0.24.0"),
    ):
        installed = version(package)
        if installed and installed != upper:
            requirements[requirement] = f"{package}=={installed}"
    # PEFT was verified on a subset of the reviewed trainer pairs. Preserve
    # LF's own bounds for every other build, including PEFT local variants.
    if (
        version("peft") == "0.21.0"
        and public_version(version("llamafactory")) == "0.9.5"
        and public_version(version("transformers")) in {"5.16.1", "5.17.0"}
        and public_version(version("trl")) == "0.29.1"
    ):
        requirements["peft>=0.18.0,<=0.20.0"] = "peft==0.21.0"
    if not requirements:
        return None

    @wraps(original)
    def check_version(requirement: str, mandatory: bool = False) -> None:
        if requirement in requirements and musa_available():
            requirement = requirements[requirement]
        return original(requirement, mandatory=mandatory)

    return check_version


def _steps_from_ratio(value: object, total: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not 0 <= value <= 1
    ):
        raise ValueError("warmup_ratio must be a number in [0, 1]")
    # Transformers 5.16 treats any warmup_steps >= 1 as an absolute count.
    # An epoch-based run has no known total at LF argument parsing time.
    if value == 1:
        if type(total) is not int or total <= 0:
            raise ValueError("warmup_ratio=1 requires a positive integer max_steps")
        return total
    return float(value)


def _translate(raw: Any, map_warmup: bool) -> tuple[Any, frozenset[str]]:
    if isinstance(raw, Mapping):
        keys = frozenset(raw)
        if not map_warmup or "warmup_ratio" not in raw:
            return (raw if isinstance(raw, dict) else dict(raw)), keys
        out = dict(raw)
        value = out.pop("warmup_ratio")
        steps = out.get("warmup_steps")
        if steps is None or float(steps) == 0:
            out["warmup_steps"] = _steps_from_ratio(value, out.get("max_steps"))
        return out, keys
    # LF accepts both CLI lists and its higher-level dict/YAML entry. Do not mutate caller-owned args.
    end = raw.index("--") if "--" in raw else len(raw)
    keys = frozenset(
        x[2:].split("=", 1)[0].replace("-", "_")
        for x in raw[:end]
        if x.startswith("--")
    )
    if not map_warmup or "warmup_ratio" not in keys:
        return raw, keys
    remaining = []
    it = iter(raw[:end])
    ratio = None
    steps = None
    total = None
    for token in it:
        key, eq, value = token.partition("=")
        if key in ("--max_steps", "--max-steps"):
            remaining.append(token)
            if not eq:
                value = next(it, None)
                if value is None:
                    raise ValueError(f"{key} requires a numeric value")
                remaining.append(value)
            total = value
            continue
        if key not in (
            "--warmup_ratio",
            "--warmup-ratio",
            "--warmup_steps",
            "--warmup-steps",
        ):
            remaining.append(token)
            continue
        if not eq:
            value = next(it, None)
        if value is None:
            raise ValueError(f"{key} requires a numeric value")
        if key.replace("-", "_").endswith("_ratio"):
            ratio = float(value)
        else:
            steps = value
    if steps is not None and float(steps) != 0:
        remaining.extend(("--warmup_steps", steps))
    else:
        if ratio == 1 and total is not None:
            total = int(total)
        remaining.extend(("--warmup_steps", str(_steps_from_ratio(ratio, total))))
    return remaining + list(raw[end:]), keys


def replace_parse_train_args(original: Any) -> Any:
    if not _reviewed():
        return None

    @wraps(original)
    def _parse_train_args(args: dict[str, Any] | list[str] | None = None) -> Any:
        if not musa_available():
            return original(args)
        from transformers import TrainingArguments

        map_warmup = "warmup_ratio" not in TrainingArguments.__dataclass_fields__
        if args is None:
            from llamafactory.hparams.parser import read_args

            args = read_args(None)
        arguments, _ = _translate(args, map_warmup)
        return original(arguments)

    return _parse_train_args


class _OmittedTarget(float):
    """Equal to the LF default, distinct from every CLI float conversion."""


def replace_training_options(original: Any) -> Any:
    """Observe the parser LF actually uses, including aliases and .args files."""
    if not _reviewed():
        return None

    @wraps(original)
    def _parse_args(
        parser: Any,
        args: dict[str, Any] | list[str] | None = None,
        allow_extra_keys: bool = False,
    ) -> Any:
        if not musa_available():
            return original(parser, args, allow_extra_keys)
        from llamafactory.hparams.parser import _TRAIN_ARGS, read_args

        if tuple(getattr(parser, "dataclass_types", ())) != tuple(_TRAIN_ARGS):
            return original(parser, args, allow_extra_keys)
        raw = read_args(args) if args is None else args
        explicit = None
        if isinstance(raw, dict):
            explicit = frozenset(raw)
            result = original(parser, raw, allow_extra_keys)
        else:
            # Change only this ephemeral parser's action. HF reads the optional
            # .args file and resolves abbreviations once, on its normal path.
            action = next((a for a in parser._actions if a.dest == "ppo_target"), None)
            if (
                action is None
                or action.type is not float
                or type(action.default) not in (int, float)
            ):
                result = original(parser, raw, allow_extra_keys)
            else:
                default = action.default
                marker = _OmittedTarget(default)
                action.default = marker
                try:
                    result = original(parser, raw, allow_extra_keys)
                finally:
                    if action.default is marker:
                        action.default = default
                if result[3].ppo_target is marker:
                    result[3].ppo_target = default
                    explicit = frozenset()
                else:
                    explicit = frozenset({"ppo_target"})
        train, ft = result[2:4]
        if getattr(train, "fp8", False) and not (
            getattr(train, "use_cpu", False) or getattr(train, "no_cuda", False)
        ):
            if ft.stage not in ("sft", "pt"):
                raise ValueError("MUSA FP8 only supports LF SFT and PT")
        if ft.stage == "ppo":
            ft._tma_explicit_ppo_keys = explicit
        return result

    return _parse_args


PATCHES = (
    AttrPatch(
        id="llamafactory.version.transformers-5.16.1",
        target="llamafactory.extras.misc:check_version",
        replace=replace_check_version,
        version_gates=(_LF, "transformers >=5.6,<5.20", _TORCH_MUSA),
        rationale="LF 0.9.5 caps Transformers at 5.6.0, TRL at 0.24.0 and PEFT at 0.20.0 at runtime.",
        strategy="Match LF's literal checks on reviewed MUSA stacks. Admit PEFT 0.21.0 only with Transformers 5.16.1 or 5.17.0 and TRL 0.29.1. Preserve pip metadata and unrelated checks.",
        upstream="LF v0.9.5 (7af9095) extras/misc.py:check_dependencies and check_version.",
        remove_when="Retire each rewrite when LF accepts that dependency. Verify CLI startup and LoRA training with the patch disabled.",
    ),
    AttrPatch(
        id="llamafactory.hparams.warmup-ratio-to-steps",
        target="llamafactory.hparams.parser:_parse_train_args",
        replace=replace_parse_train_args,
        version_gates=(_LF, "transformers >=5.6,<5.20", _TORCH_MUSA),
        rationale="The 5.16-5.19 trainers express a fractional warmup through warmup_steps; LF accepts legacy warmup_ratio in YAML and CLI.",
        strategy="Probe the actual dataclass on reviewed releases, translate only a removed field and only before parsing. Preserve explicit step counts, return tuple and parser exceptions.",
        upstream="LF v0.9.5 (7af9095) hparams/parser.py:read_args/_parse_train_args and transformers TrainingArguments.",
        remove_when="Disable and rerun LF YAML/CLI warmup tests when both argument APIs converge.",
    ),
    AttrPatch(
        id="llamafactory.hparams.training-options",
        target="llamafactory.hparams.parser:_parse_args",
        replace=replace_training_options,
        version_gates=(_LF, "transformers >=5.6,<5.20", _TORCH_MUSA),
        rationale="A resolved ppo_target of 6 cannot distinguish an explicit adaptive KL request from LF's default. FP8 is supported only on PT/SFT.",
        strategy="Observe the LF training parser action and merged dictionary, including CLI abbreviations and .args inputs. Restore the local default on every exit.",
        upstream="LF 7af9095 hparams/parser.py:_parse_args and finetuning_args.py:ppo_target; TRL 0.24 and 0.29 use fixed KL.",
        remove_when="Remove when LF preserves explicit PPO keys and enforces the supported FP8 stages itself.",
    ),
)
