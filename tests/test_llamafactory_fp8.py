"""The TE FP8 construction scope is instance-specific, reversible and exception-safe."""

import contextvars
import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest

from training_musa_adaptor.patches.llamafactory import fp8


def _lf_trainer(stage, **kwargs):
    name = {"sft": "CustomSeq2SeqTrainer", "pt": "CustomTrainer"}.get(
        stage, "OtherTrainer"
    )
    cls = type(
        name, (SimpleNamespace,), {"__module__": f"llamafactory.train.{stage}.trainer"}
    )
    return type("Derived", (cls,), {})(**kwargs)


def test_device_absence_declines_without_importing_te(monkeypatch):
    monkeypatch.setattr(fp8, "_board", lambda: False)
    for spec in fp8.PATCHES:
        assert spec.replace(lambda: None) is None


@pytest.mark.parametrize("stage", ["sft", "pt"])
def test_recipe_is_scoped_preserves_handlers_and_is_context_local(monkeypatch, stage):
    monkeypatch.setattr(fp8, "_board", lambda: True)
    monkeypatch.setattr(fp8, "musa_available", lambda: True)
    checked = []
    monkeypatch.setattr(fp8, "_ensure_te", lambda: checked.append(1))

    class Recipe:
        def __init__(self, **opts):
            self.opts = opts

    utils = ModuleType("accelerate.utils")
    utils.TERecipeKwargs = Recipe
    monkeypatch.setitem(sys.modules, "accelerate.utils", utils)
    args_cls = type(
        "TrainingArguments", (), {"__module__": "llamafactory.hparams.training_args"}
    )
    args = args_cls()
    args.fp8 = True
    args.fp8_backend = "te"
    owner = _lf_trainer(
        stage,
        args=args,
        accelerator=SimpleNamespace(fp8_enabled=True, fp8_backend="TE"),
    )
    plain = SimpleNamespace(args=SimpleNamespace(fp8=True, fp8_backend="te"))
    existing = object()
    raw = {"kwargs_handlers": [existing], "mixed_precision": "bf16"}
    probe = fp8.replace_capability(lambda: False)
    get = fp8.replace_constructor_arguments(lambda self, **kw: raw)

    def build(self):
        assert probe() and not contextvars.Context().run(probe)
        kw = get(self)
        assert (
            kw is not raw
            and kw["kwargs_handlers"][0] is existing
            and kw["mixed_precision"] == "fp8"
        )
        assert kw["kwargs_handlers"][1].opts == dict(
            fp8_format="HYBRID", amax_history_len=16, amax_compute_algo="max"
        )
        assert get(plain) is raw
        assert not fp8.replace_creation(lambda s: probe())(plain)
        assert probe()

    fp8.replace_creation(build)(owner)
    assert (
        checked == [1]
        and not probe()
        and get(owner) is raw
        and raw["kwargs_handlers"] == [existing]
    )
    fp8.replace_lf_global_setup(
        lambda: pytest.fail("must not run global upstream installer")
    )()
    assert checked == [1, 1]
    assert list(inspect.signature(get, follow_wrapped=False).parameters) == [
        "self",
        "kwargs",
    ]


def test_capability_scope_is_reset_on_failure_or_fallback(monkeypatch):
    monkeypatch.setattr(fp8, "_board", lambda: True)
    monkeypatch.setattr(fp8, "musa_available", lambda: True)
    monkeypatch.setattr(fp8, "_ensure_te", lambda: None)
    args_cls = type(
        "TrainingArguments", (), {"__module__": "llamafactory.hparams.training_args"}
    )
    args = args_cls()
    args.fp8 = True
    args.fp8_backend = "te"
    trainer = _lf_trainer(
        "sft",
        args=args,
        accelerator=SimpleNamespace(fp8_enabled=False, fp8_backend="NO"),
    )
    with pytest.raises(RuntimeError, match="did not select"):
        fp8.replace_creation(lambda self: None)(trainer)
    assert not fp8._te_scope.get()

    def broken(self):
        raise OSError("broken extension")

    with pytest.raises(OSError, match="broken extension"):
        fp8.replace_creation(broken)(trainer)
    assert not fp8._te_scope.get()


@pytest.mark.parametrize("flag", ["use_cpu", "no_cuda"])
def test_explicit_cpu_never_enters_te_scope(monkeypatch, flag):
    monkeypatch.setattr(fp8, "_board", lambda: True)
    monkeypatch.setattr(fp8, "musa_available", lambda: True)
    args = type(
        "TrainingArguments",
        (),
        {
            "__module__": "llamafactory.hparams.training_args",
            "fp8": True,
            "fp8_backend": "te",
            flag: True,
        },
    )()
    monkeypatch.setattr(fp8, "_ensure_te", lambda: pytest.fail("unexpected TE"))
    assert (
        fp8.replace_creation(lambda self: fp8._te_scope.get())(
            SimpleNamespace(args=args)
        )
        is False
    )


@pytest.mark.parametrize("backend", ["auto", "torchao", "msamp"])
def test_other_fp8_choices_never_inject_te(monkeypatch, backend):
    monkeypatch.setattr(fp8, "_board", lambda: True)
    monkeypatch.setattr(fp8, "musa_available", lambda: True)
    monkeypatch.setattr(fp8, "_ensure_te", lambda: pytest.fail("unexpected TE"))
    args = type(
        "TrainingArguments",
        (),
        dict(
            __module__="llamafactory.hparams.training_args",
            fp8=True,
            fp8_backend=backend,
        ),
    )()
    backend_id = {"auto": "TE", "torchao": "AO", "msamp": "MSAMP"}[backend]
    obj = _lf_trainer(
        "pt",
        args=args,
        accelerator=SimpleNamespace(
            fp8_enabled=True, fp8_backend=SimpleNamespace(value=backend_id)
        ),
    )
    build = fp8.replace_creation(lambda s: fp8._te_scope.get())
    assert build(obj) is False
    obj.accelerator.fp8_enabled = False
    with pytest.raises(RuntimeError, match="not select"):
        build(obj)


@pytest.mark.parametrize(
    "requested,actual",
    [
        ("msamp", "AO"),
        ("torchao", "MSAMP"),
        ("te", "AO"),
        ("msamp", None),
        ("auto", "NO"),
        ("other", "TE"),
    ],
)
def test_fp8_wrong_provider_is_not_success(monkeypatch, requested, actual):
    monkeypatch.setattr(fp8, "_board", lambda: True)
    monkeypatch.setattr(fp8, "musa_available", lambda: True)
    monkeypatch.setattr(fp8, "_ensure_te", lambda: None)
    args = type(
        "TrainingArguments",
        (),
        dict(
            __module__="llamafactory.hparams.training_args",
            fp8=True,
            fp8_backend=requested,
        ),
    )()
    obj = _lf_trainer(
        "sft",
        args=args,
        accelerator=SimpleNamespace(fp8_enabled=True, fp8_backend=actual),
    )
    with pytest.raises((RuntimeError, ValueError), match=requested):
        fp8.replace_creation(lambda s: None)(obj)
    assert not fp8._te_scope.get()


def test_fp8_ignores_stale_marker_for_unrelated_trainer(monkeypatch):
    monkeypatch.setattr(fp8, "_board", lambda: True)
    monkeypatch.setattr(fp8, "musa_available", lambda: True)
    monkeypatch.setattr(fp8, "_ensure_te", lambda: pytest.fail("unexpected TE"))
    args = type(
        "TrainingArguments",
        (),
        dict(
            __module__="llamafactory.hparams.training_args",
            fp8=True,
            fp8_backend="te",
            _tma_te_stage="sft",
        ),
    )()
    with pytest.raises(ValueError, match="SFT"):
        fp8.replace_creation(lambda self: pytest.fail("unsupported stage"))(
            _lf_trainer("rm", args=args)
        )


@pytest.mark.parametrize("stage", ["sft", "pt"])
@pytest.mark.parametrize("mode", ["explicit", "plugin", "accelerator", "auto"])
def test_te_deepspeed_never_claims_recipe(monkeypatch, stage, mode):
    monkeypatch.setattr(fp8, "_board", lambda: True)
    monkeypatch.setattr(fp8, "musa_available", lambda: True)
    monkeypatch.setattr(fp8, "_ensure_te", lambda: None)
    args = type(
        "TrainingArguments", (), {"__module__": "llamafactory.hparams.training_args"}
    )()
    args.fp8 = True
    args.fp8_backend = "auto" if mode == "auto" else "te"
    args.deepspeed = {"zero_optimization": {}} if mode == "explicit" else None
    args.deepspeed_plugin = object() if mode == "plugin" else None
    acc = SimpleNamespace(
        fp8_enabled=True,
        fp8_backend="TE",
        state=SimpleNamespace(deepspeed_plugin=object()),
    )
    t = _lf_trainer(stage, args=args, accelerator=acc)
    constructed = []
    with pytest.raises(ValueError, match="DeepSpeed"):
        fp8.replace_creation(lambda tr: constructed.append(tr))(t)
    assert (
        bool(constructed) == (mode in ("accelerator", "auto"))
        and not fp8._te_scope.get()
    )


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "fp8_format",
        "amax_history_len",
        "amax_compute_algo",
        "missing",
        "duplicate",
    ],
)
def test_existing_te_recipe_is_checked_without_mutation(monkeypatch, fault):
    monkeypatch.setattr(fp8, "_board", lambda: True)
    monkeypatch.setattr(fp8, "musa_available", lambda: True)
    monkeypatch.setattr(fp8, "_ensure_te", lambda: None)

    class Recipe(SimpleNamespace):
        pass

    utils = ModuleType("accelerate.utils")
    utils.TERecipeKwargs = Recipe
    monkeypatch.setitem(sys.modules, "accelerate.utils", utils)
    args = type(
        "TrainingArguments",
        (),
        dict(
            __module__="llamafactory.hparams.training_args", fp8=True, fp8_backend="te"
        ),
    )()
    owner = _lf_trainer(
        "sft",
        args=args,
        accelerator=SimpleNamespace(fp8_enabled=True, fp8_backend="TE"),
    )
    recipe = Recipe(fp8_format="HYBRID", amax_history_len=16, amax_compute_algo="max")
    if fault == "missing":
        del recipe.amax_compute_algo
    elif fault in vars(recipe):
        setattr(
            recipe,
            fault,
            {
                "fp8_format": "E4M3",
                "amax_history_len": 1024,
                "amax_compute_algo": "most_recent",
            }[fault],
        )
    handlers = [object(), recipe]
    before = vars(recipe).copy()
    if fault == "duplicate":
        handlers.append(Recipe(**before))
    original = list(handlers)
    captured = []
    build = fp8.replace_constructor_arguments(
        lambda self, **kw: dict(kwargs_handlers=handlers)
    )
    create = fp8.replace_creation(lambda trainer: captured.append(build(trainer)))
    if fault is None:
        create(owner)
        actual = captured[0]["kwargs_handlers"]
        assert len(actual) == 2 and actual[0] is handlers[0] and actual[1] is recipe
    else:
        with pytest.raises(
            ValueError,
            match={"duplicate": "multiple", "missing": "amax_compute_algo"}.get(
                fault, fault
            ),
        ):
            create(owner)
        assert not captured
    assert original == handlers and vars(recipe) == before and not fp8._te_scope.get()
