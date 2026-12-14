"""LF v0 FP8 via Trainer constructor arguments; no replacement of Accelerator.__init__."""

from __future__ import annotations

from contextvars import ContextVar
from functools import wraps
from typing import Any

from ..._engine import AttrPatch, compat
from ...backends import musa_available

# A single construction, local to the requesting context. Other trainers/tasks and
# externally installed CUDA or TE functions retain their original behavior.
_te_scope = ContextVar("lf_trainer_constructing_te_accelerator", default=False)
_LF = "llamafactory >=0.9.5,<0.9.6"
_HF = "transformers >=5.6,<5.20"
_ACC = "accelerate >=1.11,<1.12"
_BOARD = (_LF, _HF, _ACC, "torch-musa >=2.13,<2.14")


def _board() -> bool:
    from ...integrations.llamafactory.trl_api import public_version, reviewed_pair

    version = compat.distribution_version
    return (
        bool(version("llamafactory") and version("torch-musa"))
        and reviewed_pair(version("transformers"), version("trl"))
        and public_version(version("accelerate")) == "1.11.0"
    )


def _requested(trainer: Any) -> bool:
    args = trainer.args
    return (
        type(args).__module__ == "llamafactory.hparams.training_args"
        and bool(getattr(args, "fp8", False))
        and not getattr(args, "use_cpu", False)
        and not getattr(args, "no_cuda", False)
        and musa_available()
    )


def _ensure_te() -> None:
    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

    available, reason = FP8GlobalStateManager.is_fp8_available()
    if not available:
        raise RuntimeError(
            f"LF requested TE FP8 on MUSA but Transformer Engine rejected it: {reason}"
        )


def replace_lf_global_setup(original: Any) -> Any:
    if not _board():
        return None

    @wraps(original)
    def patch_accelerator_for_fp8() -> None:
        # The upstream helper permanently rewrites Accelerator.__init__. The Trainer
        # integration below supplies the same recipe through an existing HF argument.
        if not musa_available():
            return original()
        _ensure_te()

    return patch_accelerator_for_fp8


def replace_creation(original: Any) -> Any:
    if not _board():
        return None

    @wraps(original)
    def create_accelerator_and_postprocess(self: Any) -> None:
        requested = _requested(self)
        # LF's own PT/SFT constructors call the TE setup helper. Identify
        # them here, even for direct Python use or a disabled parser bridge.
        if requested and not any(
            (cls.__module__, cls.__name__)
            in (
                ("llamafactory.train.sft.trainer", "CustomSeq2SeqTrainer"),
                ("llamafactory.train.pt.trainer", "CustomTrainer"),
            )
            for cls in type(self).__mro__
        ):
            raise ValueError("MUSA FP8 only supports LF SFT and PT trainers")
        backend: str = self.args.fp8_backend if requested else "auto"
        expected = {"te": "TE", "torchao": "AO", "msamp": "MSAMP"}
        if requested and backend != "auto" and backend not in expected:
            raise ValueError(f"unknown LF FP8 backend: {backend}")
        selected = backend == "te"
        # Accelerate 1.11's DS preparation reads only the legacy FP8 handler,
        # unlike prepare_model which consumes TERecipeKwargs.
        if selected and (
            getattr(self.args, "deepspeed", None)
            or getattr(self.args, "deepspeed_plugin", None) is not None
        ):
            raise ValueError(
                "LF TE FP8 with DeepSpeed cannot preserve the requested recipe"
            )
        token = _te_scope.set(selected)
        try:
            if selected:
                _ensure_te()
            result = original(self)
            if requested:
                acc = self.accelerator
                actual = getattr(acc, "fp8_backend", None)
                actual = getattr(actual, "value", actual)
                if actual == "TE" and (
                    getattr(self, "is_deepspeed_enabled", False)
                    or getattr(getattr(acc, "state", None), "deepspeed_plugin", None)
                    is not None
                ):
                    raise ValueError(
                        "LF TE FP8 with DeepSpeed cannot preserve the requested recipe"
                    )
                if (
                    not getattr(acc, "fp8_enabled", False)
                    or actual not in expected.values()
                    or (backend != "auto" and actual != expected[backend])
                ):
                    raise RuntimeError(
                        f"Accelerate did not select requested MUSA FP8 backend: "
                        f"requested={backend}, actual={actual}, enabled={getattr(acc, 'fp8_enabled', False)}"
                    )
            return result
        finally:
            _te_scope.reset(token)

    return create_accelerator_and_postprocess


def replace_constructor_arguments(original: Any) -> Any:
    if not _board():
        return None

    @wraps(original)
    def _build_accelerator_args(self: Any, **kwargs: Any) -> dict[str, Any]:
        result = original(self, **kwargs)
        if not _te_scope.get() or not _requested(self) or self.args.fp8_backend != "te":
            return result
        from accelerate.utils import TERecipeKwargs

        values = dict(result)
        handlers = list(result.get("kwargs_handlers") or [])
        expected = dict(
            fp8_format="HYBRID", amax_history_len=16, amax_compute_algo="max"
        )
        recipes = [h for h in handlers if isinstance(h, TERecipeKwargs)]
        if not recipes:
            handlers.append(TERecipeKwargs(**expected))
        elif len(recipes) > 1:
            raise ValueError("LF TE FP8 received multiple TE recipes")
        else:
            for field, wanted in expected.items():
                actual = getattr(recipes[0], field, None)
                if actual != wanted:
                    raise ValueError(
                        f"conflicting LF TE FP8 recipe: {field}={actual!r}, expected {wanted!r}"
                    )
        values.update(kwargs_handlers=handlers, mixed_precision="fp8")
        return values

    return _build_accelerator_args


def replace_capability(original: Any) -> Any:
    if not _board():
        return None

    @wraps(original)
    def check_cuda_fp8_capability() -> bool:
        # _ensure_te already checked this device in this construction context.
        return True if _te_scope.get() else original()

    return check_cuda_fp8_capability


_REMOVE = (
    "Remove the LF constructor bridge when the unmodified trainer passes a TE recipe and "
    "Accelerate selects real FP8 on the MUSA board. Disable these IDs and check real TE forward + backward."
)
PATCHES = (
    AttrPatch(
        id="llamafactory.fp8.te-musa-capability",
        target="llamafactory.train.fp8_utils:patch_accelerator_for_fp8",
        replace=replace_lf_global_setup,
        version_gates=_BOARD,
        rebind_prefixes=("llamafactory.train.sft", "llamafactory.train.pt"),
        rationale="LF 0.9.5 permanently patches all Accelerator constructors; its recipe does not apply when DDP handlers exist.",
        strategy="On the supported MUSA board validate TE without writing any global constructors. The three narrowly gated companion bindings handle LF Trainer construction.",
        upstream="LF 7af9095 train/fp8_utils.py:patch_accelerator_for_fp8 and train/{sft,pt}/trainer.py.",
        remove_when=_REMOVE,
    ),
    AttrPatch(
        id="llamafactory.fp8.trainer-scope",
        target="transformers.trainer:Trainer.create_accelerator_and_postprocess",
        replace=replace_creation,
        version_gates=_BOARD,
        requires=("llamafactory.fp8.trainer-recipe",),
        rationale="The capability check does not receive the LF training arguments. Only explicit LF SFT/PT TE construction may substitute the MUSA capability result.",
        strategy="Use a context-local TE scope with exception cleanup. Require the requested backend on return; only auto accepts another supported provider.",
        upstream="Transformers 5.6.0 and 5.16.1-5.19.0 Trainer.create_accelerator_and_postprocess; LF 0.9.5 Fp8Arguments.",
        remove_when=_REMOVE,
    ),
    AttrPatch(
        id="llamafactory.fp8.trainer-recipe",
        target="transformers.trainer:Trainer._build_accelerator_args",
        replace=replace_constructor_arguments,
        version_gates=_BOARD,
        rationale="Existing LF 0.9.5 TE code only sets mixed_precision when there are no kwargs handlers; HF adds a DDP handler.",
        strategy="Keep DDP/plugin handlers. Add the LF recipe if absent, reuse a matching TE handler, and reject duplicate or conflicting TE recipes without changing the caller.",
        upstream="Transformers 5.6.0 and 5.16.1-5.19.0 Trainer._build_accelerator_args(self, **kwargs); LF TERecipeKwargs.",
        remove_when=_REMOVE,
    ),
    AttrPatch(
        id="llamafactory.fp8.accelerate-te-probe",
        target="accelerate.state:check_cuda_fp8_capability",
        replace=replace_capability,
        version_gates=_BOARD,
        rationale="NVIDIA capability >= (8,9) does not identify a MUSA GPU that the TE backend has accepted.",
        strategy="Use the existing upstream probe except inside the checked LF TE scope. Do not overwrite the function during training.",
        upstream="Accelerate v1.11.0 state.AcceleratorState.__init__ and utils.environment.check_cuda_fp8_capability.",
        remove_when=_REMOVE,
    ),
)
