"""LLaMA-Factory 0.9.5 DPO entry point for TRL 0.29.1.

The LF 0.9.5 workflow prepares pairwise examples with the LF collator
(``chosen_input_ids``/``rejected_input_ids`` and ``labels``), while TRL 0.29
moved DPO to a new trainer implementation and expects a ``completion_mask``.
This module is deliberately an entry-point adapter, not a copy of TRL's loss
implementation: it keeps LF's tokenizer/template/model/data construction and
lets the installed native ``trl.trainer.dpo_trainer.DPOTrainer`` own the
training algorithm.

The module is intentionally not imported at package bootstrap.  The caller
selects it only for the verified LF/TRL 0.29 compatibility board.
"""

from __future__ import annotations

import importlib.metadata
from contextlib import contextmanager
from dataclasses import fields
from functools import partial, wraps
from pathlib import Path
from types import FunctionType
from typing import Any

__all__ = ["run_dpo"]

_TRL_VERSION = "0.29.1"
_IGNORE_INDEX = -100
_MODAL_COLUMNS = ("image", "images", "video", "videos", "audio", "audios")


def _require_native_trl() -> tuple[type[Any], type[Any], Any]:
    """Return native TRL 0.29 DPO classes without importing TRL at module load."""
    from .trl_api import public_version

    version = importlib.metadata.version("trl")
    if public_version(version) != _TRL_VERSION:
        raise RuntimeError(
            f"LF 0.9.5 native DPO adapter requires trl=={_TRL_VERSION}, found trl=={version}"
        )

    from trl.trainer.dpo_config import DPOConfig
    from trl.trainer.dpo_trainer import DPOTrainer

    if not all(
        callable(getattr(DPOTrainer, name, None))
        for name in ("_compute_loss", "compute_ref_log_probs")
    ):
        raise NotImplementedError("missing native TRL DPO probability entry")
    return DPOTrainer, DPOConfig, version


def _copy_training_fields(config_type: type[Any], training_args: Any) -> dict[str, Any]:
    """Copy only fields accepted by native DPOConfig from LF's HF arguments."""
    accepted = {field.name for field in fields(config_type) if field.init}
    return {
        name: getattr(training_args, name)
        for name in accepted
        if hasattr(training_args, name)
    }


def _build_dpo_config(
    config_type: type[Any],
    training_args: Any,
    data_args: Any,
    finetuning_args: Any,
) -> Any:
    """Translate LF argument namespaces to TRL 0.29's DPOConfig.

    LF's names are kept at the boundary.  In particular, ``pref_*`` values are
    not passed through as unknown HF arguments, and the pre-tokenized LF
    collator requires ``remove_unused_columns=False``.
    """
    accepted = {field.name for field in fields(config_type) if field.init}
    values = _copy_training_fields(config_type, training_args)
    if "lr_scheduler_kwargs" in values:
        values["lr_scheduler_kwargs"] = dict(values["lr_scheduler_kwargs"] or {})

    # LF PairwiseDatasetProcessor has already applied cutoff_len.  Native TRL
    # must not truncate a second time (which can remove completion tokens).
    if "max_length" in accepted:
        values["max_length"] = None

    pref_loss = getattr(finetuning_args, "pref_loss", "sigmoid")
    if "loss_type" in accepted:
        values["loss_type"] = pref_loss if isinstance(pref_loss, list) else [pref_loss]
    if "beta" in accepted:
        values["beta"] = getattr(finetuning_args, "pref_beta", 0.1)
    if "label_smoothing" in accepted:
        values["label_smoothing"] = getattr(finetuning_args, "dpo_label_smoothing", 0.0)

    # The adapter's collator emits already-tokenized LF pairwise features.  TRL
    # must not remove them as non-model columns before the collator sees them.
    if "remove_unused_columns" in accepted:
        values["remove_unused_columns"] = False

    return config_type(**values)


class LF029PairwiseCollator:
    """Pickleable adapter from LF pairwise batches to TRL completion masks."""

    def __init__(self, lf_collator: Any) -> None:
        self.lf_collator = lf_collator

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        # LF's collator indexes these keys unconditionally. The dataset
        # sanitizer removed proven-empty placeholders so native TRL does not
        # classify text as VLM; restore them only in this private copy.
        lf_features = []
        for feature in features:
            item = dict(feature)
            item.setdefault("images", [])
            item.setdefault("videos", [])
            item.setdefault("audios", [])
            lf_features.append(item)
        batch = self.lf_collator(lf_features)
        labels = batch.pop("labels", None)
        if labels is None:
            raise ValueError(
                "LF pairwise collator must return labels for native TRL 0.29 DPO"
            )
        # LF get_batch_logps ignores exactly IGNORE_INDEX. When the user
        # requests pad-token loss, LF deliberately pads labels with pad_token_id.
        batch["completion_mask"] = labels.ne(_IGNORE_INDEX).long()
        return batch


def _restore_trainable(saved):
    for param, original in saved:
        param.data = original
    saved.clear()


@contextmanager
def _preserve_quantized_weights(model):
    # TRL 0.29.1 replaces .data with a BF16 copy; keep the original storage
    # (not a lossy round trip) and leave frozen base parameters untouched.
    saved = []
    if getattr(model, "is_loaded_in_4bit", False) or getattr(
        model, "is_loaded_in_8bit", False
    ):
        import torch

        saved = [
            (p, p.detach())
            for p in model.parameters()
            if p.requires_grad and p.dtype != torch.bfloat16
        ]
    try:
        yield saved
        if saved:
            raise RuntimeError(
                "DPO trainer missed the pre-Accelerator precision boundary"
            )
    finally:
        _restore_trainable(saved)


def _fp32_logps(method):
    """Keep TRL's loss, but match LF's FP32 log-softmax and sequence sums."""
    import torch

    if (
        not isinstance(method, FunctionType)
        or "selective_log_softmax" not in method.__code__.co_names
    ):
        raise NotImplementedError("unexpected TRL DPO probability entry")
    original = method.__globals__.get("selective_log_softmax")
    if not callable(original):
        raise NotImplementedError("missing TRL selective_log_softmax")

    @wraps(original)
    def logps(logits, index):
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        return original(logits, index)

    local = FunctionType(
        method.__code__,
        {**method.__globals__, "selective_log_softmax": logps},
        method.__name__,
        method.__defaults__,
        method.__closure__,
    )
    local.__kwdefaults__ = method.__kwdefaults__
    return wraps(method)(local)


def _mixed_resume_weights(model, checkpoint, sharded):
    """Validate the two-adapter layout before HF loads any adapter."""
    root = Path(checkpoint)
    adapters = set(getattr(model, "peft_config", None) or {})
    if not (root / "ref").exists():
        if "ref" in adapters and not sharded:
            raise ValueError("missing ref adapter in mixed DPO checkpoint")
        return None
    if sharded:
        raise NotImplementedError(
            "mixed default/ref DPO resume requires unsharded weights"
        )
    from peft import get_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights

    names = ("adapter_model.safetensors", "adapter_model.bin")
    if (
        adapters != {"default", "ref"}
        or list(model.active_adapters) != ["default"]
        or any(
            sub.is_dir()
            and sub.name != "ref"
            and any((sub / n).is_file() for n in names)
            for sub in root.iterdir()
        )
    ):
        raise ValueError("ambiguous default/ref DPO checkpoint layout")
    weights = {}
    for adapter, folder in (("default", root), ("ref", root / "ref")):
        if (
            not (folder / "adapter_config.json").is_file()
            or sum((folder / n).is_file() for n in names) != 1
        ):
            raise ValueError(f"missing or ambiguous {adapter} adapter in {folder}")
        state = load_peft_weights(str(folder), device="cpu")
        expected = get_peft_model_state_dict(model, adapter_name=adapter)
        if (
            not state
            or state.keys() != expected.keys()
            or any(
                v.shape != expected[k].shape or v.dtype != expected[k].dtype
                for k, v in state.items()
            )
        ):
            raise ValueError(
                f"incompatible {adapter} DPO adapter keys, shapes or dtypes in {folder}"
            )
        if adapter == "default":
            weights = state
    return weights


def _make_native_trainer(
    base_type: type[Any],
    finetuning_args: Any = None,
    *,
    schema_probe: Any = None,
    saved_weights=None,
) -> type[Any]:
    """Keep LF training options outside TRL's DPOConfig, as in CustomDPOTrainer."""

    class LF029DPOTrainer(base_type):
        """Native TRL DPO with LF's pre-tokenized dataset contract."""

        optimizer: Any
        _metrics: dict[str, dict[str, list[float]]]
        _wsd_options: dict[str, Any] | None = None

        def _load_from_checkpoint(
            self, resume_from_checkpoint: str, model: Any = None
        ) -> None:
            target = self.model if model is None else model
            weights = _mixed_resume_weights(
                target,
                resume_from_checkpoint,
                self.is_deepspeed_enabled or self.is_fsdp_enabled,
            )
            if weights is None:
                return super()._load_from_checkpoint(resume_from_checkpoint, model)
            # HF enumerates adapter subdirectories (ref) instead of loading
            # default. PEFT also promotes the frozen ref to FP32 by default.
            # Keep HF's loader, but preserve the checkpoint dtype on this call.
            from peft import set_peft_model_state_dict

            previous = vars(target).get("load_adapter")
            loader = partial(target.load_adapter, autocast_adapter_dtype=False)
            target.load_adapter = loader
            try:
                super()._load_from_checkpoint(resume_from_checkpoint, model)
            finally:
                if vars(target).get("load_adapter") is loader:
                    if previous is None:
                        del target.load_adapter
                    else:
                        target.load_adapter = previous
            set_peft_model_state_dict(target, weights, adapter_name="default")
            if list(target.active_adapters) != ["default"] or any(
                p.requires_grad
                for name, p in target.named_parameters()
                if "ref" in name.split(".")
            ):
                raise RuntimeError("resumed DPO must train default and keep ref frozen")

        def create_accelerator_and_postprocess(self) -> None:
            # HF binds self.model here, before on_init_end or any optimizer.
            if saved_weights:
                _restore_trainable(saved_weights)
            return super().create_accelerator_and_postprocess()

        def _get_train_sampler(self, train_dataset: Any = None) -> Any:
            if finetuning_args is not None and finetuning_args.disable_shuffling:
                from torch.utils.data import SequentialSampler

                dataset = (
                    train_dataset if train_dataset is not None else self.train_dataset
                )
                return SequentialSampler(dataset)
            return super()._get_train_sampler(train_dataset)

        def create_optimizer(self, model: Any = None) -> Any:
            if self.optimizer is None and finetuning_args is not None:
                from llamafactory.train.trainer_utils import create_custom_optimizer

                target_model = model if model is not None else self.model
                self.optimizer = create_custom_optimizer(
                    target_model, self.args, finetuning_args
                )
            return super().create_optimizer(model)

        def create_scheduler(
            self, num_training_steps: int, optimizer: Any = None
        ) -> Any:
            from llamafactory.train.trainer_utils import create_custom_scheduler

            if self.lr_scheduler is not None:
                return self.lr_scheduler
            if self.args.lr_scheduler_type == "warmup_stable_decay":
                if self._wsd_options is None:
                    self._wsd_options = dict(self.args.lr_scheduler_kwargs or {})
                self.args.lr_scheduler_kwargs = self._wsd_options.copy()
            create_custom_scheduler(self.args, num_training_steps, optimizer)
            return super().create_scheduler(num_training_steps, optimizer)

        def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
            # TRL 0.29 logs a merged copy. Only an explicit eval loss prefix
            # identifies evaluation; model.training is not stable at log time.
            prefixes = [
                key.removesuffix("loss")
                for key in logs
                if key.startswith("eval_") and key.endswith("_loss")
            ]
            if len(prefixes) != 1:
                return super().log(logs, start_time)
            buckets = self._metrics
            for key, values in buckets["eval"].items():
                if values:
                    logs.setdefault(prefixes[0] + key, sum(values) / len(values))
            # TRL would add a second unprefixed set or consume pending train
            # metrics if mode changed after evaluation. Delegate logging once.
            self._metrics = {"train": {}, "eval": {}}
            try:
                super().log(logs, start_time)
            finally:
                self._metrics = buckets
                buckets["eval"].clear()

        def _prepare_dataset(
            self,
            dataset: Any,
            processing_class: Any,
            args: Any,
            dataset_name: str,
        ) -> Any:
            # TRL 0.29.1 inspects one row for vision columns, then calls us
            # first for "train". Never pass the schema source on to HF as a
            # training split, including when a named eval split is "train".
            if schema_probe is not None and dataset is schema_probe:
                return None
            # LF's PairwiseDatasetProcessor has already applied the chat
            # template and cutoff policy.  Re-tokenizing would change token
            # boundaries and can duplicate EOS/chat-template markers.
            return dataset

    # A BF16 backbone can emit BF16 logits even with FP32 LoRA and no AMP.
    # Route by the actual logits in both policy and reference paths.
    if hasattr(base_type, "_compute_loss"):
        LF029DPOTrainer._compute_loss = _fp32_logps(base_type._compute_loss)
        LF029DPOTrainer.compute_ref_log_probs = _fp32_logps(
            base_type.compute_ref_log_probs
        )

    LF029DPOTrainer.__name__ = "LF029DPOTrainer"
    LF029DPOTrainer.__qualname__ = "LF029DPOTrainer"
    return LF029DPOTrainer


def _make_collator(lf_collator: Any) -> Any:
    """Adapt LF's pairwise labels to TRL's completion-mask contract."""

    return LF029PairwiseCollator(lf_collator)


def _is_empty_modal_value(value: Any) -> bool:
    """Return whether one LF modal field is an explicitly empty placeholder."""
    return value is None or value == "" or value == [] or value == {}


def _strip_empty_modal_columns(dataset: Any) -> Any:
    """Remove only columns proven empty across an LF dataset.

    LF's pre-tokenized text datasets currently carry ``images/videos/audios``
    columns containing empty lists.  TRL treats the mere presence of ``images``
    as a VLM dataset.  A non-empty value is rejected instead of silently
    dropping a real multimodal input.
    """
    if dataset is None:
        return None
    columns = tuple(getattr(dataset, "column_names", ()) or ())
    if not columns:
        raise ValueError("native DPO requires a materialized dataset with column_names")

    removable: list[str] = []
    for name in _MODAL_COLUMNS:
        if name not in columns:
            continue
        values = dataset[name]
        if any(not _is_empty_modal_value(value) for value in values):
            raise ValueError(
                f"TRL 0.29 native DPO adapter cannot drop non-empty modal column {name!r}"
            )
        removable.append(name)
    return dataset.remove_columns(removable) if removable else dataset


def _validate_supported_lf_dpo(
    finetuning_args: Any, data_args: Any | None = None
) -> None:
    """Reject LF DPO options whose semantics are not identical in native TRL."""
    if data_args is not None and getattr(data_args, "streaming", False):
        raise NotImplementedError(
            "native TRL 0.29 DPO requires a materialized dataset with stable columns; "
            "streaming is not supported"
        )
    loss_type = getattr(finetuning_args, "pref_loss", "sigmoid")
    if getattr(finetuning_args, "dpo_label_smoothing", 0.0) != 0.0:
        raise NotImplementedError(
            "TRL 0.29.1 sigmoid DPO does not apply label smoothing"
        )
    if loss_type != "sigmoid":
        raise NotImplementedError(
            "LF 0.9.5 native TRL 0.29 DPO adapter currently supports pref_loss='sigmoid' only"
        )
    if abs(getattr(finetuning_args, "pref_ftx", 0.0)) > 1e-12:
        raise NotImplementedError(
            "pref_ftx is not enabled by the native TRL 0.29 DPO adapter"
        )
    if abs(getattr(finetuning_args, "pref_bco_weight", 0.0)) > 1e-12:
        raise NotImplementedError(
            "pref_bco_weight is not enabled by the native TRL 0.29 DPO adapter"
        )
    if getattr(finetuning_args, "ld_alpha", None) is not None:
        raise NotImplementedError(
            "ld_alpha is not enabled by the native TRL 0.29 DPO adapter"
        )
    if not getattr(finetuning_args, "use_ref_model", True):
        raise NotImplementedError(
            "native TRL 0.29 adapter requires a reference model for sigmoid DPO"
        )
    for name in ("use_badam", "use_galore", "use_apollo"):
        if getattr(finetuning_args, name, False):
            raise NotImplementedError(
                f"native TRL 0.29 DPO does not yet support {name}"
            )


def _check_reference(model_args: Any, ft: Any, train: Any) -> None:
    if ft.ref_model is not None:
        return
    if not train.do_train:
        if train.deepspeed or train.fsdp:
            raise NotImplementedError(
                "DPO self-reference evaluation with DeepSpeed/FSDP requires an explicit ref_model"
            )
        return
    if ft.finetuning_type != "lora":
        return
    adapters = model_args.adapter_name_or_path
    if adapters and (
        len(adapters) > 1
        or model_args.quantization_bit is not None
        or getattr(model_args, "use_unsloth", False)
        or getattr(model_args, "use_kt", False)
    ):
        # Merged adapters and non-mergeable/quantized backbones are not
        # necessarily the same as a fresh load of model_name_or_path.
        raise NotImplementedError(
            "DPO with multiple, quantized or nonstandard adapters requires an explicit ref_model"
        )


def _uses_bare_reference(model_args: Any, ft: Any) -> bool:
    if (
        ft.ref_model is not None
        or ft.finetuning_type != "lora"
        or not model_args.adapter_name_or_path
    ):
        return False
    if not ft.create_new_adapter:
        return True
    # LF merges before creating a new adapter except under ZeRO-3, where
    # the existing adapter is resumed instead.
    from transformers.integrations import is_deepspeed_zero3_enabled

    return bool(is_deepspeed_zero3_enabled())


def _training_reference(
    model_args: Any, ft: Any, create_ref_model: Any, policy: Any, *, bare: bool
) -> Any:
    if not bare:
        return create_ref_model(model_args, ft)

    # LF disables the active LoRA. Without an explicit base, TRL 0.29 would
    # clone the nonzero policy adapter for its reference and change the loss.
    from copy import copy

    from .trl_api import check_implicit_adapter

    check_implicit_adapter(policy)
    reference = copy(ft)
    reference.ref_model = model_args.model_name_or_path
    reference.ref_model_adapters = None
    reference.ref_model_quantization_bit = None
    return create_ref_model(model_args, reference).requires_grad_(False).eval()


def _get_eval_dataset(dataset_module: dict[str, Any]) -> Any:
    """Keep LF's single or named evaluation dataset shape unchanged."""
    return dataset_module.get("eval_dataset")


def _sanitize_dataset_module(dataset_module: dict[str, Any]) -> dict[str, Any]:
    """Validate and remove empty modal placeholders before native TRL schema detection."""
    result = dict(dataset_module)
    if "train_dataset" in result:
        result["train_dataset"] = _strip_empty_modal_columns(result["train_dataset"])
    eval_dataset = result.get("eval_dataset")
    if isinstance(eval_dataset, dict):
        result["eval_dataset"] = {
            name: _strip_empty_modal_columns(ds) for name, ds in eval_dataset.items()
        }
    elif eval_dataset is not None:
        result["eval_dataset"] = _strip_empty_modal_columns(eval_dataset)
    return result


def _evaluation_reference(model: Any) -> Any:
    """TRL rejects ref_model is model; LF evaluates the live policy, including adapters."""
    from torch.nn import Module

    class PolicyView(Module):
        # Do not register the policy as another submodule or prepare its weights twice.
        def forward(self, **kwargs: Any) -> Any:
            return model(**kwargs)

    return PolicyView().eval()


def run_dpo(
    model_args: Any,
    data_args: Any,
    training_args: Any,
    finetuning_args: Any,
    callbacks: list[Any] | None = None,
) -> None:
    """Run LF's DPO workflow through the native TRL 0.29 trainer.

    The signature intentionally matches
    ``llamafactory.train.dpo.workflow.run_dpo``.  Imports are deferred until
    invocation so installing the adapter does not import TRL, torch, or LF.
    """
    # TRL's fused loss bypasses both log-probability entry points. LF's
    # model-level enable_liger_kernel is a separate option retaining logits.
    if getattr(training_args, "use_liger_kernel", False):
        raise NotImplementedError(
            "native DPO cannot use the fused Liger loss (use_liger_kernel)"
        )
    from llamafactory.data import PairwiseDataCollatorWithPadding, get_dataset
    from llamafactory.data import get_template_and_fix_tokenizer as _get_template
    from llamafactory.extras.constants import IGNORE_INDEX
    from llamafactory.extras.misc import calculate_tps
    from llamafactory.extras.ploting import plot_loss
    from llamafactory.model import load_model, load_tokenizer
    from llamafactory.train.trainer_utils import (
        create_modelcard_and_push,
        create_ref_model,
    )

    if getattr(training_args, "fp8", False):
        raise ValueError("native DPO cannot honor LF FP8 training")
    if (
        training_args.do_train
        and model_args.quantization_bit is not None
        and (training_args.deepspeed or training_args.fsdp)
    ):
        raise NotImplementedError("quantized native DPO requires an unsharded policy")
    resume = training_args.resume_from_checkpoint
    if (
        training_args.do_train
        and resume
        and (training_args.deepspeed or training_args.fsdp)
    ):
        # DeepSpeed can bypass HF's _load_from_checkpoint entirely.
        if resume is True:
            from transformers.trainer_utils import get_last_checkpoint

            resume = get_last_checkpoint(training_args.output_dir)
        if resume and (Path(resume) / "ref").exists():
            raise NotImplementedError(
                "mixed default/ref DPO resume requires unsharded weights"
            )
    _validate_supported_lf_dpo(finetuning_args, data_args)
    _check_reference(model_args, finetuning_args, training_args)
    DPOTrainer, DPOConfig, _trl_version = _require_native_trl()
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template = _get_template(tokenizer, data_args)
    bare = training_args.do_train and _uses_bare_reference(model_args, finetuning_args)
    if bare:
        # Templates may add tokens without setting resize_vocab. Separate LF
        # loads can then disagree on the rows or initialize them independently.
        from .trl_api import check_vocab_capacity

        check_vocab_capacity(model_args, tokenizer, stage="DPO implicit reference")
    dataset_module = get_dataset(
        template, model_args, data_args, training_args, stage="rm", **tokenizer_module
    )
    dataset_module = _sanitize_dataset_module(dataset_module)
    eval_dataset = _get_eval_dataset(dataset_module)
    schema_probe = None
    if not training_args.do_train:
        split = (
            next(iter(eval_dataset.values()), None)
            if isinstance(eval_dataset, dict)
            else eval_dataset
        )
        if split is None or (hasattr(split, "__len__") and not len(split)):
            raise ValueError("DPO evaluation requires a non-empty eval_dataset")
        # TRL 0.29.1 requires a schema probe even for evaluation. Only let it
        # inspect column names, never construct a training dataset from eval rows.
        schema_probe = iter(split)
    model = load_model(tokenizer, model_args, finetuning_args, training_args.do_train)

    processor = tokenizer_module.get("processor")
    data_collator = PairwiseDataCollatorWithPadding(
        template=template,
        # Text pairwise padding does not require a model. Do not serialize
        # the entire live policy (and device hooks) into DataLoader workers.
        model=None,
        pad_to_multiple_of=8,
        label_pad_token_id=(
            IGNORE_INDEX
            if data_args.ignore_pad_token_for_loss
            else tokenizer.pad_token_id
        ),
        **tokenizer_module,
    )

    if finetuning_args.ref_model is None and not training_args.do_train:
        ref_model = model
    else:
        ref_model = _training_reference(
            model_args, finetuning_args, create_ref_model, model, bare=bare
        )

    config = _build_dpo_config(DPOConfig, training_args, data_args, finetuning_args)
    with _preserve_quantized_weights(model) as saved:
        trainer_type = _make_native_trainer(
            DPOTrainer, finetuning_args, schema_probe=schema_probe, saved_weights=saved
        )
        trainer = trainer_type(
            model=model,
            ref_model=_evaluation_reference(model) if ref_model is model else ref_model,
            args=config,
            data_collator=_make_collator(data_collator),
            train_dataset=(
                dataset_module["train_dataset"]
                if training_args.do_train
                else schema_probe
            ),
            eval_dataset=eval_dataset,
            processing_class=processor or tokenizer,
            callbacks=callbacks,
        )

    if not training_args.do_train:
        # TRL already prepared the reference. HF 5.16 skips policy preparation
        # when Accelerate has any models, leaving BF16 logits on only one side.
        if not trainer.is_deepspeed_enabled and not trainer.is_fsdp_enabled:
            trainer.model = trainer.accelerator.prepare_model(
                model, evaluation_mode=True
            )
            if ref_model is model:
                trainer.ref_model = trainer.model

    if training_args.do_train:
        import logging

        loss_module = trainer.compute_loss.__func__.__module__
        accelerator = trainer.accelerator
        logging.getLogger(__name__).warning(
            "LF native DPO worker: loss=%s rank=%d world=%d trainer=%s",
            loss_module,
            accelerator.process_index,
            accelerator.num_processes,
            DPOTrainer.__module__,
        )
        train_result = trainer.train(
            resume_from_checkpoint=training_args.resume_from_checkpoint
        )
        trainer.save_model()
        if getattr(finetuning_args, "include_effective_tokens_per_second", False):
            train_result.metrics["effective_tokens_per_sec"] = calculate_tps(
                dataset_module["train_dataset"], train_result.metrics, stage="rm"
            )
        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()
        if trainer.is_world_process_zero() and finetuning_args.plot_loss:
            keys = ["loss", "rewards/accuracies"]
            if isinstance(eval_dataset, dict):
                keys.extend(f"eval_{key}_loss" for key in eval_dataset)
            else:
                keys.append("eval_loss")
            plot_loss(training_args.output_dir, keys=keys)

    if training_args.do_eval:
        metrics = trainer.evaluate(metric_key_prefix="eval")
        if id(model) == id(ref_model):
            for key in [key for key in metrics if "rewards" in key]:
                metrics.pop(key)
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    create_modelcard_and_push(
        trainer, model_args, data_args, training_args, finetuning_args
    )
