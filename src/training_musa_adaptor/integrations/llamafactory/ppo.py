"""LF 0.9.5 text/LoRA workflow for TRL 0.24.0 / 0.29.1's native PPO loops.

Registration and exact board gates live in patches.llamafactory. This module never
changes torch, Accelerate or TRL classes or their unwrap/collective functions.
"""

import logging
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import fields
from functools import wraps
from pathlib import Path
from types import FunctionType, MethodType
from typing import TYPE_CHECKING, Any

from .scorer import load_scorer, save_critic

if TYPE_CHECKING:
    from llamafactory.hparams import (
        DataArguments,
        FinetuningArguments,
        GeneratingArguments,
        ModelArguments,
    )
    from transformers import Seq2SeqTrainingArguments, TrainerCallback


log = logging.getLogger(__name__)


def _check_options(model, data, train, ft, gen):
    if getattr(train, "fp8", False):
        raise ValueError("native PPO cannot honor LF FP8 training")
    if (
        ft.finetuning_type != "lora"
        or ft.reward_model_type != "lora"
        or not ft.reward_model
    ):
        raise ValueError(
            "native PPO requires LoRA policy and reward_model_type=lora with a local LF RM"
        )
    if (
        not train.do_train
        or train.resume_from_checkpoint
        or train.do_eval
        or train.do_predict
    ):
        raise ValueError(
            "native PPO supports training only, without resume_from_checkpoint"
        )
    if train.fsdp or train.world_size > 1 and not train.deepspeed:
        raise ValueError("multi-rank native PPO requires DeepSpeed ZeRO-2")
    adapters = getattr(model, "adapter_name_or_path", None)
    if adapters and (len(adapters) > 1 or getattr(ft, "create_new_adapter", False)):
        raise ValueError(
            "native PPO does not support a policy with pre-merged adapters"
        )
    if getattr(train, "push_to_hub", False) or getattr(ft, "plot_loss", False):
        raise ValueError(
            "native PPO supports local policy/critic export and native metrics, not hub push or plot_loss"
        )
    if (
        train.deepspeed
        and getattr(getattr(train, "deepspeed_plugin", None), "zero_stage", None) != 2
    ):
        raise ValueError("native PPO supports only DeepSpeed ZeRO-2")
    if getattr(train.save_strategy, "value", train.save_strategy) != "no":
        raise ValueError(
            "set save_strategy=no; native PPO exports policy+critic at the end, not resumable checkpoints"
        )
    if not model.disable_gradient_checkpointing or train.gradient_checkpointing:
        raise ValueError(
            "set disable_gradient_checkpointing=true and gradient_checkpointing=false for native PPO"
        )
    if data.streaming or data.packing or data.eval_dataset or data.val_size:
        raise ValueError(
            "native PPO requires non-streaming, unpacked text prompts without evaluation"
        )
    if getattr(ft, "loraplus_lr_ratio", None) is not None:
        raise ValueError("unsupported native PPO option: loraplus_lr_ratio")
    if getattr(train, "use_liger_kernel", False):
        raise ValueError("unsupported native PPO option: use_liger_kernel")
    for name in (
        "use_badam",
        "use_galore",
        "use_apollo",
        "use_muon",
        "use_adam_mini",
        "reward_model_quantization_bit",
        "ref_model_quantization_bit",
        "reward_model_adapters",
    ):
        if getattr(ft, name, None):
            raise ValueError(f"unsupported native PPO option: {name}")
    for name in ("quantization_bit", "use_unsloth", "use_kt", "enable_liger_kernel"):
        if getattr(model, name, None):
            raise ValueError(f"unsupported native PPO option: {name}")
    explicit = getattr(ft, "_tma_explicit_ppo_keys", None)
    if explicit is None:
        raise ValueError(
            "cannot determine explicit ppo_target; use LF argument parsing with llamafactory.hparams.training-options enabled"
        )
    if ft.ppo_target != 6.0 or "ppo_target" in explicit:
        raise ValueError(
            "ppo_target is adaptive KL; native PPO uses fixed kl_coef and cannot honor it"
        )
    if ft.ppo_score_norm or ft.ppo_buffer_size != 1:
        raise ValueError(
            "native PPO supports ppo_score_norm=false and ppo_buffer_size=1 only"
        )
    if (
        ft.ppo_whiten_rewards
        and train.per_device_train_batch_size * train.gradient_accumulation_steps < 8
    ):
        raise ValueError(
            "native ppo_whiten_rewards requires at least 8 samples per local minibatch"
        )
    if (
        not gen.do_sample
        or gen.num_beams != 1
        or gen.repetition_penalty != 1.0
        or gen.length_penalty != 1.0
        or gen.temperature <= 0
        or gen.max_new_tokens < 2
        or ft.ppo_epochs < 1
    ):
        raise ValueError(
            "native PPO needs sampling with one beam, positive temperature, no penalties and >=2 new tokens"
        )
    # Both native TRL loops disable top-k/top-p filtering. Check the resolved
    # values so LF's defaults cannot silently change the rollout distribution.
    if gen.top_k != 0 or gen.top_p != 1.0:
        raise ValueError(
            "Native TRL PPO does not support top-k or top-p filtering. "
            "Set top_k: 0 and top_p: 1.0 in the training YAML."
        )


def _config_kwargs(config_class, train, ft, gen, dataset_len):
    # The two argument classes share HF dataclass fields. Pass original values (not
    # to_dict(), which masks tokens and serializes accelerator objects lossily).
    args = {
        f.name: getattr(train, f.name)
        for f in fields(config_class)
        if f.init and hasattr(train, f.name)
    }
    local_batch = train.per_device_train_batch_size * train.gradient_accumulation_steps
    world = int(train.world_size)
    batch = local_batch * world
    if dataset_len < batch:
        raise ValueError(
            f"PPO needs at least one full rollout batch ({batch} prompts); got {dataset_len}"
        )
    episodes = (
        train.max_steps * batch
        if train.max_steps > 0
        else int(train.num_train_epochs * dataset_len)
    )
    if episodes < batch:
        raise ValueError(
            f"PPO needs at least one full rollout batch ({batch} episodes); got {episodes}"
        )
    args.update(
        world_size=world,
        total_episodes=episodes,
        num_mini_batches=1,
        num_ppo_epochs=ft.ppo_epochs,
        num_sample_generations=0,
        local_rollout_forward_batch_size=train.per_device_train_batch_size,
        whiten_rewards=ft.ppo_whiten_rewards,
        response_length=gen.max_new_tokens,
        temperature=gen.temperature,
        stop_token="eos",
        stop_token_id=None,
    )
    return args


@contextmanager
def _during_training(owner, name, replacement):
    """Restore an instance override or return ownership to its descriptor."""
    missing = object()
    previous = vars(owner).get(name, missing)
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        if vars(owner).get(name) is replacement:
            if previous is missing:
                delattr(owner, name)
            else:
                setattr(owner, name, previous)


def _stop_ids(tokenizer, eos, pad):
    """LF PPO stops on tokenizer extras, not every special token (e.g. PAD)."""
    extra = getattr(tokenizer, "additional_special_tokens_ids", None)
    if not extra:  # Transformers 5 renamed the tokenizer field.
        extra = getattr(tokenizer, "extra_special_tokens_ids", None) or ()
    ids = (eos, *extra)
    limit = len(tokenizer) if hasattr(tokenizer, "__len__") else None
    if any(
        type(i) is not int or i < 0 or i == pad or (limit is not None and i >= limit)
        for i in ids
    ):
        raise ValueError("invalid PPO stop token IDs or conflict with PAD")
    return tuple(dict.fromkeys(ids))


def _stop_mask(tokens, stops):
    ends = tokens.eq(stops[0])
    for token in stops[1:]:
        ends.logical_or_(tokens.eq(token))
    return ends


def _normalize_rollout(result, queries, local_batch, pad, stops):
    """Preserve the sampled action and its score; mask only the suffix."""
    import torch

    if isinstance(result, tuple) and len(result) == 2:
        sequences, scores = result
        if (
            isinstance(sequences, torch.Tensor)
            and isinstance(scores, torch.Tensor)
            # TRL uses IDs as gather indices and computes log-softmax or
            # logsumexp on scores. MUSA 2.13 does not support double here.
            and sequences.dtype in (torch.int32, torch.int64)
            and scores.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and sequences.ndim == 2
            and scores.ndim == 3
            and sequences.device == scores.device == queries.device
            and sequences.layout == scores.layout == torch.strided
            and sequences.shape[0] == queries.shape[0] == scores.shape[0] == local_batch
            and sequences.shape[1] - queries.shape[1] == scores.shape[1] > 0
            and scores.shape[2] > 0
        ):
            start = queries.shape[1]
            tokens = sequences[:, start:]
            if len(stops) > 1:
                # Right pad after the first stop in each row. TRL's scalar EOS
                # truncation is then idempotent, including stops at the last token.
                ends = _stop_mask(tokens, stops) | tokens.eq(pad)
                after = ends[:, :-1].cumsum(1) > 0
                sequences = sequences.clone()
                tokens = sequences[:, start:]
                tokens[:, 1:].masked_fill_(after, pad)
                result = (sequences, scores)
            bad = tokens[:, 0].eq(pad).any()
            if local_batch == 1:
                bad = (
                    bad
                    | _stop_mask(tokens[:, 0], stops).any()
                    | (tokens[:, :2].ne(pad).sum() < 2)
                )
            return result, bad
    return result, torch.ones((), dtype=torch.bool, device=queries.device)


def _rollout_config(config, base, stops, pad):
    # HF fills None from the base generation config before global defaults.
    out = copy(config)
    out.do_sample = True
    out.num_beams = out.num_return_sequences = 1
    out.repetition_penalty = 1.0
    out.top_k, out.top_p = 0, 1.0
    if (
        getattr(base, "min_p", None) is not None
        or getattr(out, "min_p", None) is not None
    ):
        out.min_p = 0.0
    out.eos_token_id = list(stops) if len(stops) > 1 else stops[0]
    out.pad_token_id = pad
    return out


@contextmanager
def _preserve_policy_eos(policy, primary):
    # Both TRL constructors write the tokenizer's scalar EOS into the shared
    # policy. Keep trainer.stop_token_id, but undo that write for user callbacks.
    config = policy.generation_config
    original = config.eos_token_id
    try:
        yield
    finally:
        if policy.generation_config is config and config.eos_token_id == primary:
            config.eos_token_id = original


def _check_policy_dropout(policy):
    import torch

    # TRL calls model.train() after this check. Qwen2 passes a numeric
    # probability directly to attention; disabling nn.Dropout does not cover it.
    for name, module in policy.named_modules():
        probability = getattr(module, "attention_dropout", None)
        if isinstance(probability, (int, float)) and probability != 0:
            raise ValueError(
                f"native PPO cannot use {name}.attention_dropout={probability}"
            )
        if isinstance(module, torch.nn.Dropout) and module.p != 0:
            raise ValueError(f"native PPO cannot use active dropout at {name}")


def _rollout_autocast(trainer):
    """Generation bypasses the prepared forward; reuse its native AMP scope."""
    acc = trainer.accelerator
    if not getattr(trainer, "is_deepspeed_enabled", False) and getattr(
        acc, "native_amp", False
    ):
        return acc.autocast
    return nullcontext


def _check_sampling(policy, args, stops, pad, *, queries=None, config=None):
    """Validate the merged training policy, not the base used by callbacks."""
    from transformers import GenerationConfig
    from transformers.generation.logits_process import (
        MinPLogitsWarper,
        TemperatureLogitsWarper,
    )
    from transformers.generation.stopping_criteria import (
        EosTokenCriteria,
        MaxLengthCriteria,
        StoppingCriteriaList,
    )

    temperature = args.temperature + 1e-7
    if config is None:
        config = GenerationConfig(
            max_new_tokens=args.response_length,
            temperature=temperature,
            do_sample=True,
            top_k=0,
            top_p=1.0,
        )
    request = _rollout_config(config, policy.generation_config, stops, pad)
    effective, _ = policy._prepare_generation_config(request)
    if (
        effective.get_generation_mode() != "sample"
        or effective.num_return_sequences != 1
    ):
        raise ValueError("native PPO requires single-beam sampling and one response")
    if (
        effective.temperature != temperature
        or effective.max_new_tokens != args.response_length
    ):
        raise ValueError("unexpected PPO rollout temperature or response length")
    if effective.stop_strings or effective.token_healing:
        raise ValueError("native PPO does not support stop_strings or token_healing")
    # Without a prompt HF warns and *omits* encoder processors, even for
    # decoder-only models. Refuse them before preparing either processor list.
    if effective.encoder_repetition_penalty not in (None, 1.0):
        raise ValueError("native PPO requires neutral encoder_repetition_penalty")
    if effective.encoder_no_repeat_ngram_size not in (None, 0):
        raise ValueError("native PPO requires neutral encoder_no_repeat_ngram_size")
    if effective.max_time is not None:
        raise ValueError("native PPO does not support max_time")

    # At entry validate static defaults. At each batch mirror TRL's real
    # two-dimensional input preparation before any rank can enter generate().
    ids = None
    kwargs = {}
    length = 1
    device = "cpu"
    if queries is not None:
        mask = queries.ne(pad)
        ids = queries.masked_fill(~mask, 0)
        kwargs["attention_mask"] = mask
        length, device = ids.shape[1], ids.device
    policy._prepare_special_tokens(
        effective, kwargs_has_attention_mask=True, device=device
    )
    effective = policy._prepare_generated_length(
        effective,
        has_default_max_length=True,
        has_default_min_length=True,
        model_input_name="input_ids",
        input_ids_length=length,
        inputs_tensor=ids,
    )
    processors = policy._get_logits_processor(
        effective,
        input_ids_seq_length=length,
        encoder_input_ids=ids,
        device=device,
        model_kwargs=kwargs,
    )
    for processor in processors:
        if (
            type(processor) is TemperatureLogitsWarper
            and processor.temperature == temperature
        ):
            continue
        if type(processor) is MinPLogitsWarper and processor.min_p == 0:
            continue
        raise ValueError(
            f"unsupported PPO logits processor: {type(processor).__name__}"
        )
    criteria = policy._get_stopping_criteria(
        generation_config=effective, stopping_criteria=StoppingCriteriaList()
    )
    if len(criteria) != 2 or {type(c) for c in criteria} != {
        MaxLengthCriteria,
        EosTokenCriteria,
    }:
        raise ValueError(
            f"unsupported PPO stopping criteria: {[type(c).__name__ for c in criteria]}"
        )
    if (
        effective.eos_token_id != request.eos_token_id
        or effective.pad_token_id != pad
        # HF passes its prepared EOS tensor directly to EosTokenCriteria.
        # Checking ownership here avoids a device-to-host read per rollout.
        or any(
            type(c) is EosTokenCriteria
            and c.eos_token_id is not effective._eos_token_tensor
            for c in criteria
        )
        or any(
            type(c) is MaxLengthCriteria
            and c.max_length != length + args.response_length
            for c in criteria
        )
    ):
        raise ValueError("unexpected PPO stop IDs or length limit")
    return request


def _stop_aware_reward(original, reward_model, stops, penalty):
    @wraps(original)
    def get_reward(model, query_responses, pad_token_id, context_length):
        result = original(model, query_responses, pad_token_id, context_length)
        if model is not reward_model:
            return result  # Never penalize the critic or prompt tokens.
        logits, scores, lengths = result
        missing = ~_stop_mask(query_responses[:, context_length:], stops).any(dim=1)
        return logits, scores - missing.to(scores.dtype) * penalty, lengths

    return get_reward


def _check_rollout_loop(native):
    """TRL 0.24/0.29: the first range drives updates, not tokens or epochs."""
    import ast
    import inspect
    from textwrap import dedent

    source = ast.parse(dedent(inspect.getsource(native))).body[0]
    if not isinstance(source, ast.FunctionDef):
        raise ValueError("cannot inspect native PPO train")
    loops = [node for node in source.body if isinstance(node, ast.For)]
    if len(loops) != 1 or native.__globals__.get("range", range) is not range:
        raise ValueError("unexpected native PPO outer loop")
    loop = loops[0]
    # Only the outer update iterator may consume the private binding. Check
    # its semantic bound and reject earlier uses before any rank enters train.
    earlier = source.body[: source.body.index(loop)]
    if any(
        isinstance(n, ast.Name) and n.id == "range"
        for stmt in earlier
        for n in ast.walk(stmt)
    ):
        raise ValueError("unexpected range before PPO rollout")
    match loop.iter:
        case ast.Call(
            func=ast.Name(id="range"),
            args=[
                ast.Constant(value=1),
                ast.BinOp(
                    left=ast.Attribute(attr="num_total_batches"),
                    op=ast.Add(),
                    right=ast.Constant(value=1),
                ),
            ],
            keywords=[],
        ):
            if any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "batch_generation"
                for n in ast.walk(loop)
            ):
                return
    raise ValueError("unexpected native PPO rollout range")


def _native_entry(trainer: Any, native_type: type[Any]):
    """Inspect the actual binding without bypassing an override via unwrap."""
    from inspect import signature

    bound = trainer.train
    native = native_type.train
    if (
        not isinstance(bound, MethodType)
        or bound.__self__ is not trainer
        or bound.__func__ is not native
        or not isinstance(native, FunctionType)
        or hasattr(native, "__wrapped__")
        or tuple(signature(native, follow_wrapped=False).parameters) != ("self",)
        or native.__globals__.get("__name__") != native_type.__module__
        or "batch_generation" not in native.__code__.co_names
    ):
        raise ValueError("expected the unmodified native TRL train method")
    batch_generation = native.__globals__.get("batch_generation")
    if not callable(batch_generation):
        raise ValueError("missing native TRL batch_generation")
    try:
        signature(batch_generation).bind(None, None, None, None, None)
    except (TypeError, ValueError) as exc:
        raise ValueError("unexpected native TRL batch_generation signature") from exc
    _check_rollout_loop(native)
    return native, batch_generation


@contextmanager
def _rollout_checks(trainer: Any, native_type: type[Any]):
    """Scope stop and batch checks to native training, never policy.generate."""
    import torch

    acc = trainer.accelerator
    # Preflight is collective once per train(), before any rank can start
    # generating. A rank-local override must not leave peers in collectives.
    error = None
    try:
        native, batch_generation = _native_entry(trainer, native_type)
        tokenizer = trainer.processing_class
        stops = _stop_ids(tokenizer, trainer.stop_token_id, tokenizer.pad_token_id)
        policy = getattr(trainer, "policy_model", None)
        if policy is None:
            policy = trainer.model.policy
        _check_policy_dropout(policy)
        rollout_autocast = _rollout_autocast(trainer)
        _check_sampling(policy, trainer.args, stops, tokenizer.pad_token_id)
        penalty = getattr(trainer.args, "missing_eos_penalty", None)
        adjust = penalty is not None and len(stops) > 1
        if adjust and not callable(native.__globals__.get("get_reward")):
            raise ValueError("missing native TRL get_reward for multi-stop penalty")
    except (
        AttributeError,
        TypeError,
        ValueError,
        OSError,
        SyntaxError,
        RuntimeError,
        ImportError,
    ) as exc:
        error = exc
    failed = error is not None
    if acc.num_processes > 1:
        flag = torch.tensor(int(failed), device=acc.device, dtype=torch.int32)
        failed = bool(acc.reduce(flag, reduction="sum").item())
    if failed:
        reason = str(error) if error is not None else "invalid entry on another rank"
        raise RuntimeError(f"native PPO preflight failed: {reason}") from error

    local_batch = trainer.args.local_batch_size
    backward = acc.backward

    def any_rank(flag):
        if acc.num_processes > 1:
            flag = acc.reduce(flag.to(torch.int32), reduction="sum")
        return bool(flag.item())

    @wraps(batch_generation)
    def checked_batch(
        model,
        queries,
        local_rollout_forward_batch_size,
        pad_token_id,
        generation_config,
    ):
        # One pre-generation reduction per rollout (not per chunk or token).
        # Keep the post-generation validation separate: a bad peer must not
        # enter generation while another rank has already thrown an exception.
        reason = None
        try:
            rollout_config = _check_sampling(
                model,
                trainer.args,
                stops,
                pad_token_id,
                queries=queries,
                config=generation_config,
            )
        except (
            AttributeError,
            TypeError,
            ValueError,
            RuntimeError,
            IndexError,
            ImportError,
        ) as exc:
            reason = exc
        blocked = reason is not None
        if acc.num_processes > 1:
            blocked = any_rank(
                torch.tensor(int(blocked), device=acc.device, dtype=torch.int32)
            )
        if blocked:
            message = (
                str(reason)
                if reason is not None
                else "invalid configuration on another rank"
            )
            raise RuntimeError(f"native PPO generation rejected: {message}") from reason
        with rollout_autocast():
            result = batch_generation(
                model,
                queries,
                local_rollout_forward_batch_size,
                pad_token_id,
                rollout_config,
            )
        result, bad = _normalize_rollout(
            result,
            queries,
            local_batch,
            pad_token_id,
            stops,
        )
        if any_rank(bad):
            raise ValueError(
                "PPO rollout requires a complete batch with int32/int64 token IDs, "
                "FP16/BF16/FP32 scores, nonempty responses and at least two valid "
                "response tokens per rank for advantage whitening"
            )
        return result

    @wraps(backward)
    def checked_backward(loss, **kwargs):
        if any_rank(~torch.isfinite(loss.detach()).all()):
            raise FloatingPointError(
                "nonfinite PPO loss; stopping before backward on all ranks"
            )
        return backward(loss, **kwargs)

    # Bind only the audited first range in this function's private globals.
    # Restore the builtin immediately, including for reversed(range(...)).
    def rollout_range(start, stop):
        namespace["range"] = range
        for update in range(start, stop):
            control = trainer.control
            requested = control.should_training_stop or control.should_epoch_stop
            if acc.num_processes > 1:
                requested = any_rank(
                    torch.tensor(int(requested), device=acc.device, dtype=torch.int32)
                )
            if requested:
                break  # Native train still calls on_train_end and performs cleanup.
            yield update

    namespace = {
        **native.__globals__,
        "batch_generation": checked_batch,
        "range": rollout_range,
    }
    if adjust:
        namespace["get_reward"] = _stop_aware_reward(
            native.__globals__["get_reward"], trainer.reward_model, stops, penalty
        )
    local = FunctionType(
        native.__code__,
        namespace,
        native.__name__,
        native.__defaults__,
        native.__closure__,
    )
    local.__kwdefaults__ = native.__kwdefaults__
    with (
        # Both TRL releases otherwise charge missing_eos_penalty using only
        # tokenizer.eos_token_id. The private reward binding handles it once.
        (
            _during_training(trainer.args, "missing_eos_penalty", None)
            if adjust
            else nullcontext()
        ),
        _during_training(trainer, "train", MethodType(local, trainer)),
        _during_training(acc, "backward", checked_backward),
    ):
        yield


def _train_native(trainer):
    """One TRL rollout contains complete accumulation groups, even at loader EOF."""
    acc, optimizer = trainer.accelerator, trainer.optimizer
    threshold = trainer.args.max_grad_norm
    original = optimizer.step

    state = acc.gradient_state
    opt_state = optimizer.gradient_state
    # Accelerate 1.11 otherwise forces sync on *every* microbatch of the
    # last rollout. Scope the override to this trainer and restore on errors.
    scoped = copy(state)
    scoped.plugin_kwargs = {**state.plugin_kwargs, "sync_with_dataloader": False}

    @wraps(original)
    def step(closure=None):
        if acc.sync_gradients:
            # Must precede AcceleratedOptimizer.step: GradScaler may unscale
            # inside that call, and the raw optimizer can handle AMP itself.
            acc.clip_grad_norm_(
                (p for p in trainer.model.parameters() if p.requires_grad), threshold
            )
        return original(closure)

    try:
        if trainer.args.gradient_accumulation_steps > 1:
            acc.gradient_state = optimizer.gradient_state = scoped
        # ZeRO-2 consumes acc.sync_gradients in backward, not optimizer.step.
        # It needs the same accumulation boundary but owns gradient clipping.
        if not trainer.is_deepspeed_enabled and threshold is not None and threshold > 0:
            with _during_training(optimizer, "step", step):
                return trainer.train()
        return trainer.train()
    finally:
        if acc.gradient_state is scoped:
            acc.gradient_state = state
        if optimizer.gradient_state is scoped:
            optimizer.gradient_state = opt_state


def _wsd_trainer(base: type[Any]) -> type[Any]:
    """Use TRL's rollout count, not the number of inner PPO optimizer steps."""

    class LFWSDScheduler(base):
        def create_scheduler(self, num_training_steps, optimizer=None):
            from llamafactory.train.trainer_utils import create_custom_scheduler

            self.args.lr_scheduler_kwargs = dict(self.args.lr_scheduler_kwargs or {})
            create_custom_scheduler(self.args, num_training_steps, optimizer)
            return super().create_scheduler(num_training_steps, optimizer)

    return LFWSDScheduler


def _prepare_ds(config):
    """Native PPO calls Accelerator(gradient_accumulation_steps=...) without its DS plugin.

    On the validated Accelerate 1.11.0 board the first Accelerator must receive the
    HF-resolved plugin, before PPO constructs its own instance with the shared state.
    Never reset an existing state or change attributes on DDP, DS or Accelerator.
    """
    from accelerate import Accelerator
    from accelerate.state import AcceleratorState

    precision = "bf16" if config.bf16 else "fp16" if config.fp16 else "no"
    if config.deepspeed_plugin is None or config.deepspeed_plugin.zero_stage != 2:
        raise ValueError("native PPO ZeRO-2 requires the HF-resolved DeepSpeed plugin")
    if "_mixed_precision" not in AcceleratorState._shared_state:
        state = Accelerator(
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            mixed_precision=precision,
            deepspeed_plugin=config.deepspeed_plugin,
        ).state
    else:
        state = AcceleratorState()
    plugin = state.deepspeed_plugin
    if (
        plugin is None
        or plugin.zero_stage != 2
        or state.mixed_precision != precision
        or plugin.deepspeed_config != config.deepspeed_plugin.deepspeed_config
    ):
        raise RuntimeError(
            "existing Accelerator state does not match the requested native PPO ZeRO-2 config"
        )


def _check_precision(trainer, requested):
    actual = trainer.accelerator.state.mixed_precision
    if (
        trainer.is_deepspeed_enabled
        or requested not in ("no", "bf16", "fp16")
        or actual != requested
    ):
        raise RuntimeError(
            f"native PPO accelerator precision mismatch: requested={requested}, actual={actual}, deepspeed={trainer.is_deepspeed_enabled}"
        )


def _check_vocab_capacity(model_args, tokenizer):
    if getattr(model_args, "resize_vocab", False):
        from .trl_api import check_vocab_capacity

        check_vocab_capacity(model_args, tokenizer, stage="PPO")


class _PromptCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        for row in features:
            if any(row.get(key) for key in ("images", "videos", "audios")):
                raise ValueError("native PPO supports only text prompts")
        return self.tokenizer.pad(
            [{"input_ids": row["input_ids"]} for row in features],
            padding=True,
            return_tensors="pt",
        )


def run_ppo(
    model_args: "ModelArguments",
    data_args: "DataArguments",
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    generating_args: "GeneratingArguments",
    callbacks: list["TrainerCallback"] | None = None,
):
    _check_options(
        model_args, data_args, training_args, finetuning_args, generating_args
    )
    rm = Path(finetuning_args.reward_model)
    if not (rm / "adapter_config.json").is_file() or not any(
        (rm / f"adapter_model.{suffix}").is_file() for suffix in ("safetensors", "bin")
    ):
        raise ValueError(f"expected local LF reward adapter in {rm}")
    if not (rm / "value_head.safetensors").is_file():
        raise ValueError(f"missing LF value_head.safetensors in {rm}")
    from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
    from llamafactory.hparams import FinetuningArguments
    from llamafactory.model import load_model, load_tokenizer
    from llamafactory.train.trainer_utils import create_ref_model

    from .trl_api import check_implicit_adapter, native_ppo_api

    api = native_ppo_api()
    PPOConfig, PPOTrainer = api.config, api.trainer

    if not training_args.output_dir:
        raise ValueError("native PPO requires an output_dir for policy and critic")
    output = Path(training_args.output_dir)
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    if (
        tokenizer.pad_token_id is None
        or tokenizer.eos_token_id is None
        or tokenizer.pad_token_id == tokenizer.eos_token_id
    ):
        raise ValueError(
            "native PPO requires distinct, defined pad/eos token IDs for endpoint scoring"
        )
    stops = _stop_ids(tokenizer, tokenizer.eos_token_id, tokenizer.pad_token_id)
    if not set(template.get_stop_token_ids(tokenizer)).issubset(stops):
        raise ValueError(
            "LF template needs stop tokens outside the PPO tokenizer stop set"
        )
    _check_vocab_capacity(model_args, tokenizer)
    dataset = get_dataset(
        template, model_args, data_args, training_args, stage="ppo", **tokenizer_module
    )["train_dataset"]
    tokenizer.padding_side = "left"
    config = PPOConfig(
        **_config_kwargs(
            PPOConfig, training_args, finetuning_args, generating_args, len(dataset)
        )
    )
    if not training_args.deepspeed and getattr(config, "mixed_precision", "no") not in (
        "no",
        "bf16",
        "fp16",
    ):
        raise ValueError(f"unsupported native PPO precision: {config.mixed_precision}")
    # Validate and load all model roles before creating the process-global
    # Accelerator state used by native TRL PPO.
    policy = load_model(
        tokenizer, model_args, finetuning_args, is_trainable=True, add_valuehead=False
    )
    if getattr(policy.config, "vision_config", None) is not None:
        raise ValueError("native PPO requires a text-only causal language model")
    if (
        getattr(model_args, "adapter_name_or_path", None)
        and not finetuning_args.ref_model
    ):
        check_implicit_adapter(policy)
    # A bare base for each role: never use the critic/actor's mutable adapter for scoring.
    # In particular, keep reward adapters *unmerged* and apply their PEFT forward hooks.

    base_args = copy(model_args)
    base_args.adapter_name_or_path = None
    # LF validates full PPO together with a full reward model; these arguments
    # load the bare backbone only. Each LoRA is attached separately below.
    base_ft = FinetuningArguments(
        finetuning_type="full",
        stage=finetuning_args.stage,
        reward_model=finetuning_args.reward_model,
        reward_model_type="full",
    )

    def load_base():
        return load_model(
            tokenizer, base_args, base_ft, is_trainable=False, add_valuehead=False
        )

    reward = load_scorer(load_base(), finetuning_args.reward_model)
    critic = load_scorer(load_base(), finetuning_args.reward_model, trainable=True)
    # An explicit reference avoids accessing model.policy through a distributed
    # wrapper for PEFT's disable_adapter() context. It is the frozen base for a
    # single policy adapter, equivalent to disabled policy LoRA (extra model RAM).
    ref = (
        create_ref_model(model_args, finetuning_args, add_valuehead=False)
        if finetuning_args.ref_model
        else load_base()
    )
    ref.requires_grad_(False).eval()
    if training_args.deepspeed:
        _prepare_ds(config)
    elif config.fp16 or config.bf16:
        # Native TRL constructs Accelerator without mixed_precision, unlike HF
        # Trainer. Initialize it just as for ZeRO, not via process environment.
        from accelerate import Accelerator

        Accelerator(
            mixed_precision="fp16" if config.fp16 else "bf16",
            gradient_accumulation_steps=config.gradient_accumulation_steps,
        )
    log.warning(
        "Using native TRL %s PPO: fixed kl_coef=%s (not adaptive KL), top_k=0, top_p=1, "
        "tokenizer stop IDs=%s, global rollout batch=%d, episodes=%d",
        api.version,
        config.kl_coef,
        stops,
        config.world_size
        * config.gradient_accumulation_steps
        * config.per_device_train_batch_size,
        config.total_episodes,
    )
    if getattr(config, "lr_scheduler_type", None) == "warmup_stable_decay":
        PPOTrainer = _wsd_trainer(PPOTrainer)
    with _preserve_policy_eos(policy, tokenizer.eos_token_id):
        trainer = PPOTrainer(
            args=config,
            processing_class=tokenizer,
            model=policy,
            ref_model=ref,
            reward_model=reward,
            value_model=critic,
            train_dataset=dataset,
            data_collator=_PromptCollator(tokenizer),
            eval_dataset=dataset.select([]),
            callbacks=callbacks,
        )
    if not training_args.deepspeed:
        _check_precision(trainer, config.mixed_precision)
    if (
        not training_args.deepspeed
        and config.fp16
        and (
            trainer.accelerator.scaler is None
            or not trainer.accelerator.scaler.is_enabled()
        )
    ):
        raise RuntimeError("native FP16 PPO requires an active gradient scaler")
    if training_args.deepspeed and (
        not trainer.is_deepspeed_enabled
        or getattr(trainer.accelerator.state.deepspeed_plugin, "zero_stage", None) != 2
    ):
        raise RuntimeError(
            "requested ZeRO-2 but native PPO Accelerator did not select that engine"
        )
    log.warning(
        "LF native PPO worker: trainer=%s.%s rank=%d world=%d device=%s zero_stage=%s",
        type(trainer).__module__,
        type(trainer).__name__,
        trainer.accelerator.process_index,
        trainer.accelerator.num_processes,
        trainer.accelerator.device,
        (
            trainer.accelerator.state.deepspeed_plugin.zero_stage
            if trainer.is_deepspeed_enabled
            else None
        ),
    )
    accelerator = trainer.accelerator
    wrapped = accelerator.unwrap_model(trainer.model)
    expected = accelerator.device
    if expected.type == "musa" and expected.index is None:
        # A single-process Accelerator reports 'musa', but parameters have
        # an explicit index. Resolve the current device before comparing.
        import torch

        expected = torch.device("musa", torch.musa.current_device())
    for name in ("policy", "value_model"):
        role = getattr(wrapped, name, None)
        if role is None or not any(p.requires_grad for p in role.parameters()):
            raise RuntimeError(f"native PPO requires a trainable {name}")
        if next(role.parameters()).device != expected:
            raise RuntimeError(f"native PPO {name} is not on the selected device")
    # DeepSpeedEngine.training is not the wrapped module's evaluation state.
    # Check the models TRL actually scores, not the container's flag.
    for name in ("ref_model", "reward_model"):
        container = getattr(trainer, name, None)
        if container is None:
            raise RuntimeError(f"native PPO requires {name}")
        role = accelerator.unwrap_model(container)
        if role.training or any(p.requires_grad for p in role.parameters()):
            raise RuntimeError(f"native PPO requires a frozen evaluation-only {name}")
        if next(role.parameters()).device != expected:
            raise RuntimeError(f"native PPO {name} is not on the selected device")
    with _rollout_checks(trainer, api.trainer):
        _train_native(trainer)
    # Native save_model handles policy inference only and routes through HF Trainer
    # internals. On the supported ZeRO-2 board weights are replicated, so use the
    # actual unwrapped *post-training* policy/critic without gathering optimizer shards.
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        wrapped = accelerator.unwrap_model(trainer.model)
        wrapped.policy.save_pretrained(str(output), safe_serialization=True)
        tokenizer.save_pretrained(str(output))
        save_critic(wrapped.value_model, output / "critic")
        trainer.save_state()
    accelerator.wait_for_everyone()
