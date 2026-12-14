"""Contracts for the local/native LF PPO bridge (CPU; no MUSA initialization required)."""

from dataclasses import dataclass
from types import SimpleNamespace as NS

import pytest

from training_musa_adaptor.integrations.llamafactory.ppo import (
    _check_options,
    _config_kwargs,
    _prepare_ds,
    _PromptCollator,
)
from training_musa_adaptor.integrations.llamafactory.scorer import (
    build_scorer,
    load_scorer,
    save_critic,
)


def opts():
    model = NS(disable_gradient_checkpointing=True)
    data = NS(streaming=False, packing=False, eval_dataset=None, val_size=0)
    train = NS(
        do_train=True,
        do_eval=False,
        do_predict=False,
        resume_from_checkpoint=None,
        world_size=1,
        deepspeed=None,
        fsdp=[],
        save_strategy="no",
        gradient_checkpointing=False,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=3,
        max_steps=7,
        num_train_epochs=2,
    )
    ft = NS(
        finetuning_type="lora",
        reward_model_type="lora",
        reward_model="rm",
        ppo_target=6.0,
        _tma_explicit_ppo_keys=frozenset({"stage"}),
        ppo_score_norm=False,
        ppo_buffer_size=1,
        ppo_whiten_rewards=False,
        ppo_epochs=2,
    )
    gen = NS(
        temperature=0.9,
        do_sample=True,
        num_beams=1,
        repetition_penalty=1.0,
        length_penalty=1.0,
        max_new_tokens=16,
        top_k=0,
        top_p=1.0,
    )
    return model, data, train, ft, gen


@pytest.mark.parametrize(
    "idx,key,val,error",
    [
        (3, "_tma_explicit_ppo_keys", {"ppo_target"}, "adaptive KL"),
        (3, "ppo_target", 3.0, "adaptive KL"),
        (3, "ppo_buffer_size", 2, "ppo_buffer_size"),
        (3, "ppo_score_norm", True, "ppo_score_norm"),
        (3, "reward_model_type", "api", "reward_model_type"),
        (3, "ppo_whiten_rewards", True, "8 samples"),
        (2, "world_size", 2, "multi-rank"),
        (2, "resume_from_checkpoint", "ckpt", "resume_from_checkpoint"),
        (2, "save_strategy", "steps", "save_strategy"),
        (1, "packing", True, "unpacked"),
        (4, "num_beams", 2, "sampling"),
        (0, "quantization_bit", 4, "quantization_bit"),
        (0, "enable_liger_kernel", True, "enable_liger_kernel"),
        (2, "use_liger_kernel", True, "use_liger_kernel"),
    ],
)
def test_unsupported_before_model_load(idx, key, val, error):
    args = opts()
    setattr(args[idx], key, val)
    with pytest.raises(ValueError, match=error):
        _check_options(*args)


@pytest.mark.parametrize(
    "provided",
    [
        {},
        {"top_k": 50, "top_p": 0.7},
        {"top_k": 0},
        {"top_p": 1.0},
        {"top_k": 10, "top_p": 0.9},
    ],
)
def test_ppo_rejects_sampling_filters_even_when_inherited_from_lf(provided):
    model, data, train, ft, gen = opts()
    # LF 0.9.5 fills in each omitted field before dispatching to the workflow.
    gen.top_k = provided.get("top_k", 50)
    gen.top_p = provided.get("top_p", 0.7)
    ft._tma_explicit_ppo_keys = frozenset(provided)
    with pytest.raises(ValueError, match=r"top_k: 0.*top_p: 1\.0"):
        _check_options(model, data, train, ft, gen)


def test_batches_max_steps_and_native_fixed_kl():
    @dataclass
    class Config:
        world_size: int = 0
        max_steps: int = 0
        gradient_accumulation_steps: int = 1

    model, data, train, ft, gen = opts()
    _check_options(model, data, train, ft, gen)
    train.world_size = 8
    train.deepspeed = "ds2.json"
    train.deepspeed_plugin = NS(zero_stage=2)
    _check_options(model, data, train, ft, gen)
    kwargs = _config_kwargs(Config, train, ft, gen, 100)
    assert kwargs["total_episodes"] == 7 * 2 * 3 * 8
    assert kwargs["world_size"] == 8 and kwargs["gradient_accumulation_steps"] == 3
    assert kwargs["num_ppo_epochs"] == 2 and kwargs["response_length"] == 16
    assert (
        kwargs["num_mini_batches"] == 1
        and "kl_coef" not in kwargs
        and "target" not in kwargs
    )
    with pytest.raises(ValueError, match="full rollout batch"):
        _config_kwargs(Config, train, ft, gen, 47)
    train.deepspeed_plugin.zero_stage = 3
    with pytest.raises(ValueError, match="only DeepSpeed ZeRO-2"):
        _check_options(model, data, train, ft, gen)


def test_ds_accelerator_preparation_requires_exact_existing_configuration(monkeypatch):
    import sys
    from types import ModuleType

    plugin = NS(zero_stage=2, deepspeed_config={"zero_optimization": {"stage": 2}})
    config = NS(
        bf16=True, fp16=False, gradient_accumulation_steps=3, deepspeed_plugin=plugin
    )
    state = NS(mixed_precision="bf16", deepspeed_plugin=plugin)
    calls = []

    def accelerator(**kwargs):
        calls.append(kwargs)
        return NS(state=state)

    def accelerator_state():
        return state

    accelerator_state._shared_state = {}
    pkg, st = ModuleType("accelerate"), ModuleType("accelerate.state")
    pkg.Accelerator, st.AcceleratorState = accelerator, accelerator_state
    monkeypatch.setitem(sys.modules, "accelerate", pkg)
    monkeypatch.setitem(sys.modules, "accelerate.state", st)
    _prepare_ds(config)
    assert calls == [
        dict(
            gradient_accumulation_steps=3,
            mixed_precision="bf16",
            deepspeed_plugin=plugin,
        )
    ]
    accelerator_state._shared_state["_mixed_precision"] = "no"
    _prepare_ds(config)
    assert len(calls) == 1
    state.mixed_precision = "fp16"
    with pytest.raises(RuntimeError, match="does not match"):
        _prepare_ds(config)
    assert len(calls) == 1


def test_collator_does_not_leak_supervised_labels_or_drop_multimodal_inputs():
    collator = _PromptCollator(NS(pad=lambda rows, padding, return_tensors: rows))
    assert collator([{"input_ids": [1, 2], "labels": [3], "images": None}]) == [
        {"input_ids": [1, 2]}
    ]
    with pytest.raises(ValueError, match="text prompts"):
        collator([{"input_ids": [1], "images": ["image.jpg"]}])


def test_score_dtype_adapter_gradient_and_independent_reward():
    import torch
    from torch import nn

    class Backbone(nn.Module):
        config = NS(hidden_size=2)

        def __init__(self):
            super().__init__()
            self.adapter = nn.Parameter(torch.tensor([2.0, -1.0]))

        def forward(self, values):
            return values * self.adapter

    head = {
        "v_head.summary.weight": torch.tensor([[1.0, 2.0]]),
        "v_head.summary.bias": torch.tensor([0.5]),
    }
    reward = build_scorer(Backbone(), head, trainable=False)
    critic = build_scorer(Backbone(), head, trainable=True)
    inputs = torch.tensor([[[1.0, 3.0], [-1.0, -3.0]]])
    target = torch.tensor([[[-3.5], [4.5]]])
    torch.testing.assert_close(reward.score(reward.backbone(inputs).half()), target)
    assert not reward.training and not any(p.requires_grad for p in reward.parameters())
    opt = torch.optim.SGD(critic.parameters(), lr=0.1)
    critic.score(critic.backbone(inputs)).square().mean().backward()
    for p in critic.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    opt.step()
    assert not torch.equal(critic.score(critic.backbone(inputs)), target)
    torch.testing.assert_close(reward.score(reward.backbone(inputs)), target)
    with pytest.raises(ValueError, match="hidden_size"):
        build_scorer(
            Backbone(),
            {**head, "v_head.summary.weight": torch.ones(2, 2)},
            trainable=False,
        )


def _native_stack():
    import importlib.metadata

    from packaging.version import Version

    try:
        trl = Version(importlib.metadata.version("trl")).public
        tf = Version(importlib.metadata.version("transformers")).public
    except importlib.metadata.PackageNotFoundError as error:
        pytest.skip(f"native CPU integration requires TRL and Transformers: {error}")
    if tf not in {
        "0.24.0": {"5.6.0", "5.16.1"},
        "0.29.1": {"5.16.1", "5.17.0", "5.18.0", "5.19.0"},
    }.get(trl, set()):
        pytest.skip(f"unaudited TRL {trl} / Transformers {tf} combination")
    from training_musa_adaptor.integrations.llamafactory.trl_api import native_ppo_api

    return native_ppo_api()


def test_native_rm_fixed_input_and_critic_save_reload(tmp_path):
    # Real CPU integration uses only an in-memory tiny Qwen2 and local adapter/head.
    from packaging.version import Version

    api = _native_stack()
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from safetensors.torch import save_file
    from transformers import Qwen2Config, Qwen2ForCausalLM

    AutoModelForCausalLMWithValueHead, get_reward = api.value_head, api.get_reward
    prefix = (
        "trl.experimental.ppo"
        if Version(api.version).public == "0.29.1"
        else "trl.trainer"
    )
    assert api.trainer.__module__.startswith(prefix + ".")

    cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        pad_token_id=0,
        eos_token_id=1,
    )

    def base():
        torch.manual_seed(811)
        return Qwen2ForCausalLM(cfg)

    rm_dir = tmp_path / "rm"
    rm = get_peft_model(
        base(),
        LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4, target_modules=["v_proj"]),
    )
    with torch.no_grad():
        next(p for n, p in rm.named_parameters() if "lora_B" in n).fill_(0.3)
    rm.save_pretrained(rm_dir)
    head = {
        "v_head.summary.weight": torch.linspace(-1, 1, 16)[None],
        "v_head.summary.bias": torch.tensor([0.5]),
    }
    save_file(head, str(rm_dir / "value_head.safetensors"))
    rm = AutoModelForCausalLMWithValueHead.from_pretrained(
        PeftModel.from_pretrained(base(), rm_dir)
    ).eval()
    rm.v_head.summary.load_state_dict(
        {"weight": head["v_head.summary.weight"], "bias": head["v_head.summary.bias"]}
    )
    scorer = load_scorer(base(), rm_dir)
    critic = load_scorer(base(), rm_dir, trainable=True)
    batch = torch.tensor([[0, 2, 3, 4, 1, 0], [2, 3, 4, 5, 6, 1]])
    import runpy
    from pathlib import Path

    compare_fixed_rewards = runpy.run_path(
        str(
            Path(__file__).resolve().parents[1]
            / "scripts/llamafactory/forward_check.py"
        )
    )["compare_fixed_rewards"]
    scores, _ = compare_fixed_rewards(scorer, rm, batch, 0, 3, rtol=1e-6, atol=1e-6)
    critic_initial = get_reward(critic, batch, 0, 3)[1]
    torch.testing.assert_close(critic_initial, scores)
    # The optimizer deliberately owns only the critic; an independently loaded policy
    # and reference serve as negative controls for the sampled-parameter receipt.
    import json

    policy = PeftModel.from_pretrained(base(), rm_dir, is_trainable=True)
    ref = base().requires_grad_(False).eval()
    # Only the opt-in validation executable performs sampled parameter auditing.
    import importlib.util

    path = (
        Path(__file__).resolve().parents[1] / "scripts/llamafactory/ppo_audit_worker.py"
    )
    spec = importlib.util.spec_from_file_location("ppo_audit_worker", path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    models = (policy, critic, scorer, ref)
    initial = audit._witnesses(*models)
    opt = torch.optim.AdamW(
        [p for p in critic.parameters() if p.requires_grad], lr=0.05
    )
    critic_initial.square().sum().backward()
    assert critic.summary.weight.grad.abs().sum() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for n, p in critic.named_parameters()
        if "lora_" in n
    )
    opt.step()
    expected = get_reward(critic.eval(), batch, 0, 3)[1].detach()
    assert not torch.equal(expected, scores)
    save_critic(critic, tmp_path / "critic")
    audit._record_deltas(initial, audit._witnesses(*models), tmp_path)
    receipt = json.loads((tmp_path / "ppo_parameter_witnesses.json").read_text())[
        "samples"
    ]
    for name in ("critic_lora", "critic_head"):
        assert receipt[name]["max_abs_delta"] > 0
    for name in ("reference", "reward_head", "reward_lora", "policy_lora"):
        assert receipt[name]["max_abs_delta"] == 0
    reloaded = load_scorer(base(), tmp_path / "critic")
    torch.testing.assert_close(get_reward(reloaded, batch, 0, 3)[1], expected)


def test_unsupported_custom_optimizers_are_rejected_before_model_load():
    for name in ("use_muon", "use_adam_mini", "use_badam", "use_galore", "use_apollo"):
        args = opts()
        setattr(args[3], name, True)
        with pytest.raises(ValueError, match=f"unsupported native PPO option: {name}"):
            _check_options(*args)


def test_explicit_loraplus_ratio_is_not_an_omitted_option():
    args = opts()
    args[3].loraplus_lr_ratio = None
    _check_options(*args)
    for ratio in (0.0, 16.0):
        args[3].loraplus_lr_ratio = ratio
        with pytest.raises(ValueError, match="loraplus_lr_ratio"):
            _check_options(*args)


def test_fractional_epochs_must_cover_one_complete_rollout_batch():
    @dataclass
    class Config:
        world_size: int = 1
        max_steps: int = 0
        gradient_accumulation_steps: int = 1

    model, data, train, ft, gen = opts()
    train.max_steps = -1
    train.per_device_train_batch_size = 16
    train.gradient_accumulation_steps = 1
    for epochs in (0.1, 15.9 / 64):
        train.num_train_epochs = epochs
        with pytest.raises(ValueError, match="full rollout batch"):
            _config_kwargs(Config, train, ft, gen, 64)
    train.num_train_epochs = 0.25
    assert _config_kwargs(Config, train, ft, gen, 64)["total_episodes"] == 16
    train.world_size = 2
    with pytest.raises(ValueError, match="full rollout batch"):
        _config_kwargs(Config, train, ft, gen, 64)
    train.max_steps = 2
    assert _config_kwargs(Config, train, ft, gen, 64)["total_episodes"] == 64


def test_scorer_is_a_module_level_picklable_class():
    import pickle

    import torch
    from torch import nn

    backbone = nn.Linear(2, 2)
    backbone.config = NS(hidden_size=2)
    scorer = build_scorer(
        backbone,
        {
            "v_head.summary.weight": torch.ones(1, 2),
            "v_head.summary.bias": torch.zeros(1),
        },
        trainable=False,
    )
    restored = pickle.loads(pickle.dumps(scorer))
    assert type(restored).__module__.endswith(".scorer")
    assert type(restored).__name__ == "Scorer"
    torch.testing.assert_close(
        restored.score(torch.ones(1, 2, dtype=torch.float64)), torch.tensor([[2.0]])
    )


def test_ppo_validation_precedes_deepspeed_and_reentry(monkeypatch, tmp_path):
    import sys
    from unittest.mock import Mock

    import torch

    from training_musa_adaptor.integrations.llamafactory import ppo, trl_api

    args = opts()
    model, data, train, ft, gen = args
    ft.stage = "ppo"
    ft.ref_model = None
    ft.reward_model = str(tmp_path / "rm")
    with pytest.raises(ValueError, match="reward adapter"):
        ppo.run_ppo(*args)
    (tmp_path / "rm").mkdir()
    (tmp_path / "rm/adapter_config.json").write_text("{}")
    (tmp_path / "rm/adapter_model.safetensors").touch()
    with pytest.raises(ValueError, match="value_head.safetensors"):
        ppo.run_ppo(*args)
    (tmp_path / "rm/value_head.safetensors").touch()
    train.output_dir = str(tmp_path)
    train.deepspeed = "zero2.json"
    train.deepspeed_plugin = None
    with pytest.raises(ValueError, match="ZeRO-2"):
        _check_options(*args)
    train.deepspeed_plugin = NS(zero_stage=2)
    tokenizer = NS(pad_token_id=0, eos_token_id=1)
    template = NS(get_stop_token_ids=lambda _: [1])

    class Dataset(list):
        def select(self, indices):
            return []

    monkeypatch.setitem(
        sys.modules,
        "llamafactory.data",
        NS(
            get_dataset=lambda *a, **kw: {"train_dataset": Dataset(range(30))},
            get_template_and_fix_tokenizer=lambda *a: template,
        ),
    )
    monkeypatch.setitem(sys.modules, "llamafactory.hparams", NS(FinetuningArguments=NS))
    monkeypatch.setitem(
        sys.modules, "llamafactory.train.trainer_utils", NS(create_ref_model=Mock())
    )
    policy = torch.nn.Linear(2, 2)
    policy.config = NS(vision_config=object())
    policy.generation_config = NS(eos_token_id=[1, 7])

    def load(tok, base, settings, is_trainable, add_valuehead):
        assert settings.stage == "ppo"
        return policy if is_trainable else torch.nn.Linear(2, 2)

    monkeypatch.setitem(
        sys.modules,
        "llamafactory.model",
        NS(load_model=load, load_tokenizer=lambda _: {"tokenizer": tokenizer}),
    )
    config = NS(
        kl_coef=0.1,
        world_size=1,
        gradient_accumulation_steps=1,
        per_device_train_batch_size=2,
        total_episodes=2,
    )
    monkeypatch.setattr(ppo, "_config_kwargs", lambda *a: vars(config))
    prepared = Mock()
    monkeypatch.setattr(ppo, "_prepare_ds", prepared)
    trainer = Mock()
    trainer.accelerator = NS(
        process_index=0,
        num_processes=1,
        device=torch.device("cpu"),
        state=NS(deepspeed_plugin=train.deepspeed_plugin),
        unwrap_model=lambda x: x,
    )
    trainer.model = NS(policy=policy)
    make_trainer = Mock(return_value=trainer)
    monkeypatch.setattr(
        trl_api,
        "native_ppo_api",
        lambda: NS(config=NS, trainer=make_trainer, version="test"),
    )
    with pytest.raises(ValueError, match="text-only"):
        ppo.run_ppo(*args)
    policy.config.vision_config = None
    monkeypatch.setattr(ppo, "load_scorer", Mock(side_effect=ValueError("bad reward")))
    with pytest.raises(ValueError, match="bad reward"):
        ppo.run_ppo(*args)
    prepared.assert_not_called()
    make_trainer.assert_not_called()
    monkeypatch.setattr(ppo, "load_scorer", lambda base, *a, **kw: base)
    with pytest.raises(RuntimeError, match="value_model"):
        ppo.run_ppo(*args)
    prepared.assert_called_once()
    trainer.train.assert_not_called()
    ref = make_trainer.call_args.kwargs["ref_model"]
    assert not ref.training and not any(p.requires_grad for p in ref.parameters())

    trainer.model.value_model = torch.nn.Linear(2, 2)
    trainer.ref_model = NS(training=True, module=ref)
    trainer.reward_model = NS(training=True, module=torch.nn.Linear(2, 2))
    trainer.accelerator.unwrap_model = lambda x: getattr(x, "module", x)
    with pytest.raises(RuntimeError, match="frozen evaluation-only reward_model"):
        ppo.run_ppo(*args)
    trainer.train.assert_not_called()
    trainer.reward_model.module.requires_grad_(False).eval()
    trainer.accelerator.is_main_process = False
    trainer.accelerator.backward = Mock()
    trainer.accelerator.gradient_state = NS(plugin_kwargs={})
    trainer.args.gradient_accumulation_steps = 1
    trainer.optimizer.gradient_state = trainer.accelerator.gradient_state
    from contextlib import nullcontext

    monkeypatch.setattr(ppo, "_rollout_checks", lambda *args: nullcontext())
    trainer.accelerator.wait_for_everyone = Mock()
    ppo.run_ppo(*args)
    trainer.train.assert_called_once_with()


@pytest.mark.parametrize("threshold", [0.1, 0.0, -1.0])
def test_rollout_step_owns_clipping_only_at_updates(threshold):
    import torch

    from training_musa_adaptor.integrations.llamafactory.ppo import _train_native

    model = torch.nn.Linear(1, 1)
    state = NS(plugin_kwargs={"other": True})
    acc = NS(sync_gradients=False, gradient_state=state)
    events = []

    class Optimizer:
        def step(self, closure=None):
            if acc.sync_gradients:
                events.append("update")
            return closure

    optimizer = Optimizer()
    optimizer.gradient_state = state

    def clip(params, limit):
        assert list(params) == list(model.parameters()) and limit == threshold
        events.append("clip")

    def train():
        assert acc.gradient_state.plugin_kwargs["sync_with_dataloader"] is False
        assert (
            acc.gradient_state is optimizer.gradient_state
            and acc.gradient_state is not state
        )
        assert state.plugin_kwargs == {"other": True}
        for i in range(4):
            acc.sync_gradients = i % 2 == 1
            assert optimizer.step(closure=i) == i
        raise RuntimeError("end probe")

    acc.clip_grad_norm_ = clip
    args = NS(max_grad_norm=threshold, gradient_accumulation_steps=2)
    trainer = NS(
        accelerator=acc,
        optimizer=optimizer,
        args=args,
        model=model,
        is_deepspeed_enabled=False,
        train=train,
    )
    with pytest.raises(RuntimeError, match="end probe"):
        _train_native(trainer)
    assert events == (["clip", "update"] if threshold > 0 else ["update"]) * 2
    assert state.plugin_kwargs == {"other": True}
    assert "step" not in vars(optimizer)
    assert acc.gradient_state is state is optimizer.gradient_state


def test_ppo_rejects_fp8_before_loading():
    args = opts()
    args[2].fp8 = True
    with pytest.raises(ValueError, match="FP8"):
        _check_options(*args)


@pytest.mark.parametrize("ds", [False, True])
def test_accumulation_owned_by_accelerator_including_zero2(ds):
    from training_musa_adaptor.integrations.llamafactory.ppo import _train_native

    shared = NS(plugin_kwargs={"num_steps": 2})
    acc = NS(gradient_state=shared)
    opt = NS(gradient_state=shared, step=lambda: None)
    original = opt.step

    def run():
        assert not acc.gradient_state.plugin_kwargs.get("sync_with_dataloader", True)
        assert shared.plugin_kwargs == {"num_steps": 2}
        assert (opt.step is original) is ds
        raise ValueError("interrupted")

    trainer = NS(
        train=run,
        accelerator=acc,
        optimizer=opt,
        is_deepspeed_enabled=ds,
        args=NS(gradient_accumulation_steps=2, max_grad_norm=0.1),
    )
    with pytest.raises(ValueError, match="interrupted"):
        _train_native(trainer)
    assert acc.gradient_state is shared is opt.gradient_state and opt.step is original


@pytest.fixture
def hf_sampling(monkeypatch):
    """Stand in only for HF's processor construction, not the rollout contract."""
    import sys
    from types import ModuleType

    class GenerationConfig(NS):
        stop_strings = None
        token_healing = False
        max_time = None
        encoder_repetition_penalty = 1.0
        encoder_no_repeat_ngram_size = 0

        def get_generation_mode(self):
            return "sample"

    tf = ModuleType("transformers")
    tf.GenerationConfig = GenerationConfig
    criteria = ModuleType("transformers.generation.stopping_criteria")
    criteria.StoppingCriteriaList = list
    criteria.MaxLengthCriteria = type("MaxLengthCriteria", (NS,), {})
    criteria.EosTokenCriteria = type("EosTokenCriteria", (NS,), {})
    monkeypatch.setitem(sys.modules, criteria.__name__, criteria)
    processors = ModuleType("transformers.generation.logits_process")
    processors.TemperatureLogitsWarper = type("TemperatureLogitsWarper", (), {})
    processors.MinPLogitsWarper = type("MinPLogitsWarper", (), {})
    monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.setitem(sys.modules, processors.__name__, processors)


def _native_probe(output, reduce, loss=0.3):
    """A trainer with a real method/global lookup and the native call signature."""
    from types import FunctionType

    import torch

    def batch(
        model,
        queries,
        local_rollout_forward_batch_size,
        pad_token_id,
        generation_config,
    ):
        return output

    def train(self):
        args = self.args
        self.callback()
        result = None
        for update in range(1, args.num_total_batches + 1):
            # Even identical inner ranges must remain native and reversible.
            self.inner.append(range(1, args.num_total_batches + 1))
            self.reverse.append(list(reversed(range(2))))
            result = batch_generation(  # noqa: F821
                self.policy, self.queries, 1, 0, self.config
            )
            self.accelerator.backward(self.loss, retain_graph=True)
            self.step_end(update)
        self.finished += 1
        return result

    native = FunctionType(
        train.__code__, {"batch_generation": batch, "__name__": __name__}, "train"
    )
    cls = type("PPOTrainer", (), {"train": native})
    from training_musa_adaptor.integrations.llamafactory.ppo import _wsd_trainer

    t = _wsd_trainer(cls)()
    t.args = NS(local_batch_size=1, num_total_batches=1)
    from transformers import GenerationConfig
    from transformers.generation.stopping_criteria import (
        EosTokenCriteria,
        MaxLengthCriteria,
    )

    t.config = GenerationConfig(
        repetition_penalty=None, temperature=0.75 + 1e-7, max_new_tokens=4
    )
    t.control = NS(should_training_stop=False, should_epoch_stop=False)
    t.inner, t.reverse = [], []
    t.step_end = lambda update: None
    t.finished = 0
    t.processing_class = NS(pad_token_id=0)
    t.stop_token_id = 2
    t.loss = torch.tensor(loss)
    t.queries = torch.tensor([[0, 2, 4]])
    t.policy = NS(
        generate=lambda *a, **kw: NS(sequences=torch.zeros(5, 7)),
        generation_config=NS(),
    )

    def merge(g):
        from copy import copy

        effective = copy(g)
        for k, v in vars(t.policy.generation_config).items():
            if k not in vars(g):
                setattr(effective, k, v)
        return effective, {}

    t.policy._prepare_generation_config = merge

    def lengths(g, **kw):
        g.max_length = g.max_new_tokens + kw["input_ids_length"]
        return g

    t.policy._prepare_generated_length = lengths
    t.policy._get_stopping_criteria = lambda generation_config, stopping_criteria: [
        MaxLengthCriteria(max_length=generation_config.max_length),
        EosTokenCriteria(eos_token_id=generation_config._eos_token_tensor),
    ]
    t.policy.named_modules = lambda: []
    t.policy._prepare_special_tokens = lambda config, **kw: setattr(
        config, "_eos_token_tensor", torch.as_tensor(config.eos_token_id)
    )
    t.policy._get_logits_processor = lambda *a, **kw: []
    t.policy_model = t.policy
    t.args.response_length = 4
    t.args.temperature = 0.75
    t.calls = []
    t.callback = lambda: None
    t.accelerator = NS(
        num_processes=2 if reduce is not None else 1,
        device=torch.device("cpu"),
        reduce=reduce,
        backward=lambda loss, **kw: t.calls.append(kw),
    )
    return cls, t


@pytest.mark.parametrize(
    "responses,valid",
    [
        ([[2]], False),
        ([[2, 17]], False),
        ([[4, 0, 5]], False),
        ([[0, 17], [4, 5]], False),
        ([[2], [2]], True),
        ([[4, 2, 0]], True),
        ([[2, 0], [17, 3]], True),
        ([[]], False),
    ],
)
def test_check_complete_rollout_before_whitening(responses, valid, hf_sampling):
    import torch

    from training_musa_adaptor.integrations.llamafactory.ppo import _rollout_checks

    flags = []

    def reduce(x, reduction):
        assert reduction == "sum" and x.ndim == 0 and x.dtype == torch.int32
        flags.append(x.item())
        return x

    rows = len(responses)
    output = (
        torch.tensor([[0, 2, 4, *row] for row in responses]),
        torch.zeros(rows, len(responses[0]), 32),
    )
    cls, t = _native_probe(output, reduce)
    t.queries = t.queries.repeat(rows, 1)
    t.args.local_batch_size = rows
    orig = t.policy.generate
    back = t.accelerator.backward
    bound = t.train

    def preview():
        assert t.policy.generate is orig and flags == [0]
        for positional in (False, True):
            args, kw = (
                ((t.queries,), {}) if positional else ((), dict(input_ids=t.queries))
            )
            t.policy.generate(
                *args, **kw, output_scores=True, return_dict_in_generate=True
            )
        assert flags == [0]

    t.callback = preview

    def one():
        with _rollout_checks(t, cls):
            assert t.train() is output

    if valid:
        one()
    else:
        with pytest.raises(ValueError, match="rollout"):
            one()
    assert flags == ([0, 0, 0, 0, 0] if valid else [0, 0, 0, 1])
    assert t.calls == ([{"retain_graph": True}] if valid else [])
    assert (
        t.train == bound
        and t.policy.generate is orig
        and t.accelerator.backward is back
    )
    assert "train" not in vars(t)


@pytest.mark.parametrize(
    "bad", [None, (), (None, None), "bad_rows", "bad_logits", "remote", "loss"]
)
def test_rollout_collective_before_local_failure(bad, hf_sampling):
    import torch

    from training_musa_adaptor.integrations.llamafactory.ppo import _rollout_checks

    flags = []

    def reduce(x, reduction):
        flags.append(x.item())
        return x + int(bad == "remote" and len(flags) == 4)

    if isinstance(bad, str):
        output = (
            torch.tensor([[0, 2, 4, 7, 8]]).repeat(2 if bad == "bad_rows" else 1, 1),
            torch.zeros(1, 1 if bad == "bad_logits" else 2, 32),
        )
    else:
        output = bad
    cls, t = _native_probe(output, reduce, float("nan") if bad == "loss" else 1.0)
    with pytest.raises(FloatingPointError if bad == "loss" else ValueError):
        with _rollout_checks(t, cls):
            t.train()
    assert flags == (
        [0, 0, 0, 0, 1]
        if bad == "loss"
        else [0, 0, 0, 0] if bad == "remote" else [0, 0, 0, 1]
    )
    assert not t.calls


@pytest.mark.parametrize(
    "override",
    ["instance", "subclass", "wrapped_base", "wrong_owner", "changed_batch_api"],
)
def test_refuse_non_native_train_without_unwrapping(override, hf_sampling):
    from functools import wraps

    from training_musa_adaptor.integrations.llamafactory.ppo import _rollout_checks

    cls, t = _native_probe(None, None)

    @wraps(cls.train)
    def other(self):
        pytest.fail("must not run")

    if override == "changed_batch_api":
        cls.train.__globals__["batch_generation"] = lambda queries: None
    elif override == "subclass":
        type(t).train = other
    elif override == "wrapped_base":
        cls.train = other
    elif override == "wrong_owner":
        t.train = cls().train
    else:
        t.train = other.__get__(t)
    before = t.train
    with pytest.raises(RuntimeError, match="native"):
        with _rollout_checks(t, cls):
            pytest.fail("unsafe entry")
    assert t.train == before


def test_foreign_replacements_survive_failed_rollout(hf_sampling):
    from training_musa_adaptor.integrations.llamafactory.ppo import _rollout_checks

    cls, t = _native_probe(None, None)
    foreign = object()
    with pytest.raises(RuntimeError, match="interrupt"):
        with _rollout_checks(t, cls):
            t.train = t.accelerator.backward = foreign
            raise RuntimeError("interrupt")
    assert t.train is t.accelerator.backward is foreign


@pytest.mark.parametrize(
    "fault",
    [
        "remote",
        "wrapped",
        "no_batch",
        "signature",
        "batch_signature",
        "range_shadow",
        "earlier_range",
    ],
)
def test_preflight_is_one_collective_before_installing_any_wrapper(fault, hf_sampling):
    import torch

    from training_musa_adaptor.integrations.llamafactory.ppo import _rollout_checks

    flags = []

    def reduce(x, reduction):
        assert (
            x.device == t.accelerator.device
            and x.ndim == 0
            and x.dtype == torch.int32
            and reduction == "sum"
        )
        assert t.train == original and t.accelerator.backward is backward
        flags.append(x.item())
        return x + int(fault == "remote")

    cls, t = _native_probe(None, reduce)
    if fault == "wrapped":
        t.train = lambda: pytest.fail("overridden train should never run")
    elif fault == "no_batch":
        del cls.train.__globals__["batch_generation"]
    elif fault == "signature":
        cls.train.__signature__ = "invalid"
    elif fault == "range_shadow":
        cls.train.__globals__["range"] = lambda *args: ()
    elif fault == "earlier_range":
        from types import FunctionType

        def train(self):
            args = self.args
            range(1, args.num_total_batches + 1)
            for _ in range(1, args.num_total_batches + 1):
                batch_generation(None, None, None, None, None)  # noqa: F821

        cls.train = FunctionType(train.__code__, cls.train.__globals__)
    elif fault == "batch_signature":
        cls.train.__globals__["batch_generation"] = lambda queries: None
    original = t.train
    backward = t.accelerator.backward
    with pytest.raises(
        RuntimeError, match="another rank" if fault == "remote" else "native"
    ):
        with _rollout_checks(t, cls):
            pytest.fail("entered train despite preflight failure")
    assert flags == [int(fault != "remote")] and not t.calls


@pytest.mark.parametrize(
    "ids,scores,valid",
    [
        ("int32", "float16", True),
        ("int64", "bfloat16", True),
        ("int64", "float32", True),
        ("float32", "float32", False),
        ("bool", "float16", False),
        ("int16", "float32", False),
        ("int32", "int64", False),
        ("int64", "bool", False),
        ("int64", "float64", False),
    ],
)
def test_rollout_dtype_reuses_batch_collective(ids, scores, valid, hf_sampling):
    import torch

    from training_musa_adaptor.integrations.llamafactory.ppo import _rollout_checks

    flags = []

    def reduce(x, reduction):
        flags.append(x.item())
        return x

    result = (
        torch.tensor([[0, 2, 4, 7, 8]], dtype=getattr(torch, ids)),
        torch.ones(1, 2, 32, dtype=getattr(torch, scores)),
    )
    cls, t = _native_probe(result, reduce)
    with _rollout_checks(t, cls):
        if valid:
            assert t.train() is result
        else:
            with pytest.raises(ValueError, match="rollout"):
                t.train()
    assert flags == ([0, 0, 0, 0, 0] if valid else [0, 0, 0, 1])
    assert bool(t.calls) == valid


@pytest.mark.parametrize("flag", ["should_training_stop", "should_epoch_stop"])
@pytest.mark.parametrize(
    "when,steps", [("begin", 0), ("first", 1), ("remote", 1), ("never", 2)]
)
def test_native_stop_is_scoped_to_the_outer_rollout(flag, when, steps, hf_sampling):
    import torch

    from training_musa_adaptor.integrations.llamafactory.ppo import _rollout_checks

    flags = []

    def reduce(value, reduction):
        flags.append(int(value))
        return value + int(when == "remote" and len(flags) == 6)

    output = (torch.tensor([[0, 2, 4, 7, 8]]), torch.zeros(1, 2, 32))
    cls, t = _native_probe(output, reduce)
    t.args.num_total_batches = 2
    t.callback = lambda: setattr(t.control, flag, when == "begin")
    t.step_end = lambda i: setattr(t.control, flag, when == "first" and i == 1)
    original = t.train
    with _rollout_checks(t, cls):
        t.train()
    assert t.finished == 1 and len(t.calls) == steps and t.train == original
    assert len(flags) == 1 + min(steps + 1, 2) + 3 * steps
    assert all(type(x) is range for x in t.inner)
    assert t.reverse == [[1, 0]] * steps


def test_only_rollout_receives_explicit_repetition_penalty(hf_sampling):
    import torch

    from training_musa_adaptor.integrations.llamafactory.ppo import _rollout_checks

    output = (torch.tensor([[0, 2, 4, 7, 8]]), torch.zeros(1, 2, 32))
    cls, t = _native_probe(output, None)
    t.policy.generation_config = NS(repetition_penalty=1.1)
    passed = []

    def batch(model, queries, chunk, pad, config):
        passed.append(config)
        assert model.generation_config.repetition_penalty == 1.1
        return output

    cls.train.__globals__["batch_generation"] = batch
    with _rollout_checks(t, cls):
        t.train()
    assert passed[0] is not t.config and passed[0].repetition_penalty == 1.0
    assert (
        passed[0].temperature == t.config.temperature
        and t.config.repetition_penalty is None
    )
    assert t.policy.generation_config.repetition_penalty == 1.1
    assert "range" not in cls.train.__globals__


def test_ppo_requires_provenance_for_default_kl():
    args = opts()
    del args[3]._tma_explicit_ppo_keys
    with pytest.raises(ValueError, match="explicit"):
        _check_options(*args)


@pytest.mark.parametrize(
    "current,requested,ds,valid",
    [
        ("no", "no", False, True),
        ("fp8", "fp8", False, False),
        ("bf16", "bf16", False, True),
        ("bf16", "no", False, False),
        ("no", "fp16", False, False),
        ("fp16", "fp16", True, False),
    ],
)
def test_non_ds_ppo_checks_resolved_precision(current, requested, ds, valid):
    from training_musa_adaptor.integrations.llamafactory.ppo import _check_precision

    trainer = NS(
        is_deepspeed_enabled=ds, accelerator=NS(state=NS(mixed_precision=current))
    )
    if valid:
        _check_precision(trainer, requested)
    else:
        with pytest.raises(RuntimeError, match="precision"):
            _check_precision(trainer, requested)


@pytest.mark.parametrize(
    "ids,output",
    [
        ([6, 7, 9, 2], [6, 7, 0, 0]),
        ([6, 7, 9, 9], [6, 7, 0, 0]),
        ([6, 9, 7], [6, 9, 7]),
        ([6, 2, 7], [6, 2, 0]),
        ([6, 8, 9], [6, 8, 9]),
        ([6, 8, 0, 7], [6, 8, 0, 0]),
    ],
)
def test_ppo_keeps_actual_stop_action_and_ignores_suffix(ids, output, hf_sampling):
    import torch

    from training_musa_adaptor.integrations.llamafactory.ppo import _rollout_checks

    seq = torch.tensor([[0, 2, 4, *ids]])
    scores = torch.randn(1, len(ids), 20)
    cls, t = _native_probe((seq, scores), None)
    t.processing_class.extra_special_tokens_ids = [7, 2, 7]
    with _rollout_checks(t, cls):
        y, logits = t.train()
    assert (
        y.tolist() == [[0, 2, 4, *output]]
        and seq.tolist() == [[0, 2, 4, *ids]]
        and logits is scores
    )


def test_extra_stop_first_token_cannot_bypass_whitening(hf_sampling):
    import torch

    from training_musa_adaptor.integrations.llamafactory.ppo import _rollout_checks

    seq = torch.tensor([[0, 2, 4, 7, 9, 2]])
    cls, t = _native_probe((seq, torch.zeros(1, 3, 20)), None)
    t.processing_class.additional_special_tokens_ids = [7]
    with pytest.raises(ValueError, match="rollout"), _rollout_checks(t, cls):
        t.train()
    assert not t.calls


def test_ppo_training_generation_normalizes_inherited_filters(hf_sampling):
    import torch

    from training_musa_adaptor.integrations.llamafactory.ppo import _rollout_checks

    result = (torch.tensor([[0, 2, 4, 6, 7]]), torch.zeros(1, 2, 20))
    cls, t = _native_probe(result, None)
    base = NS(min_p=0.9, num_beams=3, num_return_sequences=2, repetition_penalty=1.1)
    t.policy.generation_config = base
    t.processing_class.extra_special_tokens_ids = [7, 2]

    def check(model, queries, chunk, pad, config):
        assert config.eos_token_id == [2, 7] and config.pad_token_id == 0
        assert (
            config.num_beams == config.num_return_sequences == 1
            and config.min_p == 0
            and config.top_p == 1
            and config.top_k == 0
        )
        return result

    cls.train.__globals__["batch_generation"] = check
    with _rollout_checks(t, cls):
        t.train()
    assert base.num_beams == 3 and base.min_p == 0.9 and not hasattr(t.config, "min_p")


def test_ppo_only_penalizes_missing_all_stop_ids(hf_sampling):
    import torch

    from training_musa_adaptor.integrations.llamafactory.ppo import _rollout_checks

    cls, t = _native_probe(None, None)
    t.reward_model = object()
    t.args.missing_eos_penalty = 0.75
    t.processing_class.extra_special_tokens_ids = [7]
    rows = torch.tensor(
        [[7, 8, 6, 7, 0], [7, 8, 6, 9, 9], [7, 8, 6, 2, 0], [7, 8, 6, 9, 7]]
    )

    def reward(model, query_responses, pad_token_id, context_length):
        return None, torch.ones(4), None

    cls.train.__globals__["get_reward"] = reward
    with _rollout_checks(t, cls):
        score = t.train.__func__.__globals__["get_reward"]
        assert t.args.missing_eos_penalty is None
        assert score(t.reward_model, rows, 0, 2)[1].tolist() == [1.0, 0.25, 1.0, 1.0]
        assert score(object(), rows, 0, 2)[1].tolist() == [1.0] * 4
    assert (
        t.args.missing_eos_penalty == 0.75
        and cls.train.__globals__["get_reward"] is reward
    )


def test_unsupported_processor_fails_in_collective_preflight(hf_sampling):
    from training_musa_adaptor.integrations.llamafactory.ppo import _rollout_checks

    calls = []

    def reduce(flag, reduction):
        calls.append(int(flag))
        return flag

    cls, t = _native_probe(None, reduce)
    t.policy._get_logits_processor = lambda *a, **kw: [type("ForcedToken", (), {})()]
    with pytest.raises(RuntimeError, match="ForcedToken"), _rollout_checks(t, cls):
        pytest.fail("entered generation")
    assert calls == [1] and not t.calls


@pytest.mark.parametrize("ids", [[0], [2, -1], [True], [100]])
def test_invalid_extra_stop_rejected(ids):
    from training_musa_adaptor.integrations.llamafactory.ppo import _stop_ids

    class Tok:
        extra_special_tokens_ids = ids

        def __len__(self):
            return 100

    with pytest.raises(ValueError, match="stop token"):
        _stop_ids(Tok(), 2, 0)


@pytest.mark.parametrize(
    "key,value",
    [
        ("max_time", 0.1),
        ("encoder_repetition_penalty", 2.0),
        ("encoder_no_repeat_ngram_size", 2),
    ],
)
def test_inherited_generation_constraints_rejected_at_entry(hf_sampling, key, value):
    from training_musa_adaptor.integrations.llamafactory.ppo import _rollout_checks

    cls, t = _native_probe(None, None)
    setattr(t.policy.generation_config, key, value)
    with pytest.raises(RuntimeError, match=key), _rollout_checks(t, cls):
        pytest.fail("entered native training")


@pytest.mark.parametrize("fault", ["processor", "criterion", "remote", "changed_base"])
def test_prompt_check_precedes_generation_on_every_rank(hf_sampling, fault):
    from training_musa_adaptor.integrations.llamafactory.ppo import _rollout_checks

    flags = []
    seen = []

    def reduce(x, reduction):
        flags.append(int(x))
        return x + int(fault == "remote" and len(flags) == 3)

    cls, t = _native_probe(None, reduce)

    def batch(model, queries, chunk, pad, config):
        pytest.fail("unsafe generation")

    def check(g, **kw):
        ids = kw.get("encoder_input_ids")
        if ids is not None:
            seen.append(ids.tolist())
            assert kw["input_ids_seq_length"] == ids.size(1)
            if fault == "processor":
                return [object()]
        return []

    def change():
        t.policy._get_logits_processor = check
        if fault == "criterion":
            t.policy._get_stopping_criteria = lambda **kw: [object()]
        if fault == "changed_base":
            t.policy.generation_config.max_time = 1.0

    t.callback = change
    cls.train.__globals__["batch_generation"] = batch
    with _rollout_checks(t, cls), pytest.raises(RuntimeError, match="generation"):
        t.train()
    assert flags == [0, 0, int(fault != "remote")] and not t.calls
    if fault != "changed_base":
        assert seen == [[[0, 2, 4]]]


@pytest.mark.parametrize("functional", [True, False])
def test_dropout_guard_before_native_train_mode(hf_sampling, functional):
    import torch

    from training_musa_adaptor.integrations.llamafactory.ppo import _rollout_checks

    cls, t = _native_probe(None, None)
    layer = torch.nn.Module() if functional else torch.nn.Dropout(0.5)
    if functional:
        layer.attention_dropout = 0.5
    layer.eval()
    t.policy.named_modules = lambda: [("attention", layer)]
    with pytest.raises(RuntimeError, match="dropout"), _rollout_checks(t, cls):
        pytest.fail("started")
    assert not layer.training


@pytest.mark.parametrize("mode", ["normal", "error", "foreign"])
def test_ppo_trainer_construction_recovers_callback_eos(mode):
    from training_musa_adaptor.integrations.llamafactory.ppo import _preserve_policy_eos

    original = [2, 8]
    policy = NS(generation_config=NS(eos_token_id=original))
    config = policy.generation_config

    def construct():
        with _preserve_policy_eos(policy, 2):
            policy.generation_config.eos_token_id = 2
            if mode == "error":
                raise ValueError("construction")
            if mode == "foreign":
                policy.generation_config.eos_token_id = [9]

    if mode == "error":
        with pytest.raises(ValueError, match="construction"):
            construct()
    else:
        construct()
    assert policy.generation_config is config
    assert config.eos_token_id == ([9] if mode == "foreign" else [2, 8])


@pytest.mark.parametrize(
    "capacity,valid", [(None, False), (32, False), (65, True), (128, True)]
)
def test_ppo_actual_vocab_capacity(monkeypatch, capacity, valid):
    import sys

    from training_musa_adaptor.integrations.llamafactory import ppo

    monkeypatch.setitem(
        sys.modules,
        "llamafactory.model",
        NS(load_config=lambda args: NS(vocab_size=capacity)),
    )
    args = NS(resize_vocab=True)
    if valid:
        ppo._check_vocab_capacity(args, range(65))
    else:
        with pytest.raises(ValueError, match="vocab"):
            ppo._check_vocab_capacity(args, range(65))
    args.resize_vocab = False
    ppo._check_vocab_capacity(args, range(65))


@pytest.mark.parametrize(
    "bias,init,allowed",
    [
        ("all", True, False),
        ("lora_only", True, False),
        (None, True, False),
        ("none", True, True),
        ("none", False, True),
        ("none", "gaussian", True),
        ("none", "pissa", False),
        ("none", "pissa_niter_4", False),
        ("none", "olora", False),
        ("none", None, False),
        ("none", "unknown", False),
        ("none", 1, False),
    ],
)
def test_existing_adapter_implicit_reference_requires_unchanged_base(
    bias, init, allowed
):
    from training_musa_adaptor.integrations.llamafactory.trl_api import (
        check_implicit_adapter,
    )

    policy = NS(
        active_adapter="live",
        peft_config={
            "live": NS(bias=bias, init_lora_weights=init),
            "default": NS(bias="none", init_lora_weights=True),
        },
    )
    if allowed:
        check_implicit_adapter(policy)
    else:
        with pytest.raises(NotImplementedError, match="ref_model"):
            check_implicit_adapter(policy)
    policy.active_adapter = "missing"
    with pytest.raises(NotImplementedError, match="ref_model"):
        check_implicit_adapter(policy)


@pytest.mark.parametrize(
    "kind,amp_enabled",
    [
        ("bias", True),
        ("embedding", True),
        ("ordinary", True),
        ("fp32", True),
        ("fp16", True),
        ("pure", False),
        ("zero2", False),
        ("off", False),
    ],
)
def test_policy_amp_scope_follows_prepared_forward(kind, amp_enabled, hf_sampling):
    from contextlib import contextmanager

    import torch

    from training_musa_adaptor.integrations.llamafactory.ppo import _rollout_checks

    cls, t = _native_probe(None, None)
    events = []
    base_dtype = {"fp32": torch.float32, "fp16": torch.float16}.get(
        kind, torch.bfloat16
    )
    base = torch.nn.Parameter(torch.ones(1, dtype=base_dtype), requires_grad=False)
    param = torch.nn.Parameter(
        torch.ones(1, dtype=torch.bfloat16 if kind == "pure" else torch.float32)
    )
    name = {
        "embedding": "embed_tokens.modules_to_save.default.weight",
        "bias": "q_proj.base_layer.bias",
    }.get(kind, "q_proj.lora_B.default.weight")
    t.policy.named_parameters = lambda: [("base.weight", base), (name, param)]
    t.is_deepspeed_enabled = kind == "zero2"
    t.accelerator.native_amp = kind not in ("off", "pure")

    @contextmanager
    def amp():
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    t.accelerator.autocast = amp
    t.callback = lambda: events.append("callback")

    def batch(model, queries, chunk, pad, config):
        events.append("batch")
        raise RuntimeError("interrupted")

    cls.train.__globals__["batch_generation"] = batch
    with pytest.raises(RuntimeError, match="interrupted"), _rollout_checks(t, cls):
        t.train()
    assert events == (
        ["callback", "enter", "batch", "exit"] if amp_enabled else ["callback", "batch"]
    )


@pytest.mark.parametrize("layers", [None, [], [[0, 1], [0, 1]], [[0, 2], [0, 1]]])
def test_layer_replication_uses_only_active_adapter(layers):
    from training_musa_adaptor.integrations.llamafactory.trl_api import (
        check_implicit_adapter,
    )

    active = NS(bias="none", init_lora_weights=True, layer_replication=layers)
    other = NS(bias="none", init_lora_weights=True, layer_replication=[[0, 1]])
    policy = NS(active_adapter="live", peft_config={"live": active, "other": other})
    if layers:
        with pytest.raises(NotImplementedError, match="layer_replication.*ref_model"):
            check_implicit_adapter(policy)
    else:
        check_implicit_adapter(policy)


@pytest.mark.integration
@pytest.mark.parametrize(
    "settings,late,reject",
    [
        ({}, False, False),
        ({"repetition_penalty": 1.2}, False, False),
        ({"repetition_penalty": 1.2, "min_p": 0.1}, False, False),
        (
            {"repetition_penalty": 1.2, "min_p": 0.1, "no_repeat_ngram_size": 4},
            False,
            True,
        ),
        ({"no_repeat_ngram_size": 4}, False, True),
        ({"min_new_tokens": 2}, False, True),
        ({"no_repeat_ngram_size": 4}, True, True),
        ({"min_new_tokens": 2}, True, True),
    ],
)
def test_real_rollout_effective_config(monkeypatch, settings, late, reject):
    """Use native TRL unwrap/batching and HF generate; stop before reward or update."""
    from copy import deepcopy
    from unittest.mock import Mock

    from training_musa_adaptor.integrations.llamafactory.ppo import _rollout_checks

    cls = _native_stack().trainer
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM, TrainerControl

    class Measured(Exception):
        pass

    class Reference(torch.nn.Module):
        def forward(self, **kwargs):
            raise Measured()

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(47)
        policy = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                bos_token_id=3,
                eos_token_id=2,
                pad_token_id=1,
                attention_dropout=0.0,
                use_cache=False,
                tie_word_embeddings=False,
            )
        ).cpu()
        if not late:
            policy.generation_config.update(**settings)
        original = policy.generation_config

        def begin(args, state, control):
            if late:
                original.update(**settings)
            return control

        # Isolate Accelerate's shared state. The native train method and
        # generation context are unmodified; no optimizer is needed here.
        t = object.__new__(cls)
        t.accelerator = NS(
            device=torch.device("cpu"),
            num_processes=1,
            print=lambda *a: None,
            unwrap_model=lambda m: m,
            state=NS(deepspeed_plugin=None),
            backward=Mock(),
        )
        t.model = torch.nn.Module()
        t.model.policy = policy
        t.model.is_gradient_checkpointing = False
        t.optimizer = t.reward_model = None
        t.ref_model = Reference()
        t.processing_class = NS(pad_token_id=1, eos_token_id=2)
        t.stop_token_id = 2
        t.state = NS()
        t.control = TrainerControl()
        t.callback_handler = NS(on_train_begin=begin)
        t.is_deepspeed_enabled = False
        t.args = NS(
            response_length=5,
            temperature=1.0,
            num_ppo_epochs=1,
            num_mini_batches=1,
            gradient_accumulation_steps=1,
            num_total_batches=1,
            total_episodes=2,
            logging_steps=None,
            eval_steps=None,
            save_steps=None,
            batch_size=2,
            local_batch_size=2,
            ds3_gather_for_generation=False,
            local_rollout_forward_batch_size=2,
        )
        queries = torch.tensor([[3, 4, 3, 4, 3], [3, 7, 3, 7, 3]])
        t.dataloader = [{"input_ids": queries}]
        t.train_dataset_len = len(queries)
        actual = []
        generate = policy.generate
        processors = policy._get_logits_processor
        seen = []

        def observe(*args, **kwargs):
            config = kwargs["generation_config"]
            assert not reject, "unsafe configuration reached generate"
            assert config is not original
            result = generate(*args, **kwargs)
            actual.append(result)
            return result

        def inspect_processors(*args, **kwargs):
            config = args[0] if args else kwargs["generation_config"]
            ops = processors(*args, **kwargs)
            if kwargs.get("encoder_input_ids") is not None:
                seen.append(
                    (config.repetition_penalty, config.min_p, [type(op) for op in ops])
                )
            return ops

        monkeypatch.setattr(policy, "generate", observe)
        monkeypatch.setattr(policy, "_get_logits_processor", inspect_processors)
        before = deepcopy(original.to_dict())
        torch.random.default_generator.manual_seed(101)
        if reject:
            where = "generation rejected" if late else "preflight failed"
            with (
                pytest.raises(
                    RuntimeError, match=where + ": unsupported PPO logits processor"
                ),
                _rollout_checks(t, cls),
            ):
                t.train()
            assert not actual
        else:
            with pytest.raises(Measured), _rollout_checks(t, cls):
                t.train()
            assert len(actual) == 1 and len(seen) == 2 and seen[0] == seen[1]
            assert seen[-1][0] == 1.0 and seen[-1][1] in (None, 0.0)
            output = actual[0]
            ids = output.sequences
            start = queries.size(1)
            with torch.no_grad():
                raw = policy(input_ids=ids, use_cache=False).logits[
                    :, start - 1 : -1
                ] / (t.args.temperature + 1e-7)
            tokens = ids[:, start:]
            mask = tokens.eq(1).cumsum(dim=1).eq(0)
            assert mask.any(dim=1).all()

            def selected(logits):
                return (
                    logits.log_softmax(-1)
                    .gather(-1, tokens.unsqueeze(-1))
                    .squeeze(-1)[mask]
                )

            ratio = (selected(raw) - selected(torch.stack(output.scores, dim=1))).exp()
            torch.testing.assert_close(ratio, torch.ones_like(ratio), rtol=0, atol=1e-5)
        t.accelerator.backward.assert_not_called()
        assert policy.generation_config is original
        assert all(getattr(original, k) == v for k, v in settings.items())
        if not late:
            assert original.to_dict() == before
