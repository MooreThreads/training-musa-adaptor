"""CPU-only contract tests for the LF 0.9.5 / TRL 0.29 DPO adapter."""

import inspect
from dataclasses import dataclass
from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace

import pytest
import torch

from training_musa_adaptor.integrations.llamafactory import dpo as lf029_dpo


def test_run_dpo_signature_matches_lf() -> None:
    assert list(inspect.signature(lf029_dpo.run_dpo).parameters) == [
        "model_args",
        "data_args",
        "training_args",
        "finetuning_args",
        "callbacks",
    ]


def _mock_trl_version(monkeypatch, release):
    # Do not patch importlib.metadata.version process-wide: another module
    # imported during the probe could retain that fake after teardown.
    metadata = SimpleNamespace(version=lambda _: release)
    monkeypatch.setattr(lf029_dpo, "importlib", SimpleNamespace(metadata=metadata))


def test_native_trl_version_gate_rejects_old_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_trl_version(monkeypatch, "0.24.0")
    with pytest.raises(RuntimeError, match="requires trl==0.29.1"):
        lf029_dpo._require_native_trl()


@dataclass
class _Config:
    output_dir: str = "out"
    learning_rate: float = 1e-6
    max_length: int | None = 1024
    beta: float = 0.1
    loss_type: list[str] | None = None
    label_smoothing: float = 0.0
    ld_alpha: float | None = None
    remove_unused_columns: bool = True


def test_config_maps_lf_preference_arguments_and_preserves_cutoff() -> None:
    training = SimpleNamespace(
        output_dir="run", learning_rate=2e-5, remove_unused_columns=True
    )
    data = SimpleNamespace(cutoff_len=77)
    fine = SimpleNamespace(
        pref_loss="sigmoid", pref_beta=0.25, dpo_label_smoothing=0.03, ld_alpha=0.7
    )

    config = lf029_dpo._build_dpo_config(_Config, training, data, fine)

    assert config.output_dir == "run"
    assert config.learning_rate == 2e-5
    assert config.max_length is None
    assert config.loss_type == ["sigmoid"]
    assert config.beta == 0.25
    assert config.label_smoothing == 0.03
    assert config.remove_unused_columns is False


def test_lf_collator_translates_ignore_index_to_completion_mask() -> None:
    class SourceCollator:
        def __call__(self, features):
            assert features[0]["row"] == 1
            assert features[0]["images"] == []
            assert features[0]["videos"] == []
            assert features[0]["audios"] == []
            return {
                "input_ids": torch.tensor([[10, 11, 12], [10, 11, 13]]),
                "attention_mask": torch.ones((2, 3), dtype=torch.long),
                "labels": torch.tensor([[-100, -100, 12], [-100, 11, 13]]),
                "pixel_values": torch.tensor([[1.0], [2.0]]),
            }

    batch = lf029_dpo._make_collator(SourceCollator())([{"row": 1}])

    assert "labels" not in batch
    assert torch.equal(
        batch["completion_mask"],
        torch.tensor([[0, 0, 1], [0, 1, 1]], dtype=torch.long),
    )
    assert "pixel_values" in batch


def test_native_trainer_skips_retokenizing_lf_features() -> None:
    class Base:
        pass

    trainer_type = lf029_dpo._make_native_trainer(Base)
    trainer = trainer_type()
    dataset = [{"chosen_input_ids": [1], "rejected_input_ids": [2]}]
    assert trainer._prepare_dataset(dataset, object(), object(), "train") is dataset


def test_native_trl_accepts_local_0291(monkeypatch, stub_module):
    _mock_trl_version(monkeypatch, "0.29.1+local")
    stub_module("trl.trainer.dpo_config", DPOConfig=_Config)
    module = stub_module("trl.trainer.dpo_trainer", DPOTrainer=_BF16Base)
    assert lf029_dpo._require_native_trl() == (_BF16Base, _Config, "0.29.1+local")
    module.DPOTrainer = object
    with pytest.raises(NotImplementedError, match="probability entry"):
        lf029_dpo._require_native_trl()


def test_native_trl_version_gate_accepts_only_exact_0291(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for version in ("0.29.0", "0.29.2", "0.24.0", "0.29.1rc1", "0.29.1.post1"):
        _mock_trl_version(monkeypatch, version)
        with pytest.raises(RuntimeError):
            lf029_dpo._require_native_trl()


def test_supported_dpo_rejects_semantics_not_mapped_to_native_trl() -> None:
    good = SimpleNamespace(
        pref_loss="sigmoid",
        pref_ftx=0.0,
        pref_bco_weight=0.0,
        ld_alpha=None,
        use_ref_model=True,
    )
    lf029_dpo._validate_supported_lf_dpo(good)
    for field, value in (
        ("pref_loss", "ipo"),
        ("pref_ftx", 0.1),
        ("pref_bco_weight", 0.1),
        ("ld_alpha", 0.5),
        ("use_badam", True),
        ("use_ref_model", False),
    ):
        bad = SimpleNamespace(**good.__dict__)
        setattr(bad, field, value)
        with pytest.raises(NotImplementedError):
            lf029_dpo._validate_supported_lf_dpo(bad)


def test_empty_modal_columns_are_removed_but_real_modal_data_is_rejected() -> None:
    class Dataset:
        column_names = ["input_ids", "images"]

        def __init__(self, values):
            self.values = values
            self.removed = None

        def __getitem__(self, key):
            return self.values if key == "images" else []

        def remove_columns(self, columns):
            self.removed = columns
            return self

    empty = Dataset([[], None])
    assert lf029_dpo._strip_empty_modal_columns(empty) is empty
    assert empty.removed == ["images"]
    with pytest.raises(ValueError, match="non-empty modal"):
        lf029_dpo._strip_empty_modal_columns(Dataset([["img.jpg"], []]))


def test_lf_sampler_and_optimizer_options(monkeypatch):
    import sys

    class Base:
        optimizer = None
        train_dataset: list[int] = []

        def create_optimizer(self, model=None):
            return self.optimizer

        def _get_train_sampler(self, train_dataset=None):
            return torch.utils.data.RandomSampler(self.train_dataset)

    calls = []

    def create_custom_optimizer(model, args, fine):
        calls.append((model, args, fine))
        return torch.optim.SGD(
            [
                {"params": [model.weight]},
                {
                    "params": [model.bias],
                    "lr": args.learning_rate * fine.loraplus_lr_ratio,
                },
            ],
            lr=args.learning_rate,
        )

    monkeypatch.setitem(
        sys.modules,
        "llamafactory.train.trainer_utils",
        SimpleNamespace(create_custom_optimizer=create_custom_optimizer),
    )
    ft = SimpleNamespace(disable_shuffling=True, loraplus_lr_ratio=16)
    trainer = lf029_dpo._make_native_trainer(Base, ft)()
    trainer.train_dataset = list(range(6))
    trainer.model = torch.nn.Linear(2, 1)
    trainer.args = SimpleNamespace(learning_rate=1e-5)
    trainer.optimizer = None
    assert list(trainer._get_train_sampler(trainer.train_dataset)) == list(range(6))
    other = [10, 20]
    assert trainer._get_train_sampler(other).data_source is other
    ft.disable_shuffling = False
    assert isinstance(trainer._get_train_sampler(), torch.utils.data.RandomSampler)
    opt = trainer.create_optimizer()
    assert [g["lr"] for g in opt.param_groups] == [1e-5, 1.6e-4]
    assert trainer.create_optimizer() is opt
    assert calls == [(trainer.model, trainer.args, ft)]
    other_model = torch.nn.Linear(2, 1)
    trainer.optimizer = None
    assert (
        trainer.create_optimizer(other_model).param_groups[0]["params"][0]
        is other_model.weight
    )
    assert calls[-1][0] is other_model


@pytest.mark.parametrize("named", [False, True])
def test_eval_only_requires_no_training_examples(named):
    rows = [{"chosen_input_ids": [1], "rejected_input_ids": [2]}]

    class Materialized(list):
        column_names = tuple(rows[0])

    rows = Materialized(rows)
    split = {"train": rows} if named else rows
    datasets = lf029_dpo._sanitize_dataset_module({"eval_dataset": split})
    assert "train_dataset" not in datasets
    assert datasets["eval_dataset"] == split


class _SchemaCheckingTrainer:
    def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
        raise AssertionError("must use LF-prepared features")

    def __init__(self, train_dataset, eval_dataset):
        assert next(iter(train_dataset))["chosen_input_ids"] == [1]
        self.train_dataset = self._prepare_dataset(train_dataset, None, None, "train")
        self.eval_dataset = self._prepare_dataset(eval_dataset, None, None, "train")


def test_eval_schema_only_never_becomes_a_training_dataset():
    rows = [{"chosen_input_ids": [1], "rejected_input_ids": [2]}]
    schema = iter(rows)
    trainer = lf029_dpo._make_native_trainer(
        _SchemaCheckingTrainer, schema_probe=schema
    )(train_dataset=schema, eval_dataset=rows)
    assert trainer.train_dataset is None
    assert trainer.eval_dataset is rows  # even an eval split named 'train'


def test_named_eval_metrics_returned_even_when_trl_logs_a_copy():
    class Base:
        def log(self, logs, start_time):
            mode = "train" if self.model.training else "eval"
            self.logged = dict(logs)
            self.logged.update(self._metrics[mode])
            self._metrics[mode].clear()

    trainer = lf029_dpo._make_native_trainer(Base)()
    trainer.model = SimpleNamespace(training=False)
    trainer._metrics = {"eval": {"rewards/chosen": [0.1, 0.3]}, "train": {}}
    metrics = {"eval_holdout_loss": 0.5}
    trainer.log(metrics)
    assert metrics == {"eval_holdout_loss": 0.5, "eval_holdout_rewards/chosen": 0.2}
    assert trainer.logged == metrics
    assert not trainer._metrics["eval"]
    trainer._metrics["eval"]["rewards/chosen"] = [0.4]
    supplied = {"eval_loss": 0.5, "eval_rewards/chosen": 0.9}
    trainer.log(supplied)
    assert supplied["eval_rewards/chosen"] == 0.9
    assert trainer.logged == supplied and not trainer._metrics["eval"]
    for key in ["train_loss", "loss", "eval_runtime", "eval_a_loss"]:
        trainer.model.training = key.startswith("eval")
        logs = {key: 0.5}
        if key == "eval_a_loss":
            trainer._metrics["eval"]["rewards/chosen"] = [0.2]
            trainer._metrics["train"]["keep"] = [2.0]
        trainer.log(logs)
        if key == "eval_a_loss":
            assert logs["eval_a_rewards/chosen"] == 0.2
            assert trainer._metrics["train"] == {"keep": [2.0]}
            assert not trainer._metrics["eval"]
        else:
            assert logs == {key: 0.5}


def test_evaluation_policy_reference_shares_live_policy_without_own_weights():
    model = torch.nn.Linear(2, 3).eval()
    view = lf029_dpo._evaluation_reference(model)
    assert view is not model and not list(view.parameters())
    with torch.no_grad():
        model.weight.fill_(2)
        x = torch.ones((2, 2))
        torch.testing.assert_close(view(input=x), model(x))


def test_materialized_schema_and_streaming_rejected_before_iteration():
    class Unknown:
        column_names = None

        def __iter__(self):
            raise AssertionError("never peek into a stream")

    with pytest.raises(ValueError, match="column_names"):
        lf029_dpo._strip_empty_modal_columns(Unknown())
    with pytest.raises(NotImplementedError, match="streaming"):
        lf029_dpo._validate_supported_lf_dpo(
            SimpleNamespace(), SimpleNamespace(streaming=True)
        )


def _pad_features(rows):
    assert rows[0]["images"] == []
    return {
        "input_ids": torch.tensor([[2, 3, 1], [2, 4, 5]]),
        "labels": torch.tensor([[-100, 3, 1], [-100, 4, 5]]),
        "attention_mask": torch.tensor([[1, 1, 0], [1, 1, 1]]),
    }


@pytest.mark.parametrize("context", [None, "spawn", "forkserver"])
def test_dpo_workers_preserve_user_selected_label_padding(context, monkeypatch):
    # The suite disables torch backend discovery for the parent. Vendor torch
    # needs its normal storage registration in spawned CPU workers too.
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "1")
    monkeypatch.setenv("TRAINING_MUSA_ADAPTOR_AUTOLOAD", "0")
    collator = lf029_dpo._make_collator(_pad_features)
    restored = ForkingPickler.loads(ForkingPickler.dumps(collator))
    loader = torch.utils.data.DataLoader(
        [{}, {}],
        batch_size=1,
        num_workers=2 if context else 0,
        multiprocessing_context=context,
        timeout=90 if context else 0,
        collate_fn=restored,
    )
    # The actual LF loss uses labels != -100, not the attention mask. A pad
    # label retained by ignore_pad_token_for_loss=False must be scored.
    assert [b["completion_mask"].tolist() for b in loader] == [
        [[0, 1, 1], [0, 1, 1]]
    ] * 2


def _reference(args, ft, load, policy):
    return lf029_dpo._training_reference(
        args, ft, load, policy, bare=lf029_dpo._uses_bare_reference(args, ft)
    )


def test_resumed_lora_reference_and_explicit_override():
    from unittest.mock import Mock

    ft = SimpleNamespace(
        finetuning_type="lora", ref_model=None, create_new_adapter=False
    )
    model_args = SimpleNamespace(
        adapter_name_or_path=["existing"],
        model_name_or_path="base",
        quantization_bit=None,
    )
    train = SimpleNamespace(do_train=True, deepspeed=None, fsdp=[])
    lf029_dpo._check_reference(model_args, ft, train)
    factory = Mock(return_value=torch.nn.Linear(3, 1))
    policy = SimpleNamespace(
        active_adapter="saved",
        peft_config={"saved": SimpleNamespace(bias="all", init_lora_weights=True)},
    )
    with pytest.raises(NotImplementedError, match="ref_model"):
        _reference(model_args, ft, factory, policy)
    factory.assert_not_called()
    policy.peft_config["saved"].bias = "none"
    ref = _reference(model_args, ft, factory, policy)
    assert not ref.training and not any(p.requires_grad for p in ref.parameters())
    args, ref_ft = factory.call_args.args
    assert (
        args is model_args
        and ref_ft.ref_model == "base"
        and ref_ft.ref_model_adapters is None
    )
    assert ft.ref_model is None and model_args.adapter_name_or_path == ["existing"]
    ft.ref_model = "explicit"
    _reference(model_args, ft, factory, None)
    assert factory.call_args.args[1] is ft
    ft.ref_model = None
    model_args.adapter_name_or_path = None
    _reference(model_args, ft, factory, None)
    assert factory.call_args.args[1] is ft
    for field in ("fsdp", "deepspeed"):
        train.do_train = False
        setattr(train, field, True)
        with pytest.raises(NotImplementedError, match="ref_model"):
            lf029_dpo._check_reference(model_args, ft, train)
        setattr(train, field, False)
    train.do_train = True
    model_args.adapter_name_or_path = ["a", "b"]
    with pytest.raises(NotImplementedError, match="ref_model"):
        lf029_dpo._check_reference(model_args, ft, train)


@pytest.mark.parametrize(
    "init,replication",
    [
        ("pissa", None),
        ("pissa_niter_2", None),
        ("olora", None),
        (True, [[0, 1], [0, 1]]),
    ],
)
def test_non_equivalent_adapter_needs_explicit_reference(init, replication):
    from unittest.mock import Mock

    ft = SimpleNamespace(
        finetuning_type="lora", ref_model=None, create_new_adapter=False
    )
    args = SimpleNamespace(adapter_name_or_path=["saved"], model_name_or_path="base")
    policy = SimpleNamespace(
        active_adapter="saved",
        peft_config={
            "saved": SimpleNamespace(
                bias="none", init_lora_weights=init, layer_replication=replication
            )
        },
    )
    load = Mock(return_value=torch.nn.Linear(1, 1))
    with pytest.raises(NotImplementedError, match="ref_model"):
        _reference(args, ft, load, policy)
    load.assert_not_called()
    ft.ref_model = "explicit"
    assert _reference(args, ft, load, policy) is load.return_value
    load.assert_called_once_with(args, ft)


def test_reference_follows_lf_mergeability_under_zero3(monkeypatch):
    import sys
    from unittest.mock import Mock

    ft = SimpleNamespace(
        finetuning_type="lora", ref_model=None, create_new_adapter=True
    )
    args = SimpleNamespace(
        adapter_name_or_path=["existing"],
        model_name_or_path="base",
        quantization_bit=None,
    )
    load = Mock(return_value=torch.nn.Linear(2, 1))
    policy = SimpleNamespace(
        active_adapter="default",
        peft_config={"default": SimpleNamespace(bias="none", init_lora_weights=True)},
    )
    hf = SimpleNamespace(is_deepspeed_zero3_enabled=lambda: False)
    monkeypatch.setitem(sys.modules, "transformers.integrations", hf)
    _reference(args, ft, load, policy)
    assert load.call_args.args[1] is ft  # LF can merge the existing adapter
    hf.is_deepspeed_zero3_enabled = lambda: True
    ref = _reference(args, ft, load, policy)
    assert load.call_args.args[1].ref_model == "base"
    assert not ref.training and not any(p.requires_grad for p in ref.parameters())
    assert ft.ref_model is None and ft.create_new_adapter
    ft.ref_model = "explicit"
    _reference(args, ft, load, policy)
    assert load.call_args.args[1] is ft
    ft.ref_model = None
    ft.create_new_adapter = False
    for kind in ("full", "freeze", "oft"):
        ft.finetuning_type = kind
        _reference(args, ft, load, policy)
        assert load.call_args.args[1] is ft


@pytest.mark.parametrize(
    "named,capacity,resize,added,valid",
    [
        (False, 64, False, True, False),
        (False, 64, True, True, False),
        (False, None, False, False, False),
        (False, 0, True, False, False),
        (True, 64, True, False, True),
        (False, 128, False, True, True),
    ],
)
def test_run_dpo_routes_existing_adapter_and_detaches_worker_model(
    monkeypatch, named, capacity, resize, added, valid
):
    import sys
    from unittest.mock import Mock

    def module(name, **attrs):
        monkeypatch.setitem(
            sys.modules, "llamafactory." + name, SimpleNamespace(**attrs)
        )

    ft = SimpleNamespace(
        finetuning_type="lora", ref_model=None, create_new_adapter=False, plot_loss=True
    )
    model = SimpleNamespace(
        adapter_name_or_path=["nonzero"],
        model_name_or_path="base",
        quantization_bit=None,
    )
    args = SimpleNamespace(
        do_train=True, do_eval=False, resume_from_checkpoint=None, output_dir="out"
    )
    data = SimpleNamespace(ignore_pad_token_for_loss=False)
    model.resize_vocab = resize

    class Tok(list):
        pad_token_id = 1

    tokenizer = Tok(range(64))

    def template(tok, args):
        if added:
            tok.append(64)
        return object()

    policy = torch.nn.Linear(3, 1)
    policy.active_adapter = "default"
    policy.peft_config = {
        "default": SimpleNamespace(bias="none", init_lora_weights=True)
    }
    ref = torch.nn.Linear(3, 1)
    dataset = SimpleNamespace(column_names=["chosen_input_ids", "rejected_input_ids"])
    make_ref = Mock(return_value=ref)
    make_collator = Mock(return_value=_pad_features)
    load = Mock(return_value=policy)
    module(
        "data",
        PairwiseDataCollatorWithPadding=make_collator,
        get_template_and_fix_tokenizer=template,
        get_dataset=lambda *a, **kw: {
            "train_dataset": dataset,
            "eval_dataset": {"val": dataset} if named else dataset,
        },
    )
    module(
        "model",
        load_tokenizer=lambda _: {"tokenizer": tokenizer},
        load_config=lambda _: SimpleNamespace(vocab_size=capacity),
        load_model=load,
    )
    module(
        "train.trainer_utils",
        create_ref_model=make_ref,
        create_modelcard_and_push=Mock(),
    )
    module("extras.constants", IGNORE_INDEX=-100)
    module("extras.misc", calculate_tps=Mock())
    plot = Mock()
    module("extras.ploting", plot_loss=plot)
    trainer = Mock(accelerator=SimpleNamespace(process_index=0, num_processes=1))
    trainer.compute_loss.__func__ = test_run_dpo_signature_matches_lf
    construct = Mock(return_value=trainer)
    monkeypatch.setattr(
        lf029_dpo, "_require_native_trl", lambda: (object, _Config, "0.29.1")
    )
    monkeypatch.setattr(lf029_dpo, "_make_native_trainer", lambda *a, **kw: construct)
    if not valid:
        with pytest.raises(
            ValueError, match="tokenizer length=.*base vocab_size=.*Expand and save"
        ):
            lf029_dpo.run_dpo(model, data, args, ft)
        assert len(tokenizer) == 64 + int(added)
        load.assert_not_called()
        make_ref.assert_not_called()
        construct.assert_not_called()
        return
    lf029_dpo.run_dpo(model, data, args, ft)
    assert make_collator.call_args.kwargs["model"] is None
    assert make_collator.call_args.kwargs["label_pad_token_id"] == 1
    assert construct.call_args.kwargs["model"] is policy
    assert construct.call_args.kwargs["ref_model"] is ref
    assert make_ref.call_args.args[1].ref_model == "base"
    trainer.train.assert_called_once_with(resume_from_checkpoint=None)
    trainer.save_model.assert_called_once_with()
    trainer.evaluate.assert_not_called()
    plot.assert_called_once_with(
        "out",
        keys=["loss", "rewards/accuracies", "eval_val_loss" if named else "eval_loss"],
    )


def _oracle_versions():
    from importlib import metadata

    from packaging.version import Version

    try:
        lf, trl, tf = (
            Version(metadata.version(name)).public
            for name in ("llamafactory", "trl", "transformers")
        )
    except metadata.PackageNotFoundError:
        pytest.skip("requires LF and TRL")
    if lf != "0.9.5" or trl not in {"0.24.0", "0.29.1"}:
        pytest.skip("needs a supported LF / TRL board")
    return trl, tf


@pytest.mark.integration
def test_real_sigmoid_loss_gradients_and_reference_freeze(tmp_path):
    version, tf = _oracle_versions()
    if (version, tf) == ("0.24.0", "5.16.1"):
        pytest.skip("this pairing runs in the MUSA version-adapter test")
    _check_sigmoid(tmp_path, version)


@pytest.mark.integration
@pytest.mark.musa
def test_extended_024_sigmoid_with_version_adapter(tmp_path, engine):
    from training_musa_adaptor._engine import compat
    from training_musa_adaptor.patches.llamafactory import params

    version, tf = _oracle_versions()
    if (version, tf) != ("0.24.0", "5.16.1"):
        pytest.skip("specific to TRL 0.24 with Transformers 5.16.1")
    spec = params.PATCHES[0]
    for gate in spec.version_gates:
        blocked, detail = compat.check_version_gate(gate)
        if blocked:
            pytest.skip(detail)
    # Backend discovery is disabled by conftest. This extra pairing needs
    # the real MUSA version adapter even though the loss oracle runs on CPU.
    if not hasattr(torch, "musa"):
        import torch_musa  # noqa: F401
    assert torch.musa.is_available(), "requires a visible MUSA board"
    engine.register([spec])
    engine.install()
    _check_sigmoid(tmp_path, version)
    assert engine.is_applied(spec.id)


def _check_sigmoid(tmp_path, version):
    """Variable-length pairs: native loss vs. independent token log-probs."""
    import copy

    from datasets import Dataset
    from tokenizers import Tokenizer, models
    from transformers import (
        PreTrainedTokenizerFast,
        Qwen2Config,
        Qwen2ForCausalLM,
        TrainingArguments,
    )

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordLevel({str(i): i for i in range(16)}, unk_token="0")
        ),
        unk_token="0",
        pad_token="1",
        eos_token="2",
    )
    cfg = Qwen2Config(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        pad_token_id=1,
        eos_token_id=2,
        bos_token_id=3,
        attention_dropout=0.0,
        tie_word_embeddings=False,
    )
    cfg._name_or_path = "offline-tiny-dpo"
    torch.manual_seed(510)
    policy = Qwen2ForCausalLM(cfg).float().eval()
    oracle_policy = copy.deepcopy(policy)
    torch.manual_seed(640)
    ref = Qwen2ForCausalLM(cfg).float().requires_grad_(False).eval()
    ref0 = {n: p.clone() for n, p in ref.named_parameters()}
    ids = torch.tensor(
        [[3, 4, 6, 7, 2], [3, 8, 5, 2, 1], [3, 4, 9, 2, 1], [3, 8, 10, 11, 2]]
    )
    attn = ids.ne(1).long()
    mask = attn.clone()
    mask[:, :2] = 0
    labels = ids.masked_fill(mask == 0, -100)
    ds = Dataset.from_dict(
        {
            "prompt_ids": [[3, 4], [3, 8]],
            "chosen_ids": [[6, 7, 2], [5, 2]],
            "rejected_ids": [[9, 2], [10, 11, 2]],
        }
    )
    common = dict(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        fp16=False,
        gradient_checkpointing=False,
        per_device_train_batch_size=2,
        report_to="none",
        seed=42,
        remove_unused_columns=False,
    )
    beta = 0.35
    if version == "0.29.1":
        from trl import DPOConfig, DPOTrainer

        tr = lf029_dpo._make_native_trainer(DPOTrainer)(
            model=policy,
            ref_model=ref,
            args=DPOConfig(**common, beta=beta, max_length=None, loss_type=["sigmoid"]),
            processing_class=tokenizer,
            train_dataset=ds,
        )
        batch = dict(input_ids=ids, attention_mask=attn, completion_mask=mask)
    else:
        from llamafactory.hparams import FinetuningArguments
        from llamafactory.train.dpo.trainer import CustomDPOTrainer

        ft = FinetuningArguments(
            stage="dpo", finetuning_type="lora", pref_loss="sigmoid", pref_beta=beta
        )
        tr = CustomDPOTrainer(
            model=policy,
            ref_model=ref,
            finetuning_args=ft,
            processor=None,
            args=TrainingArguments(**common),
            tokenizer=tokenizer,
            train_dataset=ds,
        )
        batch = dict(input_ids=ids, attention_mask=attn, labels=labels)
    actual = tr.compute_loss(policy, batch)
    actual.backward()

    def logps(model):
        logits = (
            model(input_ids=ids, attention_mask=attn, use_cache=False)
            .logits[:, :-1]
            .float()
        )
        return (
            logits.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
            * mask[:, 1:]
        ).sum(-1)

    gap = logps(oracle_policy) - logps(ref).detach()
    oracle = -torch.nn.functional.logsigmoid(beta * (gap[:2] - gap[2:])).mean()
    oracle.backward()
    torch.testing.assert_close(actual.detach(), oracle.detach(), rtol=3e-5, atol=1e-6)
    assert not torch.isclose(oracle.detach(), torch.tensor(0.6931472), atol=1e-4)
    observed = 0
    for lhs, rhs in zip(policy.parameters(), oracle_policy.parameters(), strict=True):
        if lhs.grad is None or rhs.grad is None:
            assert lhs.grad is rhs.grad is None
        else:
            torch.testing.assert_close(lhs.grad, rhs.grad, rtol=4e-4, atol=4e-6)
            observed += int(lhs.grad.abs().max() > 0)
    assert observed and all(
        p.grad is None and torch.equal(p, ref0[n]) for n, p in ref.named_parameters()
    )
    print(
        f"oracle: trl={version}, trainer={tr.compute_loss.__func__.__module__}, loss={actual.item():.8f}, gradients={observed}"
    )


@pytest.mark.parametrize("fail", [False, True])
def test_quantized_policy_restored_before_hf_callbacks_and_on_failure(fail):
    policy = torch.nn.Linear(2, 3, bias=False)
    policy.is_loaded_in_4bit = True
    weight = policy.weight
    initial = weight.detach().clone()

    class HF:
        def create_accelerator_and_postprocess(self):
            assert policy.weight is weight and policy.weight.dtype == initial.dtype
            assert torch.equal(policy.weight, initial)

    with pytest.raises(RuntimeError, match="stop"):
        with lf029_dpo._preserve_quantized_weights(policy) as saved:
            trainer = lf029_dpo._make_native_trainer(HF, saved_weights=saved)()
            weight.data = weight.data.bfloat16()
            if not fail:
                trainer.create_accelerator_and_postprocess()
            raise RuntimeError("stop")
    assert policy.weight is weight and torch.equal(policy.weight, initial)
    assert policy.weight.dtype == initial.dtype


@pytest.mark.parametrize(
    "explicit,pairs",
    [
        ({}, [(10, 20), (30, 60)]),
        ({"num_stable_steps": 7}, [(7, 20), (7, 60)]),
        ({"num_decay_steps": 9}, [(10, 9), (30, 9)]),
        ({"num_stable_steps": 7, "num_decay_steps": 9}, [(7, 9)] * 2),
    ],
)
def test_wsd_does_not_share_inferred_stages(monkeypatch, explicit, pairs):
    import sys

    class Base:
        lr_scheduler = None

        def create_scheduler(self, num_training_steps, optimizer=None):
            self.lr_scheduler = object()
            return self.lr_scheduler

    def helper(args, steps, optimizer):
        args.lr_scheduler_kwargs.setdefault("num_stable_steps", steps // 3)
        args.lr_scheduler_kwargs.setdefault("num_decay_steps", steps - steps // 3)

    monkeypatch.setitem(
        sys.modules,
        "llamafactory.train.trainer_utils",
        SimpleNamespace(create_custom_scheduler=helper),
    )

    @dataclass
    class Config(_Config):
        lr_scheduler_kwargs: dict | None = None
        lr_scheduler_type: str = "warmup_stable_decay"

    user = dict(min_lr_ratio=0.1, **explicit)
    args = SimpleNamespace(lr_scheduler_kwargs=user)
    trainer = lf029_dpo._make_native_trainer(Base)()
    trainer.args = lf029_dpo._build_dpo_config(Config, args, None, SimpleNamespace())
    for steps, (stable, decay) in zip([30, 90], pairs, strict=True):
        trainer.lr_scheduler = None
        created = trainer.create_scheduler(steps)
        assert trainer.create_scheduler(42) is created
        assert trainer.args.lr_scheduler_kwargs == dict(
            min_lr_ratio=0.1, num_stable_steps=stable, num_decay_steps=decay
        )
        assert user == dict(min_lr_ratio=0.1, **explicit)


def _score_probe(logits, tokens):
    return logits.log_softmax(-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)


class _BF16Base:
    def _compute_loss(self, model, inputs, return_outputs=False):
        chosen = selective_log_softmax(model, inputs).sum(-1)  # noqa: F821
        ref = selective_log_softmax(self.reference, inputs).sum(-1)  # noqa: F821
        return chosen, ref

    def compute_ref_log_probs(self, inputs):
        return selective_log_softmax(self.reference, inputs).sum(-1)  # noqa: F821


@pytest.mark.parametrize(
    "pure, dtype",
    [
        (True, torch.bfloat16),
        (False, torch.bfloat16),
        (False, torch.float16),
        (False, torch.float32),
    ],
)
def test_probability_upcast_all_three_sites(monkeypatch, pure, dtype):
    monkeypatch.setitem(globals(), "selective_log_softmax", _score_probe)
    trainer = lf029_dpo._make_native_trainer(
        _BF16Base, SimpleNamespace(pure_bf16=pure)
    )()
    ids = torch.zeros(2, 256, dtype=torch.long)
    ref = torch.zeros(2, 256, 64, dtype=dtype)
    trainer.reference = ref
    p = ref.clone()
    p[0, :, 0] = 1 / 256
    p.requires_grad_()
    policy, reference = trainer._compute_loss(p, ids)
    assert policy.dtype == reference.dtype == torch.float32
    assert torch.equal(reference, trainer.compute_ref_log_probs(ids))

    def loss(x):
        return -torch.nn.functional.logsigmoid(0.1 * (x[0] - x[1]))

    actual = loss(policy - reference)
    expected = loss(
        _score_probe(p.float(), ids).sum(-1) - _score_probe(ref.float(), ids).sum(-1)
    )
    torch.testing.assert_close(actual, expected)
    assert actual < 0.66
    torch.testing.assert_close(
        torch.autograd.grad(actual, p)[0], torch.autograd.grad(expected, p)[0]
    )
    assert (
        p.dtype == dtype
        and ref.grad is None
        and globals()["selective_log_softmax"] is _score_probe
    )
    assert _BF16Base._compute_loss.__globals__ is globals()


@pytest.mark.parametrize(
    "defect",
    [
        None,
        "missing_default",
        "missing_ref",
        "dtype",
        "hf_raises",
        "no_ref_dir",
        "missing_key",
        "shape",
        "unknown",
        "sharded",
    ],
)
def test_mixed_resume_loads_both_adapters_in_place(tmp_path, monkeypatch, defect):
    import sys
    from unittest.mock import Mock

    policy = torch.nn.Module()
    policy.default = torch.nn.Parameter(torch.zeros(2))
    policy.ref = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
    policy.peft_config = {"default": object(), "ref": object()}
    policy.active_adapters = ["default"]

    def load_adapter(
        path, adapter_name, is_trainable=False, autocast_adapter_dtype=True
    ):
        assert adapter_name == "ref" and not is_trainable and not autocast_adapter_dtype
        write(policy, store[str(path)], adapter_name)

    policy.load_adapter = load_adapter
    params = list(policy.parameters())
    optimizer = torch.optim.AdamW(params[:1])
    store = {}
    for tag, folder in [("default", tmp_path), ("ref", tmp_path / "ref")]:
        if defect == "no_ref_dir" and tag == "ref":
            continue
        folder.mkdir(exist_ok=True)
        (folder / "adapter_config.json").write_text("{}")
        if defect != "missing_" + tag:
            (folder / "adapter_model.safetensors").touch()
        store[str(folder)] = {
            "adapter": torch.full((2,), 1.0 if tag == "default" else 2.0)
        }
    if defect == "missing_key":
        store[str(tmp_path)] = {}
    if defect == "dtype":
        store[str(tmp_path)]["adapter"] = torch.ones(2, dtype=torch.bfloat16)
    if defect == "shape":
        store[str(tmp_path / "ref")]["adapter"] = torch.ones(3)
    if defect == "unknown":
        (tmp_path / "other").mkdir()
        (tmp_path / "other/adapter_model.safetensors").touch()

    def write(model, weights, adapter_name):
        getattr(model, adapter_name).data.copy_(weights["adapter"])

    api = SimpleNamespace(
        get_peft_model_state_dict=lambda m, adapter_name: {
            "adapter": getattr(m, adapter_name)
        },
        set_peft_model_state_dict=write,
    )
    monkeypatch.setitem(sys.modules, "peft", api)
    monkeypatch.setitem(
        sys.modules,
        "peft.utils.save_and_load",
        SimpleNamespace(load_peft_weights=lambda path, device: store[str(path)]),
    )
    called = Mock()

    class Base:
        def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
            called()
            if defect == "hf_raises":
                raise RuntimeError("HF load error")
            self.model.load_adapter(tmp_path / "ref", "ref", is_trainable=False)

    trainer = lf029_dpo._make_native_trainer(Base)()
    trainer.model = policy
    trainer.is_deepspeed_enabled = defect == "sharded"
    trainer.is_fsdp_enabled = False
    if defect == "hf_raises":
        with pytest.raises(RuntimeError, match="HF load error"):
            trainer._load_from_checkpoint(str(tmp_path))
        assert policy.load_adapter is load_adapter and not torch.count_nonzero(
            policy.default
        )
        return
    if defect:
        with pytest.raises((ValueError, NotImplementedError)):
            trainer._load_from_checkpoint(str(tmp_path))
        called.assert_not_called()
        return
    trainer._load_from_checkpoint(str(tmp_path))
    called.assert_called_once()
    assert torch.equal(policy.default, torch.ones(2)) and torch.equal(
        policy.ref, torch.full((2,), 2.0)
    )
    assert (
        policy.active_adapters == ["default"]
        and not policy.ref.requires_grad
        and policy.default.requires_grad
    )
    assert optimizer.param_groups[0]["params"][0] is params[0] is policy.default
    assert params[1] is policy.ref and policy.load_adapter is load_adapter


def test_dpo_single_adapter_defers_to_hf(tmp_path):
    class HF:
        def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
            assert model is self.model and resume_from_checkpoint == str(tmp_path)
            self.loaded = True

    trainer = lf029_dpo._make_native_trainer(HF)()
    trainer.model = SimpleNamespace(peft_config={"default": object()})
    trainer.is_deepspeed_enabled = trainer.is_fsdp_enabled = False
    trainer._load_from_checkpoint(str(tmp_path), trainer.model)
    assert trainer.loaded


@pytest.mark.parametrize("pure", [False, True])
def test_native_dpo_liger_loss_is_not_a_logit_path(pure):
    with pytest.raises(NotImplementedError, match="[Ll]iger"):
        lf029_dpo.run_dpo(
            SimpleNamespace(),
            SimpleNamespace(),
            SimpleNamespace(fp8=False, do_train=True, use_liger_kernel=True),
            SimpleNamespace(pure_bf16=pure),
        )
