"""ms-swift 4.5.3 channel-loss repair under sequence parallel."""

from dataclasses import replace

import pytest
import torch

from training_musa_adaptor.patches.ms_swift import channel_loss as patch


class _Outputs:
    def __init__(self, loss, logits):
        self.loss = loss
        self.logits = logits


class _Metric:
    def __init__(self):
        self.values = []

    def update(self, value):
        self.values.append(value.detach().clone())


class _Args:
    enable_channel_loss = True
    enable_dft_loss = False
    tuner_backend = "peft"
    average_tokens_across_devices = False
    router_aux_loss_coef = None
    acc_strategy = "token"


class _Model:
    training = True

    def _get_name(self):
        return "FakeLM"


class _Accelerator:
    num_processes = 1

    def unwrap_model(self, model):
        return model


class _Template:
    sequence_parallel_size = 2
    padding_free = False
    forwards = 0

    def compute_sft_loss(self, model, inputs, num_items_in_batch=None, trainer=None):
        self.forwards += 1
        # 4.5.3 leaves the gathered loss as (batch, full sequence).
        loss = torch.arange(8, dtype=torch.float32).view(1, 8)
        return _Outputs(loss, logits=torch.zeros(1, 4, 3))


class _Trainer:
    def __init__(self, template=None):
        self.args = _Args()
        self.template = template or _Template()
        self.model = _Model()
        self.label_smoother = None
        self.model_accepts_loss_kwargs = False
        self.accelerator = _Accelerator()
        self.custom_metrics = {"train": {}, "eval": {}}
        self.acc_shapes = []
        self.denominators = []
        self.seen = []
        self.cu_calls = []

    def _compute_acc(self, outputs, labels, cu_seqlens=None):
        self.acc_shapes.append(tuple(labels.shape))

    def get_cu_seqlens(self, text_position_ids, logits_to_keep):
        self.cu_calls.append((text_position_ids, logits_to_keep))
        return torch.tensor([0, 8])


def _swift_compute_loss(
    self, model, inputs, return_outputs=False, num_items_in_batch=None
):
    """The audited 4.5.3 channel slice, reduced to the lines that crash.

    ``labels.shape[1]`` is the local shard.  Indexing the still-2D gathered
    loss with that slice returns the whole row, and the short mask raises
    ``IndexError``.
    """
    labels = inputs.pop("labels")
    self.seen.append(tuple(labels.shape))
    outputs = self.template.compute_sft_loss(
        model, inputs, num_items_in_batch=num_items_in_batch, trainer=self
    )
    if self.args.enable_channel_loss:
        masks = torch.roll(labels, shifts=-1, dims=-1).view(-1) != -100
        cu = torch.arange(0, labels.shape[0] + 1) * labels.shape[1]
        mode = "train" if self.model.training else "eval"
        metrics = self.custom_metrics[mode]
        for index in range(int(cu.shape[0]) - 1):
            bounds = slice(int(cu[index]), int(cu[index + 1]))
            metrics.setdefault("loss_c0", _Metric()).update(
                outputs.loss[bounds][masks[bounds]]
            )
    num = (labels != -100).sum()
    self.denominators.append(int(num))
    loss = outputs.loss.sum() / num
    self._compute_acc(outputs, labels)
    return (loss, outputs) if return_outputs else loss


def _install_sequence_parallel(monkeypatch, positions=None):
    import types

    sequence = types.SimpleNamespace(
        real_position_ids=positions,
        pad=lambda tensor, padding_value=-1, position_ids=None: tensor,
    )
    module = types.ModuleType("swift.sequence_parallel")
    module.sequence_parallel = sequence
    parent = types.ModuleType("swift")
    parent.sequence_parallel = module
    modules = __import__("sys").modules
    monkeypatch.setitem(modules, "swift", parent)
    monkeypatch.setitem(modules, "swift.sequence_parallel", module)
    return sequence


@pytest.fixture
def wrapped():
    built = patch.replace_compute_loss(_swift_compute_loss)
    assert built is not None
    return built


def _batch():
    return {
        "labels": torch.tensor([[11, -100, 12, 13]]),
        "channel": ["c0"],
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
    }


def test_channel_metric_uses_gathered_width_and_one_forward(wrapped, monkeypatch):
    _install_sequence_parallel(monkeypatch)
    trainer = _Trainer()
    inputs = _batch()
    loss, outputs = wrapped(trainer, trainer.model, inputs, return_outputs=True)
    assert float(loss) == pytest.approx(float(torch.arange(8.0).sum() / 3))
    assert trainer.template.forwards == 1
    assert trainer.args.enable_channel_loss is True
    # The resume pops the pre-gather labels again; both views stay local.
    assert trainer.seen == [(1, 4), (1, 4)]
    assert trainer.acc_shapes == [(1, 4)]
    assert trainer.denominators == [3]
    metric = trainer.custom_metrics["train"]["loss_c0"].values
    assert [item.tolist() for item in metric] == [[0.0, 2.0, 3.0, 4.0, 6.0, 7.0]]
    assert tuple(outputs.loss.shape) == (1, 8)
    assert trainer.template.compute_sft_loss.__func__ is _Template.compute_sft_loss
    assert "labels" not in inputs


def test_unrelated_index_error_propagates_and_restores(wrapped, monkeypatch):
    _install_sequence_parallel(monkeypatch)

    class _Boom(_Template):
        def compute_sft_loss(self, *args, **kwargs):
            self.forwards += 1
            raise IndexError("not the channel slice")

    trainer = _Trainer(_Boom())
    with pytest.raises(IndexError, match="not the channel slice"):
        wrapped(trainer, trainer.model, _batch())
    assert trainer.template.forwards == 1
    assert trainer.args.enable_channel_loss is True
    assert trainer.template.compute_sft_loss.__func__ is _Boom.compute_sft_loss
    assert trainer.custom_metrics["train"] == {}


def test_channel_off_is_one_passthrough(wrapped, monkeypatch):
    _install_sequence_parallel(monkeypatch)
    trainer = _Trainer()
    trainer.args.enable_channel_loss = False
    loss = wrapped(trainer, trainer.model, _batch())
    assert float(loss) == pytest.approx(28.0 / 3)
    assert trainer.template.forwards == 1
    assert trainer.custom_metrics["train"] == {}
    assert trainer.seen == [(1, 4)]
    assert trainer.acc_shapes == [(1, 4)]


def test_sequence_parallel_off_keeps_the_unfixed_slice(wrapped, monkeypatch):
    """Sequence parallel off is not this bug, so the unfixed slice still raises.

    The stub loss stays gathered and two-dimensional.  With the parallel size
    at 1 the wrapper calls the original once, and that body indexes the row
    with the local mask.  The wrapper must not catch an IndexError it did
    not take responsibility for.
    """
    _install_sequence_parallel(monkeypatch)
    trainer = _Trainer()
    trainer.template.sequence_parallel_size = 1
    with pytest.raises(IndexError, match="does not match"):
        wrapped(trainer, trainer.model, _batch())
    assert trainer.template.forwards == 1
    assert trainer.args.enable_channel_loss is True
    assert trainer.custom_metrics["train"]["loss_c0"].values == []
    assert trainer.template.compute_sft_loss.__func__ is _Template.compute_sft_loss


def test_labels_tile_then_apply_position_mask(monkeypatch):
    labels = torch.tensor([[11, -100, 12, 13]])
    _install_sequence_parallel(monkeypatch)
    assert patch.labels_aligned_with(torch.arange(8.0), labels).tolist() == [
        11,
        -100,
        12,
        13,
        11,
        -100,
        12,
        13,
    ]
    _install_sequence_parallel(
        monkeypatch, positions=torch.tensor([[0, 1, 2, 3, -1, 4, 5, -1]])
    )
    assert patch.labels_aligned_with(torch.arange(6.0), labels).tolist() == [
        11,
        -100,
        12,
        13,
        -100,
        12,
    ]
    with pytest.raises(RuntimeError, match="do not match"):
        patch.labels_aligned_with(torch.arange(5.0), labels)


def test_padding_free_asks_the_trainer_for_cu_seqlens(wrapped, monkeypatch):
    _install_sequence_parallel(monkeypatch)
    trainer = _Trainer()
    trainer.template.padding_free = True
    inputs = _batch()
    inputs["position_ids"] = torch.arange(4)
    inputs["logits_to_keep"] = 4
    wrapped(trainer, trainer.model, inputs)
    assert trainer.cu_calls == [(inputs["position_ids"], 4)]
    assert trainer.template.forwards == 1
    assert trainer.denominators == [3]


def test_helper_returns_labels_only_when_asked(monkeypatch):
    _install_sequence_parallel(monkeypatch)

    def original(outputs, labels, enable_dft_loss=False, **kwargs):
        return torch.arange(8.0)

    built = patch.replace_per_token_loss_func_sp(original)
    labels = torch.tensor([[11, -100, 12, 13]])
    assert built(None, labels).tolist() == list(range(8))
    loss, aligned = built(None, labels, return_labels=True, enable_dft_loss=True)
    assert loss.tolist() == list(range(8))
    assert aligned.tolist() == [11, -100, 12, 13, 11, -100, 12, 13]

    def already(outputs, labels, enable_dft_loss=False, return_labels=False, **kwargs):
        return "fixed"

    assert patch.replace_per_token_loss_func_sp(already) is None


def test_wraps_audited_signatures():
    loss = patch.replace_compute_loss(_swift_compute_loss)
    assert loss.__wrapped__ is _swift_compute_loss
    assert loss.__code__.co_varnames[:5] == (
        "self",
        "model",
        "inputs",
        "return_outputs",
        "num_items_in_batch",
    )

    def helper(outputs, labels, enable_dft_loss=False, **kwargs):
        return outputs

    wrapped_helper = patch.replace_per_token_loss_func_sp(helper)
    assert wrapped_helper.__code__.co_varnames[:5] == (
        "outputs",
        "labels",
        "enable_dft_loss",
        "return_labels",
        "kwargs",
    )


@pytest.mark.parametrize(
    ("distribution", "version", "allowed"),
    [
        ("ms-swift", "4.5.2", False),
        ("ms-swift", "4.5.3", True),
        ("ms-swift", "4.5.3rc0", False),
        ("ms-swift", "4.6.0rc1", False),
        ("ms-swift", "4.6.0", False),
        ("ms-swift", "4.6.1", False),
        ("ms-swift", "4.5.3+musa", True),
        ("torch", "2.13.0", True),
        ("torch-musa", "2.7.1", True),
    ],
)
def test_registration_gate_and_reversible_bindings(
    engine, stub_module, monkeypatch, distribution, version, allowed
):
    from training_musa_adaptor._engine import compat

    class _Utils:
        @staticmethod
        def per_token_loss_func_sp(outputs, labels, enable_dft_loss=False, **kwargs):
            raise AssertionError("gate test must not execute the helper")

    class _TrainerModule:
        class Seq2SeqTrainer:
            def compute_loss(
                self, model, inputs, return_outputs=False, num_items_in_batch=None
            ):
                raise AssertionError("gate test must not execute compute_loss")

    originals = (
        _Utils.per_token_loss_func_sp,
        _TrainerModule.Seq2SeqTrainer.compute_loss,
    )
    utils = stub_module(
        "swift_utils_gate", per_token_loss_func_sp=_Utils.per_token_loss_func_sp
    )
    trainer = stub_module(
        "swift_trainer_gate", Seq2SeqTrainer=_TrainerModule.Seq2SeqTrainer
    )
    versions = {
        "ms-swift": "4.5.3",
        "torch": "2.13.0.post1",
        "torch-musa": "2.13.0.post1",
    }
    versions[distribution] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    renamed = []
    for item in patch.PATCHES:
        target = item.target
        target = target.replace("swift.trainers.utils", "swift_utils_gate")
        target = target.replace("swift.trainers.seq2seq_trainer", "swift_trainer_gate")
        renamed.append(replace(item, target=target, rebind_prefixes=()))
    engine.register(renamed)
    engine.install()
    records = engine.report()["patches"]
    assert [record["status"] for record in records] == [
        "applied" if allowed else "skipped"
    ] * 2
    if not allowed:
        assert all("does not match" in record["detail"] for record in records)
    bound = (
        utils.per_token_loss_func_sp,
        trainer.Seq2SeqTrainer.compute_loss,
    )
    if allowed:
        assert all(
            current is not original
            for current, original in zip(bound, originals, strict=True)
        )
        assert all(
            current.__wrapped__ is original
            for current, original in zip(bound, originals, strict=True)
        )
    else:
        assert bound == originals
    engine.uninstall()
    assert (
        utils.per_token_loss_func_sp,
        trainer.Seq2SeqTrainer.compute_loss,
    ) == originals
