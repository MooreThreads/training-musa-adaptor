"""Repair the ms-swift 4.5.3 channel-loss slice under sequence parallel.

Sequence parallel gathers the per-token loss to the full sequence, but
``compute_loss`` still builds channel masks from the pre-gather labels.
The lengths disagree and indexing raises ``IndexError``.

``per_token_loss_func_sp`` grows the ``return_labels`` contract added in
1ac8cc0479 (PR #9977).  ``compute_loss`` calls the original once.  Only
the ``IndexError`` from the channel slice is caught: the metric is
recorded from labels aligned with the loss that call already stored, and
the original is resumed with the channel flag off so reduction and
accuracy still use the pre-gather labels.  The resume returns the stored
outputs instead of calling the model again.  A helper that already
accepts ``return_labels`` is left alone.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any

from ..._engine import AttrPatch

__all__ = ["PATCHES"]

_UTILS = "swift.trainers.utils"
_TRAINER = "swift.trainers.seq2seq_trainer"


def replace_per_token_loss_func_sp(original: Any) -> Any:
    """Return the gathered labels when the 4.5.3 helper drops them.

    The installed helper runs once and its loss is returned unchanged.
    ``return_labels`` only adds the label tensor 4.6.0 returns beside it:
    the gathered length, the local ignore mask repeated across that width,
    and the active sequence-parallel position mask applied to both.
    """

    if _accepts_return_labels(original):
        return None

    @functools.wraps(original)
    def per_token_loss_func_sp(
        outputs, labels, enable_dft_loss=False, return_labels=False, **kwargs
    ):
        loss = original(outputs, labels, enable_dft_loss=enable_dft_loss, **kwargs)
        if not return_labels:
            return loss
        return loss, labels_aligned_with(loss, labels)

    return per_token_loss_func_sp


def _accepts_return_labels(original: Any) -> bool:
    try:
        parameters = inspect.signature(original).parameters
    except (TypeError, ValueError):
        return False
    return "return_labels" in parameters


def labels_aligned_with(loss: Any, labels: Any) -> Any:
    """Labels flattened to ``loss``, preserving the local ignore mask.

    The 4.5.3 helper gathers labels with the loss and then discards them.
    Channel metrics only test ``label != -100`` and use the label count as
    the slice width, so the local shard is repeated out to the gathered
    width.  An active sequence-parallel position mask is applied to that
    gathered layout and shortens it to ``loss``; the mask is read before
    the shortening, because the shortened loss is no longer divisible by
    the batch.
    """
    from swift.sequence_parallel import sequence_parallel

    flat_loss = loss.reshape(-1)
    rows = labels.reshape(labels.shape[0], -1)
    if labels.shape[0] == 0 or flat_loss.numel() % labels.shape[0] != 0:
        # A position mask may already have shortened the loss. The width
        # then comes from the position ids below, not from this division.
        target_width = None
    else:
        target_width = flat_loss.numel() // labels.shape[0]
    position_ids = getattr(sequence_parallel, "real_position_ids", None)
    if position_ids is not None:
        position_ids = sequence_parallel.pad(
            position_ids, padding_value=-1, position_ids=position_ids
        )
        target_width = int(position_ids.reshape(position_ids.shape[0], -1).shape[1])
    if target_width is None:
        raise RuntimeError(
            "sequence-parallel loss is not divisible by the batch and no "
            "position ids describe the gathered width; "
            f"loss {tuple(loss.shape)} labels {tuple(labels.shape)}"
        )
    gathered_rows = _gathered_rows(rows, target_width)
    aligned = gathered_rows.reshape(-1)
    if position_ids is not None and int(position_ids.reshape(-1).min()) == -1:
        flat_positions = position_ids.reshape(-1)
        if flat_positions.shape != aligned.shape:
            raise RuntimeError(
                "sequence-parallel position mask does not match the gathered "
                f"labels; positions {tuple(flat_positions.shape)} "
                f"labels {tuple(aligned.shape)}"
            )
        aligned = aligned[flat_positions >= 0].contiguous()
    if aligned.shape != flat_loss.shape:
        raise RuntimeError(
            "aligned labels do not match the sequence-parallel loss; "
            f"labels {tuple(aligned.shape)} loss {tuple(flat_loss.shape)}"
        )
    return aligned


def _gathered_rows(rows: Any, gathered_width: int) -> Any:
    """Repeat a local shard out to ``gathered_width``.

    The width is the gathered sequence before a position mask shortens it:
    the loss width when no mask is active, otherwise the position-id width.
    """
    local_width = int(rows.shape[1])
    if local_width == gathered_width:
        return rows
    if local_width != 0 and gathered_width % local_width == 0:
        return rows.repeat(1, gathered_width // local_width)
    raise RuntimeError(
        "local labels do not tile the gathered sequence; "
        f"labels {tuple(rows.shape)} gathered width {gathered_width}"
    )


def replace_compute_loss(original: Any) -> Any:
    """Finish the one original call after its channel slice raises.

    4.5.3 gathers the loss, then indexes it with the pre-gather mask and
    raises ``IndexError`` before reduction.  The wrapper lets that call
    run and keeps the outputs its forward returned.  Only this path's
    ``IndexError`` is caught.  The metric is recorded from labels aligned
    with the loss already on those outputs, and the original is resumed
    with the channel flag off so reduction and accuracy still use the
    pre-gather labels.  The resume does not call the model: it returns the
    outputs the failed attempt stored.  Every other exception propagates
    with the forward restored.
    """

    @functools.wraps(original)
    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        if not _channel_sequence_parallel(self):
            return original(
                self,
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )
        snapshot = dict(inputs) if isinstance(inputs, dict) else inputs
        captured = _CapturedForward(self.template)
        try:
            return original(
                self,
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )
        except IndexError:
            outputs = captured.outputs
            labels = snapshot.get("labels") if isinstance(snapshot, dict) else None
            if (
                outputs is None
                or labels is None
                or getattr(outputs, "loss", None) is None
            ):
                raise
            _record_channel(self, outputs, labels, snapshot)
            return _finish_without_channel(
                original,
                self,
                model,
                snapshot,
                outputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )
        finally:
            captured.restore()

    return compute_loss


class _CapturedForward:
    """Remember the outputs of the one forward inside the original call.

    4.5.3 does not keep those outputs anywhere a wrapper can see once the
    channel slice raises.  Replacing the template forward for that one
    call records them and still runs the model exactly once.
    """

    def __init__(self, template: Any) -> None:
        self._template = template
        self._forward = template.compute_sft_loss
        self.outputs = None

        def compute_sft_loss(*args, **kwargs):
            self.outputs = self._forward(*args, **kwargs)
            return self.outputs

        template.compute_sft_loss = compute_sft_loss

    def restore(self) -> None:
        self._template.compute_sft_loss = self._forward


def _channel_sequence_parallel(trainer: Any) -> bool:
    args = getattr(trainer, "args", None)
    template = getattr(trainer, "template", None)
    return bool(
        getattr(args, "enable_channel_loss", False)
        and getattr(template, "sequence_parallel_size", 1) > 1
    )


def _record_channel(trainer: Any, outputs: Any, labels: Any, inputs: dict) -> None:
    """Record the 4.6.0 channel slice from the loss the original gathered.

    No second cross entropy: the aligned labels are the local ignore mask
    stretched to ``outputs.loss``.  Padding-free still asks the trainer for
    ``cu_seqlens``; every other layout takes its width from the gathered
    label count.  The denominator is not touched.
    """
    channel_labels = labels_aligned_with(outputs.loss, labels)
    mode = "train" if trainer.model.training else "eval"
    metrics = trainer.custom_metrics[mode]
    channel_loss = outputs.loss.reshape(-1)
    masks = channel_labels.reshape(-1) != -100
    template = trainer.template
    if template.padding_free:
        text_position_ids = (
            None
            if not isinstance(inputs, dict)
            else inputs.get("text_position_ids", inputs.get("position_ids"))
        )
        logits_to_keep = (
            None if not isinstance(inputs, dict) else inputs.get("logits_to_keep")
        )
        cu_seqlens = trainer.get_cu_seqlens(text_position_ids, logits_to_keep)
    else:
        import torch

        seq_len = channel_labels.numel() // labels.shape[0]
        cu_seqlens = torch.arange(labels.shape[0] + 1) * seq_len
    channels = None if not isinstance(inputs, dict) else inputs.get("channel")
    for index in range(int(cu_seqlens.shape[0]) - 1):
        channel = None if channels is None else channels[index]
        bounds = slice(int(cu_seqlens[index]), int(cu_seqlens[index + 1]))
        metrics[f"loss_{channel}"].update(channel_loss[bounds][masks[bounds]])


def _finish_without_channel(original, trainer, model, inputs, outputs, **kwargs):
    """Resume reduction on the outputs the failed attempt already produced.

    The channel flag is the only thing that selects the crashing slice.
    Clearing it for the resume keeps reduction and accuracy on the
    pre-gather labels.  The resumed body must return ``outputs`` rather
    than run the model again; a 4.5.3 body does not, so the wrapper
    supplies the stored outputs through the template for that one call
    and restores both afterwards.  ``inputs`` is the mapping from before
    the failed call, because that body pops labels before the forward.
    """
    template = trainer.template
    forward = template.compute_sft_loss

    def compute_sft_loss(*args, **kwargs):
        return outputs

    enabled = trainer.args.enable_channel_loss
    trainer.args.enable_channel_loss = False
    template.compute_sft_loss = compute_sft_loss
    try:
        return original(trainer, model, inputs, **kwargs)
    finally:
        trainer.args.enable_channel_loss = enabled
        template.compute_sft_loss = forward


_GATES = ("ms-swift >=4.5.3,<4.6.0",)
_UPSTREAM = (
    "v4.5.3 sdist (tag v4.5.3) against local v4.6.1 (58808cc), which already "
    "contains the fix. swift/trainers/utils.py per_token_loss_func_sp learned "
    "return_labels in 1ac8cc0479 (PR #9977, 2026-09-07): GatherLoss still "
    "returns loss and labels together, the sequence-parallel position mask "
    "is applied to both, and return_labels selects the pair. "
    "swift/trainers/seq2seq_trainer.py compute_loss passes "
    "return_labels=enable_channel_loss and, under sequence parallel, builds "
    "the channel mask and the non-padding-free width from those labels "
    "(channel_labels.numel() // labels.shape[0]) rather than the pre-gather "
    "labels.shape[1]. Reduction uses (labels != -100).sum() all-reduced "
    "across the sequence-parallel group, and accuracy keeps the pre-gather "
    "labels. v4.6.0 (2026-10-13) is the first tag containing 1ac8cc0479, so "
    "the gate stops there. A helper that already accepts return_labels makes "
    "the labels factory decline. The two patches target different modules, "
    "so neither uses requires."
)

PATCHES = (
    AttrPatch(
        id="ms-swift.trainer.channel-loss-sp-labels",
        target=f"{_UTILS}:per_token_loss_func_sp",
        replace=replace_per_token_loss_func_sp,
        version_gates=_GATES,
        rationale=(
            "Sequence parallel gathers the per-token loss to the full "
            "sequence. ms-swift 4.5.3 drops the gathered labels, and "
            "compute_loss still slices channel metrics with the pre-gather "
            "labels, raising IndexError."
        ),
        strategy=(
            "If the installed helper already accepts return_labels, decline. "
            "Otherwise call it once for the loss and, when return_labels is "
            "set, also return labels reshaped to that loss: a local shard is "
            "repeated to the gathered width and the active sequence-parallel "
            "position mask is applied. The default call still returns only "
            "the loss."
        ),
        upstream=_UPSTREAM,
        remove_when=(
            "Remove on ms-swift >=4.6.0. The gate already excludes it, and "
            "a helper that already accepts return_labels makes the factory "
            "decline."
        ),
    ),
    AttrPatch(
        id="ms-swift.trainer.channel-loss-sp-metrics",
        target=f"{_TRAINER}:Seq2SeqTrainer.compute_loss",
        replace=replace_compute_loss,
        version_gates=_GATES,
        rationale=(
            "compute_loss in 4.5.3 slices channel metrics with "
            "labels.shape[1] after sequence parallel has gathered the loss "
            "to the full sequence. The mask is the local shard and indexing "
            "raises IndexError."
        ),
        strategy=(
            "Outside channel loss with sequence parallel, call the original "
            "once. On that path, call it once while the template forward is "
            "wrapped so the outputs it returns are kept, and the model still "
            "runs once. When that call raises IndexError, record the channel "
            "metric from labels aligned with the loss on those outputs: the "
            "local ignore mask repeated to the gathered width, the position "
            "mask applied, padding-free still using get_cu_seqlens and every "
            "other layout using the gathered label count as the slice width. "
            "Resume the original with enable_channel_loss held False and the "
            "template forward replaced by the outputs already produced, so "
            "reduction and accuracy keep the pre-gather labels and the model "
            "is not run again. The resume receives the inputs from before "
            "the failed call, because the 4.5.3 body pops labels before the "
            "forward. Restore the flag and the forward afterwards. Any other "
            "IndexError, and any call that is not this path, propagates "
            "unchanged."
        ),
        upstream=_UPSTREAM,
        remove_when=(
            "Remove when compute_loss builds the channel mask and slice "
            "width from the labels returned by per_token_loss_func_sp. The "
            "gate excludes 4.6.0 and newer, which contain 1ac8cc0479."
        ),
    ),
)
