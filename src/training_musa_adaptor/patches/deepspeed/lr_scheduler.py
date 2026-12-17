"""DeepSpeed zero-warmup schedules."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def replace_zero_warmup_get_lr(original: Any) -> Any:
    """No warmup means max LR even before the first scheduler step."""
    import torch

    @functools.wraps(original)
    def get_lr(self):
        musa = getattr(torch, "musa", None)
        if (
            musa is not None
            and musa.is_available()
            and self.warmup_num_steps == 0
            and self.last_batch_iteration < 0
        ):
            return list(self.max_lrs)
        return original(self)

    return get_lr


def replace_warmup_lr_init(original: Any) -> Any:
    """Accept exact zero without moving the scheduler's iteration counter."""
    import torch

    @functools.wraps(original)
    def initialize(
        self,
        optimizer,
        warmup_min_lr=0.0,
        warmup_max_lr=None,
        warmup_num_steps=1000,
        warmup_type="log",
        last_batch_iteration=-1,
    ):
        options = dict(
            warmup_min_lr=warmup_min_lr,
            warmup_max_lr=warmup_max_lr,
            warmup_num_steps=warmup_num_steps,
            warmup_type=warmup_type,
            last_batch_iteration=last_batch_iteration,
        )
        musa = getattr(torch, "musa", None)
        if musa is None or not musa.is_available():
            return original(self, optimizer, **options)
        value = warmup_num_steps
        if type(value) is not int or value != 0:
            return original(self, optimizer, **options)
        # Let the original validate optimizer/groups and establish all fields.
        # Keep last_batch_iteration verbatim, including explicit resume values.
        options["warmup_num_steps"] = 1
        result = original(self, optimizer, **options)
        self.warmup_num_steps = 0
        self.inverse_log_warm_up = 0.0
        if self.last_batch_iteration == -1:
            self._last_lr = self.get_lr()
            for group, lr in zip(
                self.optimizer.param_groups, self._last_lr, strict=True
            ):
                group["lr"] = lr
        return result

    return initialize


PATCHES = (
    AttrPatch(
        id="deepspeed.lr-scheduler.zero-warmup-initial-lr",
        target="deepspeed.runtime.lr_schedules:WarmupLR.get_lr",
        replace=replace_zero_warmup_get_lr,
        version_gates=("deepspeed >=0.19.3,<0.21",),
        rationale="WarmupLR.get_lr returns min_lrs before step zero, which contradicts immediate max_lr for an explicitly requested zero-warmup schedule.",
        strategy="Only in a MUSA process with warmup_num_steps=0 and a negative last_batch_iteration, return a fresh list of max_lrs. Delegate all active, positive-warmup and non-MUSA cases to the captured method, retaining WarmupDecayLR's original decay formula.",
        upstream="WarmupLR.get_lr is byte-identical in 0.19.3-0.19.7 and the installed MUSA fork 0.19.3+3791c4da; the __init__ differences are limited to _format_param binding and the default max-LR list, which the delegating wrapper does not touch. See the scheduler audit evidence. lr_schedules.py is byte-identical across the 0.19.7/0.19.8/0.19.9 sdists, so the same get_lr contract holds through the installed 0.19.9. Upper bound widened to <0.21 on 2026-12-15: lr_schedules.py is byte-identical across the five audited sources.",
        remove_when="Remove with zero-warmup constructor repair once upstream defines zero-warmup LR before step zero and preserves resumed counters and optimizer state.",
    ),
    AttrPatch(
        id="deepspeed.lr-scheduler.zero-warmup",
        target="deepspeed.runtime.lr_schedules:WarmupLR.__init__",
        replace=replace_warmup_lr_init,
        version_gates=("deepspeed >=0.19.3,<0.21",),
        requires=("deepspeed.lr-scheduler.zero-warmup-initial-lr",),
        rationale="DeepSpeed 0.19.3-0.19.7 (and the installed MUSA fork) reject warmup_num_steps=0 although its scheduler formulas naturally define zero warmup as immediate max_lr on the first step; Transformers resume tests use this explicit configuration.",
        strategy="Only in a MUSA process and for exact integer zero, construct through original validation with a temporary positive value, then restore zero warmup. Preserve last_batch_iteration: -1 starts with max_lr, first step is 0, and explicit resumed counters retain the optimizer LR and native get_last_lr precondition. Requires the initial-LR repair; positive warmup, other validation and non-MUSA calls delegate.",
        upstream="deepspeed.runtime.lr_schedules.WarmupLR/WarmupDecayLR __init__, _get_gamma and state_dict in 0.19.3-0.19.7 and the MUSA fork; all reject warmup_num_steps<=0 in __init__, which the wrapper delegates around. lr_schedules.py is byte-identical across the 0.19.7/0.19.8/0.19.9 sdists; 0.19.7+ clamps warmup_num_steps to max(2, ...) after validation, so the wrapper's temporary-value construction (1 -> max(2,1)=2, inverse_log_warm_up=1/log(2)) is safe before it overwrites the real zero, and _get_gamma at warmup=0 returns 1.0 (last_batch_iteration >= 0 is not below it). Upper bound widened to <0.21 on 2026-12-15: lr_schedules.py is byte-identical across the five audited sources.",
        remove_when="Remove when DeepSpeed accepts and specifies zero warmup; validate zero-warmup optimizer step, scheduler state/resume and WarmupDecayLR on MUSA with this patch disabled.",
    ),
)
