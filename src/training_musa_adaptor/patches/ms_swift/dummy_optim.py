"""Pass DeepSpeed's placeholder optimizer through Swift's post-setup.

``SwiftMixin.create_optimizer`` always filters empty parameter groups and
then runs ``_disable_foreach_for_deepspeed`` whenever the callback returns
an optimizer.  Under DeepSpeed that object is ``accelerate.utils.DummyOptim``
until the real optimizer is built, and ``DummyOptim`` has no
``param_groups``.  Reading the attribute raises
``AttributeError: 'DummyOptim' object has no attribute 'param_groups'``
before training starts.

The wrapper keeps Swift's own post-setup for a real optimizer and returns
the placeholder unchanged.  It does not import DeepSpeed or accelerate
unless DeepSpeed is reported available.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch

__all__ = ["PATCHES"]

_MODULE = "swift.trainers.mixin"


def replace_create_optimizer(original: Any) -> Any:
    """Wrap ``SwiftMixin.create_optimizer`` around the DummyOptim hole."""

    @functools.wraps(original)
    def create_optimizer(self, model=None):
        try:
            return original(self, model=model)
        except AttributeError as exc:
            optimizer = _passthrough_optimizer(self, exc)
            if optimizer is None:
                raise
            # DeepSpeed replaces this placeholder once the real optimizer
            # exists.  Do not read ``param_groups`` or rerun the foreach
            # workaround on it.
            self._optimizer_ori = self.optimizer = optimizer
            return optimizer

    return create_optimizer


def _passthrough_optimizer(trainer: Any, exc: AttributeError) -> Any:
    """Return a DummyOptim to pass through, or None if ``exc`` is unrelated.

    Swift stores the callback result on ``trainer.optimizer`` before reading
    ``param_groups``, so a DummyOptim failure leaves that object in place.
    The type is imported only after DeepSpeed is reported available.
    """
    if "param_groups" not in str(exc):
        return None
    optimizer = getattr(trainer, "optimizer", None)
    if optimizer is None:
        return None
    try:
        from accelerate.utils import is_deepspeed_available
    except ImportError:
        return None
    if not is_deepspeed_available():
        return None
    from accelerate.utils import DummyOptim

    if not isinstance(optimizer, DummyOptim):
        return None
    return optimizer


_GATES = ("ms-swift >=4.5.3,<4.7.0",)
_UPSTREAM = (
    "swift/trainers/mixin.py: SwiftMixin.create_optimizer(self, model=None) "
    "assigns ``self._optimizer_ori = self.optimizer = "
    "self.optimizer_callback.create_optimizer(model=model)`` and, when the "
    "result is not None, filters empty parameter groups "
    "(``len(pg['params']) > 0``) before ``_disable_foreach_for_deepspeed()``. "
    "That body is unchanged from the empty-group filter introduced by "
    "7e7545b (in v4.2.0) through the foreach workaround added by PR #10023 "
    "(2026-09-03). Audited unfixed checkout: local tag v4.6.1 (58808cc), "
    "method at lines 1194-1199. The author of modelscope/ms-swift#10904 "
    "reproduced ``AttributeError: 'DummyOptim' object has no attribute "
    "'param_groups'`` on ms-swift 4.5.3, 4.6.0, 4.6.2 and pre-merge main "
    "eb0fcb8; v4.5.3 is therefore the audited lower bound. 4.2.0 through "
    "4.5.2 already filter empty groups but were not audited for a "
    "DummyOptim return, so they stay outside the gate. The upstream fix "
    "merged as a36ec96 (PR #10904, 2026-12-24): when "
    "``is_deepspeed_available()`` is true and the object is "
    "``accelerate.utils.DummyOptim``, return it unchanged; otherwise keep "
    "the empty-group filter and the foreach workaround. Fixed main and "
    "unaudited >=4.7.0 stay outside the gate. ``is_deepspeed_available`` "
    "gates the DummyOptim import, matching the upstream test that a "
    "DeepSpeed-unavailable process must not import DummyOptim."
)

PATCHES = (
    AttrPatch(
        id="ms-swift.trainer.dummy-optim-passthrough",
        target=f"{_MODULE}:SwiftMixin.create_optimizer",
        replace=replace_create_optimizer,
        version_gates=_GATES,
        rationale=(
            "SwiftMixin.create_optimizer reads optimizer.param_groups for "
            "every non-None optimizer. DeepSpeed supplies "
            "accelerate.utils.DummyOptim before its real optimizer exists, "
            "and DummyOptim has no param_groups, so optimizer construction "
            "raises AttributeError."
        ),
        strategy=(
            "Call the original create_optimizer first, so a real optimizer "
            "still drops empty parameter groups and still runs "
            "_disable_foreach_for_deepspeed. If that call raised "
            "AttributeError because the callback returned a DummyOptim, "
            "catch only that error and only when is_deepspeed_available() "
            "is true and the raised object's optimizer is an instance of "
            "accelerate.utils.DummyOptim; restore Swift's _optimizer_ori "
            "and optimizer bindings to that same object and return it "
            "without reading param_groups. Any other exception, a missing "
            "accelerate import, or DeepSpeed being unavailable propagates "
            "unchanged. The DummyOptim import happens only after the "
            "availability check."
        ),
        upstream=_UPSTREAM,
        remove_when=(
            "Remove when the installed ms-swift already returns DummyOptim "
            "before touching param_groups (upstream a36ec96 / PR #10904) "
            "and a fresh process with this patch disabled no longer raises "
            "AttributeError on DeepSpeed optimizer setup. Do not retire "
            "from the merge note alone; the running source has to contain "
            "the guard."
        ),
    ),
)
