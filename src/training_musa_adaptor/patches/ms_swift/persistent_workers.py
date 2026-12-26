"""Clear Swift's persistent-worker flag when the loader has no workers.

``dataloader_persistent_workers`` defaults to True and stays True when
``dataloader_num_workers`` resolves to 0, so the loader raises
``ValueError: persistent_workers option needs num_workers > 0``.
``TrainArgumentsMixin.__post_init__`` gains the zero-worker reset added in
55d61570a8 (PR #10123).
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch

__all__ = ["PATCHES"]

_ARGUMENTS = "swift.trainers.arguments"
_ZERO_WORKERS = (
    "Setting args.dataloader_persistent_workers: False because "
    "dataloader_num_workers is 0."
)


def replace_post_init(original: Any) -> Any:
    """Clear persistent workers once Swift resolves zero dataloader workers."""

    @functools.wraps(original)
    def post_init(self):
        original(self)
        workers = getattr(self, "dataloader_num_workers", None)
        if workers == 0 and getattr(self, "dataloader_persistent_workers", False):
            self.dataloader_persistent_workers = False
            logger = getattr(original, "__globals__", {}).get("logger")
            if logger is not None:
                logger.info(_ZERO_WORKERS)

    return post_init


_GATES = ("ms-swift >=4.5.3,<4.6.0",)
_UPSTREAM = (
    "v4.5.3 sdist (tag v4.5.3) against local v4.6.1 (58808cc), which already "
    "contains the fix. swift/trainers/arguments.py "
    "TrainArgumentsMixin.__post_init__ clears dataloader_persistent_workers "
    "when dataloader_num_workers resolves to 0 in 55d61570a8 (PR #10123, "
    "2026-09-17). v4.6.0 (2026-10-13) is the first tag containing that "
    "commit, so the gate stops there."
)

PATCHES = (
    AttrPatch(
        id="ms-swift.trainer.persistent-workers-zero",
        target=f"{_ARGUMENTS}:TrainArgumentsMixin.__post_init__",
        replace=replace_post_init,
        version_gates=_GATES,
        rationale=(
            "dataloader_persistent_workers defaults to True. With "
            "dataloader_num_workers resolved to 0, PyTorch raises "
            "ValueError: persistent_workers option needs num_workers > 0. "
            "4.5.3 does not clear the flag."
        ),
        strategy=(
            "Run the original __post_init__, then set "
            "dataloader_persistent_workers False when the resolved worker "
            "count is 0 and the flag is still True. Positive worker counts "
            "and an explicit False stay as they are. Swift's own logger "
            "emits the 4.6.0 message when it is reachable from the wrapped "
            "function."
        ),
        upstream=_UPSTREAM,
        remove_when=(
            "Remove when __post_init__ already clears the flag. The gate "
            "excludes 4.6.0 and newer, which contain 55d61570a8."
        ),
    ),
)
