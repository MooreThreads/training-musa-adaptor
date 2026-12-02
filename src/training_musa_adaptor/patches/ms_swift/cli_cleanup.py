"""Release CLI-owned MCCL groups after a successful Trainer pipeline."""

from __future__ import annotations

import functools
import sys
from pathlib import Path
from types import FunctionType
from typing import Any

from ..._engine import AttrPatch, compat

_ENTRIES = (
    ("sft", "sft", "sft_main"),
    ("pt", "pretrain", "pretrain_main"),
    ("rlhf", "rlhf", "rlhf_main"),
)


def replace_cli_main(original: Any) -> Any:
    if any(
        compat.distribution_version(name) is None
        for name in ("ms-swift", "torch", "torch-musa")
    ):
        return None
    if type(original) is not FunctionType:
        return None
    cli = next(
        (
            cli
            for cli, module, name in _ENTRIES
            if original.__module__ == f"swift.pipelines.train.{module}"
            and original.__name__ == name
        ),
        None,
    )
    namespace = original.__globals__
    if (
        cli is None
        or namespace.get("__name__") != original.__module__
        or namespace.get("__file__") != original.__code__.co_filename
    ):
        return None
    cli_file = (
        Path(original.__code__.co_filename).resolve().parents[2] / "cli" / f"{cli}.py"
    )

    @functools.wraps(original)
    def main(args=None):
        caller = sys._getframe(1)
        is_cli = (
            caller.f_code.co_name == "<module>"
            and caller.f_globals.get("__name__") == "__main__"
            and caller.f_globals
            is getattr(sys.modules.get("__main__"), "__dict__", None)
            and Path(caller.f_code.co_filename).resolve() == cli_file
            and caller.f_globals.get("__file__") == caller.f_code.co_filename
        )
        del caller
        if not is_cli:
            return original(args)

        import torch

        dist = torch.distributed
        # A caller-owned world must outlive this pipeline. Do not initialize
        # anything just to decide whether cleanup is needed.
        owns_world = dist.is_available() and not dist.is_initialized()
        result = original(args)
        if (
            owns_world
            and dist.is_initialized()
            and str(dist.get_backend()).lower() == "mccl"
            and hasattr(torch, "musa")
            and torch.musa.is_available()
        ):
            # Retain the validated launcher sequence. No barrier, finally or
            # atexit handler: training and cleanup failures propagate as-is.
            torch.musa.synchronize()
            dist.destroy_process_group()
        return result

    return main


_GATES = ("ms-swift >=4.0.0,<4.7.0",)
_UPSTREAM = (
    "Audited swift/cli/{sft,pt,rlhf}.py module bodies and the "
    "swift.pipelines.train.{sft,pretrain,rlhf} *_main entries across every v4 tag "
    "v4.0.0 (5e853413) through v4.6.0 (ad818a2c): cli/pt.py (f0b77e14) and "
    "cli/rlhf.py (4baedb75) are byte-identical over the whole line, cli/sft.py "
    "differs only in the try_init_ray import (swift.ray before v4.3.0, "
    "swift.ray_utils after), and the module-body 'from swift.pipelines import "
    "*_main; *_main()' route matches the caller contract in all of them. v3.x is "
    "excluded: through the v3 tail v3.12.6 (8773ecd0) swift.pipelines does not "
    "exist and swift/cli/{sft,pt,rlhf}.py call swift.llm entries instead. "
    "v4.6.1 (58808cc) is audited and included: "
    "swift/cli/{sft,pt,rlhf}.py and swift/pipelines/train/{sft,pretrain,rlhf}.py "
    "are byte-identical to v4.6.0 (ad818a2c) (0-diff on every file), so the "
    "module-body caller contract and the *_main entries are unchanged. v4.6.1 "
    "is the tail tag of the 4.6 line (upstream ls-remote), so the upper bound "
    "moves to the next unaudited release line: <4.7.0 is an unaudited "
    "conservative boundary, not a proven incompatibility. torch/torch_musa "
    "gates are not declared: cleanup is "
    "decided at runtime by world ownership, MCCL backend and torch.musa "
    "availability, and the distribution presence check above is retained; hardware "
    "validation stays tied to the torch/torch_musa 2.9.0.post1 stack. Megatron "
    "already cleans up and is not targeted. Full comparison table in the ledger's "
    "ms-swift gate-extension record."
)

PATCHES = tuple(
    AttrPatch(
        id=f"ms-swift.{cli}.cli-mccl-cleanup",
        target=f"swift.pipelines.train.{module}:{name}",
        replace=replace_cli_main,
        rebind_prefixes=("swift.pipelines",),
        version_gates=_GATES,
        rationale="Trainer CLI entrypoints return without releasing their MCCL world; leaving teardown to interpreter shutdown can abort an otherwise completed MUSA job.",
        strategy="Match only the direct module-body call from this installation's CLI running as the process main module. After successful pipeline completion, synchronize MUSA and destroy groups only when no world existed at entry and the resulting backend is MCCL. Preserve API callers, borrowed worlds, other backends, return values and exceptions.",
        upstream=_UPSTREAM,
        remove_when="Remove when upstream Trainer CLI owns successful distributed teardown and raw MUSA CLI normal/error exits pass without this patch; never transfer cleanup to general Python API calls.",
    )
    for cli, module, name in _ENTRIES
)
