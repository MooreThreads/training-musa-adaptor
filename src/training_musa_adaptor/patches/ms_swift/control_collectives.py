"""Keep long I/O ordering barriers off the MUSA device watchdog."""

from __future__ import annotations

import functools
import inspect
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from ..._engine import AttrPatch

_UNSET = object()
_MODULE = "swift.utils.torch_utils"


class _DistributedProxy:
    def __init__(self, original):
        self._original = original
        self._barrier_signature = inspect.signature(original.barrier)
        self._world = None
        self._group = None
        self._active_group = ContextVar("swift_safe_ddp_host_group", default=_UNSET)

    def __getattr__(self, name):
        return getattr(self._original, name)

    def host_group(self):
        dist = self._original
        if not dist.is_initialized() or "mccl" not in str(dist.get_backend()).lower():
            return None
        world = dist.group.WORLD
        if self._world is not world:
            # The original context requires every world rank to participate.
            # Create collectively at context entry, before rank-dependent I/O.
            # Group lifetime belongs to distributed teardown, not patch undo.
            timeout = getattr(getattr(world, "options", None), "_timeout", None)
            if timeout is None:
                import torch

                # A generic ProcessGroup does not expose options; its actual
                # MCCL backend owns the configured timeout.
                timeout = world._get_backend(torch.device("musa")).options._timeout
            group = dist.new_group(backend="gloo", timeout=timeout)
            self._world, self._group = world, group
        return self._group

    def barrier(self, *args, **kwargs):
        self._barrier_signature.bind(*args, **kwargs)
        caller = sys._getframe(1)
        group = self._active_group.get()
        if (
            group is not _UNSET
            and caller.f_globals.get("__name__") == _MODULE
            and caller.f_code.co_name == "safe_ddp_context"
            and not args
            and not kwargs
        ):
            return self._original.barrier(group=group)
        return self._original.barrier(*args, **kwargs)


def replace_dist(original: Any) -> Any:
    return _DistributedProxy(original)


def replace_safe_context(original: Any) -> Any:
    generator = getattr(original, "__wrapped__", None)
    if generator is None:
        return None
    namespace = generator.__globals__

    @functools.wraps(original)
    @contextmanager
    def safe_ddp_context(hash_id, use_barrier=True):
        dist = namespace.get("dist")
        if (
            not isinstance(dist, _DistributedProxy)
            or not use_barrier
            or namespace["_DISABLE_USE_BARRIER"]
            or not namespace["is_dist"]()
        ):
            with original(hash_id, use_barrier):
                yield
            return
        group = dist.host_group()
        if group is None:
            with original(hash_id, use_barrier):
                yield
            return
        token = dist._active_group.set(group)
        try:
            with original(hash_id, use_barrier):
                yield
        finally:
            dist._active_group.reset(token)

    return safe_ddp_context


_GATES = ("ms-swift >=4.0.0,<4.7.0",)
_UPSTREAM = (
    "swift/utils/torch_utils.py: safe_ddp_context, init_process_group, the disable "
    "context, the _DISABLE_USE_BARRIER assign and the .env is_dist import are "
    "AST-identical in every tag v4.0.0 (5e853413) through v4.5.3 (faed594c). "
    "v4.6.0 (ad818a2c) only adds an is_torch_musa_available mccl default-backend "
    "branch in init_process_group, which the proxied dist forwards untouched; "
    "safe_ddp_context is unchanged. Every safe_ddp_context importer across "
    "v4.0.0-v4.6.0 lives under swift.utils, swift.dataset or swift.model, inside "
    "rebind_prefixes. v3.x is excluded: the same function ASTs and the "
    "_DISABLE_USE_BARRIER=False assign already exist from v3.9.3 (aa368293) "
    "through the v3 tail v3.12.6 (8773ecd0), but every safe_ddp_context caller "
    "there lives in swift.llm.* or swift.megatron.*, outside the prefixes, so "
    "stale from-imports keep the unwrapped context; v3.0.0 (6a34e967) lacks the "
    "contract. "
    "v4.6.1 (58808cc) is audited and included: "
    "The whole swift/utils/torch_utils.py is byte-identical to v4.6.0 (ad818a2c) "
    "across every patch target (440 lines, 0-diff), and every safe_ddp_context "
    "caller still lives under swift.utils, swift.dataset or swift.model (dataset "
    "media/preprocessor core/dataset_meta/loader, utils hub_utils and __init__, "
    "model patcher; swift.megatron imports only the disable context). v4.6.1 is "
    "the tail tag of the 4.6 line (upstream ls-remote), so the upper bound moves "
    "to the next unaudited release line: <4.7.0 is an unaudited conservative "
    "boundary, not a proven incompatibility. "
    "torch/torch_musa gates are not declared: the initialized + MCCL-backend "
    "runtime probes gate behavior, and both ProcessGroup timeout API shapes are "
    "handled; hardware validation stays tied to the torch/torch_musa 2.9.0.post1 "
    "stack. Full comparison table in the ledger's ms-swift "
    "gate-extension record."
)

PATCHES = (
    AttrPatch(
        id="ms-swift.safe-ddp.host-barrier-proxy",
        target=f"{_MODULE}:dist",
        replace=replace_dist,
        version_gates=_GATES,
        rationale="MCCL barriers waiting for a master rank's model or dataset I/O hit the device watchdog even when the process-group timeout is longer.",
        strategy="Replace only Swift torch_utils' distributed namespace. Route argument-free barriers directly inside its safe_ddp_context through an active Gloo group; all tensor collectives, explicit barriers and other callers retain their original implementations.",
        upstream=_UPSTREAM,
        remove_when="Long host-I/O ordering in safe_ddp_context completes without the MUSA device watchdog or Swift provides a native host control group; retire together with host-barrier-context.",
    ),
    AttrPatch(
        id="ms-swift.safe-ddp.host-barrier-context",
        target=f"{_MODULE}:safe_ddp_context",
        requires=("ms-swift.safe-ddp.host-barrier-proxy",),
        replace=replace_safe_context,
        rebind_prefixes=("swift.utils", "swift.dataset", "swift.model"),
        version_gates=_GATES,
        rationale="All ranks must create the host group before entering the original master/local-master I/O ordering, including externally initialized distributed jobs.",
        strategy="At collective context entry create one Gloo world group per WORLD identity and scope it with a ContextVar. Delegate the original context, preserving two-phase ordering, locks, disable flag, explicit use_barrier=False and exception behavior. Non-MCCL worlds remain unchanged. Groups live until distributed teardown; patch uninstall does not collectively destroy them.",
        upstream=_UPSTREAM,
        remove_when="Swift handles host ordering natively and slow-I/O, nested contexts, failures and world destruction/reinitialization pass without both IDs.",
    ),
)
