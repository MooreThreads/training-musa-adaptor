"""Restore the lazy loader's complete cache when upstream initialization fails.

Only Python loader state is transactional. External hub/kernel registrations
are not undone, and exceptions are never retried or converted into fallback.
This eager-only repair does not add torch.compile support.
"""

from __future__ import annotations

import functools
import threading
from typing import Any

from ..._engine import AttrPatch

# HF targets/callers match v5.16.1; public Torch operations and unchanged
# DeepSpeed partitioner re-audited on the 2.9.0.post1 image. <2.9.1 remains
# a conservative review boundary; see IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


STATE_NAMES = (
    "_loaded_implementation",
    "_flash_fn",
    "_flash_varlen_fn",
    "_flash_with_kvcache_fn",
    "_pad_fn",
    "_unpad_fn",
    "_process_flash_kwargs_fn",
)
#: v5.19.0 publishes a second kwargs builder (paged cache) in the same block; it
#: is restored whenever the audited field set is present on the running module.
OPTIONAL_STATE_NAMES = ("_process_with_kvcache_kwargs_fn",)


def replace_lazy_loader(original: Any) -> Any:
    import torch

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None
    namespace = original.__globals__
    if any(name not in namespace for name in STATE_NAMES):
        raise RuntimeError("Unsupported Transformers flash loader state contract")
    state_names = STATE_NAMES + tuple(
        name for name in OPTIONAL_STATE_NAMES if name in namespace
    )
    lock = threading.RLock()

    @functools.wraps(original)
    def load(implementation, attention_wrapper=None, allow_all_kernels=False):
        with lock:
            before = {name: namespace[name] for name in state_names}
            try:
                return original(
                    implementation,
                    attention_wrapper=attention_wrapper,
                    allow_all_kernels=allow_all_kernels,
                )
            except BaseException:
                namespace.update(before)
                raise

    return load


PATCHES = (
    AttrPatch(
        id="transformers.flash-attention.loader.failure-atomic",
        target="transformers.modeling_flash_attention_utils:lazy_import_flash_attention",
        replace=replace_lazy_loader,
        version_gates=("transformers >=5.4,<5.20", "torch_musa >=2.7.1,<2.9.1,!=2.8.*"),
        rationale="Upstream publishes the implementation name before imports and kwargs processing succeed, poisoning later calls after a hub or ABI exception.",
        strategy="Serialize loader calls on MUSA and restore the audited Python cache fields -- plus the v5.19.0 paged-cache kwargs builder when the running module defines it -- on failure, then rethrow the original exception. Successful sparse/varlen/FA2/FA3 behavior and all arguments delegate. External kernel registrations remain irreversible.",
        upstream="transformers/modeling_flash_attention_utils.py:lazy_import_flash_attention and _lazy_imports; v5.4.0 through v5.19.0 (5.19.0 publishes _process_with_kvcache_kwargs_fn alongside the seven audited fields and returns the two kwargs builders as a second tuple element); v5.3 lacks the kvcache cache field source audit in round report",
        remove_when="Remove when upstream commits the full loader state only on success; verify failed import, failed kwargs introspection, retry and implementation switching without this patch.",
    ),
)
