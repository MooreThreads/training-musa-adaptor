"""Load Megatron-LM's test Utils or provide an equivalent built-in distributed helper.

Honors the repository-wide ``MEGATRON_LM_PATH`` convention (see ``AGENTS.md``
and ``tests/conftest.py``). When Megatron-Core is installed from a wheel
(without ``tests/unit_tests/test_utilities.py`` on disk), falls back to a
self-contained ``_BuiltinMcoreUtils`` that actually initializes
``torch.distributed`` instead of silently skipping distributed tests.
"""

from __future__ import annotations

import importlib.util
import os
from datetime import timedelta
from pathlib import Path


def _find_mcore_test_utilities() -> Path | None:
    env_root = os.environ.get("MEGATRON_LM_PATH", "").strip()
    candidates: list[Path] = []
    if env_root:
        candidates.append(Path(env_root) / "tests/unit_tests/test_utilities.py")
    try:
        import megatron.core as _mc

        mc_file = getattr(_mc, "__file__", None)
        if mc_file:
            for parent in Path(mc_file).resolve().parents[:4]:
                candidates.append(parent / "tests/unit_tests/test_utilities.py")
    except Exception:
        pass
    for path in candidates:
        if path.is_file():
            return path
    return None


class _BuiltinMcoreUtils:
    """Self-contained distributed initializer matching Megatron-LM ``Utils``."""

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    inited = False
    store = None

    @staticmethod
    def initialize_distributed() -> None:
        import torch
        from torch._C._distributed_c10d import PrefixStore
        from torch.distributed import rendezvous

        for env_name in (
            "NVTE_FLASH_ATTN",
            "NVTE_FUSED_ATTN",
            "NVTE_UNFUSED_ATTN",
            "NVTE_FLASH_ATTN_V2",
            "NVTE_FLASH_ATTN_V3",
            "NVTE_FLASH_ATTN_V4",
        ):
            os.environ.pop(env_name, None)

        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        _BuiltinMcoreUtils.world_size = world_size
        _BuiltinMcoreUtils.rank = rank
        _BuiltinMcoreUtils.local_rank = local_rank

        try:
            import torch_musa  # noqa: F401
        except Exception:
            pass
        if (
            not torch.distributed.is_nccl_available()
            and hasattr(torch, "musa")
            and torch.musa.is_available()
        ):
            torch.musa.set_device(local_rank % torch.musa.device_count())
            backend = "mccl"
        elif torch.cuda.is_available() and torch.cuda.device_count() > 0:
            torch.cuda.set_device(local_rank % torch.cuda.device_count())
            backend = "nccl"
        else:
            backend = "gloo"

        if not torch.distributed.is_initialized() and rank >= 0:
            master_ip = os.getenv("MASTER_ADDR", "localhost")
            master_port = os.getenv("MASTER_PORT", "29500")
            init_method = f"tcp://{master_ip}:{master_port}"
            rendezvous_iter = rendezvous(
                init_method, rank, world_size, timeout=timedelta(minutes=1)
            )
            store, rank, world_size = next(rendezvous_iter)
            store.set_timeout(timedelta(minutes=1))
            store = PrefixStore("default_pg", store)
            _BuiltinMcoreUtils.store = store
            torch.distributed.init_process_group(
                backend=backend, world_size=world_size, rank=rank, store=store
            )
            torch.distributed.barrier()
        _BuiltinMcoreUtils.inited = True

    @staticmethod
    def destroy_model_parallel() -> None:
        try:
            import megatron.core.parallel_state as ps

            ps.destroy_model_parallel()
        except Exception:
            pass


_UTILS_PATH = _find_mcore_test_utilities()
if _UTILS_PATH is not None:
    _spec = importlib.util.spec_from_file_location(
        "_mcore_unit_test_utilities", _UTILS_PATH
    )
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    Utils = _mod.Utils
else:
    Utils = _BuiltinMcoreUtils


def gpu_device_count() -> int:
    """Return visible CUDA/MUSA device count even when torch_musa autoload is disabled."""
    import torch

    count = torch.cuda.device_count()
    if count > 0:
        return count
    try:
        import torch_musa  # noqa: F401

        musa = getattr(torch, "musa", None)
        if musa is not None:
            return int(musa.device_count())
    except Exception:
        pass
    return 0


__all__ = [
    "Utils",
    "_BuiltinMcoreUtils",
    "_find_mcore_test_utilities",
    "gpu_device_count",
]
