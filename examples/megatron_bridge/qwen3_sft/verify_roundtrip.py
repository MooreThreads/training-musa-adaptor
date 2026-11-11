"""Bridge multi-GPU roundtrip verification (MUSA patches come from training_musa_adaptor)."""

from __future__ import annotations

import os
import runpy
from pathlib import Path


def _save_megatron_model_async(
    self,
    model,
    path,
    hf_tokenizer_path=None,
    low_memory_save=False,
    hf_tokenizer_kwargs=None,
):
    if low_memory_save:
        raise ValueError(
            "Async roundtrip verification does not support low_memory_save=True"
        )

    from megatron.bridge.training.checkpointing import (
        maybe_finalize_async_save,
        save_checkpoint,
    )
    from megatron.bridge.training.config import (
        CheckpointConfig,
        ConfigContainer,
        LoggerConfig,
    )
    from megatron.bridge.training.state import GlobalState
    from megatron.bridge.training.utils.pg_utils import get_pg_collection
    from megatron.core.optimizer import OptimizerConfig
    from megatron.core.utils import get_model_config

    tokenizer_config = None
    if hf_tokenizer_path is not None:
        from megatron.bridge.training.tokenizers.config import TokenizerConfig

        tokenizer_config = TokenizerConfig(
            tokenizer_type="HuggingFaceTokenizer",
            tokenizer_model=str(hf_tokenizer_path),
            hf_tokenizer_kwargs=hf_tokenizer_kwargs or {},
        )

    async_strategy = os.getenv("ROUNDTRIP_ASYNC_STRATEGY", "mcore")
    if async_strategy not in {"mcore", "nvrx"}:
        raise ValueError(
            f"ROUNDTRIP_ASYNC_STRATEGY must be mcore or nvrx: {async_strategy}"
        )

    state = GlobalState()
    state.cfg = ConfigContainer(
        model=get_model_config(model[0]),
        train=None,
        optimizer=OptimizerConfig(use_distributed_optimizer=False),
        ddp=None,
        scheduler=None,
        dataset=None,
        logger=LoggerConfig(),
        tokenizer=tokenizer_config,
        checkpoint=CheckpointConfig(
            async_save=True,
            async_strategy=async_strategy,
            use_persistent_ckpt_worker=True,
            save=str(path),
            save_optim=False,
            save_rng=False,
            ckpt_format="torch_dist",
            dist_ckpt_optim_fully_reshardable=True,
        ),
        dist=None,
    )
    state.initialize_async_checkpoint_worker()
    try:
        save_checkpoint(
            state=state,
            model=model,
            optimizer=None,
            opt_param_scheduler=None,
            num_floating_point_operations_so_far=0,
            pg_collection=get_pg_collection(model),
            callback_manager=None,
        )
    finally:
        maybe_finalize_async_save(
            state, state.cfg.checkpoint, blocking=True, terminate=True
        )


def main():
    from megatron.bridge import AutoBridge

    AutoBridge.save_megatron_model = _save_megatron_model_async
    workspace_root = Path(
        os.getenv("WORKSPACE_ROOT") or os.getenv("REPO_ROOT") or Path.cwd()
    )
    bridge_home = Path(
        os.getenv("BRIDGE_HOME", str(workspace_root / "Megatron-Bridge"))
    )
    bridge_example = (
        bridge_home / "examples/conversion/hf_megatron_roundtrip_multi_gpu.py"
    )
    runpy.run_path(str(bridge_example), run_name="__main__")


if __name__ == "__main__":
    main()
