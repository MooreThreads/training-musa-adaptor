"""Exercise save dispatch with real Bridge imports, without workers or collectives.

Run in the MUSA environment with Megatron-Core on PYTHONPATH. Only the backend
save call is intercepted; this is not a multi-rank checkpoint roundtrip.
"""

from __future__ import annotations

import tempfile
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import training_musa_adaptor as adaptor

adaptor.install()

from megatron.bridge.training import checkpointing as up
from megatron.bridge.training import train as train_module
from megatron.bridge.training.config import CheckpointConfig, OptimizerConfig


class BackendReached(Exception):
    """Stop before disk/collective work in the selected backend."""


def check_save_dispatch(ckpt_format, have_nvrx):
    with (
        tempfile.TemporaryDirectory(prefix="tma-save-dispatch-") as directory,
        ExitStack() as stack,
    ):
        # Model the upstream optional-import contract, even on images with NVRX.
        stack.enter_context(patch.dict(up.__dict__))
        up.__dict__.pop("FileSystemWriterAsync", None)
        up.__dict__.pop("save_state_dict_async_plan", None)
        stack.enter_context(patch.object(up, "HAVE_NVRX", have_nvrx))
        stack.enter_context(
            patch.object(up, "unwrap_model", side_effect=lambda model: model)
        )
        stack.enter_context(patch.object(up, "get_rng_state", return_value=None))
        stack.enter_context(
            patch.object(
                up,
                "get_rerun_state_machine",
                return_value=SimpleNamespace(state_dict=lambda **kw: {}),
            )
        )
        stack.enter_context(patch.object(up, "maybe_save_dataloader_state"))
        stack.enter_context(
            patch.object(
                up, "_get_model_glu_interleave_sizes", return_value=(None, None)
            )
        )
        stack.enter_context(patch.object(up, "is_empty_async_queue", return_value=True))
        stack.enter_context(patch.object(up.fault_tolerance, "on_checkpointing_start"))
        ckpt = CheckpointConfig(
            save=directory,
            ckpt_format=ckpt_format,
            async_save=True,
            async_strategy="mcore",
            fully_parallel_save=False,
        )
        state = SimpleNamespace(
            train_state=SimpleNamespace(step=20),
            cfg=SimpleNamespace(
                checkpoint=ckpt,
                optimizer=OptimizerConfig(),
                rng=SimpleNamespace(data_parallel_random_init=False),
                dataset=None,
                peft=None,
            ),
        )
        model = [SimpleNamespace()]
        pg_collection = SimpleNamespace(dp_cp=None)
        payload = {"model": {}}
        backend = Mock(side_effect=BackendReached)
        if ckpt_format == "torch_dist":
            stack.enter_context(
                patch.object(up, "TorchDistSaveShardedStrategy", return_value=object())
            )
            stack.enter_context(patch.object(up.dist_checkpointing, "save", backend))
        elif have_nvrx:
            stack.enter_context(
                patch.object(
                    up, "preprocess_fsdp_dtensor_state_dict", return_value=payload
                )
            )
            stack.enter_context(
                patch.object(up, "FileSystemWriterAsync", Mock(), create=True)
            )
            stack.enter_context(
                patch.object(up, "save_state_dict_async_plan", backend, create=True)
            )
        else:
            stack.enter_context(
                patch.object(up, "save_fsdp_dtensor_checkpoint", backend)
            )
        try:
            up.save_checkpoint(
                state,
                model,
                None,
                None,
                0,
                prebuilt_state_dict=payload,
                pg_collection=pg_collection,
            )
        except BackendReached:
            pass
        else:
            raise AssertionError("Expected the configured save backend to be called")
        backend.assert_called_once()
        assert (
            backend.call_args.args[0] is payload
            if ckpt_format == "torch_dist" or have_nvrx
            else backend.call_args.args[1] is payload
        )
        if ckpt_format == "torch_dist":
            assert backend.call_args.kwargs["async_sharded_save"] is True
            assert backend.call_args.kwargs["async_strategy"] == "mcore"
        print(f"PASS save dispatch: format={ckpt_format}, HAVE_NVRX={have_nvrx}")


def check_train_optional_entry():
    class TrainBodyReached(Exception):
        pass

    class State:
        @property
        def cfg(self):
            raise TrainBodyReached

    with patch.dict(train_module.__dict__):
        for name in ("OptimizerCudaGraphWrapper", "PagedStashRunner"):
            train_module.__dict__.pop(name, None)
        train_module.HAS_OPTIMIZER_CUDA_GRAPH = False
        train_module.HAS_PAGED_STASHING = False
        try:
            train_module.train(None, [], None, None, None, None, State(), None, None)
        except TrainBodyReached:
            pass
        else:
            raise AssertionError("Expected entry imports to reach the training body")
    print("PASS train entry: optional CUDA graph and paged stashing symbols absent")


if __name__ == "__main__":
    assert adaptor.is_applied("megatron.bridge.muon.checkpointing.save-checkpoint")
    check_save_dispatch("torch_dist", False)
    check_save_dispatch("fsdp_dtensor", False)
    check_save_dispatch("fsdp_dtensor", True)
    check_train_optional_entry()
