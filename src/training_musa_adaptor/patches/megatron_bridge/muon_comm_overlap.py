# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Reviewed function ports from Bridge e89277e13; see docs/BRIDGE_MUON.md."""

from __future__ import annotations

from ..._engine import AttrPatch
from ...backends.bridge import replacement


def CommOverlapConfig_setup(self, model_config, optimizer_config, ddp_config):
    """Set up communication overlap configurations for the model, optimizer, and DDP.

    Args:
        model_config: Model configuration containing parallelism settings
        optimizer_config: Optimizer configuration for gradient overlap settings
        ddp_config: Distributed data parallel configuration
    """
    from megatron.bridge.training.comm_overlap import (
        DistributedDataParallelConfig,
        OptimizerConfig,
        asdict,
        logging,
    )

    from ...ops.bridge_optimizer import uses_distributed_optimizer

    comm_overlap_cfg = self._get_model_comm_overlap_cfgs(model_config, ddp_config)
    self._apply_cfgs(comm_overlap_cfg, model_config)
    if model_config.tp_comm_overlap:
        if comm_overlap_cfg.tp_comm_overlap_cfg is None:
            logging.warning(
                "Tensor parallel overlap: No overlap config provided. Initializing TP comm overlap with the default config."
            )
            model_config.tp_comm_overlap_cfg = None
        else:
            model_config.tp_comm_overlap_cfg = asdict(
                comm_overlap_cfg.tp_comm_overlap_cfg
            )
            model_config.tp_comm_overlap_cfg = {
                key: value
                for (key, value) in model_config.tp_comm_overlap_cfg.items()
                if value is not None
            }
        model_config.tp_comm_bootstrap_backend = (
            comm_overlap_cfg.tp_comm_bootstrap_backend
        )
    if (
        isinstance(optimizer_config, OptimizerConfig)
        and isinstance(ddp_config, DistributedDataParallelConfig)
        and (
            ddp_config.use_distributed_optimizer
            or uses_distributed_optimizer(optimizer_config)
        )
    ):
        comm_overlap_cfg = self._get_optimizer_overlap_cfgs(model_config)
        if optimizer_config.optimizer not in ("adam", "sgd"):
            if self.user_comm_overlap_cfg.bucket_size is None:
                comm_overlap_cfg.bucket_size = ddp_config.bucket_size
            if self.user_comm_overlap_cfg.overlap_grad_reduce is None:
                comm_overlap_cfg.overlap_grad_reduce = ddp_config.overlap_grad_reduce
        self._apply_cfgs(comm_overlap_cfg, optimizer_config)
        self._apply_cfgs(comm_overlap_cfg, ddp_config)


PATCHES = (
    AttrPatch(
        id="megatron.bridge.muon.comm_overlap.config.setup",
        target="megatron.bridge.training.comm_overlap:CommOverlapConfig.setup",
        replace=replacement(
            CommOverlapConfig_setup,
            "450a30f0a0cb449f539f311f61416e81c41b305b9441de8bd43a3ef7dff1d913",
            "megatron.bridge.muon.comm_overlap.config.setup",
        ),
        version_gates=("megatron-bridge >=0.6.2,<0.6.3",),
        rationale="Apply distributed overlap settings to layer-wise optimizers while preserving their bucket and reduction defaults.",
        strategy="Replace only the reviewed function; resolve upstream dependencies at call time. Reject source drift.",
        upstream="NVIDIA-NeMo/Megatron-Bridge c0e164ed2 -> e89277e13; docs/BRIDGE_MUON.md",
        remove_when="Remove when upstream implements the supplied patch behavior.",
    ),
)
