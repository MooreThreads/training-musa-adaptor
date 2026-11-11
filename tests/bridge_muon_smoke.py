"""Run against an unpatched Bridge 0.6.2 on PYTHONPATH; no device work."""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import tempfile
from types import SimpleNamespace

import training_musa_adaptor as adaptor

adaptor.install()

import torch
from megatron.bridge.models import model_provider
from megatron.bridge.training import checkpointing, config, optim, train

from training_musa_adaptor.patches import PATCHES

ports = [p for p in PATCHES if p.id.startswith("megatron.bridge.muon.")]
for port in ports:
    importlib.import_module(port.module_name)
records = {p["id"]: p for p in adaptor.report()["patches"]}
assert all(records[p.id]["status"] == "applied" for p in ports), [
    records[p.id] for p in ports
]
assert config.__file__.startswith("/tmp/tma-bridge-pristine/"), config.__file__
assert "use_layer_wise_param_layout" in model_provider.GetModelKwargs.__optional_keys__
assert config.ConfigContainer.__annotations__["optimizer"] is config.OptimizerConfig
assert (
    config.ConfigContainer.__dataclass_fields__["optimizer"].type
    is config.OptimizerConfig
)
opt = config.OptimizerConfig(optimizer="dist_muon", lr=1e-4, muon_split_glu=True)
opt.finalize()
assert opt.optimizer == "muon" and opt.use_layer_wise_distributed_optimizer
cfg = SimpleNamespace(
    optimizer=opt,
    ddp=config.DistributedDataParallelConfig(use_distributed_optimizer=True),
)
config._validate_and_sync_distributed_optimizer_settings(cfg)
assert not cfg.ddp.use_distributed_optimizer and not opt.use_distributed_optimizer
assert dataclasses.asdict(opt)["muon_split_glu"]
from megatron.bridge.training.utils.omegaconf_utils import process_config_with_overrides

with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as yaml_file:
    yaml_file.write("muon_split_mla: true\nuse_layer_wise_param_layout: true\n")
    yaml_file.flush()
    process_config_with_overrides(opt, config_filepath=yaml_file.name)
assert opt.muon_split_mla and opt.use_layer_wise_param_layout
ckpt = config.CheckpointConfig(
    dist_ckpt_optim_fully_reshardable=True,
    distrib_optim_fully_reshardable_mem_efficient=True,
)
ckpt.finalize()  # validation now lives at container level, where dist is available
assert (
    "use_layer_wise_param_layout"
    in inspect.signature(model_provider.get_model, follow_wrapped=False).parameters
)
assert model_provider.get_model.__kwdefaults__["use_layer_wise_param_layout"] is False
state = {
    "state": {0: {"exp_avg": torch.ones(2), "exp_avg_sq": torch.ones(2), "step": 3}}
}
assert optim._optimizer_state_is_fp32_adam(state)
state["state"][0]["extra"] = torch.ones(2)
assert not optim._optimizer_state_is_fp32_adam(state)
calls = []
train.force_param_sync(
    [SimpleNamespace(start_param_sync=lambda **kw: calls.append(kw))],
    SimpleNamespace(
        prepare_model_params_for_param_sync=lambda: calls.append("prepare")
    ),
)
assert calls == ["prepare", {"force_sync": True}]
assert checkpointing._build_sharded_state_dict_metadata(True, ckpt)[
    "distrib_optim_sharding_type"
]
# Verify actual declarations, defaults, annotations and contextmanager restoration.
originals = {
    p.id: inspect.unwrap(
        getattr(__import__(p.module_name, fromlist=["*"]), p.attr_name)
    )
    for p in ports
    if "." not in p.attr_name
    and inspect.isfunction(
        getattr(__import__(p.module_name, fromlist=["*"]), p.attr_name)
    )
}
adaptor.uninstall()
assert not hasattr(config.OptimizerConfig, "muon_split_glu")
assert (
    config.ConfigContainer.__dataclass_fields__["optimizer"].type
    is config.OptimizerConfig
)
for p in ports:
    if p.id not in originals or p.attr_name == "OptimizerConfig":
        continue
    restored = inspect.unwrap(
        getattr(__import__(p.module_name, fromlist=["*"]), p.attr_name)
    )
    actual = inspect.signature(originals[p.id], follow_wrapped=False)
    expected = inspect.signature(restored, follow_wrapped=False)
    if p.attr_name == "get_model":
        actual = actual.replace(
            parameters=[
                v
                for k, v in actual.parameters.items()
                if not k.startswith("use_layer_wise_")
            ]
        )
    assert actual == expected, (p.id, actual, expected)
print(
    f"PASS: {len(ports)} applied targets; config, defaults, state predicates, sync, and uninstall"
)
