"""Boundaries of the public single-node AutoModel MoE profile and MUSA bias backward."""

from __future__ import annotations

import copy
import importlib.util
import inspect
import os
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from training_musa_adaptor.backends import automodel_support as _support
from training_musa_adaptor.backends.automodel_moe import (
    check_expert_features,
    check_moe_model,
)
from training_musa_adaptor.ops.moe_routes import empty_route_output, run_empty_gather
from training_musa_adaptor.patches.automodel import (
    deepep,
    moe_permute_zerosync,
    moe_public,
    moe_repairs,
    public_torch_bias,
)


def _load_example_recipe_validator():
    path = Path(__file__).resolve().parents[1] / "examples/automodel/_moe_recipe.py"
    spec = importlib.util.spec_from_file_location("_tma_test_moe_recipe", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.validate_moe_recipe


validate_moe_recipe = _load_example_recipe_validator()


def recipe() -> dict:
    return {
        "model": {"backend": {"dispatcher": "deepep", "experts": "gmm"}},
        "distributed": {"strategy": "fsdp2", "ep_size": 2},
    }


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("distributed", "ep_size", 1),
        ("distributed", "ep_size", 3),
        ("distributed", "tp_size", 2),
        ("distributed", "cp_size", 2),
        ("distributed", "pp_size", 2),
        ("distributed", "strategy", "ddp"),
        ("distributed", "activation_checkpointing", "moe"),
        ("distributed", "activation_checkpointing", "selective"),
        ("distributed", "checkpoint_moe_only", True),
        ("distributed", "activation_checkpointing_scope", ["vision"]),
        ("backend", "experts", "te"),
        ("backend", "experts", "torch_mm_mxfp8"),
        ("backend", "dispatcher", "hybridep"),
        ("backend", "dispatcher", "uccl_ep"),
        ("backend", "dispatcher", "nccl_ep"),
        ("backend", "dispatcher", "mok"),
        ("backend", "dispatcher_async_dispatch", True),
        ("backend", "dispatcher_recompute_cache", "combine"),
        ("backend", "dispatcher_equal_token_counts", True),
        ("backend", "dispatcher_capacity_factor", 1.0),
        ("backend", "te_fp8", {}),
        ("backend", "te_nvfp4", {}),
        ("backend", "te_quantization", object()),
        ("root", "fp8", {"enabled": True, "emulate": True}),
        ("root", "qat", {"enabled": True}),
        ("root", "fp8", True),
        ("root", "quantization", {"load_in_4bit": True}),
        ("model", "load_in_8bit", True),
        ("model", "torch_dtype", "float16"),
        ("model", "quantization_config", {"quant_method": "mxfp4"}),
        ("model", "_nvfp4_resident", True),
        (
            "distributed",
            "mp_policy",
            {"param_dtype": "float16", "reduce_dtype": "float32"},
        ),
        (
            "distributed",
            "mp_policy",
            {"param_dtype": "bfloat16", "reduce_dtype": "bfloat16"},
        ),
        (
            "distributed",
            "moe",
            {"mp_policy": {"param_dtype": "float16", "reduce_dtype": "float32"}},
        ),
        (
            "distributed",
            "moe",
            {"mp_policy": {"param_dtype": "bfloat16", "reduce_dtype": "bfloat16"}},
        ),
    ],
)
def test_recipe_refuses_before_construction(section, key, value):
    raw = recipe()
    {
        "distributed": raw["distributed"],
        "backend": raw["model"]["backend"],
        "model": raw["model"],
        "root": raw,
    }[section][key] = value
    with pytest.raises(ValueError, match=key):
        validate_moe_recipe(raw, world_size=4, local_world_size=4)


@pytest.mark.parametrize("ac", [None, False, "off", True, "full"])
def test_recipe_uses_effective_values_and_preserves_input(ac):
    raw = recipe()
    raw["distributed"]["activation_checkpointing"] = ac
    raw.update(
        fp8={"enabled": False, "emulate": True},
        qat={"enabled": False},
        quantization={"load_in_4bit": False, "load_in_8bit": False},
    )
    raw["model"]["backend"]["te_fp8"] = False
    raw["model"]["backend"]["te_nvfp4"] = False
    original = copy.deepcopy(raw)
    choices = validate_moe_recipe(raw, world_size=4, local_world_size=4)
    assert (choices.requested_experts, choices.effective_experts) == ("gmm", "torch_mm")
    assert raw == original
    del raw["model"]["backend"]["dispatcher"]
    raw["distributed"]["ep_size"] = 1
    choices = validate_moe_recipe(raw, world_size=4, local_world_size=4)
    assert (
        choices.requested_dispatcher is None and choices.effective_dispatcher == "torch"
    )


@pytest.mark.parametrize("targets", [[], ["*.q_proj"], ["*.experts"]])
def test_mxfp4_expert_base_rejected_for_every_peft_target(targets):
    raw = recipe()
    raw["peft"] = {"expert_weight_format": "mxfp4", "target_modules": targets}
    with pytest.raises(ValueError, match="peft.expert_weight_format"):
        validate_moe_recipe(raw, world_size=2, local_world_size=2)
    raw["peft"]["expert_weight_format"] = "unquantized"
    assert (
        validate_moe_recipe(raw, world_size=2, local_world_size=2).effective_dispatcher
        == "deepep"
    )


def test_no_multi_node_or_partial_mixed_precision_policy():
    with pytest.raises(ValueError, match="local_world_size"):
        validate_moe_recipe(recipe(), world_size=8, local_world_size=4)
    raw = recipe()
    raw["distributed"]["mp_policy"] = {"param_dtype": "bfloat16"}
    with pytest.raises(ValueError, match="reduce_dtype"):
        validate_moe_recipe(raw, world_size=2, local_world_size=2)
    raw_moe = recipe()
    raw_moe["distributed"]["moe"] = {
        "mp_policy": {"param_dtype": "bfloat16", "reduce_dtype": "float32"}
    }
    assert (
        validate_moe_recipe(
            raw_moe, world_size=2, local_world_size=2
        ).effective_dispatcher
        == "deepep"
    )
    raw_moe["distributed"]["moe"]["mp_policy"] = {"param_dtype": "bfloat16"}
    with pytest.raises(ValueError, match="distributed.moe.mp_policy.reduce_dtype"):
        validate_moe_recipe(raw_moe, world_size=2, local_world_size=2)


def test_zero_edges_skips_graph_work_under_no_grad():
    from training_musa_adaptor.ops.moe_routes import zero_edges

    output = torch.zeros((0, 4))
    weight = torch.randn(2, 4, requires_grad=True)
    with torch.no_grad():
        result = zero_edges(output, weight)
    assert result is output


def test_guard_native_factory_allows_multinode_and_pp_topologies(monkeypatch):
    class FakeGroupedExperts:
        pass

    class FakeGroupedExpertsDeepEP:
        pass

    class FakeMoE:
        pass

    experts_mod = ModuleType("nemo_automodel.components.moe.experts")
    experts_mod.GroupedExperts = FakeGroupedExperts
    experts_mod.GroupedExpertsDeepEP = FakeGroupedExpertsDeepEP
    layers_mod = ModuleType("nemo_automodel.components.moe.layers")
    layers_mod.MoE = FakeMoE
    monkeypatch.setitem(sys.modules, experts_mod.__name__, experts_mod)
    monkeypatch.setitem(sys.modules, layers_mod.__name__, layers_mod)

    class FakeAutoPipeline:
        """Minimal AutoPipeline stand-in: no named_modules/modules, exposes .parts."""

        def __init__(self, parts):
            self.parts = parts

    dense_stage = torch.nn.Sequential(torch.nn.Linear(4, 4))
    next_return: list[object] = [FakeAutoPipeline([dense_stage])]

    fake_dist = SimpleNamespace(is_initialized=lambda: True, get_world_size=lambda: 16)
    fake_torch = SimpleNamespace(
        musa=SimpleNamespace(is_available=lambda: True), distributed=fake_dist
    )
    namespace: dict[str, object] = {"torch": fake_torch, "next_return": next_return}
    exec(
        "def from_config(cls, config, *args, distributed_setup=None, device_mesh=None, "
        "qat_config=None, peft_config=None, fp8_config=None, **kwargs):\n"
        "    return next_return[0]\n",
        namespace,
    )
    orig = namespace["from_config"]
    monkeypatch.setattr(_support, "require_target", lambda *args: True)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")

    wrapped = moe_public.replace_from_config(orig)
    assert wrapped is not None
    setup = SimpleNamespace(
        mesh_context=SimpleNamespace(
            device_mesh=SimpleNamespace(device_type="musa"),
            ep_size=4,
            tp_size=2,
            cp_size=2,
            pp_size=2,
            moe_mesh=SimpleNamespace(
                mesh_dim_names=("ep", "ep_shard"),
                get_group=lambda name: "ep_group",
            ),
        ),
        strategy_config=SimpleNamespace(activation_checkpointing="moe"),
        activation_checkpointing=None,
        moe_parallel_config=None,
    )
    # Multi-node + PP AutoPipeline return (parts=[dense_stage]) passes real check_moe_model.
    built = wrapped(
        object,
        SimpleNamespace(),
        distributed_setup=setup,
        backend=SimpleNamespace(dispatcher="torch", experts="torch_mm"),
    )
    assert isinstance(built, FakeAutoPipeline) and built.parts == [dense_stage]

    # Same pipeline still rejects _nvfp4_resident inside any stage part.
    resident_leaf = torch.nn.Linear(4, 4)
    resident_leaf._nvfp4_resident = True
    next_return[0] = FakeAutoPipeline([torch.nn.Sequential(resident_leaf)])
    with pytest.raises(ValueError, match="_nvfp4_resident"):
        wrapped(
            object,
            SimpleNamespace(),
            distributed_setup=setup,
            backend=SimpleNamespace(dispatcher="torch", experts="torch_mm"),
        )
    next_return[0] = FakeAutoPipeline([dense_stage])

    # With allow_empty_layers=False (e.g. pp_size=1), empty parts still fail.
    with pytest.raises(
        ValueError, match="requires at least one public routed MoE layer"
    ):
        check_moe_model(
            FakeAutoPipeline([dense_stage]),
            dispatcher="torch",
            ep_size=4,
            allow_empty_layers=False,
        )

    # Quantized kwargs are still rejected by default factory guards.
    with pytest.raises(ValueError, match="fp8 must be disabled"):
        wrapped(
            object,
            SimpleNamespace(),
            distributed_setup=setup,
            fp8_config={"enabled": True},
            backend=SimpleNamespace(dispatcher="torch", experts="torch_mm"),
        )

    # Non-divisible world_size % ep_size is still rejected.
    fake_dist.get_world_size = lambda: 10
    with pytest.raises(ValueError, match="must divide world_size=10"):
        wrapped(
            object,
            SimpleNamespace(),
            distributed_setup=setup,
            backend=SimpleNamespace(dispatcher="torch", experts="torch_mm"),
        )


def test_empty_route_output_preserves_zero_edges_for_all_tensors():
    hidden = torch.empty(0, 4, requires_grad=True)
    weights = [torch.randn(2, 4, 4, requires_grad=True) for _ in range(6)]
    probs = torch.empty(0, 1)
    out = empty_route_output(hidden, weights[0], weights[1], probs, *weights[2:])
    out.sum().backward()
    assert out.shape == hidden.shape and hidden.grad is not None
    for weight in weights:
        assert torch.equal(weight.grad, torch.zeros_like(weight))
    assert probs.grad is None


@pytest.mark.parametrize("backend", ["deepep", "torch"])
def test_quantized_peft_base_and_lora_precision_are_checked(backend):
    raw = recipe()
    raw["model"]["backend"]["dispatcher"] = backend
    raw["model"]["config"] = {
        "text_config": {"quantization_config": {"quant_method": "mxfp4"}}
    }
    with pytest.raises(ValueError, match="quantization_config"):
        validate_moe_recipe(raw, world_size=2, local_world_size=2)
    del raw["model"]["config"]
    raw["peft"] = {"lora_dtype": "float16"}
    with pytest.raises(ValueError, match="lora_dtype"):
        validate_moe_recipe(raw, world_size=2, local_world_size=2)


def test_public_patch_registration_ledger_and_retirement():
    from training_musa_adaptor.patches import PATCH_SUITES, PATCHES

    registered = {patch.id for patch in PATCHES}
    default = (
        *deepep.PATCHES,
        *moe_public.PATCHES,
        *moe_repairs.PATCHES,
        *moe_permute_zerosync.PATCHES,
    )
    assert "automodel.kimi-k3.moe-permute-zerosync.dispatch" not in registered
    assert "automodel.moe.segment-bias-grad" not in registered
    assert {patch.id for patch in moe_repairs.PATCHES} == {
        "automodel.moe.lora-empty-matmul",
        "automodel.moe.lora-empty-receive",
    }
    assert {patch.id for patch in moe_permute_zerosync.PATCHES} == {
        "automodel.moe.torch-empty-gather",
    }
    assert {patch.id for patch in default} <= registered
    assert all(PATCH_SUITES[patch.id] == "automodel" for patch in default)
    (bias,) = public_torch_bias.PATCHES
    assert bias.id not in registered
    for patch in (*default, bias):
        assert all(
            "==" not in gate and ".post" not in gate for gate in patch.version_gates
        )
    ledger = (Path(__file__).resolve().parents[1] / "docs/PATCH_LEDGER.md").read_text()
    assert all(f"| `{patch.id}` |" in ledger for patch in (*default, bias))


def test_foreign_generated_backend_init_is_rejected(monkeypatch):
    module = types.ModuleType("foreign_generated_backend")
    module.__file__ = __file__
    monkeypatch.setitem(sys.modules, module.__name__, module)

    class Source:
        __module__ = module.__name__
        dispatcher: str = "deepep"

    module.BackendConfig = dataclass(kw_only=True)(Source)
    monkeypatch.setattr(_support, "_active", Path(__file__).resolve().parent)
    monkeypatch.setattr(_support, "_root_module", sys.modules.get("nemo_automodel"))
    with pytest.raises(RuntimeError, match="origin|changed"):
        moe_public.replace_backend_init(module.BackendConfig.__init__)

    monkeypatch.setattr(_support, "_active", None)
    monkeypatch.setattr(_support, "visible_musa", lambda: False)
    assert moe_public.replace_backend_init(module.BackendConfig.__init__) is None


def test_validate_backend_normalizes_disabled_te_flags_and_rejects_nccl_ep(monkeypatch):
    seen: list[tuple[object, object, str]] = []
    fake_torch = SimpleNamespace(musa=SimpleNamespace(is_available=lambda: True))
    namespace: dict[str, object] = {"torch": fake_torch, "seen": seen}
    exec(
        "def __post_init__(self):\n"
        "    seen.append((self.te_fp8, self.te_nvfp4, self.dispatcher))\n",
        namespace,
    )
    orig_post = namespace["__post_init__"]
    monkeypatch.setattr(_support, "require_target", lambda *args: True)
    wrapped = moe_public.replace_post_init(orig_post)
    assert wrapped is not None

    cfg = SimpleNamespace(
        dispatcher="torch", experts="torch_mm", te_fp8=False, te_nvfp4=False
    )
    wrapped(cfg)
    assert cfg.te_fp8 is None and cfg.te_nvfp4 is None
    assert seen == [(None, None, "torch")]

    bad_nccl = SimpleNamespace(
        dispatcher="nccl_ep", experts="torch_mm", te_fp8=None, te_nvfp4=None
    )
    with pytest.raises(ValueError, match="model.backend.dispatcher"):
        wrapped(bad_nccl)

    bad_te = SimpleNamespace(
        dispatcher="torch", experts="te", te_fp8=None, te_nvfp4=None
    )
    with pytest.raises(ValueError, match="model.backend.experts"):
        wrapped(bad_te)


def test_public_torch_bias_marks_wrapper_and_rejects_foreign_target(monkeypatch):
    class GroupedExperts:
        def _forward_grouped_mm(
            self,
            x,
            token_mask,
            weights,
            indices,
            gate_and_up_projs,
            down_projs,
            gate_up_proj_bias,
            down_proj_bias,
            n_local_experts,
            experts_start_idx,
            post_expert_output=None,
        ):
            return x

    namespace: dict[str, object] = {
        "torch": torch,
        "GroupedExperts": GroupedExperts,
        "_permute_tokens_for_grouped_mm": lambda *a, **k: None,
    }
    exec(
        "def forward(self, x, token_mask, weights, indices, post_expert_output=None):\n"
        "    return x\n",
        namespace,
    )
    orig_forward = namespace["forward"]
    monkeypatch.setattr(
        _support,
        "require_target",
        lambda obj, target: obj in (orig_forward, GroupedExperts._forward_grouped_mm),
    )
    wrapped = public_torch_bias.replace_forward(orig_forward)
    assert wrapped is not None
    assert getattr(wrapped, "_tma_public_torch_bias", False) is True
    # Attempting to wrap an already-wrapped function is declined by origin check.
    assert public_torch_bias.replace_forward(wrapped) is None


def test_torch_empty_gather_pads_zero_rows_and_keeps_edges(monkeypatch):
    seen_shapes: list[tuple[tuple[int, ...], object]] = []

    def orig_grouped_mm(
        self,
        x,
        token_mask,
        weights,
        indices,
        gate_and_up_projs,
        down_projs,
        gate_up_proj_bias,
        down_proj_bias,
        n_local_experts,
        experts_start_idx,
        post_expert_output,
    ):
        seen_shapes.append((tuple(x.shape), post_expert_output))
        return x[:, :4] * weights[:, :1].sum()

    monkeypatch.setattr(_support, "require_target", lambda *args: True)
    wrapped = moe_permute_zerosync.replace_torch_grouped(orig_grouped_mm)
    assert wrapped is not None
    assert inspect.signature(wrapped, follow_wrapped=False) == inspect.signature(
        orig_grouped_mm
    )

    # Non-MUSA zero rows delegates unchanged without padding.
    cpu_x = torch.empty(0, 4, requires_grad=True)
    cpu_w = torch.empty(0, 2, requires_grad=True)
    wrapped(
        None,
        cpu_x,
        torch.empty(0, dtype=torch.bool),
        cpu_w,
        torch.empty(0, 2, dtype=torch.long),
        None,
        None,
        None,
        None,
        2,
        0,
        None,
    )
    assert seen_shapes == [((0, 4), None)]
    seen_shapes.clear()

    # Exercise _run_empty_gather directly: pads 0 -> 1 locally and keeps grad edges.
    post_shapes: list[tuple[int, ...]] = []
    post_weight = torch.randn(4, 4, requires_grad=True)

    def _post(tensor: torch.Tensor) -> torch.Tensor:
        post_shapes.append(tuple(tensor.shape))
        return tensor @ post_weight

    out = run_empty_gather(
        cpu_x,
        torch.empty(0, dtype=torch.bool),
        cpu_w,
        torch.empty(0, 2, dtype=torch.long),
        _post,
        lambda px, pm, pw, pi: orig_grouped_mm(
            None, px, pm, pw, pi, None, None, None, None, 2, 0, None
        ),
    )
    assert seen_shapes == [((1, 4), None)]
    assert post_shapes == [(0, 4)]
    assert out.shape == (0, 4)
    out.sum().backward()
    assert cpu_x.grad is not None and cpu_x.grad.shape == (0, 4)
    assert cpu_w.grad is not None and cpu_w.grad.shape == (0, 2)
    assert post_weight.grad is not None and torch.equal(
        post_weight.grad, torch.zeros_like(post_weight)
    )


def test_public_torch_bias_edges_attaches_bias_grads_on_empty_routes(monkeypatch):
    class FakeMusaTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="musa")

    def _route(indices, weights, mask, n_local, start_idx, *, return_slot_ids=False):
        return (
            torch.empty(0, dtype=torch.long),
            torch.empty(0, dtype=torch.long),
            torch.empty(0, dtype=torch.float32),
            torch.zeros(n_local, dtype=torch.long),
            torch.zeros(n_local, dtype=torch.int32),
        )

    class FakeGroupedExperts:
        pass

    namespace: dict[str, object] = {
        "torch": torch,
        "_permute_tokens_for_grouped_mm": _route,
        "GroupedExperts": FakeGroupedExperts,
    }
    exec(
        "def forward(self, x, token_mask, weights, indices, post_expert_output=None):\n"
        "    return self._forward_grouped_mm(\n"
        "        x, token_mask, weights, indices,\n"
        "        self.gate_and_up_projs, self.down_projs,\n"
        "        self.gate_up_proj_bias, self.down_proj_bias,\n"
        "        2, 0, post_expert_output,\n"
        "    )\n"
        "def _forward_grouped_mm(\n"
        "    self, x, token_mask, weights, indices,\n"
        "    gate_and_up_projs, down_projs, gate_up_proj_bias, down_proj_bias,\n"
        "    n_local_experts, experts_start_idx, post_expert_output,\n"
        "):\n"
        "    layout = _permute_tokens_for_grouped_mm(\n"
        "        indices, weights, token_mask, n_local_experts, experts_start_idx,\n"
        "        return_slot_ids=True,\n"
        "    )\n"
        "    assert layout[0].numel() == 0\n"
        "    y = torch.zeros_like(x)\n"
        "    y[0] = y[0] + (x[0] * 0 @ gate_and_up_projs[0] @ down_projs[0])\n"
        "    return y\n",
        namespace,
    )
    FakeGroupedExperts.forward = namespace["forward"]
    FakeGroupedExperts._forward_grouped_mm = namespace["_forward_grouped_mm"]
    monkeypatch.setattr(_support, "require_target", lambda *args: True)
    wrapped = public_torch_bias.replace_forward(FakeGroupedExperts.forward)
    assert wrapped is not None

    for num_rows in (2, 0):
        gate_up = torch.randn(2, 4, 8, requires_grad=True)
        down = torch.randn(2, 8, 4, requires_grad=True)
        gate_bias = torch.randn(2, 8, requires_grad=True)
        down_bias = torch.randn(2, 4, requires_grad=True)
        owner = SimpleNamespace(
            expert_bias=True,
            use_torch_mm=True,
            gate_and_up_projs=gate_up,
            down_projs=down,
            gate_up_proj_bias=gate_bias,
            down_proj_bias=down_bias,
        )
        raw_x = torch.randn(num_rows, 4, requires_grad=True)
        x = raw_x.as_subclass(FakeMusaTensor)
        x.requires_grad_(True)
        weights = torch.randn(num_rows, 2, requires_grad=True)
        mask = torch.zeros(num_rows, dtype=torch.bool)
        indices = torch.zeros(num_rows, 2, dtype=torch.long)
        out = wrapped(owner, x, mask, weights, indices)
        assert out.shape == (num_rows, 4)
        out.sum().backward()
        assert gate_bias.grad is not None and torch.equal(
            gate_bias.grad, torch.zeros_like(gate_bias)
        )
        assert down_bias.grad is not None and torch.equal(
            down_bias.grad, torch.zeros_like(down_bias)
        )


def test_public_torch_bias_and_empty_repairs_support_per_expert_output(monkeypatch):
    class FakeMusaTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="musa")

    def _route(indices, weights, mask, n_local, start_idx, *, return_slot_ids=False):
        return (
            torch.empty(0, dtype=torch.long),
            torch.empty(0, dtype=torch.long),
            torch.empty(0, dtype=torch.float32),
            torch.zeros(n_local, dtype=torch.long),
            torch.zeros(n_local, dtype=torch.int32),
        )

    def _apply_per_expert_output(fn, values, counts):
        return fn(values, counts)

    class FakeGroupedExperts:
        pass

    ns: dict[str, object] = {
        "torch": torch,
        "_permute_tokens_for_grouped_mm": _route,
        "_apply_per_expert_output": _apply_per_expert_output,
        "GroupedExperts": FakeGroupedExperts,
    }
    exec(
        "def forward(self, x, token_mask, weights, indices, post_expert_output=None, per_expert_output=None):\n"
        "    return self._forward_grouped_mm(\n"
        "        x, token_mask, weights, indices,\n"
        "        self.gate_and_up_projs, self.down_projs,\n"
        "        self.gate_up_proj_bias, self.down_proj_bias,\n"
        "        2, 0, post_expert_output, per_expert_output,\n"
        "    )\n"
        "def _forward_grouped_mm(\n"
        "    self, x, token_mask, weights, indices,\n"
        "    gate_and_up_projs, down_projs, gate_up_proj_bias, down_proj_bias,\n"
        "    n_local_experts, experts_start_idx, post_expert_output, per_expert_output,\n"
        "):\n"
        "    assert per_expert_output is None\n"
        "    y = torch.zeros_like(x)\n"
        "    y[0] = y[0] + (x[0] * 0 @ gate_and_up_projs[0] @ down_projs[0])\n"
        "    return y\n",
        ns,
    )
    FakeGroupedExperts.forward = ns["forward"]
    FakeGroupedExperts._forward_grouped_mm = ns["_forward_grouped_mm"]
    monkeypatch.setattr(_support, "require_target", lambda *args: True)

    wrapped_bias = public_torch_bias.replace_forward(FakeGroupedExperts.forward)
    assert wrapped_bias is not None
    assert inspect.signature(wrapped_bias, follow_wrapped=False) == inspect.signature(
        FakeGroupedExperts.forward
    )

    scale = torch.ones(2, 4, requires_grad=True)
    seen: list[tuple[tuple[int, ...], list[int]]] = []

    def _per_expert(values: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        seen.append((tuple(values.shape), counts.tolist()))
        return values + scale[: counts.numel()].sum() * 0.0

    gate_up = torch.randn(2, 4, 8, requires_grad=True)
    down = torch.randn(2, 8, 4, requires_grad=True)
    gate_bias = torch.randn(2, 8, requires_grad=True)
    down_bias = torch.randn(2, 4, requires_grad=True)
    owner = SimpleNamespace(
        expert_bias=True,
        use_torch_mm=True,
        gate_and_up_projs=gate_up,
        down_projs=down,
        gate_up_proj_bias=gate_bias,
        down_proj_bias=down_bias,
    )
    raw_x = torch.empty(0, 4, requires_grad=True)
    x = raw_x.as_subclass(FakeMusaTensor)
    x.requires_grad_(True)
    out = wrapped_bias(
        owner,
        x,
        torch.zeros(0, dtype=torch.bool),
        torch.zeros(0, 2, requires_grad=True),
        torch.zeros(0, 2, dtype=torch.long),
        per_expert_output=_per_expert,
    )
    assert out.shape == (0, 4)
    assert seen == [((0, 4), [0, 0])]
    out.sum().backward()
    assert scale.grad is not None and torch.equal(scale.grad, torch.zeros_like(scale))

    # Also verify GroupedExperts._forward_grouped_mm empty-gather repair with per_expert_output.
    wrapped_grouped = moe_permute_zerosync.replace_torch_grouped(
        FakeGroupedExperts._forward_grouped_mm
    )
    assert wrapped_grouped is not None
    assert inspect.signature(
        wrapped_grouped, follow_wrapped=False
    ) == inspect.signature(FakeGroupedExperts._forward_grouped_mm)
    scale2 = torch.ones(2, 4, requires_grad=True)
    seen2: list[tuple[tuple[int, ...], list[int]]] = []

    def _per_expert2(values: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        seen2.append((tuple(values.shape), counts.tolist()))
        return values + scale2[: counts.numel()].sum() * 0.0

    out2 = wrapped_grouped(
        owner,
        torch.empty(0, 4, requires_grad=True).as_subclass(FakeMusaTensor),
        torch.zeros(0, dtype=torch.bool),
        torch.zeros(0, 2, requires_grad=True),
        torch.zeros(0, 2, dtype=torch.long),
        gate_up,
        down,
        gate_bias,
        down_bias,
        2,
        0,
        None,
        _per_expert2,
    )
    assert out2.shape == (0, 4)
    assert seen2 == [((0, 4), [0, 0])]
    out2.sum().backward()
    assert scale2.grad is not None and torch.equal(
        scale2.grad, torch.zeros_like(scale2)
    )


def test_lora_empty_router_shaped_matmul_preserves_the_checkpoint_cache():
    from functools import partial

    from torch.utils.checkpoint import (
        CheckpointPolicy,
        checkpoint,
        create_selective_checkpoint_contexts,
    )

    generator = torch.Generator().manual_seed(11)
    left = torch.randn(32, generator=generator, requires_grad=True)
    right = torch.randn(32, 8, generator=generator, requires_grad=True)
    upstream = torch.sin(left @ right).sum()
    expected = torch.autograd.grad(upstream, (left, right))

    def policy(ctx, op, *args, **kw):
        if op == torch.ops.aten.mm.default and args[1].shape == (32, 8):
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    # Exercise the implementation on CPU too, independent of MUSA availability.
    def compute(a, b):
        return moe_repairs._row_matmul(a, b).sin().sum()

    value = checkpoint(
        compute,
        left,
        right,
        use_reentrant=False,
        context_fn=partial(create_selective_checkpoint_contexts, policy),
    )
    got = torch.autograd.grad(value, (left, right))
    for actual, reference in zip(got, expected, strict=True):
        torch.testing.assert_close(actual, reference)


def test_lora_empty_receive_uses_has_dispatched_rows_and_preserves_edges(monkeypatch):
    class FakeDTensor:
        pass

    class FakeMusaTensor:
        def __init__(self, dtype=torch.float32):
            self.device = SimpleNamespace(type="musa")
            self.dtype = dtype

    original_calls: list[object] = []

    def _to_local(t):
        return t

    def _apply_router_weight_fp32(out, probs, dtype):
        return (out.float() * probs.float()).to(dtype)

    namespace: dict[str, object] = {
        "DTensor": FakeDTensor,
        "_to_local": _to_local,
        "_apply_router_weight_fp32": _apply_router_weight_fp32,
        "original_calls": original_calls,
        "GroupedExpertsDeepEPLoRA": SimpleNamespace(
            _has_dispatched_rows=lambda *a: True
        ),
    }
    exec(
        "def forward(self, x, token_mask, weights, indices, post_expert_output=None):\n"
        "    dispatched = self._dispatch_tokens(x, token_mask, weights, indices)\n"
        "    has_rows = self._has_dispatched_rows(dispatched[0], dispatched[1])\n"
        "    original_calls.append((dispatched[0].shape, has_rows))\n"
        "    return dispatched[0]\n",
        namespace,
    )
    orig_forward = namespace["forward"]
    monkeypatch.setattr(_support, "require_target", lambda *args: True)
    saved_cls = namespace["GroupedExpertsDeepEPLoRA"]
    namespace["GroupedExpertsDeepEPLoRA"] = SimpleNamespace()
    with pytest.raises(RuntimeError, match="_has_dispatched_rows"):
        moe_repairs.replace_lora_forward(orig_forward)
    namespace["GroupedExpertsDeepEPLoRA"] = saved_cls
    wrapped = moe_repairs.replace_lora_forward(orig_forward)
    assert wrapped is not None
    assert inspect.signature(wrapped, follow_wrapped=False) == inspect.signature(
        orig_forward
    )

    # Positive branch delegates to original with a single dispatch and row check.
    dispatch_count = 0
    row_check_count = 0
    pos_hidden = torch.ones(2, 4)

    def _dispatch_pos(*a):
        nonlocal dispatch_count
        dispatch_count += 1
        return pos_hidden, torch.tensor([1, 1]), torch.ones(2, 1)

    def _has_rows_pos(h, t):
        nonlocal row_check_count
        row_check_count += 1
        return True

    pos_owner = SimpleNamespace(
        dispatcher_backend="deepep",
        n_routed_experts=4,
        ep_size=2,
        _dispatch_tokens=_dispatch_pos,
        _has_dispatched_rows=_has_rows_pos,
    )
    out = wrapped(pos_owner, FakeMusaTensor(), None, None, None)
    assert out is pos_hidden
    assert dispatch_count == 1 and row_check_count == 1
    assert original_calls == [((2, 4), True)]
    original_calls.clear()

    # Empty branch returns shape [0, 4] and populates grads on all LoRA tensors.
    empty_hidden = torch.empty(0, 4, requires_grad=True)
    empty_probs = torch.empty(0, 1, requires_grad=True)
    base_up = torch.randn(2, 4, 8, requires_grad=False)
    base_down = torch.randn(2, 8, 4, requires_grad=False)
    lora_up_a = torch.randn(2, 4, 2, requires_grad=True)
    lora_up_b = torch.randn(2, 2, 8, requires_grad=True)
    lora_down_a = torch.randn(2, 8, 2, requires_grad=True)
    lora_down_b = torch.randn(2, 2, 4, requires_grad=True)
    empty_owner = SimpleNamespace(
        dispatcher_backend="deepep",
        n_routed_experts=4,
        ep_size=2,
        config=SimpleNamespace(apply_router_weight_after_down=True),
        gate_and_up_projs=base_up,
        down_projs=base_down,
        lora_gate_and_up_A=lora_up_a,
        lora_gate_and_up_B=lora_up_b,
        lora_down_A=lora_down_a,
        lora_down_B=lora_down_b,
        gate_up_proj_bias=None,
        down_proj_bias=None,
        token_dispatcher=SimpleNamespace(token_unpermutation=lambda y: y),
        _dispatch_tokens=lambda *a: (empty_hidden, torch.tensor([0, 0]), empty_probs),
        _has_dispatched_rows=lambda h, t: False,
    )
    empty_out = wrapped(empty_owner, FakeMusaTensor(), None, None, None)
    assert not original_calls
    assert empty_out.shape == (0, 4)
    empty_out.sum().backward()
    for param in (
        empty_hidden,
        empty_probs,
        lora_up_a,
        lora_up_b,
        lora_down_a,
        lora_down_b,
    ):
        assert param.grad is not None and param.grad.shape == param.shape

    # Also verify newer AutoModel per_expert_output signature on GroupedExpertsDeepEPLoRA.forward.
    per_expert_scale = torch.ones(2, 4, requires_grad=True)
    per_expert_seen: list[tuple[tuple[int, ...], list[int]]] = []

    def _per_expert(values: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        per_expert_seen.append((tuple(values.shape), counts.tolist()))
        return values + per_expert_scale[: counts.numel()].sum() * 0.0

    ns_v2 = {
        **namespace,
        "_apply_per_expert_output": lambda fn, values, counts: fn(values, counts),
    }
    exec(
        "def forward(self, x, token_mask, weights, indices, post_expert_output=None, per_expert_output=None):\n"
        "    return self._dispatch_tokens(x, token_mask, weights, indices)[0]\n",
        ns_v2,
    )
    wrapped_v2 = moe_repairs.replace_lora_forward(ns_v2["forward"])
    assert wrapped_v2 is not None
    assert inspect.signature(wrapped_v2, follow_wrapped=False) == inspect.signature(
        ns_v2["forward"]
    )
    empty_hidden_v2 = torch.empty(0, 4, requires_grad=True)
    empty_probs_v2 = torch.empty(0, 1, requires_grad=True)
    empty_owner._dispatch_tokens = lambda *a: (
        empty_hidden_v2,
        torch.tensor([0, 0]),
        empty_probs_v2,
    )
    out_v2 = wrapped_v2(
        empty_owner, FakeMusaTensor(), None, None, None, per_expert_output=_per_expert
    )
    assert out_v2.shape == (0, 4)
    assert per_expert_seen == [((0, 4), [0, 0])]
    out_v2.sum().backward()
    assert per_expert_scale.grad is not None and torch.equal(
        per_expert_scale.grad, torch.zeros_like(per_expert_scale)
    )


def test_public_expert_feature_admission_and_nvfp4_rejection(monkeypatch):
    from training_musa_adaptor import activation

    # Use the exact class identities that the admission function imports.
    experts = ModuleType("nemo_automodel.components.moe.experts")
    peft = ModuleType("nemo_automodel.components._peft.lora_experts")
    layers = ModuleType("nemo_automodel.components.moe.layers")
    for mod, names in (
        (experts, ("GroupedExperts", "GroupedExpertsDeepEP")),
        (peft, ("GroupedExpertsLoRA", "GroupedExpertsDeepEPLoRA")),
        (layers, ("MoE",)),
    ):
        for name in names:
            setattr(mod, name, type(name, (), {}))
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    enabled: set[str] = set()
    monkeypatch.setattr(activation, "is_applied", enabled.__contains__)

    # segment-bias-grad is retired on Torch-MUSA 2.13 and must NOT be required.
    for cls, required in (
        (experts.GroupedExperts, {"automodel.moe.public-torch-bias-edges"}),
        (experts.GroupedExpertsDeepEP, {"automodel.deepep.empty-route-graph"}),
        (peft.GroupedExpertsLoRA, {"automodel.moe.lora-empty-matmul"}),
        (peft.GroupedExpertsDeepEPLoRA, {"automodel.moe.lora-empty-receive"}),
    ):
        obj = cls()
        is_lora = "LoRA" in cls.__name__
        obj.dispatcher_backend = "deepep"
        obj.use_torch_mm = True
        obj.gate_and_up_projs = obj.down_projs = SimpleNamespace(dtype=torch.float32)
        obj.gate_up_proj_bias = obj.down_proj_bias = SimpleNamespace(
            dtype=torch.bfloat16, requires_grad=not is_lora
        )
        for key in (
            "lora_gate_and_up_A",
            "lora_gate_and_up_B",
            "lora_down_A",
            "lora_down_B",
        ):
            setattr(obj, key, SimpleNamespace(dtype=torch.bfloat16))
        for key in required:
            enabled.clear()
            enabled.update(required - {key})
            with pytest.raises(ValueError, match=key):
                check_expert_features(obj)
        enabled.clear()
        enabled.update(required)
        check_expert_features(obj)

        obj._nvfp4_resident = True
        with pytest.raises(ValueError, match="_nvfp4_resident"):
            check_expert_features(obj)
        obj._nvfp4_resident = False

        if is_lora:
            obj.gate_up_proj_bias.requires_grad = True
            with pytest.raises(ValueError, match="bias must be frozen"):
                check_expert_features(obj)

    # check_moe_model rejects _nvfp4_resident on any submodule of a model.
    class _ResidentChild(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._nvfp4_resident = True

    class _ModelWithResident(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.child = _ResidentChild()

    with pytest.raises(ValueError, match="_nvfp4_resident"):
        check_moe_model(_ModelWithResident(), dispatcher="torch", ep_size=1)


_MUSA_BIAS_REGRESSION_SCRIPT = """
import sys
import torch
try:
    import torch_musa  # noqa: F401
except ImportError:
    raise SystemExit(77)

if not hasattr(torch, "musa") or not torch.musa.is_available():
    raise SystemExit(77)

from nemo_automodel.components.models.common.utils import BackendConfig
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.experts import (
    GroupedExperts,
    _apply_bias,
    _segment_reduce_bias_grad,
)

device = torch.device("musa")

# 1) Strict deterministic native _segment_reduce_bias_grad for BF16->FP32/FP64
#    with sparse empty experts and all-zero counts.
torch.use_deterministic_algorithms(True)
gen = torch.Generator(device="cpu").manual_seed(7)
grad_cpu = torch.randn(8, 32, generator=gen, dtype=torch.bfloat16)
grad_musa = grad_cpu.to(device)
counts_cpu = torch.tensor([3, 0, 5, 0], dtype=torch.long)
counts_musa = counts_cpu.to(device)
ref_fp64 = torch.stack(
    (
        grad_cpu[:3].double().sum(0),
        torch.zeros(32, dtype=torch.float64),
        grad_cpu[3:].double().sum(0),
        torch.zeros(32, dtype=torch.float64),
    )
)
for acc_dtype, atol in ((torch.float32, 1e-5), (torch.float64, 1e-12)):
    out_a = _segment_reduce_bias_grad(grad_musa, counts_musa, acc_dtype)
    out_b = _segment_reduce_bias_grad(grad_musa, counts_musa, acc_dtype)
    assert out_a.dtype == acc_dtype and out_a.shape == (4, 32)
    assert torch.equal(out_a, out_b)
    torch.testing.assert_close(out_a.cpu().double(), ref_fp64, atol=atol, rtol=1e-5)
    assert torch.equal(out_a[1], torch.zeros(32, device=device, dtype=acc_dtype))
    assert torch.equal(out_a[3], torch.zeros(32, device=device, dtype=acc_dtype))

all_zero = torch.zeros(4, device=device, dtype=torch.long)
out_zero = _segment_reduce_bias_grad(grad_musa[:0], all_zero, torch.float32)
assert out_zero.shape == (4, 32)
assert torch.equal(out_zero, torch.zeros(4, 32, device=device, dtype=torch.float32))

# 2) Strict deterministic _apply_bias backward on sparse counts.
val = torch.randn(8, 32, generator=gen, dtype=torch.bfloat16).to(device).requires_grad_()
bias = torch.randn(4, 32, generator=gen, dtype=torch.bfloat16).to(device).requires_grad_()
probs = torch.rand(8, 1, generator=gen, dtype=torch.float32).to(device).requires_grad_()
biased = _apply_bias(val, bias, counts_musa, probs)
biased.float().sum().backward()
assert bias.grad is not None and torch.isfinite(bias.grad).all()
assert torch.equal(bias.grad[1], torch.zeros(32, device=device, dtype=torch.bfloat16))
assert torch.equal(bias.grad[3], torch.zeros(32, device=device, dtype=torch.bfloat16))

# 3) Full GroupedExperts BF16 forward/backward with trainable bias and sparse empty
#    experts (warn_only=True because upstream _permute_tokens_for_grouped_mm calls
#    torch.bincount; the bias gradient reduction itself is strictly deterministic).
torch.use_deterministic_algorithms(True, warn_only=True)
cfg = MoEConfig(
    n_routed_experts=4,
    n_shared_experts=0,
    n_activated_experts=2,
    n_expert_groups=1,
    n_limited_groups=1,
    train_gate=True,
    gate_bias_update_factor=0.0,
    aux_loss_coeff=0.0,
    score_func="softmax",
    route_scale=1.0,
    dim=32,
    inter_dim=64,
    moe_inter_dim=64,
    norm_topk_prob=False,
    expert_bias=True,
    expert_activation="swiglu",
    dtype=torch.bfloat16,
)
backend = BackendConfig(dispatcher="torch", experts="torch_mm")
experts_mod = GroupedExperts(cfg, backend=backend).to(device=device, dtype=torch.bfloat16)
with torch.no_grad():
    for param in experts_mod.parameters():
        param.copy_(
            torch.randn(param.shape, generator=gen, dtype=torch.float32).to(
                device=device, dtype=torch.bfloat16
            )
            * 0.02
        )
x_base = torch.randn(6, 32, generator=gen, dtype=torch.bfloat16).to(device)
mask = torch.ones(6, device=device, dtype=torch.bool)
weights_base = torch.full((6, 2), 0.5, device=device, dtype=torch.float32)
indices = torch.tensor(
    [[0, 2], [2, 0], [0, 2], [0, 2], [2, 0], [0, 2]],
    device=device,
    dtype=torch.long,
)

grads_runs = []
for _ in range(2):
    experts_mod.zero_grad(set_to_none=True)
    x = x_base.detach().clone().requires_grad_()
    w = weights_base.detach().clone().requires_grad_()
    y = experts_mod(x, mask, w, indices)
    y.float().sum().backward()
    assert experts_mod.gate_up_proj_bias.grad is not None
    assert experts_mod.down_proj_bias.grad is not None
    assert torch.isfinite(experts_mod.gate_up_proj_bias.grad).all()
    assert torch.isfinite(experts_mod.down_proj_bias.grad).all()
    for empty_idx in (1, 3):
        assert torch.equal(
            experts_mod.gate_up_proj_bias.grad[empty_idx],
            torch.zeros_like(experts_mod.gate_up_proj_bias.grad[empty_idx]),
        )
        assert torch.equal(
            experts_mod.down_proj_bias.grad[empty_idx],
            torch.zeros_like(experts_mod.down_proj_bias.grad[empty_idx]),
        )
    for active_idx in (0, 2):
        assert experts_mod.down_proj_bias.grad[active_idx].abs().max().item() > 0
    grads_runs.append(
        (
            experts_mod.gate_up_proj_bias.grad.clone(),
            experts_mod.down_proj_bias.grad.clone(),
        )
    )
assert torch.equal(grads_runs[0][0], grads_runs[1][0])
assert torch.equal(grads_runs[0][1], grads_runs[1][1])
"""


@pytest.mark.musa
def test_musa_native_segment_reduce_and_grouped_experts_bias_backward(tmp_path):
    """Verify Torch-MUSA 2.13 native segment_reduce and GroupedExperts bias backward."""
    if hasattr(torch, "musa"):
        if not torch.musa.is_available():
            pytest.skip("requires a visible MUSA device")
    elif importlib.util.find_spec("torch_musa") is None:
        pytest.skip("requires torch_musa and a visible MUSA device")
    if importlib.util.find_spec("nemo_automodel") is None:
        pytest.skip("requires nemo_automodel on PYTHONPATH")

    # Run in a fresh subprocess so torch_musa initializes before PyTorch's
    # C++ autograd engine creates device ready queues.
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="0",
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        TRITON_CACHE_DIR=str(tmp_path / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(tmp_path / "inductor"),
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", _MUSA_BIAS_REGRESSION_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode == 77:
        pytest.skip("requires a visible MUSA device")
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_automodel_moe_example_preflight_and_rejection(tmp_path):
    pytest.importorskip("yaml")
    import json

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "examples/automodel/run_moe.sh"
    assert script.is_file()
    recipe_file = tmp_path / "moe_recipe.yaml"
    recipe_file.write_text(
        "recipe: TrainFinetuneRecipeForNextTokenPrediction\n"
        "model:\n"
        "  backend:\n"
        "    attn: sdpa\n"
        "    linear: torch\n"
        "    rms_norm: torch_fp32\n"
        "    rope_fusion: false\n"
        "    experts: torch_mm\n"
        "distributed:\n"
        "  strategy: fsdp2\n"
        "  ep_size: 4\n",
        encoding="utf-8",
    )
    env = dict(
        os.environ,
        PYTHON=sys.executable,
        NPROC_PER_NODE="4",
        PYTHONPATH=str(repo_root / "src"),
        PYTHON_EXEC="/nonexistent/host/python",
    )

    # 1) torch preflight attaches public-torch-bias-edges and stays safe against host PYTHON_EXEC.
    torch_run = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(recipe_file),
            "--dispatcher",
            "torch",
            "--preflight",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert torch_run.returncode == 0, torch_run.stdout + torch_run.stderr
    torch_payload = json.loads(torch_run.stdout)
    assert torch_payload["status"] == "PREFLIGHT_OK"
    assert torch_payload["dispatcher"] == "torch"
    assert torch_payload["public_torch_bias_enabled"] is True
    assert torch_payload["world_size"] == 4
    assert torch_payload["required_deepep_patches"] == []

    # 2) deepep preflight requires ep_size > 1 and lists required DeepEP patches.
    deepep_run = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(recipe_file),
            "--dispatcher",
            "deepep",
            "--preflight",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert deepep_run.returncode == 0, deepep_run.stdout + deepep_run.stderr
    deepep_payload = json.loads(deepep_run.stdout)
    assert deepep_payload["status"] == "PREFLIGHT_OK"
    assert deepep_payload["dispatcher"] == "deepep"
    assert deepep_payload["public_torch_bias_enabled"] is False
    assert (
        "automodel.deepep.empty-route-graph"
        in deepep_payload["required_deepep_patches"]
    )

    # 3) TE backend override and ep_size=1 with deepep are rejected before framework import.
    bad_te = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(recipe_file),
            "--dispatcher",
            "torch",
            "--model.backend.rope_fusion",
            "true",
            "--preflight",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert bad_te.returncode != 0 and "rope_fusion" in bad_te.stderr

    bad_ep = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(recipe_file),
            "--dispatcher",
            "deepep",
            "--distributed.ep_size",
            "1",
            "--preflight",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert bad_ep.returncode != 0 and "ep_size" in bad_ep.stderr

    # 4) Bare boolean and --key=value overrides match NeMo's parser semantics.
    bare_te = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(recipe_file),
            "--dispatcher",
            "torch",
            "--model.backend.te_grouped_tensor",
            "--preflight",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert bare_te.returncode != 0 and "te_grouped_tensor" in bare_te.stderr

    eq_true_te = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(recipe_file),
            "--dispatcher",
            "torch",
            "--model.backend.te_grouped_tensor=true",
            "--preflight",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert eq_true_te.returncode != 0 and "te_grouped_tensor" in eq_true_te.stderr

    eq_false_te = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(recipe_file),
            "--dispatcher",
            "torch",
            "--model.backend.te_grouped_tensor=false",
            "--preflight",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert eq_false_te.returncode == 0, eq_false_te.stdout + eq_false_te.stderr

    # NeMo translate_value keeps "off" as a truthy string (which BackendConfig rejects)
    # and translates "None" to Python None (which BackendConfig accepts).
    off_te = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(recipe_file),
            "--dispatcher",
            "torch",
            "--model.backend.te_grouped_tensor=off",
            "--preflight",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert off_te.returncode != 0 and "te_grouped_tensor" in off_te.stderr

    none_cap = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(recipe_file),
            "--dispatcher",
            "torch",
            "--model.backend.dispatcher_capacity_factor=None",
            "--preflight",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert none_cap.returncode == 0, none_cap.stdout + none_cap.stderr

    # 5) Launcher NPROC_PER_NODE vs --world-size conflict is rejected.
    conflict_env = dict(env, NPROC_PER_NODE="2")
    conflict_run = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(recipe_file),
            "--dispatcher",
            "torch",
            "--world-size",
            "4",
            "--local-world-size",
            "4",
            "--preflight",
        ],
        env=conflict_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert conflict_run.returncode != 0 and "world_size conflict" in conflict_run.stderr

    # 6) Fully-qualified recipe._target_ must match the exact module path.
    canonical_recipe = tmp_path / "canonical_recipe.yaml"
    canonical_recipe.write_text(
        recipe_file.read_text(encoding="utf-8").replace(
            "recipe: TrainFinetuneRecipeForNextTokenPrediction",
            "recipe:\n"
            "  _target_: nemo_automodel.recipes.llm.train_ft.TrainFinetuneRecipeForNextTokenPrediction",
        ),
        encoding="utf-8",
    )
    canonical_run = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(canonical_recipe),
            "--dispatcher",
            "torch",
            "--preflight",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert canonical_run.returncode == 0, canonical_run.stdout + canonical_run.stderr

    bad_recipe = tmp_path / "bad_recipe.yaml"
    bad_recipe.write_text(
        recipe_file.read_text(encoding="utf-8").replace(
            "recipe: TrainFinetuneRecipeForNextTokenPrediction",
            "recipe:\n"
            "  _target_: nonexistent.pkg.TrainFinetuneRecipeForNextTokenPrediction",
        ),
        encoding="utf-8",
    )
    bad_recipe_run = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(bad_recipe),
            "--dispatcher",
            "torch",
            "--preflight",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert (
        bad_recipe_run.returncode != 0 and "unsupported recipe" in bad_recipe_run.stderr
    )
