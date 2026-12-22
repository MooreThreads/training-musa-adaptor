"""Boundaries of the public single-node AutoModel MoE profile and MUSA bias backward."""

from __future__ import annotations

import copy
import importlib.util
import inspect
import json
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


@pytest.mark.parametrize("ac", [None, False, "off", True, "full", "selective"])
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
    del raw["model"]["backend"]["experts"]
    raw["distributed"]["ep_size"] = 1
    choices = validate_moe_recipe(raw, world_size=4, local_world_size=4)
    assert (
        choices.requested_dispatcher is None
        and choices.effective_dispatcher == "torch"
        and choices.requested_experts is None
        and choices.effective_experts == "torch_mm"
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
    dense_stage.config = SimpleNamespace(quantization_config={})
    next_return[0].config = SimpleNamespace(dtype=torch.float16)
    assert (
        check_moe_model(
            next_return[0],
            dispatcher="torch",
            ep_size=1,
            allow_empty_layers=True,
            require_routed_layers=False,
        )
        == 0
    )
    with pytest.raises(ValueError, match="float16"):
        check_moe_model(
            next_return[0],
            dispatcher="torch",
            ep_size=4,
            allow_empty_layers=True,
            require_routed_layers=True,
        )
    del next_return[0].config
    with pytest.raises(ValueError, match="quantization_config"):
        check_moe_model(
            next_return[0],
            dispatcher="torch",
            ep_size=4,
            allow_empty_layers=True,
            require_routed_layers=True,
        )
    del dense_stage.config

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
        experts: str = "torch"

    module.BackendConfig = dataclass(kw_only=True)(Source)
    monkeypatch.setattr(_support, "_active", Path(__file__).resolve().parent)
    monkeypatch.setattr(_support, "_root_module", sys.modules.get("nemo_automodel"))
    with pytest.raises(RuntimeError, match="origin|changed"):
        moe_public.replace_backend_init(module.BackendConfig.__init__)

    monkeypatch.setattr(_support, "_active", None)
    monkeypatch.setattr(_support, "visible_musa", lambda: False)
    assert moe_public.replace_backend_init(module.BackendConfig.__init__) is None


def test_replace_backend_init_pins_musa_dispatcher_and_experts_defaults(monkeypatch):
    module = types.ModuleType("verified_backend_defaults")
    module.torch = SimpleNamespace(musa=SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, module.__name__, module)

    class FakeBackendConfig:
        __module__ = module.__name__
        dispatcher: str = "deepep"
        experts: str = "torch"

    FakeBackendConfig = dataclass(kw_only=True)(FakeBackendConfig)
    monkeypatch.setattr(_support, "require_class_or_method_target", lambda *a: True)

    patched_init = moe_public.replace_backend_init(FakeBackendConfig.__init__)
    assert patched_init is not None
    sig = inspect.signature(patched_init, follow_wrapped=False)
    assert sig.parameters["dispatcher"].default == "torch"
    assert sig.parameters["experts"].default == "torch_mm"

    cfg = FakeBackendConfig.__new__(FakeBackendConfig)
    patched_init(cfg)
    assert (cfg.dispatcher, cfg.experts) == ("torch", "torch_mm")

    explicit = FakeBackendConfig.__new__(FakeBackendConfig)
    patched_init(explicit, dispatcher="torch", experts="torch")
    assert (explicit.dispatcher, explicit.experts) == ("torch", "torch")


@pytest.mark.parametrize(
    "replace,kwargs,error",
    [
        (
            moe_public.replace_from_config,
            {"config": {"num_experts": 4}, "fp8_config": {"enabled": True}},
            "fp8",
        ),
        (
            moe_public.replace_from_config,
            {
                "config": SimpleNamespace(n_routed_experts=8),
                "backend": {},
                "qat_config": {},
            },
            "qat",
        ),
        (
            moe_public.replace_from_config,
            {
                "config": {"text_config": {"num_local_experts": 8}},
                "backend": {"dispatcher": "torch"},
                "load_in_4bit": True,
            },
            "load_in_4bit",
        ),
        (
            moe_public.replace_from_pretrained,
            {"config": {"n_routed_experts": 4}, "quantization_config": {}},
            "quantization_config",
        ),
        (
            moe_public.replace_from_pretrained,
            {
                "backend": SimpleNamespace(dispatcher="torch"),
                "config": {
                    "text_config": {"num_experts": 4, "quantization_config": {}}
                },
            },
            "quantization_config",
        ),
        (
            moe_public.replace_from_pretrained,
            {"backend": {"experts": "gmm"}, "load_in_8bit": True},
            "load_in_8bit",
        ),
    ],
)
def test_ep1_grouped_rejects_quantization_before_factory(
    monkeypatch, replace, kwargs, error
):
    monkeypatch.setattr(_support, "require_target", lambda *args: True)
    monkeypatch.setattr(_support, "musa_module", lambda _: object())

    def factory(cls, *args, **options):
        pytest.fail("quantized request reached native construction")

    wrapped = replace(factory)
    with pytest.raises(ValueError, match=error):
        if replace is moe_public.replace_from_config:
            wrapped(object, **kwargs)
        else:
            wrapped(object, "local-model", **kwargs)


def test_unknown_config_checks_before_first_moe_and_restores_context(monkeypatch):
    monkeypatch.setattr(_support, "require_target", lambda *args: True)
    monkeypatch.setattr(_support, "musa_module", lambda _: object())
    calls = []

    def init(self, config, backend):
        pytest.fail("allocated an expert before rejecting quantization")

    guarded = moe_public.replace_moe_init(init)

    def factory(cls, source, **options):
        calls.append(source)
        guarded(object(), SimpleNamespace(n_routed_experts=2), None)

    wrapped = moe_public.replace_from_pretrained(factory)
    for source in ("unresolved/model", {"custom_router": True}):
        with pytest.raises(ValueError, match="fp8 must be disabled"):
            wrapped(object, source, fp8_config={"enabled": True})
        assert moe_public._BUILD.get() is None
    assert len(calls) == 2


def test_guard_native_factory_respects_subfolder_revision_and_config_overrides(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(_support, "require_target", lambda *args: True)
    monkeypatch.setattr(_support, "musa_module", lambda _: object())

    # Local checkpoint layout: root config.json is quantized MoE, bf16/ is nonquantized,
    # and quant/ is quantized.
    repo = tmp_path / "repo"
    (repo / "bf16").mkdir(parents=True)
    (repo / "quant").mkdir(parents=True)
    base_moe = {
        "model_type": "qwen3_moe",
        "num_experts": 4,
        "num_hidden_layers": 2,
    }
    (repo / "config.json").write_text(
        json.dumps({**base_moe, "quantization_config": {"quant_method": "fp8"}}),
        encoding="utf-8",
    )
    (repo / "bf16" / "config.json").write_text(
        json.dumps(base_moe),
        encoding="utf-8",
    )
    (repo / "quant" / "config.json").write_text(
        json.dumps({**base_moe, "quantization_config": {"quant_method": "fp8"}}),
        encoding="utf-8",
    )

    class _FakeMoE:
        pass

    layers_mod = ModuleType("nemo_automodel.components.moe.layers")
    layers_mod.MoE = _FakeMoE
    experts_mod = ModuleType("nemo_automodel.components.moe.experts")
    experts_mod.GroupedExperts = type("GroupedExperts", (), {})
    experts_mod.GroupedExpertsDeepEP = type("GroupedExpertsDeepEP", (), {})
    monkeypatch.setitem(sys.modules, layers_mod.__name__, layers_mod)
    monkeypatch.setitem(sys.modules, experts_mod.__name__, experts_mod)

    dense_model = torch.nn.Sequential(torch.nn.Linear(8, 8))
    mod_name = "_tma_test_auto_model_stub"
    stub_mod = ModuleType(mod_name)
    stub_mod.torch = SimpleNamespace(
        musa=SimpleNamespace(is_available=lambda: True),
        distributed=SimpleNamespace(
            is_initialized=lambda: False, get_world_size=lambda: 1
        ),
    )
    next_loaded_cfg: list[object] = [SimpleNamespace(**base_moe)]
    factory_body_calls: list[tuple[object, dict[str, object]]] = []

    def _get_hf_config(src, attn_impl=None, **kw):
        return next_loaded_cfg[0]

    stub_mod.get_hf_config = _get_hf_config

    def _init_moe(self, config, backend):
        pytest.fail("allocated an expert before rejecting resolved quantized config")

    guarded_moe_init = moe_public.replace_moe_init(_init_moe)

    exec(
        "def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):\n"
        "    loaded = get_hf_config(pretrained_model_name_or_path, **kwargs)\n"
        "    factory_body_calls.append((pretrained_model_name_or_path, dict(kwargs), loaded))\n"
        "    if kwargs.get('_trigger_moe_init'):\n"
        "        guarded_moe_init(object(), SimpleNamespace(n_routed_experts=2), None)\n"
        "    return dense_model\n"
        "def from_config(cls, config, *args, **kwargs):\n"
        "    factory_body_calls.append((config, dict(kwargs)))\n"
        "    return dense_model\n",
        stub_mod.__dict__
        | {
            "factory_body_calls": factory_body_calls,
            "guarded_moe_init": guarded_moe_init,
            "dense_model": dense_model,
            "SimpleNamespace": SimpleNamespace,
        },
        stub_mod.__dict__,
    )
    stub_mod.from_pretrained.__module__ = mod_name
    stub_mod.from_config.__module__ = mod_name
    monkeypatch.setitem(sys.modules, mod_name, stub_mod)

    wrapped_pre = moe_public.replace_from_pretrained(stub_mod.from_pretrained)
    wrapped_cfg = moe_public.replace_from_config(stub_mod.from_config)

    # 1) subfolder="bf16" reads bf16/config.json (not quantized root) and passes.
    factory_body_calls.clear()
    next_loaded_cfg[0] = SimpleNamespace(**base_moe)
    assert wrapped_pre(object, str(repo), subfolder="bf16") is dense_model
    assert len(factory_body_calls) == 1

    # 2) subfolder="quant" and root (no subfolder) reject before factory body runs.
    factory_body_calls.clear()
    with pytest.raises(ValueError, match="quantization_config must be disabled"):
        wrapped_pre(object, str(repo), subfolder="quant")
    with pytest.raises(ValueError, match="quantization_config must be disabled"):
        wrapped_pre(object, str(repo))
    assert factory_body_calls == []

    # 3) revision skips local root guess and defers to NeMo get_hf_config:
    #    BF16 resolved config passes; quantized resolved config rejects inside get_hf_config
    #    before reaching model construction.
    factory_body_calls.clear()
    next_loaded_cfg[0] = SimpleNamespace(**base_moe)
    assert wrapped_pre(object, str(repo), revision="bf16-branch") is dense_model
    assert len(factory_body_calls) == 1

    factory_body_calls.clear()
    next_loaded_cfg[0] = SimpleNamespace(
        **base_moe, quantization_config={"quant_method": "fp8"}
    )
    with pytest.raises(ValueError, match="quantization_config must be disabled"):
        wrapped_pre(object, "remote/quant-moe", revision="v2")
    assert factory_body_calls == []

    # Combined revision + explicit torch_mm (or EP>1) must STILL check the NeMo-resolved
    # config inside get_hf_config rather than marking checked=True on initial None config.
    factory_body_calls.clear()
    with pytest.raises(ValueError, match="quantization_config must be disabled"):
        wrapped_pre(
            object,
            "remote/quant-moe",
            revision="v2",
            backend={"dispatcher": "torch", "experts": "torch_mm"},
        )
    assert factory_body_calls == []

    factory_body_calls.clear()
    with pytest.raises(ValueError, match="quantization_config must be disabled"):
        wrapped_pre(
            object,
            "remote/quant-moe",
            revision="v2",
            distributed_setup=SimpleNamespace(
                mesh_context=SimpleNamespace(ep_size=2, device_mesh=None)
            ),
        )
    assert factory_body_calls == []

    # 4) Unrecognized resolved config defers to first MoE.__init__, which checks the
    #    actual NeMo-resolved config (not stale None or root config.json).
    factory_body_calls.clear()
    next_loaded_cfg[0] = SimpleNamespace(
        custom_router=True, quantization_config={"quant_method": "fp8"}
    )
    with pytest.raises(ValueError, match="quantization_config must be disabled"):
        wrapped_pre(object, "remote/custom-moe", _trigger_moe_init=True)
    assert len(factory_body_calls) == 1
    assert moe_public._BUILD.get() is None

    # 5) Config override mlp_only_layers turning all layers dense is not misclassified as MoE,
    #    while leaving at least one MoE layer still rejects FP16 before construction.
    moe_cfg = SimpleNamespace(num_experts=4, num_hidden_layers=2, mlp_only_layers=[])
    factory_body_calls.clear()
    assert (
        wrapped_cfg(
            object,
            moe_cfg,
            mlp_only_layers=[0, 1],
            torch_dtype=torch.float16,
        )
        is dense_model
    )
    assert moe_cfg.mlp_only_layers == []
    assert len(factory_body_calls) == 1

    factory_body_calls.clear()
    with pytest.raises(ValueError, match="dtype"):
        wrapped_cfg(
            object,
            moe_cfg,
            mlp_only_layers=[0],
            torch_dtype=torch.float16,
        )
    assert factory_body_calls == []

    # Same override on local subfolder checkpoint in from_pretrained.
    factory_body_calls.clear()
    next_loaded_cfg[0] = SimpleNamespace(**base_moe, mlp_only_layers=[0, 1])
    assert (
        wrapped_pre(
            object,
            str(repo),
            subfolder="bf16",
            mlp_only_layers=[0, 1],
            torch_dtype=torch.float16,
        )
        is dense_model
    )
    assert len(factory_body_calls) == 1

    # 6) Partial nested text_config dict override must merge into existing text_config
    #    rather than discarding nested quantization_config / expert counts.
    vlm_repo = tmp_path / "vlm_quant_repo"
    vlm_repo.mkdir()
    vlm_text_quant = {
        **base_moe,
        "quantization_config": {"quant_method": "fp8"},
    }
    (vlm_repo / "config.json").write_text(
        json.dumps({"model_type": "qwen3_vl_moe", "text_config": vlm_text_quant}),
        encoding="utf-8",
    )
    vlm_cfg = SimpleNamespace(
        model_type="qwen3_vl_moe",
        text_config=SimpleNamespace(**vlm_text_quant),
    )

    factory_body_calls.clear()
    with pytest.raises(ValueError, match="quantization_config must be disabled"):
        wrapped_cfg(
            object,
            vlm_cfg,
            backend={"experts": "torch_mm"},
            text_config={"router_aux_loss_coef": 0.0},
        )
    with pytest.raises(ValueError, match="quantization_config must be disabled"):
        wrapped_pre(
            object,
            str(vlm_repo),
            backend={"experts": "torch_mm"},
            text_config={"router_aux_loss_coef": 0.0},
        )
    # Also rejects when only EP=1 (no explicit torch_mm) because merged text_config
    # still declares routed experts and nested quantization_config.
    with pytest.raises(ValueError, match="quantization_config must be disabled"):
        wrapped_pre(
            object,
            str(vlm_repo),
            text_config={"router_aux_loss_coef": 0.0},
        )
    assert factory_body_calls == []
    assert not hasattr(vlm_cfg.text_config, "router_aux_loss_coef")

    # Partial text_config override setting mlp_only_layers=[0, 1] turns a BF16 VLM
    # all-dense without losing num_hidden_layers.
    vlm_bf16_cfg = SimpleNamespace(
        model_type="qwen3_vl_moe",
        text_config=SimpleNamespace(**base_moe, mlp_only_layers=[]),
    )
    factory_body_calls.clear()
    assert (
        wrapped_cfg(
            object,
            vlm_bf16_cfg,
            text_config={"mlp_only_layers": [0, 1]},
            torch_dtype=torch.float16,
        )
        is dense_model
    )
    assert len(factory_body_calls) == 1
    assert vlm_bf16_cfg.text_config.mlp_only_layers == []


def test_ep1_torch_mm_guardrails_alignment_and_dense_safety(monkeypatch):
    class FakeGroupedExperts:
        pass

    class FakeGroupedExpertsDeepEP:
        pass

    class FakeGroupedExpertsLoRA:
        pass

    class FakeGroupedExpertsDeepEPLoRA:
        pass

    class FakeMoE(torch.nn.Module):
        def __init__(self, expert):
            super().__init__()
            self.experts = expert

    experts_mod = ModuleType("nemo_automodel.components.moe.experts")
    experts_mod.GroupedExperts = FakeGroupedExperts
    experts_mod.GroupedExpertsDeepEP = FakeGroupedExpertsDeepEP
    peft_mod = ModuleType("nemo_automodel.components._peft.lora_experts")
    peft_mod.GroupedExpertsLoRA = FakeGroupedExpertsLoRA
    peft_mod.GroupedExpertsDeepEPLoRA = FakeGroupedExpertsDeepEPLoRA
    layers_mod = ModuleType("nemo_automodel.components.moe.layers")
    layers_mod.MoE = FakeMoE
    monkeypatch.setitem(sys.modules, experts_mod.__name__, experts_mod)
    monkeypatch.setitem(sys.modules, peft_mod.__name__, peft_mod)
    monkeypatch.setitem(sys.modules, layers_mod.__name__, layers_mod)

    # 1) Alignment and use_torch_mm checks on expert instances.
    aligned = FakeGroupedExperts()
    aligned.use_torch_mm = True
    aligned.gate_and_up_projs = SimpleNamespace(dtype=torch.bfloat16, shape=(4, 16, 32))
    aligned.down_projs = SimpleNamespace(dtype=torch.bfloat16, shape=(4, 16, 16))
    check_expert_features(aligned, requested_experts="torch_mm")

    with pytest.raises(ValueError, match="does not match requested experts='torch'"):
        check_expert_features(aligned, requested_experts="torch")

    unaligned = FakeGroupedExperts()
    unaligned.use_torch_mm = True
    unaligned.gate_and_up_projs = SimpleNamespace(
        dtype=torch.bfloat16, shape=(4, 10, 32)
    )
    unaligned.down_projs = SimpleNamespace(dtype=torch.bfloat16, shape=(4, 16, 10))
    with pytest.raises(ValueError, match="not divisible by 8"):
        check_expert_features(unaligned, requested_experts="torch_mm")

    unaligned.use_torch_mm = False
    check_expert_features(unaligned, requested_experts="torch")

    # 2) Direct check_moe_model rejects 0 routed layers when torch_mm is requested.
    dense_model = torch.nn.Sequential(torch.nn.Linear(16, 16))
    with pytest.raises(
        ValueError, match="requires at least one public routed MoE layer"
    ):
        check_moe_model(
            dense_model, dispatcher="torch", ep_size=1, requested_experts="torch_mm"
        )

    # 3) _guard_native_factory enforces EP=1 quantization and explicit mapping routed layers,
    #    without falsely rejecting dense models passing a defaulted BackendConfig object.
    next_return: list[object] = [dense_model]
    fake_dist = SimpleNamespace(is_initialized=lambda: False, get_world_size=lambda: 1)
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
    monkeypatch.setattr(_support, "require_target", lambda *args: True)
    wrapped = moe_public.replace_from_config(namespace["from_config"])
    assert wrapped is not None

    with pytest.raises(ValueError, match="fp8 must be disabled"):
        wrapped(
            object,
            SimpleNamespace(),
            fp8_config={"enabled": True},
            backend={"dispatcher": "torch", "experts": "torch_mm"},
        )

    with pytest.raises(
        ValueError, match="requires at least one public routed MoE layer"
    ):
        wrapped(
            object,
            SimpleNamespace(),
            backend={"dispatcher": "torch", "experts": "torch_mm"},
        )

    # Defaulted dataclass BackendConfig on a dense model stays allowed at EP=1.
    built_dense = wrapped(
        object,
        SimpleNamespace(),
        backend=SimpleNamespace(dispatcher="torch", experts="torch_mm"),
    )
    assert built_dense is dense_model
    dense_model.config = SimpleNamespace(dtype=torch.float16)
    for kwargs in ({}, {"backend": {}}, {"backend": {"dispatcher": "torch"}}):
        assert wrapped(object, {}, torch_dtype=torch.float16, **kwargs) is dense_model
    assert (
        wrapped(
            object,
            {},
            backend=SimpleNamespace(experts="torch_mm"),
            peft_config=SimpleNamespace(lora_dtype=torch.float32),
        )
        is dense_model
    )
    assert (
        wrapped(object, {}, fp8_config={"enabled": True}, quantization_config={})
        is dense_model
    )
    assert wrapped(object, {"num_experts": 0}, torch_dtype=torch.float16) is dense_model
    assert (
        wrapped(object, {"num_experts": 8}, force_hf=True, torch_dtype=torch.float16)
        is dense_model
    )
    with pytest.raises(ValueError, match="float16"):
        wrapped(
            object,
            {},
            force_hf=True,
            backend={"experts": "torch_mm"},
            torch_dtype=torch.float16,
        )
    assert (
        wrapped(
            object,
            {"num_experts": 4, "num_hidden_layers": 2, "mlp_only_layers": [0, 1]},
            torch_dtype=torch.float16,
        )
        is dense_model
    )

    # An actual MoE model at EP=1 passes with aligned torch_mm and fails when unaligned.
    next_return[0] = torch.nn.Sequential(FakeMoE(aligned))
    next_return[0].add_module("dense_sibling", torch.nn.Identity())
    next_return[0].dense_sibling._nvfp4_resident = True
    with pytest.raises(ValueError, match="_nvfp4_resident"):
        wrapped(object, {})
    del next_return[0].dense_sibling._nvfp4_resident
    with pytest.raises(ValueError, match="fp8 must be disabled"):
        wrapped(object, {}, fp8_config={"enabled": True})
    assert wrapped(object, {}) is next_return[0]
    assert wrapped(object, {}, backend={"dispatcher": "torch"}) is next_return[0]
    aligned.use_torch_mm = False
    assert wrapped(object, {}, backend={"experts": "torch"}) is next_return[0]
    aligned.use_torch_mm = True
    wrapped(
        object,
        SimpleNamespace(),
        backend={"dispatcher": "torch", "experts": "torch_mm"},
    )
    unaligned.use_torch_mm = True
    next_return[0] = torch.nn.Sequential(FakeMoE(unaligned))
    with pytest.raises(ValueError, match="not divisible by 8"):
        wrapped(
            object,
            SimpleNamespace(),
            backend={"dispatcher": "torch", "experts": "torch_mm"},
        )


def test_grouped_experts_empty_route_dummy_promotes_to_2d(monkeypatch):
    class FakeMusaTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="musa")

    seen_act_shapes: list[tuple[int, ...]] = []
    seen_non_musa_shapes: list[tuple[int, ...]] = []

    def activation_requiring_2d(x, probs):
        seen_act_shapes.append(tuple(x.shape))
        assert x.ndim == 2 and probs.ndim == 2
        gate, up = torch.chunk(x, 2, dim=-1)
        return (torch.nn.functional.silu(gate) * up) * probs

    def activation_recording(x, probs):
        seen_non_musa_shapes.append(tuple(x.shape))
        gate, up = torch.chunk(x, 2, dim=-1)
        return (torch.nn.functional.silu(gate) * up) * probs

    namespace: dict[str, object] = {"torch": torch}
    exec(
        "def _forward_grouped_mm(\n"
        "    self, x, token_mask, weights, indices,\n"
        "    gate_and_up_projs, down_projs, gate_up_proj_bias, down_proj_bias,\n"
        "    n_local_experts, experts_start_idx, post_expert_output,\n"
        "):\n"
        "    y = torch.zeros_like(x)\n"
        "    output1 = torch.matmul(x[0] * 0, gate_and_up_projs[0])\n"
        "    probs = weights[0, 0, None].unsqueeze(0) if output1.ndim == 2 else weights[0, 0, None]\n"
        "    output1_ = self.expert_activation_grouped(output1, probs)\n"
        "    output2 = torch.matmul(output1_, down_projs[0])\n"
        "    y[0] += output2[0] if output2.ndim == 2 else output2\n"
        "    return y\n",
        namespace,
    )
    monkeypatch.setattr(_support, "require_target", lambda *args: True)
    wrapped = moe_permute_zerosync.replace_torch_grouped(
        namespace["_forward_grouped_mm"]
    )
    assert wrapped is not None

    # 1) Physical zero rows on MUSA -> run_empty_gather + 2D dummy matmul.
    x_zero = torch.empty(0, 16).as_subclass(FakeMusaTensor).requires_grad_(True)
    gate_up = torch.randn(2, 16, 32, requires_grad=True)
    down = torch.randn(2, 16, 16, requires_grad=True)
    w_zero = torch.empty(0, 2, requires_grad=True)
    m_zero = torch.empty(0, dtype=torch.bool)
    i_zero = torch.empty(0, 2, dtype=torch.long)
    owner = SimpleNamespace(
        expert_activation_grouped=activation_requiring_2d,
        expert_bias=False,
        use_mxfp8=False,
    )
    out_zero = wrapped(
        owner, x_zero, m_zero, w_zero, i_zero, gate_up, down, None, None, 2, 0, None
    )
    assert out_zero.shape == (0, 16)
    assert seen_act_shapes == [(1, 32)]
    out_zero.sum().backward()
    assert (
        gate_up.grad is not None and down.grad is not None and x_zero.grad is not None
    )

    # 2) Nonempty physical rows with post_expert_output callback on MUSA ->
    #    _reason() declines zero-sync and runs fallback with 2D dummy matmul.
    seen_act_shapes.clear()
    gate_up = torch.randn(2, 16, 32, requires_grad=True)
    down = torch.randn(2, 16, 16, requires_grad=True)
    x = torch.randn(2, 16).as_subclass(FakeMusaTensor).requires_grad_(True)
    weights = torch.full((2, 2), 0.5, requires_grad=True)
    mask = torch.zeros(2, dtype=torch.bool)
    indices = torch.zeros(2, 2, dtype=torch.long)
    out_cb = wrapped(
        owner,
        x,
        mask,
        weights,
        indices,
        gate_up,
        down,
        None,
        None,
        2,
        0,
        lambda t: t,
    )
    assert out_cb.shape == (2, 16)
    assert seen_act_shapes == [(1, 32)]
    out_cb.sum().backward()
    assert gate_up.grad is not None and down.grad is not None and x.grad is not None

    # 3) Non-MUSA (CPU) input stays on unmodified original implementation (1D dummy).
    cpu_owner = SimpleNamespace(
        expert_activation_grouped=activation_recording,
        expert_bias=False,
        use_mxfp8=False,
    )
    x_cpu = torch.randn(2, 16, requires_grad=True)
    out_cpu = wrapped(
        cpu_owner,
        x_cpu,
        torch.zeros(2, dtype=torch.bool),
        torch.full((2, 2), 0.5, requires_grad=True),
        torch.zeros(2, 2, dtype=torch.long),
        torch.randn(2, 16, 32, requires_grad=True),
        torch.randn(2, 16, 16, requires_grad=True),
        None,
        None,
        2,
        0,
        None,
    )
    assert out_cpu.shape == (2, 16)
    assert seen_non_musa_shapes == [(32,)]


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

    seen_bias_shapes: list[tuple[int, ...]] = []

    def _record_2d_act(t):
        seen_bias_shapes.append(tuple(t.shape))
        assert t.ndim == 2
        return t

    namespace: dict[str, object] = {
        "torch": torch,
        "_permute_tokens_for_grouped_mm": _route,
        "GroupedExperts": FakeGroupedExperts,
        "_record_2d_act": _record_2d_act,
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
        "    out1 = _record_2d_act(torch.matmul(x[0] * 0, gate_and_up_projs[0]))\n"
        "    out2 = torch.matmul(out1, down_projs[0])\n"
        "    y[0] = y[0] + out2[0]\n"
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
    assert seen_bias_shapes == [(1, 8), (1, 8)]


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

    # A dense-only stage still needs the resident check in a routed PP build.
    class _ResidentChild(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._nvfp4_resident = True

    class _ModelWithResident(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.child = _ResidentChild()

    model = _ModelWithResident()
    assert check_moe_model(model, dispatcher="torch", ep_size=1) == 0
    with pytest.raises(ValueError, match="_nvfp4_resident"):
        check_moe_model(
            model,
            dispatcher="torch",
            ep_size=1,
            allow_empty_layers=True,
            require_routed_layers=True,
        )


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


_MUSA_FACTORY_REGRESSION_SCRIPT = """
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
import pytest
import torch
import torch_musa
if not torch.musa.is_available():
    raise SystemExit(77)
from training_musa_adaptor.patches import PATCH_SUITES, automodel

omitted = {
    "automodel.kimi-k3.kda-gate-stash.tilelang",
    "automodel.kimi-k3.kda-chunk.tilelang",
    "automodel.kimi-k3.dsa-indexer.tilelang",
}
selected = [
    pid for pid, suite in PATCH_SUITES.items()
    if suite == "automodel" and pid not in omitted
]
with tempfile.TemporaryDirectory(prefix="tma_factory_cfg_") as tmpdir:
    cfg_file = Path(tmpdir) / "automodel.toml"
    cfg_file.write_text(
        f"[patches]\\nonly = {json.dumps(selected)}\\n",
        encoding="utf-8",
    )
    automodel.install(config_path=str(cfg_file))
from nemo_automodel import NeMoAutoModelForCausalLM as Model
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe.layers import MoE
from nemo_automodel.shared.peft_config import PeftConfig
from transformers import Qwen3Config, Qwen3MoeConfig
from unittest.mock import patch

tiny = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_attention_heads=2,
            num_key_value_heads=2, head_dim=32, num_hidden_layers=1)
options = dict(use_liger_kernel=False, use_sdpa_patching=False, attn_implementation="sdpa",
               trust_remote_code=False)
moe = Qwen3MoeConfig(**tiny, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
                     architectures=["Qwen3MoeForCausalLM"])
moe.save_pretrained(sys.argv[1])
with patch.object(Model, "_build_model", side_effect=AssertionError("reached model construction")):
    with pytest.raises(ValueError, match="quantization_config must be disabled"):
        Model.from_config(moe, quantization_config={})
    for entry in (Model.from_config, Model.from_pretrained):
        with pytest.raises(ValueError, match="quantization_config must be disabled"):
            entry(sys.argv[1], quantization_config={}, local_files_only=True)

for force_hf, extra in ((True, {}), (False, {}), (False, {"backend": BackendConfig(attn="sdpa")})):
    for dtype in (torch.float16, torch.bfloat16):
        cfg = Qwen3Config(**tiny, architectures=["Qwen3ForCausalLM"])
        peft = PeftConfig(lora_dtype=torch.float32, target_modules=["*.q_proj"],
                          use_memory_efficient_lora=False) if dtype == torch.bfloat16 else None
        model = Model.from_config(cfg, force_hf=force_hf, dtype=dtype, peft_config=peft, **options, **extra)
        assert next(model.parameters()).dtype == dtype
        if peft:
            adapters = [p for n, p in model.named_parameters() if "lora_" in n]
            assert adapters and all(p.dtype == torch.float32 for p in adapters)

for forced in (True, False):
    cfg = Qwen3MoeConfig(**tiny, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
                          architectures=["Qwen3MoeForCausalLM" if forced else "UnknownHFOnlyForCausalLM"])
    hf = Model.from_config(cfg, force_hf=forced, dtype=torch.float16, **options)
    assert next(hf.parameters()).dtype == torch.float16
    assert not any(isinstance(m, MoE) for m in hf.modules())

for expert in (None, "torch", "torch_mm"):
    backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", rope_fusion=False,
                            **({"experts": expert} if expert else {}))
    model = Model.from_config(moe, backend=backend, dtype=torch.float32, **options)
    assert [m.experts.use_torch_mm for m in model.modules() if isinstance(m, MoE)] == [expert != "torch"]

# Subfolder & mlp_only_layers override on real NeMoAutoModelForCausalLM:
# root config.json is quantized MoE, bf16/ is nonquantized BF16 MoE.
sub_root = Path(sys.argv[1]).parent / "sub_repo"
(sub_root / "bf16").mkdir(parents=True, exist_ok=True)
moe.save_pretrained(str(sub_root / "bf16"))
root_cfg = json.loads((sub_root / "bf16" / "config.json").read_text(encoding="utf-8"))
root_cfg["quantization_config"] = {"quant_method": "fp8"}
(sub_root / "config.json").write_text(json.dumps(root_cfg), encoding="utf-8")

reached_build = []
with patch.object(Model, "_build_model", side_effect=lambda *a, **kw: reached_build.append(a[0]) or torch.nn.Linear(4, 4)):
    Model.from_pretrained(str(sub_root), subfolder="bf16", local_files_only=True, **options)
    assert len(reached_build) == 1
    with pytest.raises(ValueError, match="quantization_config must be disabled"):
        Model.from_pretrained(str(sub_root), local_files_only=True, **options)
    # Combined revision + explicit torch_mm must reject on resolved quantized config
    # BEFORE reaching _build_model / weight loading.
    with pytest.raises(ValueError, match="quantization_config must be disabled"):
        Model.from_pretrained(
            str(sub_root),
            revision="v2",
            backend={"dispatcher": "torch", "experts": "torch_mm"},
            local_files_only=True,
            **options,
        )
    assert len(reached_build) == 1

# Overriding all layers to dense via mlp_only_layers permits FP16 without MoE rejection.
dense_override = Model.from_config(moe, mlp_only_layers=[0], dtype=torch.float16, **options)
assert not any(isinstance(m, MoE) for m in dense_override.modules())

# Partial nested text_config dict override on a multimodal MoE checkpoint must retain
# nested quantization_config and reject BEFORE _build_model / weight loading.
vlm_sub = Path(sys.argv[1]).parent / "vlm_quant_repo"
vlm_sub.mkdir(parents=True, exist_ok=True)
(vlm_sub / "config.json").write_text(
    json.dumps({
        "model_type": "qwen3_vl_moe",
        "architectures": ["Qwen3VLMoeForConditionalGeneration"],
        "text_config": root_cfg,
    }),
    encoding="utf-8",
)
with patch.object(Model, "_build_model", side_effect=AssertionError("reached model construction")):
    with pytest.raises(ValueError, match="quantization_config must be disabled"):
        Model.from_pretrained(
            str(vlm_sub),
            backend={"experts": "torch_mm"},
            text_config={"router_aux_loss_coef": 0.0},
            local_files_only=True,
            **options,
        )
"""


_MUSA_GROUPED_MM_REGRESSION_SCRIPT = """
import inspect
import torch
try:
    import torch_musa  # noqa: F401
except ImportError:
    raise SystemExit(77)

if not hasattr(torch, "musa") or not torch.musa.is_available():
    raise SystemExit(77)

import training_musa_adaptor as tma
from training_musa_adaptor.patches import automodel

automodel.install()
from nemo_automodel.components.models.common.utils import BackendConfig
from nemo_automodel.components.moe import experts as experts_mod
from nemo_automodel.components.moe.config import MoEConfig
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

# 1) Even with TORCHADA_FORCE_CUDA_AVAILABLE=0, MUSA BackendConfig defaults stay consistent.
default_backend = BackendConfig()
assert default_backend.dispatcher == "torch", default_backend
assert default_backend.experts == "torch_mm", default_backend
assert tma.is_applied("automodel.moe.default-torch")
assert tma.is_applied("automodel.moe.torch-empty-gather")

device = torch.device("musa")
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
    dim=64,
    inter_dim=128,
    moe_inter_dim=128,
    norm_topk_prob=False,
    expert_bias=False,
    expert_activation="swiglu",
    swiglu_limit=10.0,
    dtype=torch.bfloat16,
)

# 2) Empty local routes under clamped SwiGLU + selective AC split by actual path:
#    2a) physical zero rows -> run_empty_gather + 2D dummy matmul;
#    2b) nonempty physical rows, all masked -> _zerosync_dispatch;
#    2c) nonempty physical rows, all masked + post_expert_output callback -> fallback + 2D dummy matmul.
def _forbid_compiled(*args, **kwargs):
    raise AssertionError("empty local route bypassed 2D Triton clamped SwiGLU")

experts_mod._swiglu_clamped_deepep_compiled = _forbid_compiled
empty_experts = experts_mod.GroupedExperts(
    cfg, backend=BackendConfig(dispatcher="torch", experts="torch_mm")
).to(device=device, dtype=torch.bfloat16)
gen = torch.Generator(device="cpu").manual_seed(19)
with torch.no_grad():
    for param in empty_experts.parameters():
        param.copy_(
            torch.randn(param.shape, generator=gen, dtype=torch.float32).to(
                device=device, dtype=torch.bfloat16
            )
            * 0.02
        )

def _sac_policy(ctx, op, *args, **kwargs):
    if op in (torch.ops.aten.mm.default, torch.ops.aten._grouped_mm.default):
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE

def _assert_zero_grads(mod):
    assert mod.gate_and_up_projs.grad is not None
    assert mod.down_projs.grad is not None
    assert torch.equal(
        mod.gate_and_up_projs.grad,
        torch.zeros_like(mod.gate_and_up_projs),
    )
    assert torch.equal(
        mod.down_projs.grad,
        torch.zeros_like(mod.down_projs),
    )

# 2a) Physical zero rows -> run_empty_gather + 2D dummy.
empty_experts.zero_grad(set_to_none=True)
x_zero = torch.empty((0, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
mask_zero = torch.empty((0,), device=device, dtype=torch.bool)
weights_zero = torch.empty((0, 2), device=device, dtype=torch.float32, requires_grad=True)
indices_zero = torch.empty((0, 2), device=device, dtype=torch.long)
y_zero = checkpoint(
    empty_experts,
    x_zero,
    mask_zero,
    weights_zero,
    indices_zero,
    use_reentrant=False,
    context_fn=lambda: create_selective_checkpoint_contexts(_sac_policy),
)
assert y_zero.shape == (0, 64)
y_zero.backward(torch.ones_like(y_zero))
_assert_zero_grads(empty_experts)

# 2b) Nonempty physical rows, all masked -> _zerosync_dispatch.
empty_experts.zero_grad(set_to_none=True)
x_empty = torch.randn(4, 64, generator=gen, dtype=torch.float32).to(
    device=device, dtype=torch.bfloat16
).requires_grad_()
mask_empty = torch.zeros(4, device=device, dtype=torch.bool)
weights_empty = torch.full((4, 2), 0.5, device=device, dtype=torch.float32, requires_grad=True)
indices_empty = torch.zeros(4, 2, device=device, dtype=torch.long)
y_empty = checkpoint(
    empty_experts,
    x_empty,
    mask_empty,
    weights_empty,
    indices_empty,
    use_reentrant=False,
    context_fn=lambda: create_selective_checkpoint_contexts(_sac_policy),
)
assert y_empty.shape == (4, 64) and torch.equal(y_empty, torch.zeros_like(y_empty))
y_empty.backward(torch.ones_like(y_empty))
_assert_zero_grads(empty_experts)

# 2c) Nonempty physical rows, all masked + post_expert_output callback -> fallback + 2D dummy.
empty_experts.zero_grad(set_to_none=True)
x_cb = x_empty.detach().clone().requires_grad_()
w_cb = weights_empty.detach().clone().requires_grad_()
y_cb = checkpoint(
    lambda x_, m_, w_, i_: empty_experts(
        x_, m_, w_, i_, post_expert_output=lambda t: t
    ),
    x_cb,
    mask_empty,
    w_cb,
    indices_empty,
    use_reentrant=False,
    context_fn=lambda: create_selective_checkpoint_contexts(_sac_policy),
)
assert y_cb.shape == (4, 64) and torch.equal(y_cb, torch.zeros_like(y_cb))
y_cb.backward(torch.ones_like(y_cb))
_assert_zero_grads(empty_experts)

# 2d) Real MUSA zerosync forward/backward isolation on extreme/non-finite invalid routes
#     and inf upstream gradients (both after_down=False and after_down=True).
orig_grouped_mm_fn = inspect.unwrap(experts_mod.GroupedExperts._forward_grouped_mm)
for zs_after_down in (False, True):
    zs_cfg = MoEConfig(
        dim=64,
        inter_dim=64,
        moe_inter_dim=64,
        n_routed_experts=4,
        n_shared_experts=0,
        n_activated_experts=2,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.0,
        score_func="softmax",
        route_scale=1.0,
        aux_loss_coeff=0.0,
        norm_topk_prob=False,
        expert_activation="swiglu",
        swiglu_limit=0.0,
        apply_router_weight_after_down=zs_after_down,
        dtype=torch.bfloat16,
    )
    zs_mod = experts_mod.GroupedExperts(
        zs_cfg, backend=BackendConfig(dispatcher="torch", experts="torch_mm")
    ).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        zs_mod.gate_and_up_projs.fill_(2.0)
        zs_mod.down_projs.fill_(0.05)
    zs_indices = torch.tensor(
        [[0, 1], [0, 1], [2, 3], [0, 1]], device=device, dtype=torch.long
    )
    zs_mask = torch.tensor([True, True, True, False], device=device, dtype=torch.bool)
    for bad_val in (1e38, float("inf"), float("nan")):
        x_raw = torch.ones(4, 64, device=device, dtype=torch.bfloat16) * 0.25
        # Row 2 routes only to remote experts [2, 3]; row 3 is masked out.
        x_raw[2] = bad_val
        x_raw[3] = bad_val
        p_raw = torch.full((4, 2), 0.5, device=device, dtype=torch.float32)
        p_raw[2] = bad_val
        p_raw[3] = bad_val
        results = {}
        for tag, fn in (
            ("zs", zs_mod._forward_grouped_mm),
            ("ref", lambda *a: orig_grouped_mm_fn(zs_mod, *a)),
        ):
            x_t = x_raw.clone().requires_grad_(True)
            p_t = p_raw.clone().requires_grad_(True)
            w1_t = zs_mod.gate_and_up_projs[:2].detach().clone().requires_grad_(True)
            w2_t = zs_mod.down_projs[:2].detach().clone().requires_grad_(True)
            y_t = fn(x_t, zs_mask, p_t, zs_indices, w1_t, w2_t, None, None, 2, 0, None, None)
            gy_t = torch.ones_like(y_t)
            gy_t[2] = float("inf")
            gy_t[3] = float("inf")
            y_t.backward(gy_t)
            results[tag] = (
                y_t.detach(),
                x_t.grad.detach(),
                p_t.grad.detach(),
                w1_t.grad.detach(),
                w2_t.grad.detach(),
            )
        for idx_item, (got_v, ref_v) in enumerate(zip(results["zs"], results["ref"])):
            assert torch.isfinite(got_v).all(), (zs_after_down, bad_val, idx_item)
            assert torch.equal(got_v, ref_v), (zs_after_down, bad_val, idx_item)

# 3) Single-variable torch vs torch_mm equivalence and operator-level bitwise determinism.
mod_mm = experts_mod.GroupedExperts(
    cfg, backend=BackendConfig(dispatcher="torch", experts="torch_mm")
).to(device=device, dtype=torch.bfloat16)
mod_loop = experts_mod.GroupedExperts(
    cfg, backend=BackendConfig(dispatcher="torch", experts="torch")
).to(device=device, dtype=torch.bfloat16)
with torch.no_grad():
    for param in mod_mm.parameters():
        param.copy_(
            torch.randn(param.shape, generator=gen, dtype=torch.float32).to(
                device=device, dtype=torch.bfloat16
            )
            * 0.02
        )
    mod_loop.load_state_dict(mod_mm.state_dict())

x_base = torch.randn(16, 64, generator=gen, dtype=torch.float32).to(
    device=device, dtype=torch.bfloat16
)
mask = torch.ones(16, device=device, dtype=torch.bool)
weights_base = torch.full((16, 2), 0.5, device=device, dtype=torch.float32)
indices = torch.tensor(
    [[i % 4, (i + 1) % 4] for i in range(16)], device=device, dtype=torch.long
)

def _run(mod):
    mod.zero_grad(set_to_none=True)
    x = x_base.detach().clone().requires_grad_()
    w = weights_base.detach().clone().requires_grad_()
    y = mod(x, mask, w, indices)
    y.backward(torch.ones_like(y))
    return (
        y.detach().clone(),
        x.grad.detach().clone(),
        mod.gate_and_up_projs.grad.detach().clone(),
        mod.down_projs.grad.detach().clone(),
    )

mm_a = _run(mod_mm)
mm_b = _run(mod_mm)
loop_ref = _run(mod_loop)
for a, b in zip(mm_a, mm_b, strict=True):
    assert torch.equal(a, b)
for a, ref in zip(mm_a, loop_ref, strict=True):
    torch.testing.assert_close(a.float(), ref.float(), atol=5e-2, rtol=5e-2)
"""


_MUSA_PUBLIC_TORCH_BIAS_WITH_ZEROSYNC_SCRIPT = """
import torch
try:
    import torch_musa  # noqa: F401
except ImportError:
    raise SystemExit(77)

if not hasattr(torch, "musa") or not torch.musa.is_available():
    raise SystemExit(77)

import training_musa_adaptor as tma
from training_musa_adaptor.patches import automodel
from training_musa_adaptor.patches.automodel import public_torch_bias

automodel.install(
    external_patches=public_torch_bias.PATCHES,
    patch_suites={p.id: "automodel" for p in public_torch_bias.PATCHES},
)
from nemo_automodel.components.models.common.utils import BackendConfig
from nemo_automodel.components.moe import experts as experts_mod
from nemo_automodel.components.moe.config import MoEConfig
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

assert tma.is_applied("automodel.moe.torch-empty-gather")
assert tma.is_applied("automodel.moe.public-torch-bias-edges")

device = torch.device("musa")
gen = torch.Generator(device="cpu").manual_seed(29)


def _sac_policy(ctx, op, *args, **kwargs):
    if op in (torch.ops.aten.mm.default, torch.ops.aten._grouped_mm.default):
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


x_base = torch.randn(16, 64, generator=gen, dtype=torch.float32).to(
    device=device, dtype=torch.bfloat16
)
mask_all = torch.ones(16, device=device, dtype=torch.bool)
w_base = torch.full((16, 2), 0.5, device=device, dtype=torch.float32)
indices_all = torch.tensor(
    [[i % 4, (i + 1) % 4] for i in range(16)], device=device, dtype=torch.long
)
x_empty_base = torch.randn(4, 64, generator=gen, dtype=torch.float32).to(
    device=device, dtype=torch.bfloat16
)

for act, limit in (("swiglu", 0.0), ("swiglu", 10.0), ("quick_geglu", 7.0)):
    bias_cfg = MoEConfig(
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
        dim=64,
        inter_dim=128,
        moe_inter_dim=128,
        norm_topk_prob=False,
        expert_bias=True,
        expert_activation=act,
        swiglu_limit=limit,
        activation_limit=limit if limit else 7.0,
        dtype=torch.bfloat16,
    )
    bias_experts = experts_mod.GroupedExperts(
        bias_cfg, backend=BackendConfig(dispatcher="torch", experts="torch_mm")
    ).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        for param in bias_experts.parameters():
            param.copy_(
                torch.randn(param.shape, generator=gen, dtype=torch.float32).to(
                    device=device, dtype=torch.bfloat16
                )
                * 0.02
            )

    # 1) Active routing through real public GroupedExperts.forward under Selective AC.
    x_b = x_base.detach().clone().requires_grad_()
    w_b = w_base.detach().clone().requires_grad_()
    y_b = checkpoint(
        bias_experts,
        x_b,
        mask_all,
        w_b,
        indices_all,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(_sac_policy),
    )
    y_b.backward(torch.ones_like(y_b))
    assert bias_experts.gate_up_proj_bias.grad is not None and torch.isfinite(bias_experts.gate_up_proj_bias.grad).all()
    assert bias_experts.down_proj_bias.grad is not None and torch.isfinite(bias_experts.down_proj_bias.grad).all()

    # 2) Physical zero rows under Selective AC -> 2D dummy matmul + exact zero bias/weight grads.
    bias_experts.zero_grad(set_to_none=True)
    x_bz = torch.empty((0, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
    w_bz = torch.empty((0, 2), device=device, dtype=torch.float32, requires_grad=True)
    y_bz = checkpoint(
        bias_experts,
        x_bz,
        torch.empty((0,), device=device, dtype=torch.bool),
        w_bz,
        torch.empty((0, 2), device=device, dtype=torch.long),
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(_sac_policy),
    )
    assert y_bz.shape == (0, 64)
    y_bz.backward(torch.ones_like(y_bz))
    assert torch.equal(bias_experts.gate_up_proj_bias.grad, torch.zeros_like(bias_experts.gate_up_proj_bias))
    assert torch.equal(bias_experts.down_proj_bias.grad, torch.zeros_like(bias_experts.down_proj_bias))
    assert torch.equal(bias_experts.gate_and_up_projs.grad, torch.zeros_like(bias_experts.gate_and_up_projs))
    assert torch.equal(bias_experts.down_projs.grad, torch.zeros_like(bias_experts.down_projs))

    # 3) Nonempty physical rows, all masked, under Selective AC -> 2D dummy matmul + exact zero grads.
    bias_experts.zero_grad(set_to_none=True)
    x_be = x_empty_base.detach().clone().requires_grad_()
    w_be = torch.full((4, 2), 0.5, device=device, dtype=torch.float32, requires_grad=True)
    y_be = checkpoint(
        bias_experts,
        x_be,
        torch.zeros(4, device=device, dtype=torch.bool),
        w_be,
        torch.zeros(4, 2, device=device, dtype=torch.long),
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(_sac_policy),
    )
    assert y_be.shape == (4, 64) and torch.equal(y_be, torch.zeros_like(y_be))
    y_be.backward(torch.ones_like(y_be))
    assert torch.equal(bias_experts.gate_up_proj_bias.grad, torch.zeros_like(bias_experts.gate_up_proj_bias))
    assert torch.equal(bias_experts.down_proj_bias.grad, torch.zeros_like(bias_experts.down_proj_bias))
    assert torch.equal(bias_experts.gate_and_up_projs.grad, torch.zeros_like(bias_experts.gate_and_up_projs))
    assert torch.equal(bias_experts.down_projs.grad, torch.zeros_like(bias_experts.down_projs))
"""


def _run_musa_regression(tmp_path, script):
    if hasattr(torch, "musa"):
        if not torch.musa.is_available():
            pytest.skip("requires a visible MUSA device")
    elif importlib.util.find_spec("torch_musa") is None:
        pytest.skip("requires torch_musa and a visible MUSA device")
    if importlib.util.find_spec("nemo_automodel") is None:
        pytest.skip("requires nemo_automodel on PYTHONPATH")

    repo_root = Path(__file__).resolve().parents[1]
    pythonpath = [str(repo_root / "src")]
    if os.environ.get("PYTHONPATH"):
        pythonpath.append(os.environ["PYTHONPATH"])
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="0",
        TORCHADA_FORCE_CUDA_AVAILABLE="0",
        TORCHADA_DISABLE_OP_OVERRIDE_multinomial="1",
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        PYTHONPATH=os.pathsep.join(pythonpath),
        HF_HUB_OFFLINE="1",
        HF_HOME=str(tmp_path / "hf"),
        TILELANG_CACHE_DIR=str(tmp_path / "tilelang"),
        TILELANG_TMP_DIR=str(tmp_path / "tilelang" / "tmp"),
        TRITON_CACHE_DIR=str(tmp_path / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(tmp_path / "inductor"),
        # torch_musa._inductor pins compile_threads=1 on the main thread, but
        # PyTorch's autograd worker thread reads decide_compile_threads() fresh.
        TORCHINDUCTOR_COMPILE_THREADS="1",
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path / "local-model")],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode == 77:
        pytest.skip("requires a visible MUSA device")
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.musa
def test_musa_grouped_experts_defaults_empty_route_and_determinism(tmp_path):
    _run_musa_regression(tmp_path, _MUSA_GROUPED_MM_REGRESSION_SCRIPT)


@pytest.mark.musa
def test_musa_public_torch_bias_entry_with_zerosync_mounted(tmp_path):
    _run_musa_regression(tmp_path, _MUSA_PUBLIC_TORCH_BIAS_WITH_ZEROSYNC_SCRIPT)


@pytest.mark.musa
def test_musa_native_factory_dense_and_moe_boundaries(tmp_path):
    _run_musa_regression(tmp_path, _MUSA_FACTORY_REGRESSION_SCRIPT)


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

    # 7) --experts-backend CLI flag, omitted-experts torch_mm default, conflict checks, and selective AC.
    no_experts_recipe = tmp_path / "no_experts_recipe.yaml"
    no_experts_recipe.write_text(
        recipe_file.read_text(encoding="utf-8").replace("    experts: torch_mm\n", ""),
        encoding="utf-8",
    )
    default_experts_run = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(no_experts_recipe),
            "--dispatcher",
            "torch",
            "--distributed.ep_size",
            "1",
            "--distributed.activation_checkpointing",
            "selective",
            "--preflight",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert default_experts_run.returncode == 0, (
        default_experts_run.stdout + default_experts_run.stderr
    )
    assert json.loads(default_experts_run.stdout)["experts"] == "torch_mm"

    explicit_torch_experts = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(no_experts_recipe),
            "--dispatcher",
            "torch",
            "--experts-backend",
            "torch",
            "--distributed.ep_size",
            "1",
            "--preflight",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert explicit_torch_experts.returncode == 0, (
        explicit_torch_experts.stdout + explicit_torch_experts.stderr
    )
    assert json.loads(explicit_torch_experts.stdout)["experts"] == "torch"

    conflict_experts = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(recipe_file),
            "--dispatcher",
            "torch",
            "--experts-backend",
            "torch",
            "--preflight",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert (
        conflict_experts.returncode != 0
        and "experts conflict" in conflict_experts.stderr
    )

    bad_deepep_experts = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(no_experts_recipe),
            "--dispatcher",
            "deepep",
            "--experts-backend",
            "torch",
            "--preflight",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert (
        bad_deepep_experts.returncode != 0
        and "model.backend.experts" in bad_deepep_experts.stderr
    )
