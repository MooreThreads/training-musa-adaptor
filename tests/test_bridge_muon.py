"""Contracts of the supplied Bridge patches, without devices or training jobs."""

from __future__ import annotations

import dataclasses
import inspect
from types import SimpleNamespace

import pytest

from training_musa_adaptor._engine.compat import source_sha256
from training_musa_adaptor.backends.bridge import replacement
from training_musa_adaptor.ops import bridge_optimizer as muon_optimizer_utils
from training_musa_adaptor.patches.megatron_bridge import (
    muon_compat,
    muon_model_provider,
    muon_setup,
)


@pytest.mark.parametrize(
    "name,ordinary,ddp,expected,layer",
    [
        ("adam", True, False, "adam", False),
        ("muon", False, False, "muon", False),
        ("muon", True, False, "muon", True),
        ("muon", False, True, "muon", True),
        ("dist_muon", False, False, "muon", True),
    ],
)
def test_normalize(name, ordinary, ddp, expected, layer, stub_module):
    stub_module(
        "megatron.core.optimizer.emerging_optimizers",
        _EMERGING_OPTIMIZERS={"muon": object()},
    )
    cfg = SimpleNamespace(
        optimizer=name,
        use_distributed_optimizer=ordinary,
        use_layer_wise_distributed_optimizer=False,
        overlap_param_gather_with_optimizer_step=False,
    )
    muon_optimizer_utils.normalize_optimizer_config(
        cfg, ddp_use_distributed_optimizer=ddp
    )
    assert (cfg.optimizer, cfg.use_layer_wise_distributed_optimizer) == (
        expected,
        layer,
    )
    assert cfg.use_distributed_optimizer == (ordinary and not layer)
    muon_optimizer_utils.normalize_optimizer_config(cfg)
    assert cfg.optimizer == expected


@pytest.mark.parametrize(
    "name,layer,overlap",
    [("unknown", False, False), ("adam", True, False), ("dist_muon", False, True)],
)
def test_invalid_optimizer(name, layer, overlap, stub_module):
    stub_module(
        "megatron.core.optimizer.emerging_optimizers",
        _EMERGING_OPTIMIZERS={"muon": object()},
    )
    cfg = SimpleNamespace(
        optimizer=name,
        use_distributed_optimizer=False,
        use_layer_wise_distributed_optimizer=layer,
        overlap_param_gather_with_optimizer_step=overlap,
    )
    with pytest.raises(ValueError):
        muon_optimizer_utils.normalize_optimizer_config(cfg)


def test_self_ownership(monkeypatch):
    import typing

    monkeypatch.delattr(typing, "Self", raising=False)
    assert muon_compat.install_self()
    assert not muon_compat.install_self()
    foreign = object()
    monkeypatch.setattr(typing, "Self", foreign)
    muon_compat.remove_self()
    assert typing.Self is foreign
    monkeypatch.delattr(typing, "Self")
    assert muon_compat.install_self()
    muon_compat.remove_self()
    assert not hasattr(typing, "Self")


_TOKEN = object()


def _original(a: int, token=_TOKEN, *, enabled=False) -> int:
    return a


def _implementation(a, token=None, *, enabled=False):
    return a + 1, token, enabled


def test_factory_preserves_real_signature_and_rejects_drift():
    factory = replacement(_implementation, source_sha256(_original), "test")
    result = factory(_original)
    assert inspect.signature(result, follow_wrapped=False) == inspect.signature(
        _original
    )
    assert result(4) == (5, _original.__defaults__[0], False)
    with pytest.raises(TypeError):
        result(1, unknown=True)
    assert factory(_implementation) is None
    assert factory(_original) is not result


@dataclasses.dataclass
class _Config:
    optimizer: str = "adam"
    finalized: bool = False

    def finalize(self):
        self.finalized = True


def test_optimizer_config_dataclass(monkeypatch):
    monkeypatch.setattr(muon_compat, "OPTIMIZER_CONFIG_SHA", source_sha256(_Config))
    calls = []
    monkeypatch.setattr(
        muon_compat, "normalize_optimizer_config", lambda cfg: calls.append(cfg)
    )
    cls = muon_compat.optimizer_config(_Config)
    cfg = cls(muon_split_glu=True)
    assert isinstance(cfg, _Config)
    assert dataclasses.asdict(cfg)["muon_split_glu"] is True
    cfg.finalize()
    assert calls == [cfg] and cfg.finalized
    assert not hasattr(_Config, "muon_split_glu")


class _Param:
    requires_grad = True

    def __init__(self, rows, master=True):
        self.shape = (rows, 4)
        self.main_param = _Param(rows, False) if master else None

    def dim(self):
        return 2


def test_fused_tagging(stub_module):
    stub_module("megatron.core.utils", get_model_config=lambda m: m.config)
    stub_module("megatron.bridge.utils.common_utils", print_rank_0=lambda msg: None)
    params = {
        n: _Param(r)
        for n, r in [
            ("linear_q_up_proj.weight", 12),
            ("linear_kv_up_proj.weight", 16),
            ("linear_fc1.weight", 20),
            ("experts.linear_fc1.weight0", 12),
            ("shared_experts.linear_fc1.weight", 24),
            ("linear_fc1.bias", 20),
            ("linear_fc1.weight_bad", 20),
        ]
    }
    config = SimpleNamespace(
        num_attention_heads=2,
        qk_head_dim=4,
        qk_pos_emb_head_dim=2,
        v_head_dim=4,
        ffn_hidden_size=10,
        moe_ffn_hidden_size=6,
        moe_shared_expert_intermediate_size=12,
        gated_linear_unit=True,
    )
    model = SimpleNamespace(config=config, named_parameters=lambda: params.items())
    opt = SimpleNamespace(muon_split_mla=True, muon_split_glu=True)
    assert muon_setup.tag_muon_fused_params([model], opt) == 5
    for name, shapes in [
        ("linear_q_up_proj.weight", [4, 2]),
        ("linear_kv_up_proj.weight", [4, 4]),
        ("linear_fc1.weight", [10, 10]),
        ("experts.linear_fc1.weight0", [6, 6]),
        ("shared_experts.linear_fc1.weight", [12, 12]),
    ]:
        p = params[name]
        assert p.is_qkv and p.main_param.is_qkv
        assert p.qkv_split_shapes == p.main_param.qkv_split_shapes == shapes
    assert not hasattr(params["linear_fc1.bias"], "is_qkv")
    config.tensor_model_parallel_size = 2
    assert muon_setup.tag_muon_fused_params([model], opt) == 0


def test_layout_restores_descriptor_on_error(stub_module):
    class Dist:
        @staticmethod
        def compute_full_param_layout():
            return "original"

    class Layer:
        @staticmethod
        def compute_full_param_layout():
            return "layer"

    original = inspect.getattr_static(Dist, "compute_full_param_layout")
    seen = []

    def ddp(
        model,
        data_parallel_random_init,
        ddp_config,
        overlap_param_gather_with_optimizer_step,
        *,
        use_megatron_fsdp,
        use_torch_fsdp2,
        pg_collection,
    ):
        assert Dist.compute_full_param_layout() == "layer"
        raise RuntimeError("ddp failure")

    stub_module("megatron.bridge.models.model_provider", _ddp_wrap=ddp)
    stub_module("megatron.core.optimizer.distrib_optimizer", DistributedOptimizer=Dist)
    stub_module(
        "megatron.core.optimizer.layer_wise_optimizer",
        LayerWiseDistributedOptimizer=Layer,
        tag_params_for_buffer_routing=lambda model: seen.append(model),
    )
    with pytest.raises(RuntimeError, match="ddp failure"):
        muon_model_provider._ddp_wrap_with_layer_wise(
            [],
            False,
            SimpleNamespace(use_distributed_optimizer=True),
            False,
            use_megatron_fsdp=False,
            use_torch_fsdp2=False,
            pg_collection=None,
            use_layer_wise_distributed_optimizer=True,
            use_layer_wise_param_layout=True,
        )
    assert inspect.getattr_static(Dist, "compute_full_param_layout") is original
    assert seen == [[]]


@pytest.mark.parametrize(
    ("gate", "version", "blocked"),
    [
        # >=0.6.2,<0.7 family (model-kwargs, checkpointing, config, model
        # provider, setup, train): the 0.7.0 training/* rewrite drifts these
        # targets, so the gate stops before that release line.
        ("megatron-bridge >=0.6.2,<0.7", "0.5.1", True),
        ("megatron-bridge >=0.6.2,<0.7", "0.6.0", True),
        ("megatron-bridge >=0.6.2,<0.7", "0.6.2", False),
        ("megatron-bridge >=0.6.2,<0.7", "0.6.3", False),
        ("megatron-bridge >=0.6.2,<0.7", "0.7.0", True),
        ("megatron-bridge >=0.6.2,<0.7", "0.7.1", True),
        # >=0.6.2,<0.8 family (typing, optimizer-config, container optimizer,
        # comm overlap, fp32 state, force-param-sync, save-checkpoint):
        # targets are digest/source-stable through 0.7.1; 0.8 has no tag
        # upstream, so <0.8 is a conservative re-check bound.
        ("megatron-bridge >=0.6.2,<0.8", "0.6.2", False),
        ("megatron-bridge >=0.6.2,<0.8", "0.6.3", False),
        ("megatron-bridge >=0.6.2,<0.8", "0.7.0", False),
        ("megatron-bridge >=0.6.2,<0.8", "0.7.1", False),
        ("megatron-bridge >=0.6.2,<0.8", "0.8", True),
        # Prereleases do not enter an audited range by themselves; post
        # releases and local/vendor build suffixes stay on their release line.
        ("megatron-bridge >=0.6.2,<0.8", "0.6.2rc1", True),
        ("megatron-bridge >=0.6.2,<0.8", "0.8.0rc1", True),
        ("megatron-bridge >=0.6.2,<0.8", "0.6.2.post1", False),
        ("megatron-bridge >=0.6.2,<0.8", "0.7.1+e5e4889", False),
    ],
)
def test_bridge_gate(monkeypatch, gate, version, blocked):
    from training_musa_adaptor._engine import compat

    monkeypatch.setattr(compat, "distribution_version", lambda name: version)
    assert compat.check_version_gate(gate)[0] is blocked


def test_fp32_loader_nested_wrappers_and_exception_cleanup(stub_module):
    import logging
    from collections.abc import Callable, Mapping
    from types import MethodType

    from training_musa_adaptor.patches.megatron_bridge import muon_optim

    dtype = object()
    calls = []

    class Base:
        def load_state_dict(self, state):
            calls.append(("base", state))

    class Adam(Base):
        def __init__(self):
            self.param_groups = [{"params": [SimpleNamespace(dtype=dtype)]}]

        def load_state_dict(self, state):
            calls.append(("te", state))

    inner = Adam()
    wrapper = SimpleNamespace(fp32_from_float16_groups=[], optimizer=inner)
    tree = SimpleNamespace(
        chained_optimizers=[SimpleNamespace(chained_optimizers=[wrapper])]
    )
    stub_module(
        "megatron.bridge.training.optim",
        G_LOGGER=logging.getLogger(__name__),
        Callable=Callable,
        Mapping=Mapping,
        MethodType=MethodType,
        _get_te_fused_adam_class=lambda: Adam,
        _optimizer_state_is_fp32_adam=lambda state: state == "fp32",
        torch=SimpleNamespace(
            float32=dtype,
            optim=SimpleNamespace(Optimizer=Base),
            cuda=SimpleNamespace(empty_cache=lambda: calls.append("empty")),
        ),
    )
    with pytest.raises(RuntimeError, match="load failure"):
        with muon_optim.memory_efficient_fp32_optimizer_state_loading(tree) as count:
            assert count == 1
            inner.load_state_dict("fp32")
            inner.load_state_dict("unsupported")
            raise RuntimeError("load failure")
    assert calls == [("base", "fp32"), ("te", "unsupported"), "empty"]
    assert "load_state_dict" not in inner.__dict__
    inner.load_state_dict("after")
    assert calls[-1] == ("te", "after")


def test_checkpoint_optimizer_tree_and_state_detection(stub_module):
    from training_musa_adaptor.patches.megatron_bridge import muon_checkpointing

    class Optimizer:
        pass

    class Distributed(Optimizer):
        pass

    stub_module(
        "megatron.bridge.training.checkpointing",
        MegatronOptimizer=Optimizer,
        DistributedOptimizer=Distributed,
    )
    chain = Optimizer()
    chain.chained_optimizers = [Optimizer(), Distributed()]
    cfg = SimpleNamespace(
        optimizer="muon",
        use_distributed_optimizer=False,
        use_layer_wise_distributed_optimizer=False,
    )
    assert muon_checkpointing._uses_distributed_optimizer(cfg, chain)
    assert not muon_checkpointing._uses_distributed_optimizer(cfg, Optimizer())
    cfg.use_layer_wise_distributed_optimizer = True
    assert muon_checkpointing._uses_distributed_optimizer(cfg, Optimizer())
    assert muon_checkpointing._has_distributed_optimizer_state(
        {"optimizer": [{}, {"param_state_sharding_type": "dp_reshardable"}]}
    )
    assert not muon_checkpointing._has_distributed_optimizer_state(
        {"optimizer": {"state": {}}}
    )
