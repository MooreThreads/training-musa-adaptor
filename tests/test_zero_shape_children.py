"""Shape-dependent parent initialization gates and ownership."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from training_musa_adaptor._engine import compat as _compat
from training_musa_adaptor.patches.transformers import zero_init_shapes as patch

# The 23 ids below share one audited gate declaration, so the version boundary
# matrix runs once on a representative id; each id still pins its own
# declaration and apply path.  Generic version-parsing semantics (rc /
# vendor suffix / interval bounds) live in test_version_gates.py.
_AUDITED_GATES = ("transformers >=5.16.1,<5.20", "deepspeed >=0.19.3,<0.20")
_REPRESENTATIVE_ID = "transformers.t5gemma2.zero3.initialize-shape-children"


@pytest.mark.parametrize(
    "patch_id",
    [
        "transformers.t5gemma2.zero3.initialize-shape-children",
        "transformers.whisper.zero3.initialize-shape-children",
        "transformers.siglip2.zero3.initialize-shape-children",
        "transformers.omdet-turbo.zero3.initialize-child-parameters",
        "transformers.oneformer.zero3.initialize-child-parameters",
        "transformers.oneformer.zero3.clone-query-parameters",
        "transformers.mask2former.zero3.initialize-child-parameters",
        "transformers.lw-detr.zero3.initialize-child-parameters",
        "transformers.table-transformer.zero3.initialize-position-children",
        "transformers.chinese-clip.zero3.initialize-child-parameters",
        "transformers.detr.zero3.initialize-child-parameters",
        "transformers.conditional-detr.zero3.initialize-child-parameters",
        "transformers.dab-detr.zero3.initialize-child-parameters",
        "transformers.maskformer.zero3.initialize-detr-children",
        "transformers.maskformer.zero3.initialize-main-children",
        "transformers.grounding-dino.zero3.initialize-child-parameters",
        "transformers.mm-grounding-dino.zero3.initialize-child-parameters",
        "transformers.unispeech-sat.zero3.initialize-audio-children",
        "transformers.unispeech.zero3.initialize-audio-children",
        "transformers.wavlm.zero3.initialize-audio-children",
        "transformers.wav2vec2.zero3.initialize-audio-children",
        "transformers.wav2vec2-conformer.zero3.initialize-audio-children",
    ],
)
def test_gate_declaration_and_apply(engine, stub_module, monkeypatch, patch_id):
    monkeypatch.setattr(
        _compat,
        "distribution_version",
        lambda name: {
            "transformers": "5.16.1",
            "torch-musa": "2.7.1",
            "deepspeed": "0.19.3",
        }[name],
    )
    spec = next(p for p in patch.PATCHES if p.id == patch_id)
    assert spec.version_gates == _AUDITED_GATES
    target = stub_module("shape_child_gate", value=object())
    old, new = target.value, object()
    factory = Mock(return_value=new)
    engine.register([replace(spec, target="shape_child_gate:value", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    assert record["status"] == "applied" and target.value is new
    factory.assert_called_once_with(old)


@pytest.mark.parametrize(
    "package,version,allowed",
    [
        ("transformers", "5.16.0", False),
        ("transformers", "5.16.1rc1", False),
        ("transformers", "5.16.1", True),
        ("transformers", "5.16.1+vendor", True),
        ("transformers", "5.19.0", True),
        ("transformers", "5.20.0", False),
        ("deepspeed", "0.19.3", True),
        ("deepspeed", "0.19.3+3791c4da", True),
        ("deepspeed", "0.19.2", False),
        ("deepspeed", "0.20.0", False),
    ],
)
def test_gate_boundaries(engine, stub_module, monkeypatch, package, version, allowed):
    versions = {"transformers": "5.16.1", "torch-musa": "2.7.1", "deepspeed": "0.19.7"}
    versions[package] = version
    monkeypatch.setattr(_compat, "distribution_version", lambda name: versions[name])
    target = stub_module("shape_child_gate", value=object())
    old, new = target.value, object()
    factory = Mock(return_value=new)
    spec = next(p for p in patch.PATCHES if p.id == _REPRESENTATIVE_ID)
    engine.register([replace(spec, target="shape_child_gate:value", replace=factory)])
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied" and target.value is new
        factory.assert_called_once_with(old)
    else:
        assert record["status"] == "skipped" and "does not match" in record["detail"]
        assert target.value is old
        factory.assert_not_called()


def test_pooling_scope_outer_ownership_and_exception(stub_module, monkeypatch):
    from contextlib import contextmanager
    from types import FunctionType, SimpleNamespace

    import torch

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )

    class Pool(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.probe = torch.nn.Parameter(torch.ones(1, 1, 4))
            self.attention = torch.nn.MultiheadAttention(4, 2)
            self.unrelated = torch.nn.Linear(4, 4)

    module = Pool()
    for i, p in enumerate(module.parameters()):
        p.ds_id = i
    module.probe._ds_z3_gathered_param_context_depth = 1
    expected = [module.attention.in_proj_weight, module.attention.in_proj_bias]
    events = []

    @contextmanager
    def gather(parameters, modifier_rank):
        assert [id(p) for p in parameters] == [id(p) for p in expected]
        assert modifier_rank == 0
        events.append("gather")
        try:
            yield
        finally:
            events.append("partition")

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))

    def original(self, module):
        raise ValueError("original initialization error")

    original = FunctionType(
        original.__code__,
        dict(original.__globals__, Siglip2MultiheadAttentionPoolingHead=Pool),
    )
    wrapped = patch.replace_shape_child_initializer(original)
    with pytest.raises(ValueError, match="original initialization error"):
        wrapped(None, module)
    assert events == ["gather", "partition"]
    assert module.probe._ds_z3_gathered_param_context_depth == 1
    for p in module.parameters():
        del p.ds_id
    events.clear()
    with pytest.raises(ValueError, match="original initialization error"):
        wrapped(None, module)
    assert not events
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    assert patch.replace_shape_child_initializer(original) is None


def test_audio_weight_property_is_only_read_inside_gather(stub_module, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    import torch

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    conv = torch.nn.utils.parametrizations.weight_norm(torch.nn.Conv1d(4, 4, 3), dim=2)
    conv.unrelated = torch.nn.Parameter(torch.ones(2))
    for i, p in enumerate(conv.parameters()):
        p.ds_id = i
    conv.bias._ds_z3_gathered_param_context_depth = 1
    originals = conv.parametrizations.weight
    expected = [originals.original0, originals.original1]
    events = []
    active = False
    native = originals[0].forward

    def guarded(*args):
        assert active, "computed weight was read before gather"
        events.append("weight")
        return native(*args)

    monkeypatch.setattr(originals[0], "forward", guarded)

    @contextmanager
    def gather(parameters, modifier_rank):
        nonlocal active
        assert [id(p) for p in parameters] == [id(p) for p in expected]
        assert modifier_rank == 0
        active = True
        events.append("gather")
        try:
            yield
        finally:
            active = False
            events.append("partition")

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))

    def original(self, module):
        assert module.weight.shape == (4, 4, 3)
        raise ValueError("original error after weight access")

    wrapped = patch.replace_audio_initializer(original)
    with pytest.raises(ValueError, match="original error after weight access"):
        wrapped(None, conv)
    assert events == ["gather", "weight", "partition"] and not active
    assert conv.bias._ds_z3_gathered_param_context_depth == 1


def test_omdet_encoder_scope_and_exception(stub_module, monkeypatch):
    from contextlib import contextmanager
    from types import FunctionType, SimpleNamespace

    import torch

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(3, 5)
            self.fc2 = torch.nn.Linear(5, 3)
            self.unrelated = torch.nn.Linear(3, 3)

    module = Encoder()
    for i, p in enumerate(module.parameters()):
        p.ds_id = i
    module.fc1.weight._ds_z3_gathered_param_context_depth = 1
    expected = [module.fc1.bias, module.fc2.weight, module.fc2.bias]
    events = []

    @contextmanager
    def gather(parameters, modifier_rank):
        assert [id(p) for p in parameters] == [id(p) for p in expected]
        assert modifier_rank == 0
        events.append("gather")
        try:
            yield
        finally:
            events.append("partition")

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))

    def original(self, module):
        raise ValueError("original omdet error")

    original = FunctionType(
        original.__code__,
        dict(
            original.__globals__,
            OmDetTurboEncoderLayer=Encoder,
            OmDetTurboDecoder=type("Decoder", (), {}),
        ),
    )
    wrapped = patch.replace_omdet_initializer(original)
    with pytest.raises(ValueError, match="original omdet error"):
        wrapped(None, module)
    assert events == ["gather", "partition"]
    assert module.fc1.weight._ds_z3_gathered_param_context_depth == 1
    for p in module.parameters():
        del p.ds_id
    events.clear()
    with pytest.raises(ValueError, match="original omdet error"):
        wrapped(None, module)
    assert not events


@pytest.mark.parametrize("two_stage", [False, True])
def test_grounding_reference_scope(two_stage, stub_module, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    import torch

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    module = torch.nn.Module()
    module.reference_points = torch.nn.Linear(4, 2)
    module.level_embed = torch.nn.Parameter(torch.ones(2, 4))
    module.unrelated = torch.nn.Parameter(torch.ones(3))
    for i, p in enumerate(module.parameters()):
        p.ds_id = i
    module.reference_points.weight._ds_z3_gathered_param_context_depth = 1
    expected = [module.level_embed] + (
        [] if two_stage else [module.reference_points.bias]
    )
    events = []

    @contextmanager
    def gather(parameters, modifier_rank):
        assert [id(p) for p in parameters] == [id(p) for p in expected]
        assert modifier_rank == 0
        events.append("gather")
        try:
            yield
        finally:
            events.append("partition")

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))

    def original(self, module):
        raise ValueError("original grounding error")

    wrapped = patch.replace_grounding_initializer(original)
    owner = SimpleNamespace(config=SimpleNamespace(two_stage=two_stage))
    with pytest.raises(ValueError, match="original grounding error"):
        wrapped(owner, module)
    assert events == ["gather", "partition"]
    assert module.reference_points.weight._ds_z3_gathered_param_context_depth == 1
    for p in module.parameters():
        del p.ds_id
    events.clear()
    with pytest.raises(ValueError, match="original grounding error"):
        wrapped(owner, module)
    assert not events


@pytest.mark.parametrize("detr", [False, True])
@pytest.mark.parametrize("has_projection", [False, True])
def test_maskformer_parent_branches_remain_separate(
    detr, has_projection, stub_module, monkeypatch
):
    from contextlib import contextmanager
    from types import FunctionType, SimpleNamespace

    import torch

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )

    class Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_projection = torch.nn.Conv2d(4, 4, 1) if has_projection else None
            self.unrelated = torch.nn.Linear(4, 4)

    module = Transformer()
    for i, p in enumerate(module.parameters()):
        p.ds_id = i
    events = []
    if has_projection:
        module.input_projection.weight._ds_z3_gathered_param_context_depth = 1

    @contextmanager
    def gather(parameters, modifier_rank):
        assert not detr and has_projection
        assert len(parameters) == 1 and parameters[0] is module.input_projection.bias
        assert modifier_rank == 0
        events.append("gather")
        try:
            yield
        finally:
            events.append("partition")

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))

    def original(self, module):
        raise ValueError("original maskformer error")

    original = FunctionType(
        original.__code__,
        dict(original.__globals__, MaskFormerTransformerModule=Transformer),
    )
    factory = (
        patch.replace_maskformer_detr_initializer
        if detr
        else patch.replace_maskformer_initializer
    )
    wrapped = factory(original)
    with pytest.raises(ValueError, match="original maskformer error"):
        wrapped(None, module)
    assert events == (["gather", "partition"] if has_projection and not detr else [])
    if has_projection:
        assert module.input_projection.weight._ds_z3_gathered_param_context_depth == 1


def test_chinese_clip_attention_excludes_biases_and_norms(stub_module, monkeypatch):
    from contextlib import contextmanager
    from types import FunctionType, SimpleNamespace

    import torch

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(4, 4)
            self.k_proj = torch.nn.Linear(4, 4)
            self.v_proj = torch.nn.Linear(4, 4)
            self.out_proj = torch.nn.Linear(4, 4)
            self.norm = torch.nn.LayerNorm(4)

    module = Attention()
    for i, p in enumerate(module.parameters()):
        p.ds_id = i
    module.q_proj.weight._ds_z3_gathered_param_context_depth = 1
    expected = [module.k_proj.weight, module.v_proj.weight, module.out_proj.weight]
    events = []

    @contextmanager
    def gather(parameters, modifier_rank):
        assert [id(p) for p in parameters] == [id(p) for p in expected]
        assert modifier_rank == 0
        events.append("gather")
        try:
            yield
        finally:
            events.append("partition")

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))

    def original(self, module):
        raise ValueError("original clip error")

    original = FunctionType(
        original.__code__,
        dict(original.__globals__, ChineseCLIPVisionAttention=Attention),
    )
    wrapped = patch.replace_chinese_clip_initializer(original)
    with pytest.raises(ValueError, match="original clip error"):
        wrapped(None, module)
    assert events == ["gather", "partition"]
    assert module.q_proj.weight._ds_z3_gathered_param_context_depth == 1
    for p in module.parameters():
        del p.ds_id
    events.clear()
    with pytest.raises(ValueError, match="original clip error"):
        wrapped(None, module)
    assert not events


def test_table_position_deduplicates_shared_rows(stub_module, monkeypatch):
    from contextlib import contextmanager
    from types import FunctionType, SimpleNamespace

    import torch

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )

    class Position(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.row_embeddings = torch.nn.Embedding(5, 4)
            self.column_embeddings = torch.nn.Embedding(5, 4)
            self.column_embeddings.weight = self.row_embeddings.weight
            self.unrelated = torch.nn.Linear(4, 4)

    module = Position()
    for i, p in enumerate(module.parameters()):
        p.ds_id = i
    events = []

    @contextmanager
    def gather(parameters, modifier_rank):
        assert len(parameters) == 1 and parameters[0] is module.row_embeddings.weight
        assert modifier_rank == 0
        events.append("gather")
        try:
            yield
        finally:
            events.append("partition")

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))

    def original(self, module):
        raise ValueError("original table error")

    original = FunctionType(
        original.__code__,
        dict(original.__globals__, TableTransformerLearnedPositionEmbedding=Position),
    )
    wrapped = patch.replace_table_position_initializer(original)
    with pytest.raises(ValueError, match="original table error"):
        wrapped(None, module)
    assert events == ["gather", "partition"]
    module.row_embeddings.weight._ds_z3_gathered_param_context_depth = 1
    events.clear()
    with pytest.raises(ValueError, match="original table error"):
        wrapped(None, module)
    assert not events
    del module.row_embeddings.weight.ds_id
    with pytest.raises(ValueError, match="original table error"):
        wrapped(None, module)
    assert not events


def test_lwdetr_heads_only_gather_original_written_parameters(stub_module, monkeypatch):
    from contextlib import contextmanager
    from types import FunctionType, SimpleNamespace

    import torch

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    module = torch.nn.Module()
    module.class_embed = torch.nn.Linear(4, 3)
    module.refpoint_embed = None
    module.bbox_embed = None
    for i, p in enumerate(module.parameters()):
        p.ds_id = i
    events = []

    @contextmanager
    def gather(parameters, modifier_rank):
        assert len(parameters) == 1 and parameters[0] is module.class_embed.bias
        assert modifier_rank == 0
        events.append("gather")
        try:
            yield
        finally:
            events.append("partition")

    stub_module("deepspeed", zero=SimpleNamespace(GatheredParameters=gather))

    def original(self, module):
        raise ValueError("original lw error")

    original = FunctionType(
        original.__code__,
        dict(
            original.__globals__,
            LwDetrMultiscaleDeformableAttention=type("Attention", (), {}),
        ),
    )
    wrapped = patch.replace_lwdetr_initializer(original)
    with pytest.raises(ValueError, match="original lw error"):
        wrapped(None, module)
    assert events == ["gather", "partition"]
    module.class_embed.bias._ds_z3_gathered_param_context_depth = 1
    events.clear()
    with pytest.raises(ValueError, match="original lw error"):
        wrapped(None, module)
    assert not events
