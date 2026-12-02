"""The cache belongs to Qwen forwards, never to global vision helpers."""

import pytest

from training_musa_adaptor.patches.transformers import qwen_vision_shape_cache as patch


def test_cache_targets_only_the_four_qwen_vision_models():
    assert {item.id for item in patch.MODEL_PATCHES} == {
        "transformers.qwen3-vl.vision.shape-cache",
        "transformers.qwen3-vl-moe.vision.shape-cache",
        "transformers.qwen3_5.vision.shape-cache",
        "transformers.qwen3_5-moe.vision.shape-cache",
    }
    assert all("VisionModel.forward" in item.target for item in patch.MODEL_PATCHES)
    assert all(not item.rebind_prefixes for item in patch.PATCHES)

    # Version expectations, mechanically derived from the patch gates:
    # model/attention seams (the three get_vision_* anchors, the 6-param
    # attention signature with one lengths.tolist() anchor, the stable
    # capture_outputs decorators) are unchanged v5.16.0-v5.19.0, so they are
    # extended to <5.20 (conservative check boundary, 5.20+ unaudited); the
    # rotary factory contract forward(self, position_ids) broke in v5.17.0
    # (four models moved to forward(self, x, position_ids), kept through
    # v5.19.0), so rotary is narrowed to the audited <5.17 window.

    def expected_gate(patch_id):
        if patch_id.endswith(".rotary"):
            return "transformers >=5.16,<5.17"
        return "transformers >=5.16,<5.20"

    assert all(
        item.version_gates[0] == expected_gate(item.id)
        for item in patch.PATCHES
        if item.id.startswith(("transformers.qwen3-vl", "transformers.qwen3_5"))
    )


def test_unknown_callable_is_declined():
    def unrelated(self, hidden_states, grid_thw, **kwargs):
        return hidden_states

    assert patch.replace_vision_forward(unrelated) is None


def test_cache_limits_mutation_and_weak_grid_lifetime(monkeypatch):
    import gc
    import weakref

    import torch

    monkeypatch.setattr(patch, "_MAX_ENTRIES", 2)
    monkeypatch.setattr(patch, "_MAX_BYTES", 32)
    cache = patch._Cache()
    metadata = {"position_ids": torch.arange(2)}
    cache.put(("a", "settings"), metadata)
    cache.put(("b", "settings"), {"position_ids": torch.arange(2)})
    assert cache.get(("a", "settings")) is metadata
    cache.put(("c", "settings"), {"position_ids": torch.arange(2)})
    assert cache.get(("b", "settings")) is None
    metadata["position_ids"].add_(1)
    assert cache.get(("a", "settings")) is None
    cache.put(("too_big", "settings"), {"position_ids": torch.arange(10)})
    assert cache.get(("too_big", "settings")) is None
    cache.put(("attach", "settings"), {"position_ids": torch.arange(2)})
    attached = cache.get(("attach", "settings"))
    cache.attach(attached, "_tma_rotary_pos_emb", torch.arange(10))
    assert cache.get(("attach", "settings")) is None
    grid = torch.tensor([[1, 2, 2]])
    cache.remember_grid(grid, ("c", "settings"))
    assert cache.captured(grid, "settings") is not None
    assert cache.captured(grid, "other_stream_or_config") is None
    grid.add_(1)
    assert cache.captured(grid, "settings") is None
    reference = weakref.ref(grid)
    del grid
    gc.collect()
    assert reference() is None


def test_graph_context_pairing_and_error_cleanup(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(patch, "distribution_version", lambda _: "2.9.0.post1")
    failure = RuntimeError("capture end failed")

    class GraphContext:
        musa_graph = SimpleNamespace()

        def __enter__(self):
            return "native-result"

        def __exit__(self, exc_type, exc_value, traceback):
            raise failure

    GraphContext.__enter__.__module__ = "torch_musa.musa_graph.graphs"
    GraphContext.__exit__.__module__ = "torch_musa.musa_graph.graphs"
    enter = patch.replace_graph_enter(GraphContext.__enter__)
    context = GraphContext()
    assert enter(context) == "native-result"
    assert patch._CAPTURE_OWNERS.get() == ()
    monkeypatch.setattr(
        GraphContext, "__exit__", patch.replace_graph_exit(GraphContext.__exit__)
    )
    assert enter(context) == "native-result"
    assert patch._CAPTURE_OWNERS.get() == (context.musa_graph,)
    with pytest.raises(RuntimeError) as caught:
        context.__exit__(None, None, None)
    assert caught.value is failure
    assert patch._CAPTURE_OWNERS.get() == ()


def test_rotary_companion_only_reuses_active_position_entry(monkeypatch):
    import torch

    monkeypatch.setattr(patch, "distribution_version", lambda _: "2.9.0.post1")
    calls = []

    def original(self, position_ids):
        calls.append(position_ids)
        return position_ids.float().unsqueeze(-1)

    original.__module__ = "transformers.models.qwen3_5.modeling_qwen3_5"
    wrapped = patch.replace_rotary_forward(original)
    assert wrapped is not None
    module = object()
    position_ids = torch.arange(4)
    metadata = {"position_ids": position_ids}
    cache = patch._Cache()
    token = patch._ACTIVE_METADATA.set((cache, metadata))
    try:
        first = wrapped(module, position_ids)
        second = wrapped(module, position_ids)
    finally:
        patch._ACTIVE_METADATA.reset(token)
    assert first is second and calls == [position_ids]
    standalone = wrapped(module, torch.arange(4))
    assert len(calls) == 2 and standalone.shape == first.shape


def test_registration_orders_rope_before_cache():
    from training_musa_adaptor.patches import PATCHES
    from training_musa_adaptor.patches.transformers import vision_rope

    for item in patch.MODEL_PATCHES:
        rope = next(p for p in vision_rope.PATCHES if p.target == item.target)
        assert PATCHES.index(rope) < PATCHES.index(item)


@pytest.mark.integration
@pytest.mark.musa
@pytest.mark.parametrize(
    "script, marker",
    [
        ("qwen_vision_shape_cache_smoke.py", "VISION_CACHE_PASS"),
        ("qwen_vision_shape_cache_graph_smoke.py", "METADATA_GRAPH_PASS"),
        (
            "qwen_vision_shape_cache_graph_backward_smoke.py",
            "METADATA_GRAPH_BACKWARD_PASS",
        ),
        ("qwen_vision_shape_cache_graph_all_smoke.py", "VISION_GRAPH_ALL_PASS"),
    ],
)
def test_real_qwen_cache(script, marker):
    import os
    import subprocess
    import sys
    from pathlib import Path

    from tests.conftest import integration_env

    if os.environ.get("TMA_RUN_INTEGRATION") != "1":
        pytest.skip("set TMA_RUN_INTEGRATION=1 with one MUSA device")
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name(script)),
        ],
        env=integration_env(
            {
                "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
                "TRAINING_MUSA_ADAPTOR_AUTOLOAD": "0",
            }
        ),
        text=True,
        capture_output=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert marker in result.stdout
