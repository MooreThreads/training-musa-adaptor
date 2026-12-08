"""Megatron-Bridge Qwen3-VL patches: behaviour against upstream references.

CPU unit tests call the implementations directly with stub upstream modules;
the integration test activates the package in a subprocess against a real
Megatron-Bridge (``MBRIDGE_PATH``/``PYTHONPATH``) and is skipped without one.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import types

import pytest

from tests.conftest import integration_env

torch = pytest.importorskip("torch")

from training_musa_adaptor._engine import compat as _compat  # noqa: E402
from training_musa_adaptor.patches.megatron_bridge import (  # noqa: E402
    qwen3_vl_model,
    qwen3_vl_patch_embed,
    qwen3_vl_vision,
)

BLOCK = "megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_block"


def test_sft_reopens_bridge_checkpoint_config_and_saved_tokenizer(
    tmp_path, monkeypatch
):
    import runpy
    from pathlib import Path
    from unittest.mock import Mock

    entry = (
        Path(__file__).resolve().parents[1]
        / "examples/megatron_bridge/qwen3_sft/finetune_main.py"
    )
    example = runpy.run_path(str(entry))
    tokenizer = tmp_path / "hf-tokenizer"
    tokenizer.mkdir()
    root = tmp_path / "checkpoints"
    iteration = root / "iter_0000004"
    iteration.mkdir(parents=True)
    (root / "latest_checkpointed_iteration.txt").write_text("4")
    config = iteration / "run_config.yaml"
    config.write_text(f"tokenizer:\n  tokenizer_model: {tokenizer}\n")
    provider = object()
    load = Mock(return_value=(provider, None))
    read = Mock(return_value={"tokenizer": {"tokenizer_model": str(tokenizer)}})
    monkeypatch.setitem(
        sys.modules,
        "megatron.bridge.training.model_load_save",
        types.SimpleNamespace(load_model_config=load),
    )
    monkeypatch.setitem(
        sys.modules,
        "megatron.bridge.training.checkpointing",
        types.SimpleNamespace(read_run_config=read),
    )
    for path in (root, iteration):
        assert example["provider_from_megatron_ckpt"](path, tokenizer) is provider
        load.assert_called_with(str(iteration))
        assert example["resolve_tokenizer"](path, None) == tokenizer
        read.assert_called_with(str(config))
    read.reset_mock()
    assert example["resolve_tokenizer"](root, tmp_path) == tmp_path
    read.assert_not_called()
    read.return_value = {"tokenizer": {"tokenizer_model": str(tmp_path / "moved")}}
    with pytest.raises(FileNotFoundError, match="--tokenizer-path"):
        example["resolve_tokenizer"](iteration, None)


@pytest.fixture(autouse=True)
def _no_leaked_megatron_modules():
    """Tests here probe for a real Megatron-Bridge; a failed ``import
    megatron.bridge`` leaves the ``megatron`` namespace cached, which would
    shadow the synthetic ``megatron`` packages later tests build."""

    def names():
        return {k for k in sys.modules if k == "megatron" or k.startswith("megatron.")}

    before = names()
    yield
    for name in names() - before:
        sys.modules.pop(name, None)


# ---------------------------------------------------------------------------
# vision recompute chunks
# ---------------------------------------------------------------------------
class _Layer:
    def __init__(self, number, calls):
        self.layer_number = number + 1
        self.calls = calls

    def __call__(self, hidden_states, context, **_):
        self.calls.append(self.layer_number - 1)
        return hidden_states + 1, context


def _vision_block(num_layers, recompute_num_layers, method="uniform"):
    calls = []
    layers = [_Layer(i, calls) for i in range(num_layers)]
    config = types.SimpleNamespace(
        recompute_method=method,
        recompute_num_layers=recompute_num_layers,
        fp8=False,
        distribute_saved_activations=False,
    )
    block = types.SimpleNamespace(
        config=config,
        num_layers_per_pipeline_rank=num_layers,
        deepstack_visual_indexes=[num_layers - 1],
        deepstack_merger_list=[lambda h: h * 10],
        tp_group=None,
        _get_layer=lambda i: layers[i],
    )
    return block, calls


@pytest.fixture
def stub_block_module(monkeypatch):
    stub = types.ModuleType(BLOCK)
    stub.tensor_parallel = types.SimpleNamespace(
        checkpoint=lambda fn, _distribute, *args: fn(*args)
    )
    stub.get_fp8_context = lambda *_: None
    monkeypatch.setitem(sys.modules, BLOCK, stub)
    return stub


@pytest.mark.parametrize(
    "num_layers,chunk", [(27, 2), (27, 4), (27, 1), (27, 27), (8, 3)]
)
def test_uniform_recompute_visits_every_layer_once(
    stub_block_module, num_layers, chunk
):
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_model import (
        vision_checkpointed_forward,
    )

    block, calls = _vision_block(num_layers, chunk)
    hidden, deepstack = vision_checkpointed_forward(
        block, torch.zeros(2), None, None, None, None, None, None, False
    )
    assert calls == list(range(num_layers))
    assert torch.equal(hidden, torch.full((2,), float(num_layers)))
    assert len(deepstack) == 1 and torch.equal(deepstack[0], hidden * 10)


def test_block_recompute_is_unchanged(stub_block_module):
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_model import (
        vision_checkpointed_forward,
    )

    block, calls = _vision_block(5, 2, method="block")
    vision_checkpointed_forward(
        block, torch.zeros(1), None, None, None, None, None, None, False
    )
    assert calls == list(range(5))


def test_checkpointed_forward_declines_on_upstream_drift():
    def not_upstream(self):
        return None

    assert qwen3_vl_model._vision_checkpointed_forward(not_upstream) is None


# ---------------------------------------------------------------------------
# deepstack index_add
# ---------------------------------------------------------------------------
def _upstream_deepstack(hidden_states, visual_pos_masks, visual_embeds):
    # Megatron-Bridge 0.4.2 Qwen3VLTransformerBlock._deepstack_process body.
    hidden_states = hidden_states.transpose(0, 1).contiguous()
    local_this = hidden_states[visual_pos_masks, :].clone() + visual_embeds
    hidden_states[visual_pos_masks, :] = local_this
    hidden_states = hidden_states.transpose(0, 1).contiguous()
    return hidden_states


def test_deepstack_indices_match_bool_mask_forward_and_backward():
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_model import (
        wrap_deepstack_process,
    )

    torch.manual_seed(0)
    seq, batch, hidden = 7, 3, 5
    mask = torch.rand(batch, seq) > 0.5
    embeds = torch.randn(int(mask.sum()), hidden)
    batch_idx, seq_idx = mask.nonzero(as_tuple=True)
    indices = seq_idx * batch + batch_idx

    process = wrap_deepstack_process(lambda self, h, m, e: _upstream_deepstack(h, m, e))
    x_ref = torch.randn(seq, batch, hidden, requires_grad=True)
    x_new = x_ref.detach().clone().requires_grad_(True)
    e_ref = embeds.clone().requires_grad_(True)
    e_new = embeds.clone().requires_grad_(True)

    ref = _upstream_deepstack(x_ref, mask, e_ref)
    new = process(None, x_new, indices, e_new)
    assert torch.equal(ref, new)
    weight = torch.randn_like(ref)
    (ref * weight).sum().backward()
    (new * weight).sum().backward()
    assert torch.equal(x_ref.grad, x_new.grad)
    assert torch.equal(e_ref.grad, e_new.grad)


def test_deepstack_bool_mask_calls_upstream():
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_model import (
        wrap_deepstack_process,
    )

    seen = []
    process = wrap_deepstack_process(lambda self, h, m, e: seen.append(m.dtype) or h)
    process(
        None,
        torch.zeros(2, 1, 3),
        torch.ones(1, 2, dtype=torch.bool),
        torch.zeros(2, 3),
    )
    assert seen == [torch.bool]


# ---------------------------------------------------------------------------
# BSHD padding mask
# ---------------------------------------------------------------------------
@pytest.fixture
def attn_mask_type(monkeypatch):
    # The unit layer must not import megatron.core (its TE extension needs the
    # activated package on MUSA); the wrapper only reads these two members.
    import enum

    class AttnMaskType(enum.Enum):
        causal = 2
        padding_causal = 3

    enums = types.ModuleType("megatron.core.transformer.enums")
    enums.AttnMaskType = AttnMaskType
    monkeypatch.setitem(sys.modules, "megatron.core.transformer.enums", enums)
    return AttnMaskType


def _recording_forward(record):
    def forward(self, hidden_states, attention_mask, *args, **kwargs):
        record.append((self.attn_mask_type, attention_mask))
        return "out"

    return forward


def test_padding_mask_switches_to_padding_causal_for_this_call(attn_mask_type):
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_model import (
        wrap_attention_forward,
    )

    record = []
    forward = wrap_attention_forward(_recording_forward(record))
    layer = types.SimpleNamespace(attn_mask_type=attn_mask_type.causal)
    keep = torch.tensor([[0, 1, 1], [1, 1, 1]])
    assert forward(layer, "h", keep, packed_seq_params=None) == "out"
    mask_type, mask = record[0]
    assert mask_type == attn_mask_type.padding_causal
    assert mask.shape == (2, 1, 1, 3) and mask.dtype == torch.bool
    assert mask[:, 0, 0].tolist() == [[True, False, False], [False, False, False]]
    assert layer.attn_mask_type == attn_mask_type.causal


@pytest.mark.parametrize(
    "mask,kwargs",
    [
        (None, {}),
        (torch.ones(1, 3, dtype=torch.bool), {"packed_seq_params": object()}),
        (torch.ones(1, 3, dtype=torch.bool), {"inference_context": object()}),
    ],
)
def test_padding_mask_leaves_other_paths_untouched(attn_mask_type, mask, kwargs):
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_model import (
        wrap_attention_forward,
    )

    record = []
    forward = wrap_attention_forward(_recording_forward(record))
    layer = types.SimpleNamespace(attn_mask_type=attn_mask_type.causal)
    forward(layer, "h", mask, **kwargs)
    assert record == [(attn_mask_type.causal, mask)]


def test_padding_mask_restores_mask_type_on_error(attn_mask_type):
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_model import (
        wrap_attention_forward,
    )

    def boom(self, *args, **kwargs):
        raise RuntimeError("kernel failed")

    layer = types.SimpleNamespace(attn_mask_type=attn_mask_type.causal)
    with pytest.raises(RuntimeError):
        wrap_attention_forward(boom)(layer, "h", torch.ones(1, 2, dtype=torch.bool))
    assert layer.attn_mask_type == attn_mask_type.causal


# ---------------------------------------------------------------------------
# upstream digest guard
# ---------------------------------------------------------------------------
def test_digest_guard_logs_and_declines(caplog):
    def fn():
        return 1

    assert _compat.source_digest_matches(fn, _compat.source_sha256(fn), "x") is True
    assert _compat.source_digest_matches(fn, "0" * 64, "probe.id") is False
    assert "probe.id" in caplog.text


# ---------------------------------------------------------------------------
# real Megatron-Bridge
# ---------------------------------------------------------------------------
BRIDGE_SCRIPT = textwrap.dedent("""
    import importlib
    import json
    import training_musa_adaptor as tma
    from training_musa_adaptor._engine import compat
    from training_musa_adaptor.patches import PATCH_SUITES, PATCHES

    import megatron.bridge

    # Every module a Bridge patch targets, on 0.4.2 or 0.6.2. A release that lacks
    # one (0.6.2 removed the recipes energon task encoder and EnergonProvider) may
    # only miss the module itself or one of its parent packages. The mrope patch
    # (mcore_bridge.qwen35.mrope-rope-fusion) lives in the megatron_bridge suite
    # but targets Swift's model-config helper, so that module is imported too:
    # since the gate covers the installed stack, this import
    # is what gives the autoloaded engine the patch's exec boundary. Without it
    # the patch stays pending while in_range is True, and the assertion below
    # must expose that (including on a machine without Swift installed).
    for name in (
        "megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model",
        "megatron.bridge.models.qwen_vl.qwen3_vl_step",
        "megatron.bridge.recipes.qwen_vl.data.energon.task_encoder",
        "megatron.bridge.models.qwen_vl.data.energon",
        "megatron.bridge.training.utils.padding_utils",
        "megatron.bridge.data.energon.energon_provider",
        "megatron.bridge.data.energon.task_encoder_utils",
        "megatron.bridge.recipes.run_plugins",
        "megatron.bridge.training.pretrain",
        "megatron.bridge.models.distillation_provider",
        "megatron.bridge.training.gpt_step",
        "megatron.bridge.training.post_training.checkpointing",
        "swift.megatron.model.utils",
    ):
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if not (exc.name and (name + ".").startswith(exc.name + ".")):
                raise

    ids = [pid for pid, suite in PATCH_SUITES.items() if suite == "megatron_bridge"]
    by_id = {p.id: p for p in PATCHES}
    in_range = {
        i: not any(compat.check_version_gate(g)[0] for g in by_id[i].version_gates)
        for i in ids
    }
    report = {r["id"]: r for r in tma.report()["patches"]}
    from inspect import signature
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import Qwen3VLVisionPatchEmbed
    # attention.padding-mask stops before the upstream 0.7.0 fix (>=0.4.2,<0.7):
    # on 0.7.1 it is gated off, so Qwen3VLSelfAttention.forward keeps its
    # upstream form. Check the implementation-level signature of every wrapper
    # the engine actually applied, and require at least one to be applied.
    wrapped = []
    if report["megatron.bridge.qwen3-vl.vision.patch-embed.linear"]["status"] == "applied":
        wrapped.append(Qwen3VLVisionPatchEmbed.__init__)
    if report["megatron.bridge.qwen3-vl.attention.padding-mask"]["status"] == "applied":
        from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention import (
            Qwen3VLSelfAttention,
        )

        wrapped.append(Qwen3VLSelfAttention.forward)
    assert wrapped
    for replacement in wrapped:
        assert signature(replacement, follow_wrapped=False) == signature(replacement.__wrapped__)
    try:
        import megatron.bridge.data.energon.energon_provider as energon_provider
    except ModuleNotFoundError:
        energon_provider = None
    fields = (
        [f.name for f in __import__("dataclasses").fields(energon_provider.EnergonProvider)]
        if energon_provider else None
    )
    import torch as _torch
    import typing as _typing

    print("RESULT" + json.dumps({
        "version": megatron.bridge.__version__,
        "status": {i: [report[i]["status"], report[i]["detail"]] for i in ids},
        "in_range": in_range,
        "typing_self_module": getattr(_typing.Self, "__module__", None),
        "device_memory_used_installed": callable(
            getattr(getattr(_torch, "cuda", None), "device_memory_used", None)
        ),
        "energon_fields": fields,
        "energon_target": energon_provider.EnergonProvider.__module__ + "."
        + energon_provider.EnergonProvider.__qualname__ if energon_provider else None,
    }))
""")


def _bridge_env():
    extra = {}
    bridge = os.environ.get("MBRIDGE_PATH")
    if bridge:
        extra["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                [
                    os.path.join(bridge, "src"),
                    os.environ.get("MCORE_PYPATH"),
                    os.environ.get("PYTHONPATH"),
                ],
            )
        )
    env = integration_env()
    if extra:
        env["PYTHONPATH"] = env["PYTHONPATH"] + os.pathsep + extra["PYTHONPATH"]
    return env


@pytest.fixture(scope="module")
def bridge_result():
    env = _bridge_env()
    probe = subprocess.run(
        [sys.executable, "-c", "import megatron.bridge"],
        env=env,
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        pytest.skip("Megatron-Bridge is not importable (set MBRIDGE_PATH/MCORE_PYPATH)")
    run = subprocess.run(
        [sys.executable, "-c", BRIDGE_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    line = next(line for line in run.stdout.splitlines() if line.startswith("RESULT"))
    return json.loads(line[len("RESULT") :])


def test_bridge_patches_apply_against_reviewed_upstream(bridge_result):
    """In-range patches apply; out-of-range ones are gated (or never reached
    because the release no longer has their target module)."""
    typing_self = "megatron.bridge.python310.typing-self"
    wrong = {}
    for pid, (status, detail) in bridge_result["status"].items():
        if bridge_result["in_range"][pid]:
            if pid == typing_self and sys.version_info >= (3, 11):
                # typing.Self exists on this interpreter, so this hook cannot
                # apply anything: if its boundary fires it declines (skipped,
                # "hook declined to run"), and on Bridge 0.7.1 the engine
                # activates mid-way through the package's own __init__ (its
                # import chain pulls torch), past megatron.bridge's
                # before-exec boundary; in-flight observation only tracks
                # AttrPatch targets and eager recovery scans are forbidden,
                # so the hook may stay pending. Either way typing.Self must
                # remain the stdlib's own (asserted below).
                ok = status == "pending" or (
                    status == "skipped" and detail == "hook declined to run"
                )
            else:
                ok = status == "applied"
        else:
            ok = status == "pending" or (
                status == "skipped"
                and (detail.startswith("version gate:") or "is not installed" in detail)
            )
        if not ok:
            wrong[pid] = (status, detail)
    assert not wrong, (bridge_result["version"], wrong)
    if sys.version_info >= (3, 11):
        # The python310 hook never rewrote typing.Self on this interpreter.
        assert bridge_result["typing_self_module"] == "typing"


def _require_applied(bridge_result, *patch_ids):
    """Skip a real-Bridge check unless one of ``patch_ids`` (release variants of one
    change) covers the running release; that one must have applied."""
    covering = [p for p in patch_ids if bridge_result["in_range"][p]]
    if not covering:
        pytest.skip(
            f"{', '.join(patch_ids)} do not cover Megatron-Bridge {bridge_result['version']}"
        )
    for patch_id in covering:
        assert bridge_result["status"][patch_id][0] == "applied", patch_id


def test_energon_provider_keeps_upstream_identity(bridge_result):
    _require_applied(
        bridge_result, "megatron.bridge.energon.provider.optional-test-loader"
    )
    assert "do_test" in bridge_result["energon_fields"]
    assert bridge_result["energon_target"] == (
        "megatron.bridge.data.energon.energon_provider.EnergonProvider"
    )


# ---------------------------------------------------------------------------
# vision shape caches: parity with the upstream methods on real Bridge
# ---------------------------------------------------------------------------
VISION_SCRIPT = textwrap.dedent("""
    import sys, types
    import torch
    import training_musa_adaptor  # noqa: F401  (activation; ids may be disabled by env)
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import Qwen3VLVisionRotaryEmbedding
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.vision_model import Qwen3VLVisionModel

    torch.manual_seed(0)
    fake = types.SimpleNamespace(
        pos_embed=torch.nn.Embedding(48 * 48, 16),
        num_grid_per_side=48,
        rotary_pos_emb=Qwen3VLVisionRotaryEmbedding(8),
        spatial_merge_size=2,
        config=types.SimpleNamespace(spatial_merge_size=2),
    )
    grid = torch.tensor([[1, 16, 24], [2, 8, 8], [1, 32, 20]])
    out = {}
    for call in range(2):  # the second call is served from the caches when patched
        fake.pos_embed.zero_grad()
        interp = Qwen3VLVisionModel.fast_pos_embed_interpolate(fake, grid)
        weight = torch.randn(interp.shape, generator=torch.Generator().manual_seed(1))
        (interp * weight).sum().backward()
        out[f"interp{call}"] = interp.detach()
        out[f"grad{call}"] = fake.pos_embed.weight.grad.clone()
        out[f"rot{call}"] = Qwen3VLVisionModel.rot_pos_emb(fake, grid)
        params = Qwen3VLVisionModel.build_packed_seq_params(fake, grid)
        out[f"cu{call}"] = params.cu_seqlens_q
        out[f"max{call}"] = torch.tensor(int(params.max_seqlen_q))
        assert params.cu_seqlens_kv is params.cu_seqlens_q
    torch.save({k: v.detach().cpu() for k, v in out.items()}, sys.argv[1])
""")

_VISION_IDS = [
    p.id
    for p in qwen3_vl_vision.PATCHES + qwen3_vl_patch_embed.PATCHES
    if p.id.startswith("megatron.bridge.qwen3-vl.vision.")
]


def test_vision_shape_caches_match_upstream_bit_exactly(tmp_path, bridge_result):
    results = {}
    for name, disable in (("patched", ""), ("upstream", ",".join(_VISION_IDS))):
        env = _bridge_env()
        env["TRAINING_MUSA_ADAPTOR_DISABLE"] = disable
        path = tmp_path / f"{name}.pt"
        run = subprocess.run(
            [sys.executable, "-c", VISION_SCRIPT, str(path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert run.returncode == 0, run.stderr[-4000:]
        results[name] = torch.load(path)
    for key, expected in results["upstream"].items():
        assert torch.equal(results["patched"][key], expected), key
    assert results["patched"]["cu0"].dtype == torch.int32


# ---------------------------------------------------------------------------
# data side: CPU MRoPE ids against Bridge's get_rope_index
# ---------------------------------------------------------------------------
ROPE_SCRIPT = textwrap.dedent("""
    import random
    import numpy as np
    import torch
    import training_musa_adaptor  # noqa: F401
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.rope import get_rope_index
    from megatron.bridge.training.utils.padding_utils import pad_or_truncate_pos_to_len
    from training_musa_adaptor.patches.megatron_bridge import qwen3_vl_data as data

    IMG, VID, START, END, MERGE = 151655, 151656, 151652, 151653, 2
    rng = random.Random(0)

    def sample():
        ids, images, videos = [rng.randrange(10, 1000) for _ in range(rng.randrange(1, 6))], [], []
        for _ in range(rng.randrange(0, 4)):
            kind = rng.choice(["image", "video"])
            t = 1 if kind == "image" else rng.choice([1, 2, 3])
            h, w = 2 * rng.randrange(1, 5), 2 * rng.randrange(1, 5)
            (images if kind == "image" else videos).append([t, h, w])
            ids += [START] + [IMG if kind == "image" else VID] * (t * h * w // MERGE**2) + [END]
            ids += [rng.randrange(10, 1000) for _ in range(rng.randrange(0, 5))]
        return ids, images, videos

    checked = rejected = 0
    for trial in range(200):
        batch = [sample() for _ in range(rng.randrange(1, 4))]
        seq = max(len(ids) for ids, _, _ in batch) + rng.randrange(0, 7)
        input_ids = torch.zeros(len(batch), seq, dtype=torch.long)
        for i, (ids, _, _) in enumerate(batch):
            input_ids[i, : len(ids)] = torch.tensor(ids)
        images = [g for _, im, _ in batch for g in im]
        videos = [g for _, _, vi in batch for g in vi]
        try:
            ref, _ = get_rope_index(
                MERGE, IMG, VID, START, input_ids,
                image_grid_thw=torch.tensor(images) if images else None,
                video_grid_thw=torch.tensor(videos) if videos else None,
            )
        except Exception:
            ref = None  # upstream rejects this layout; the port must reject it too
        longest = max(len(ids) for ids, _, _ in batch)  # encoder batch() pads to the longest
        try:
            mine = torch.from_numpy(data.build_batch_position_ids(
                input_ids[:, :longest].numpy(),
                images or None, videos or None, spatial_merge_size=MERGE,
                image_token_id=IMG, video_token_id=VID, vision_start_token_id=START,
            ))
            mine = pad_or_truncate_pos_to_len(mine, target_len=seq, max_cap=seq)
        except Exception:
            mine = None
        if ref is None:
            assert mine is None, (trial, batch)
            rejected += 1
        else:
            assert mine is not None and torch.equal(mine, ref), (trial, batch)
            checked += 1
    print("CHECKED", checked, "REJECTED", rejected)
    assert checked >= 50 and rejected >= 1, (checked, rejected)
""")


def test_cpu_mrope_ids_match_get_rope_index(bridge_result):
    _require_applied(
        bridge_result,
        "megatron.bridge.qwen3-vl.task-encoder.mrope-batch",
        "megatron.bridge.qwen3-vl.task-encoder.mrope-batch.bridge062",
    )
    run = subprocess.run(
        [sys.executable, "-c", ROPE_SCRIPT],
        env=_bridge_env(),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    assert "CHECKED" in run.stdout, run.stdout[-2000:]


def test_pad_3d_continues_from_each_sample_maximum():
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_data import (
        wrap_pad_or_truncate_pos_to_len,
    )

    upstream_calls = []
    pad = wrap_pad_or_truncate_pos_to_len(
        lambda *a: upstream_calls.append(a) or "upstream"
    )
    pos = torch.tensor(
        [[[0, 1, 5], [0, 1, 1]], [[0, 2, 3], [0, 1, 1]], [[0, 1, 4], [0, 1, 1]]]
    )
    out = pad(pos, 5, 5)
    assert (
        out[:, 0, 3:].tolist() == [[6, 7]] * 3
        and out[:, 1, 3:].tolist() == [[2, 3]] * 3
    )
    assert torch.equal(pad(pos, 2, 2), pos[..., :2])
    assert pad(torch.zeros(2, 3), 4, 4) == "upstream" and pad(None, 4, 4) == "upstream"
    assert len(upstream_calls) == 2


def test_batch_wrapper_builds_mrope_ids_or_keeps_upstream():
    from training_musa_adaptor.patches.megatron_bridge import qwen3_vl_data as data

    encoder = types.SimpleNamespace(
        hf_tokenizer=types.SimpleNamespace(convert_tokens_to_ids=lambda t: 151652),
        merge_size=2,
        image_token_id=151655,
        video_token_id=151656,
    )

    def upstream(ids, grid):
        result = types.SimpleNamespace(
            input_ids=torch.tensor(ids),
            image_grid_thw=grid,
            video_grid_thw=None,
            position_ids="2d",
        )
        return lambda self, samples: result

    good = upstream([[7, 151652, 151655, 151653, 8, 0]], torch.tensor([[1, 2, 2]]))
    out = data.wrap_batch(good)(encoder, [None])
    assert out.position_ids.tolist() == [[[0, 1, 2, 3, 4, 5]]] * 3
    # more placeholder runs than grid rows: get_rope_index would fail; keep 2D ids
    bad = upstream(
        [[151652, 151655, 151653, 151652, 151655, 151653]], torch.tensor([[1, 2, 2]])
    )
    assert data.wrap_batch(bad)(encoder, [None]).position_ids == "2d"


def test_vision_start_id_resolution_matches_upstream_style():
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_data import (
        _vision_start_token_id,
    )

    assert _vision_start_token_id(types.SimpleNamespace(vision_start_token_id=7)) == 7
    assert (
        _vision_start_token_id(types.SimpleNamespace(convert_tokens_to_ids=lambda t: 9))
        == 9
    )
    assert _vision_start_token_id(object()) == 151652


VISUAL_SCRIPT = textwrap.dedent("""
    import pickle, types
    import torch
    import training_musa_adaptor  # noqa: F401
    from megatron.bridge.recipes.qwen_vl.data.energon.task_encoder import QwenVLTaskEncoder
    from megatron.bridge.training.utils.visual_inputs import Qwen2_5_VLVisualInputs

    image = torch.tensor([[False, True, False, True], [True, False, False, False]])
    video = torch.tensor([[False, False, True, False], [False, False, False, True]])
    batch = types.SimpleNamespace(
        pixel_values=torch.ones(3, 4), image_grid_thw=torch.tensor([[1, 2, 2]]),
        pixel_values_videos=torch.ones(2, 4), video_grid_thw=torch.tensor([[2, 2, 2]]),
        image_input_mask=image, video_input_mask=video,
    )
    def upstream(self, b):
        return {"visual_inputs": Qwen2_5_VLVisualInputs(pixel_values=b.pixel_values, image_grid_thw=b.image_grid_thw)}
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_data import wrap_encode_batch
    vi = wrap_encode_batch(upstream)(None, batch)["visual_inputs"]
    assert isinstance(vi, Qwen2_5_VLVisualInputs)
    kw = pickle.loads(pickle.dumps(vi)).normalized_for_model()
    assert kw["vision_token_positions"].tolist() == [[0, 1], [0, 2], [0, 3], [1, 0], [1, 3]]
    assert kw["pixel_values_videos"].shape == (2, 4) and kw["video_grid_thw"].tolist() == [[2, 2, 2]]
    float_batch = types.SimpleNamespace(**{**vars(batch), "image_input_mask": image.float()})
    assert wrap_encode_batch(upstream)(None, float_batch)["visual_inputs"].vision_token_positions is None
    assert hasattr(QwenVLTaskEncoder.encode_batch, "__wrapped__")
    print("VISUAL_OK")
""")


def test_visual_inputs_carry_videos_and_positions_and_pickle(bridge_result):
    _require_applied(
        bridge_result, "megatron.bridge.qwen3-vl.task-encoder.visual-inputs"
    )
    run = subprocess.run(
        [sys.executable, "-c", VISUAL_SCRIPT],
        env=_bridge_env(),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    assert "VISUAL_OK" in run.stdout


# ---------------------------------------------------------------------------
# step helpers
# ---------------------------------------------------------------------------
class _Tensor:
    """Records .cuda() calls without a device."""

    def __init__(self, name):
        self.name, self.moved = name, False

    def cuda(self, non_blocking=False):
        self.moved = True
        return self


@pytest.mark.parametrize("first", [True, False])
def test_get_batch_moves_pixels_only_on_the_first_stage(first):
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_step import (
        get_batch_from_iterator,
    )

    visual = types.SimpleNamespace(
        pixel_values=_Tensor("px"),
        image_grid_thw=_Tensor("grid"),
        vision_token_positions=_Tensor("pos"),
    )
    batch = {
        "visual_inputs": visual,
        "input_ids": _Tensor("ids"),
        "labels": _Tensor("labels"),
    }
    out = get_batch_from_iterator(
        iter([batch]), is_first_pp_stage=first, is_last_pp_stage=False
    )
    kept = {k: v is not None for k, v in vars(out["visual_inputs"]).items()}
    assert kept == {
        "pixel_values": first,
        "image_grid_thw": True,
        "vision_token_positions": first,
    }
    assert out["labels"] is None and out["input_ids"].moved


@pytest.fixture
def stub_step_module(monkeypatch):
    import torch.nn.functional as F

    step = types.ModuleType("megatron.bridge.models.qwen_vl.qwen3_vl_step")

    def pad2d(x, target_len, max_cap, pad_value):
        return (
            None
            if x is None
            else F.pad(x, (0, target_len - x.size(1)), value=pad_value)
        )

    step.pad_or_truncate_2d_to_len = pad2d
    step.pad_or_truncate_attn_to_len = lambda m, target_len, max_cap: m
    step.pad_or_truncate_pos_to_len = lambda p, target_len, max_cap: p
    step.PackedSeqParams = lambda **kw: types.SimpleNamespace(**kw)
    monkeypatch.setitem(sys.modules, step.__name__, step)
    return step


def _pg(tp=1, cp=1):
    size = lambda n: types.SimpleNamespace(size=lambda: n)  # noqa: E731
    return types.SimpleNamespace(tp=size(tp), cp=size(cp))


def test_pack_or_pad_skips_params_and_matches_upstream_values(stub_step_module):
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_step import (
        pack_or_pad_batch_sequences,
    )

    tokens = torch.ones(3, 21, dtype=torch.long)
    out = pack_or_pad_batch_sequences(
        tokens,
        tokens,
        tokens,
        None,
        None,
        _pg(),
        use_fp8_padding=True,
        build_packed_seq_params=False,
    )
    assert out[0].shape == (3, 32) and out[-1] is None
    params = pack_or_pad_batch_sequences(
        tokens, tokens, tokens, None, None, _pg(), use_fp8_padding=True
    )[-1]
    # upstream: cumsum of target_len per sample, max_seqlen = seqlens.max().item()
    assert params.cu_seqlens_q.tolist() == [0, 32, 64, 96] and params.max_seqlen_q == 32
    assert (
        params.cu_seqlens_q_padded.tolist() == [0, 32, 64, 96]
        and params.max_seqlen_kv == 32
    )


# ---------------------------------------------------------------------------
# MUSA fused torch.rope: routing on CPU, numerics on a device
# ---------------------------------------------------------------------------
def test_musa_rope_routes_only_the_supported_layout():
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_rope import (
        wrap_apply_rotary_pos_emb_absolute,
    )

    calls = []
    apply = wrap_apply_rotary_pos_emb_absolute(lambda *a: calls.append(a) or "upstream")
    config = types.SimpleNamespace(
        apply_rope_fusion=False,
        apply_rotary_pos_emb_in_fp32=True,
        rotary_interleaved=False,
    )
    # CPU tensors never reach torch.rope
    assert apply(torch.zeros(4, 2, 8), torch.zeros(4, 1, 1, 8), config) == "upstream"
    fused = types.SimpleNamespace(**{**vars(config), "apply_rope_fusion": True})
    assert apply(torch.zeros(4, 2, 8), torch.zeros(4, 1, 1, 8), fused) == "upstream"
    assert len(calls) == 2


def test_mcore_mrope_config_restores_audited_dense_fusion(monkeypatch):
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_rope import (
        _preserve_mrope_fusion,
    )

    original = lambda args, hf_config: types.SimpleNamespace(
        position_embedding_type="mrope", apply_rope_fusion=False, attention_scaling=1
    )
    wrapped = _preserve_mrope_fusion(original)
    args = types.SimpleNamespace(
        packing=False,
        padding_free=False,
        context_parallel_size=1,
        apply_rope_fusion=True,
    )
    monkeypatch.delenv("SWIFT_EXPERIMENTAL_MROPE_ROPE_FUSION", raising=False)
    assert wrapped(args, object()).apply_rope_fusion is True

    args.padding_free = True
    assert wrapped(args, object()).apply_rope_fusion is False
    args.padding_free = False
    args.apply_rope_fusion = False
    assert wrapped(args, object()).apply_rope_fusion is False


@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.parametrize("legacy_value", [None, "0", "1"])
def test_mrope_uses_standard_disable(
    engine, stub_module, monkeypatch, disabled, legacy_value
):
    from training_musa_adaptor.patches.megatron_bridge import qwen3_vl_rope

    spec = qwen3_vl_rope.PATCHES[0]
    versions = {
        "mcore-bridge": "1.6.5",
        "megatron-core": "0.19.2",
        "transformers": "5.16.1",
        "torch-musa": "2.9.0.post1",
    }
    monkeypatch.setattr(_compat, "distribution_version", versions.get)
    if legacy_value is None:
        monkeypatch.delenv("SWIFT_EXPERIMENTAL_MROPE_ROPE_FUSION", raising=False)
    else:
        monkeypatch.setenv("SWIFT_EXPERIMENTAL_MROPE_ROPE_FUSION", legacy_value)
    if disabled:
        monkeypatch.setenv("TRAINING_MUSA_ADAPTOR_DISABLE", spec.id)

    def original(args, hf_config):
        return types.SimpleNamespace(
            position_embedding_type="mrope",
            apply_rope_fusion=False,
            attention_scaling=1,
        )

    module = stub_module("swift.megatron.model.utils", get_mcore_model_config=original)
    engine.register((spec,))
    engine.install()
    row = engine.report()["patches"][0]
    args = types.SimpleNamespace(
        packing=False,
        padding_free=False,
        context_parallel_size=1,
        apply_rope_fusion=True,
    )
    assert module.get_mcore_model_config(args, None).apply_rope_fusion is not disabled
    assert row["status"] == ("skipped" if disabled else "applied")
    if disabled:
        assert module.get_mcore_model_config is original
    engine.uninstall()
    assert module.get_mcore_model_config is original


@pytest.mark.parametrize(
    ("installed", "applied"),
    [
        ("1.6.1", False),
        ("1.6.2rc1", False),
        ("1.6.2", True),
        ("1.6.5", True),
        ("1.7.0", True),
        ("1.7.1", True),
        ("1.7.1+vendor", True),
        ("1.8rc0", False),
        ("1.8", False),
        ("1.9", False),
    ],
)
def test_mrope_gate_mcore_bridge_clause(
    installed, applied, engine, stub_module, monkeypatch
):
    """The mcore-bridge clause: v1.6.2..v1.6.5
    plus the audited v1.7.x lines are in; a prerelease of the floor or of the
    bound version stays out (PEP 440 ``>=V`` / ``<V``); vendor suffixes stay
    on the line; ``<1.8`` is the conservative re-check bound (no 1.8 tag
    upstream). The sibling clauses stay pinned in-range at their own audited
    lines."""
    from training_musa_adaptor.patches.megatron_bridge import qwen3_vl_rope

    versions = {
        "mcore-bridge": installed,
        "megatron-core": "0.19.2",
        "transformers": "5.16.1",
        "torch-musa": "2.9.0.post1",
    }
    monkeypatch.setattr(_compat, "distribution_version", versions.get)
    spec = qwen3_vl_rope.PATCHES[0]

    def original(args, hf_config):
        return types.SimpleNamespace(
            position_embedding_type="mrope",
            apply_rope_fusion=False,
            attention_scaling=1,
        )

    module = stub_module("swift.megatron.model.utils", get_mcore_model_config=original)
    engine.register((spec,))
    engine.install()
    row = engine.report()["patches"][0]
    args = types.SimpleNamespace(
        packing=False,
        padding_free=False,
        context_parallel_size=1,
        apply_rope_fusion=True,
    )
    if applied:
        assert row["status"] == "applied"
        assert module.get_mcore_model_config is not original
        assert module.get_mcore_model_config(args, None).apply_rope_fusion is True
    else:
        assert row["status"] == "skipped"
        assert "mcore-bridge" in row["detail"]
        assert installed in row["detail"]
        assert module.get_mcore_model_config is original
    engine.uninstall()
    assert module.get_mcore_model_config is original


@pytest.mark.parametrize(
    ("name", "version", "applied"),
    [
        # The sibling clauses carry their own audited evidence --
        # megatron-core additive-only
        # through core_v0.20.1, transformers config fields unchanged through
        # v5.19.0 -- so the in-range lines apply with the mcore-bridge clause
        # held at the current stack, and each clause still declines the gate
        # independently past its conservative re-check bound. Interior
        # prereleases pass; a prerelease of the floor or of the bound
        # version stays out (PEP 440 >=V / <V).
        ("megatron-core", "0.19.2", True),
        ("megatron-core", "0.20.0", True),
        ("megatron-core", "0.20.1", True),
        ("megatron-core", "0.20.1+vendor", True),
        ("megatron-core", "0.21.0rc0", False),
        ("megatron-core", "0.21", False),
        ("transformers", "5.16.1", True),
        ("transformers", "5.17", True),
        ("transformers", "5.19.0", True),
        ("transformers", "5.19.0+vendor", True),
        ("transformers", "5.20.0rc1", False),
        ("transformers", "5.20", False),
    ],
)
def test_mrope_gate_sibling_clauses(
    name, version, applied, engine, stub_module, monkeypatch
):
    """The megatron-core and transformers clauses of the mrope gate: the
    audited in-range lines apply while the
    mcore-bridge clause sits at the current stack, and each clause still
    declines the gate on its own past its re-check bound (<0.21 / <5.20)."""
    from training_musa_adaptor.patches.megatron_bridge import qwen3_vl_rope

    versions = {
        "mcore-bridge": "1.7.1",
        "megatron-core": "0.19.2",
        "transformers": "5.16.1",
        "torch-musa": "2.9.0.post1",
    }
    versions[name] = version
    monkeypatch.setattr(_compat, "distribution_version", versions.get)
    spec = qwen3_vl_rope.PATCHES[0]

    def original(args, hf_config):
        return types.SimpleNamespace(
            position_embedding_type="mrope",
            apply_rope_fusion=False,
            attention_scaling=1,
        )

    module = stub_module("swift.megatron.model.utils", get_mcore_model_config=original)
    engine.register((spec,))
    engine.install()
    row = engine.report()["patches"][0]
    args = types.SimpleNamespace(
        packing=False,
        padding_free=False,
        context_parallel_size=1,
        apply_rope_fusion=True,
    )
    if applied:
        assert row["status"] == "applied"
        assert module.get_mcore_model_config is not original
        assert module.get_mcore_model_config(args, None).apply_rope_fusion is True
    else:
        assert row["status"] == "skipped"
        assert name in row["detail"]
        assert version in row["detail"]
        assert module.get_mcore_model_config is original
    engine.uninstall()
    assert module.get_mcore_model_config is original


ROPE_DEVICE_SCRIPT = textwrap.dedent("""
    import types
    import torch
    import training_musa_adaptor  # noqa: F401
    import megatron.bridge.models.qwen_vl.modelling_qwen3_vl.rope as rope
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_rope import _musa_rope

    assert getattr(rope.apply_rotary_pos_emb_absolute, "__wrapped__", None) is not None
    upstream = rope.apply_rotary_pos_emb_absolute.__wrapped__
    patched = rope.apply_rotary_pos_emb_absolute
    torch.manual_seed(0)
    dev = torch.device("cuda")
    cases = [
        # vision: THD [T, H, D] fp32 path, freqs [T, 1, 1, D]
        ("vision", (300, 16, 72), (300, 1, 1, 72), torch.bfloat16, True),
        # language, batch 1: [S, 1, H, D]
        ("lang_b1", (128, 1, 8, 128), (128, 1, 1, 128), torch.bfloat16, False),
        # MRoPE with batch 2 -> upstream
        ("lang_b2", (128, 2, 8, 128), (128, 2, 1, 128), torch.bfloat16, False),
        # partial rotary -> upstream
        ("partial", (64, 1, 4, 128), (64, 1, 1, 64), torch.bfloat16, False),
    ]
    for name, t_shape, f_shape, dtype, fp32 in cases:
        config = types.SimpleNamespace(apply_rope_fusion=False, apply_rotary_pos_emb_in_fp32=fp32,
                                       rotary_interleaved=False)
        t = torch.randn(t_shape, device=dev, dtype=dtype)
        freqs = torch.rand(f_shape, device=dev, dtype=torch.float32) * 6.0
        fused_used = _musa_rope(t.float() if fp32 else t, freqs, False) is not None
        a = t.clone().requires_grad_(True); b = t.clone().requires_grad_(True)
        cu = torch.tensor([0, t.shape[0]], dtype=torch.int32, device=dev) if len(t_shape) == 3 else None
        ya = upstream(a, freqs, config, cu); yb = patched(b, freqs, config, cu)
        g = torch.randn_like(ya)
        (ya.float() * g.float()).sum().backward(); (yb.float() * g.float()).sum().backward()
        fwd = ((ya.float() - yb.float()).abs().max() / ya.float().abs().max()).item()
        bwd = ((a.grad.float() - b.grad.float()).abs().max() / a.grad.float().abs().max()).item()
        print(f"ROPE {name} fused={fused_used} dtype={yb.dtype} fwd_rel={fwd:.3e} bwd_rel={bwd:.3e}")
        assert yb.dtype == ya.dtype and yb.shape == ya.shape
        assert fwd <= 1e-2 and bwd <= 1e-2, name
""")


def test_musa_rope_matches_upstream_on_device(bridge_result):
    run = subprocess.run(
        [sys.executable, "-c", ROPE_DEVICE_SCRIPT],
        env=_bridge_env(),
        capture_output=True,
        text=True,
        timeout=600,
    )
    if "Torch not compiled" in run.stderr or "no MUSA" in run.stderr:
        pytest.skip("requires a live MUSA device")
    assert run.returncode == 0, run.stderr[-4000:]
    lines = [line for line in run.stdout.splitlines() if line.startswith("ROPE ")]
    assert len(lines) == 4
    assert "vision fused=True" in lines[0] and "lang_b1 fused=True" in lines[1]
    assert "fused=False" in lines[2] and "fused=False" in lines[3]


# ---------------------------------------------------------------------------
# energon ChatML path payloads and vision_root
# ---------------------------------------------------------------------------
def _png_bytes(color):
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (4, 3), color).save(buf, format="PNG")
    return buf.getvalue()


def _identity_image_handler(key, data):
    return data  # the raw bytes, so the test compares payloads


def test_video_handler_reads_paths_and_nearby_zip(tmp_path):
    import pickle
    import zipfile

    from training_musa_adaptor.patches.megatron_bridge.energon import (
        video_handler_with_paths,
    )

    class Base:  # stands in for upstream videohandler
        def __init__(self, imagespec):
            self.extensions = ["jpgs", "mp4s", "videos"]
            self.extensions_mapping = {"jpgs": "jpg", "mp4s": "jpg", "videos": "jpg"}
            self.image_handler = _identity_image_handler

    stub = types.ModuleType("megatron.bridge.data.energon.task_encoder_utils")
    stub.safe_pickle_loads = pickle.loads
    # Like Bridge, the patched class is what the upstream module/name resolves to.
    Base.__module__, Base.__qualname__ = stub.__name__, "videohandler"
    stub.videohandler = video_handler_with_paths(Base)
    sys.modules[stub.__name__] = stub
    try:
        handler = stub.videohandler("torchrgb", vision_root=str(tmp_path))
        (tmp_path / "a.png").write_bytes(_png_bytes("red"))
        with zipfile.ZipFile(tmp_path / "images.zip", "w") as zf:
            zf.writestr("sub/b.png", _png_bytes("blue"))
        raw = _png_bytes("green")
        out = handler("x.jpgs", pickle.dumps(["a.png", "sub/b.png", raw]))
        assert out == [_png_bytes("red"), _png_bytes("blue"), raw]
        videos = handler("x.videos", pickle.dumps([["a.png", raw], "sub/b.png"]))
        assert videos == [[_png_bytes("red"), raw], [_png_bytes("blue")]]
        assert handler("x.json", b"{}") is None
        with pytest.raises(FileNotFoundError):
            handler("x.jpgs", pickle.dumps(["missing.png"]))
        clone = pickle.loads(pickle.dumps(handler))
        assert clone._zip_readers == {} and clone.vision_root == tmp_path
    finally:
        sys.modules.pop(stub.__name__, None)


CHATML_SCRIPT = textwrap.dedent("""
    import inspect
    import training_musa_adaptor  # noqa: F401
    import megatron.bridge.data.energon.task_encoder_utils as u

    assert hasattr(u.ChatMLWebdataset.__init__, "__wrapped__")
    handler = u.videohandler("torchrgb", vision_root="/data/root")
    assert str(handler.vision_root) == "/data/root"

    class FakeDecoder:
        def __init__(self, handlers):
            self.handlers = handlers

    # Run the wrapper against a bare instance: the upstream constructor's energon
    # parent needs a real dataset, so stand in for it with the decoder it installs.
    def fake_upstream(self, path, **kwargs):
        self._decoder = FakeDecoder([u.imagehandler("torchrgb"), u.videohandler("torchrgb")])
    from training_musa_adaptor.patches.megatron_bridge.energon import wrap_chatml_init
    obj = object.__new__(u.ChatMLWebdataset)
    wrap_chatml_init(fake_upstream)(obj, "p", vision_root="/imgs")
    assert str(obj._decoder.handlers[1].vision_root) == "/imgs"
    import megatron.bridge.recipes.run_plugins as rp
    args = rp.PyTorchProfilerPluginScriptArgs(1, 2, [0], False, "/tmp/m", True)
    out = rp._default_pytorch_profiler_converter(args)
    assert "profiling.record_shapes=true" in out and out[-1] == "profiling.pytorch_profiler_collect_shapes=true"
    print("CHATML_OK")
""")


def test_chatml_vision_root_and_profiler_shapes_on_bridge(bridge_result):
    run = subprocess.run(
        [sys.executable, "-c", CHATML_SCRIPT],
        env=_bridge_env(),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    assert "CHATML_OK" in run.stdout


# ---------------------------------------------------------------------------
# vision patch embedding: Conv3d evaluated as a GEMM
# ---------------------------------------------------------------------------
def _window_conv(**kwargs):
    kernel = (2, 4, 4)
    return torch.nn.Conv3d(3, 8, kernel_size=kernel, stride=kernel, **kwargs).double()


def test_window_linear_conv3d_matches_conv3d_forward_and_backward():
    WindowLinearConv3d = qwen3_vl_patch_embed.window_linear_conv3d_class()

    torch.manual_seed(0)
    reference = _window_conv()
    patched = _window_conv()
    patched.load_state_dict(reference.state_dict())
    patched.__class__ = WindowLinearConv3d
    x = torch.randn(37, 3, 2, 4, 4, dtype=torch.float64)
    xa, xb = x.clone().requires_grad_(), x.clone().requires_grad_()
    ya, yb = reference(xa), patched(xb)
    assert yb.shape == ya.shape == (37, 8, 1, 1, 1)
    g = torch.randn_like(ya)
    ya.backward(g)
    yb.backward(g)
    torch.testing.assert_close(yb, ya, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(xb.grad, xa.grad, rtol=1e-12, atol=1e-12)
    for name, param in patched.named_parameters():
        ref = dict(reference.named_parameters())[name]
        torch.testing.assert_close(param.grad, ref.grad, rtol=1e-12, atol=1e-12)
    # the upstream caller flattens the output with .view(-1, embed_dim)
    assert yb.view(-1, 8).shape == (37, 8)


def test_window_linear_conv3d_falls_back_for_larger_inputs():
    WindowLinearConv3d = qwen3_vl_patch_embed.window_linear_conv3d_class()

    reference = _window_conv()
    patched = _window_conv()
    patched.load_state_dict(reference.state_dict())
    patched.__class__ = WindowLinearConv3d
    x = torch.randn(2, 3, 4, 8, 12, dtype=torch.float64)  # 2x2x3 windows per sample
    torch.testing.assert_close(patched(x), reference(x))


@pytest.mark.parametrize(
    "kwargs,window",
    [
        ({}, True),
        ({"padding": 1}, False),
        ({"dilation": 2}, False),
        ({"bias": False}, True),
    ],
)
def test_only_plain_window_projections_are_switched(kwargs, window):
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_patch_embed import (
        is_window_projection,
    )

    assert is_window_projection(_window_conv(**kwargs)) is window
    overlapping = torch.nn.Conv3d(3, 8, kernel_size=(2, 4, 4), stride=(1, 2, 2))
    assert not is_window_projection(overlapping)
    grouped = torch.nn.Conv3d(4, 8, kernel_size=(2, 4, 4), stride=(2, 4, 4), groups=2)
    assert not is_window_projection(grouped)


def test_patch_embed_init_wrapper_keeps_module_hooks_state_and_pickling():
    import copy
    import pickle

    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_patch_embed import (
        wrap_patch_embed_init,
    )

    WindowLinearConv3d = qwen3_vl_patch_embed.window_linear_conv3d_class()

    class Embed(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.proj = torch.nn.Conv3d(
                3, 8, kernel_size=config.kernel, stride=config.stride
            )

    upstream_init = Embed.__init__
    Embed.__init__ = wrap_patch_embed_init(upstream_init)
    try:
        embed = Embed(types.SimpleNamespace(kernel=(2, 4, 4), stride=(2, 4, 4)))
        untouched = Embed(types.SimpleNamespace(kernel=(2, 4, 4), stride=(1, 2, 2)))
    finally:
        Embed.__init__ = upstream_init
    assert type(embed.proj) is WindowLinearConv3d
    assert isinstance(embed.proj, torch.nn.Conv3d)
    assert type(untouched.proj) is torch.nn.Conv3d
    assert list(embed.state_dict()) == ["proj.weight", "proj.bias"]
    clone = pickle.loads(pickle.dumps(copy.deepcopy(embed.proj)))
    assert type(clone) is WindowLinearConv3d
    # per-module forward pre-hooks (Megatron DDP's parameter all-gather) still run
    fired = []
    embed.proj.register_forward_pre_hook(lambda module, args: fired.append(module))
    embed.proj(torch.randn(5, 3, 2, 4, 4))
    assert fired == [embed.proj]


PATCH_EMBED_SCRIPT = textwrap.dedent("""
    import types
    import torch
    import training_musa_adaptor  # noqa: F401
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import Qwen3VLVisionPatchEmbed
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_patch_embed import WindowLinearConv3d

    config = types.SimpleNamespace(patch_size=16, temporal_patch_size=2, in_channels=3, hidden_size=64)
    torch.backends.cudnn.allow_tf32 = False  # compare full-precision fp32 conv and GEMM
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    embed = Qwen3VLVisionPatchEmbed(config)
    assert type(embed.proj) is WindowLinearConv3d, type(embed.proj)
    try:
        dev = torch.device("cuda"); torch.empty(1, device=dev)
    except Exception:
        dev = torch.device("cpu")
    embed = embed.to(dev)
    pixels = torch.randn(300, 3 * 2 * 16 * 16, device=dev)
    for dtype in (torch.float32, torch.bfloat16):
        embed = embed.to(dtype)
        a = pixels.clone().requires_grad_(True); b = pixels.clone().requires_grad_(True)
        embed.zero_grad(); ya = torch.nn.Conv3d.forward(embed.proj, a.to(dtype).view(-1, 3, 2, 16, 16)).view(-1, 64)
        ya.float().square().sum().backward(); gw = embed.proj.weight.grad.clone()
        embed.zero_grad(); yb = embed(b)
        yb.float().square().sum().backward()
        rel = lambda x, y: ((x.float() - y.float()).norm() / y.float().norm()).item()
        print(f"PE {dev.type} {dtype} y={rel(yb, ya):.2e} dx={rel(b.grad, a.grad):.2e} "
              f"dw={rel(embed.proj.weight.grad, gw):.2e}")
        tol = 1e-5 if dtype == torch.float32 else 2e-2
        assert yb.dtype == ya.dtype and yb.shape == ya.shape
        assert max(rel(yb, ya), rel(b.grad, a.grad), rel(embed.proj.weight.grad, gw)) < tol
""")


def test_patch_embed_matches_conv3d_on_bridge(bridge_result):
    run = subprocess.run(
        [sys.executable, "-c", PATCH_EMBED_SCRIPT],
        env=_bridge_env(),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    assert (
        len([line for line in run.stdout.splitlines() if line.startswith("PE ")]) == 2
    )


def test_patch_embed_declares_exact_constructor_contract():
    import inspect

    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_patch_embed import (
        wrap_patch_embed_init,
    )

    def original(self, config):
        return None

    wrapped = wrap_patch_embed_init(original)
    assert inspect.signature(wrapped, follow_wrapped=False) == inspect.signature(
        original
    )
    wrapped(object(), config=object())
    with pytest.raises(TypeError):
        wrapped(object(), object(), unexpected=True)


def test_attention_positional_options_do_not_bypass_padding(attn_mask_type):
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_model import (
        wrap_attention_forward,
    )

    record = []
    wrapped = wrap_attention_forward(_recording_forward(record))
    layer = types.SimpleNamespace(attn_mask_type=attn_mask_type.causal)
    mask = torch.tensor([[0, 1, 1]])
    wrapped(layer, "hidden", mask, None)  # key_value_states=None is legal upstream
    assert record[0][0] == attn_mask_type.padding_causal
    assert record[0][1].shape == (1, 1, 1, 3)
    assert layer.attn_mask_type == attn_mask_type.causal


def test_model_extension_preserves_upstream_positional_slots():
    import inspect

    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_model import (
        qwen3_vl_forward,
    )

    names = [
        "self",
        "input_ids",
        "position_ids",
        "attention_mask",
        "labels",
        "loss_mask",
        "inference_params",
        "packed_seq_params",
        "extra_block_kwargs",
        "pixel_values",
        "pixel_values_videos",
        "image_grid_thw",
        "video_grid_thw",
        "image_input_mask",
        "video_input_mask",
        "cp_img_num",
        "images_padded",
        "inference_context",
        "runtime_gather_output",
        "mm_token_type_ids",
    ]
    markers = [object() for _ in names]
    signature = inspect.signature(qwen3_vl_forward, follow_wrapped=False)
    bound = signature.bind(*markers)
    assert all(
        bound.arguments[name] is value
        for name, value in zip(names, markers, strict=True)
    )
    assert (
        signature.parameters["vision_token_positions"].kind
        is inspect.Parameter.KEYWORD_ONLY
    )


def test_attention_rejects_unknown_keywords_before_mask_access(attn_mask_type):
    from training_musa_adaptor.patches.megatron_bridge.qwen3_vl_model import (
        wrap_attention_forward,
    )

    record = []
    wrapped = wrap_attention_forward(_recording_forward(record))
    with pytest.raises(TypeError):
        wrapped(object(), "hidden", torch.ones(1, 2), unknown=True)
    assert not record


def test_chatml_keeps_upstream_keyword_only_options(monkeypatch):
    from training_musa_adaptor.patches.megatron_bridge import energon

    class Handler:
        vision_root = None

    seen = []

    def original(self, path, *, auto_decode=True, image_decode_spec=None, **kwargs):
        seen.append((path, auto_decode, image_decode_spec, kwargs))
        self._decoder = types.SimpleNamespace(handlers=[Handler()])

    monkeypatch.setattr(
        energon, "module", lambda name: types.SimpleNamespace(videohandler=Handler)
    )
    wrapped = energon.wrap_chatml_init(original)
    owner = types.SimpleNamespace()
    wrapped(
        owner, "data", image_decode_spec="torchrgb", vision_root="/images", shuffle=True
    )
    assert seen == [("data", True, "torchrgb", {"shuffle": True})]
    assert str(owner._decoder.handlers[0].vision_root) == "/images"
    with pytest.raises(TypeError):
        wrapped(owner, "data", False)
    assert len(seen) == 1


def test_bridge_cache_and_packing_extensions_are_keyword_only():
    import inspect

    from training_musa_adaptor.patches.megatron_bridge import (
        qwen3_vl_step,
        qwen3_vl_vision,
    )

    for name in (
        "rot_pos_emb",
        "fast_pos_embed_interpolate",
        "build_packed_seq_params",
    ):
        signature = inspect.signature(getattr(qwen3_vl_vision, name))
        assert (
            signature.parameters["grid_thw_shape"].kind
            is inspect.Parameter.KEYWORD_ONLY
        )
    signature = inspect.signature(qwen3_vl_step.pack_or_pad_batch_sequences)
    assert (
        signature.parameters["build_packed_seq_params"].kind
        is inspect.Parameter.KEYWORD_ONLY
    )


def test_bridge071_vision_inherits_process_wide_backend(monkeypatch):
    from training_musa_adaptor import backends

    monkeypatch.setattr(backends, "musa_available", lambda: True)
    vision = types.SimpleNamespace(
        attention_backend="auto", flash_attention_version=None, hidden=32
    )
    fn = qwen3_vl_vision._vision_attention_backend(
        lambda hf_config, megatron_config=None: vision
    )
    parent = types.SimpleNamespace(attention_backend="flash", flash_attention_version=3)
    assert fn(object(), parent) is vision
    assert vars(vision) == {
        "attention_backend": "flash",
        "flash_attention_version": 3,
        "hidden": 32,
    }


def test_bridge071_graph_padding_forward_delegates_to_release(monkeypatch):
    monkeypatch.setattr(qwen3_vl_vision, "source_digest_matches", lambda *args: True)
    received = []

    def native(model, hidden, grid, params, extra):
        received.append((model, hidden, grid, params, extra))
        return "graph-pad-and-merge"

    f = qwen3_vl_vision._forward_062(native)
    model = types.SimpleNamespace(_uses_vision_cuda_graph=lambda: True)
    assert f(model, "pixels", "grid", None, {"flag": 1}) == "graph-pad-and-merge"
    assert received == [(model, "pixels", "grid", None, {"flag": 1})]

    # Declines when neither the 0.6.2 nor the 0.7.1 source digest matches.
    monkeypatch.setattr(qwen3_vl_vision, "source_digest_matches", lambda *args: False)
    assert qwen3_vl_vision._forward_062(native) is None


@pytest.mark.parametrize(
    "dispatcher,backend,device,major,vendor,expected",
    [
        ("flex", "deepep", "MTT S5000", 3, True, "accept"),
        ("flex", "deepep", "MTT S5000", 3, False, "reject"),
        ("flex", "deepep", "NVIDIA GB200", 10, True, "reject"),
        ("flex", "deepep", "NVIDIA B200", 10, False, "accept"),
        ("flex", "deepep", "NVIDIA H100", 9, False, "accept"),
        ("flex", "hybridep", "MTT S5000", 3, True, "delegate"),
        ("alltoall", None, "MTT S5000", 3, True, "delegate"),
    ],
)
def test_bridge071_deepep_delegation(
    stub_module, monkeypatch, dispatcher, backend, device, major, vendor, expected
):
    from unittest.mock import Mock

    from training_musa_adaptor.patches.megatron_bridge import training

    monkeypatch.setattr(training, "musa_available", lambda: True)
    probe = Mock(return_value=types.SimpleNamespace(name=device, major=major))
    stub_module("torch", cuda=types.SimpleNamespace(get_device_properties=probe))
    buffer = (
        types.SimpleNamespace(dispatch_ace=lambda: None, combine_ace=lambda: None)
        if vendor
        else object()
    )
    stub_module("deep_ep", Buffer=buffer)
    config = types.SimpleNamespace(
        moe_token_dispatcher_type=dispatcher, moe_flex_dispatcher_backend=backend
    )
    original = Mock(return_value=config)

    def native_validate(model_config):
        return original(model_config)

    wrapped = training._validate_musa_deepep(native_validate)
    if expected == "delegate":
        assert wrapped(config) is config
        original.assert_called_once_with(config)
        probe.assert_not_called()
    else:
        if expected == "reject":
            with pytest.raises(
                ValueError, match="explicitly set moe_token_dispatcher_type"
            ):
                wrapped(config)
        else:
            assert wrapped(config) is None
        original.assert_not_called()
        probe.assert_called_once_with(0)


def test_bridge071_vision_forward_respects_instance_and_subclass_overrides(monkeypatch):
    monkeypatch.setattr(qwen3_vl_vision, "source_digest_matches", lambda *args: True)
    monkeypatch.setattr(qwen3_vl_vision, "forward", lambda *args: "cached")
    validate = qwen3_vl_vision._forward_062(lambda *args: "release")

    class Vision:
        def _uses_vision_cuda_graph(self):
            return False

        fast_pos_embed_interpolate = qwen3_vl_vision.fast_pos_embed_interpolate
        rot_pos_emb = qwen3_vl_vision.rot_pos_emb
        build_packed_seq_params = qwen3_vl_vision.build_packed_seq_params

    class CustomVision(Vision):
        def rot_pos_emb(self, grid_thw):
            return grid_thw

    vision = Vision()
    assert validate(vision, None, None) == "cached"
    assert validate(CustomVision(), None, None) == "release"
    vision.fast_pos_embed_interpolate = lambda grid_thw: grid_thw
    assert validate(vision, None, None) == "release"


@pytest.mark.parametrize(
    "dtype,frequency_dtype,fp32,interleaved,expected",
    [
        (torch.bfloat16, torch.float32, False, False, "release"),
        (torch.float16, torch.float32, False, False, "release"),
        (torch.bfloat16, torch.float32, True, False, "fused"),
        (torch.float32, torch.float32, False, False, "fused"),
        (torch.float32, torch.bfloat16, True, False, "release"),
        (torch.float32, torch.float32, True, True, "release"),
    ],
)
def test_bridge071_absolute_rope_respects_precision(
    monkeypatch, dtype, frequency_dtype, fp32, interleaved, expected
):
    from training_musa_adaptor.patches.megatron_bridge import qwen3_vl_rope as rope

    called = []

    def fake_musa_rope(t, freqs, interleaved_flag):
        called.append((t.dtype, freqs.dtype, interleaved_flag))
        return torch.empty(0, dtype=t.dtype)

    monkeypatch.setattr(rope, "_musa_rope", fake_musa_rope)
    apply = rope.wrap_apply_rotary_pos_emb_absolute(lambda *args: "release")
    config = types.SimpleNamespace(
        apply_rotary_pos_emb_in_fp32=fp32, rotary_interleaved=interleaved
    )
    out = apply(
        torch.empty(0, dtype=dtype), torch.empty(0, dtype=frequency_dtype), config
    )
    if expected == "fused":
        assert isinstance(out, torch.Tensor) and out.dtype == dtype
        assert called == [(torch.float32, torch.float32, False)]
    else:
        assert out == "release"
        assert called == []


def test_bridge071_deepep_missing_vs_broken_import(stub_module, monkeypatch):
    import builtins
    from unittest.mock import Mock

    from training_musa_adaptor.patches.megatron_bridge import training

    monkeypatch.setattr(training, "musa_available", lambda: True)
    probe = Mock(return_value=types.SimpleNamespace(name="MTT S5000", major=3))
    stub_module("torch", cuda=types.SimpleNamespace(get_device_properties=probe))
    config = types.SimpleNamespace(
        moe_token_dispatcher_type="flex", moe_flex_dispatcher_backend="deepep"
    )

    def native_validate(model_config):
        return model_config

    wrapped = training._validate_musa_deepep(native_validate)
    real_import = builtins.__import__

    def make_importer(exc):
        def _imp(name, *args, **kwargs):
            if name == "deep_ep":
                raise exc
            return real_import(name, *args, **kwargs)

        return _imp

    monkeypatch.delitem(sys.modules, "deep_ep", raising=False)
    monkeypatch.setattr(
        builtins,
        "__import__",
        make_importer(ModuleNotFoundError("no deep_ep", name="deep_ep")),
    )
    with pytest.raises(ValueError, match="explicitly set moe_token_dispatcher_type"):
        wrapped(config)

    monkeypatch.setattr(
        builtins, "__import__", make_importer(OSError("libdeep_ep.so broken"))
    )
    with pytest.raises(OSError, match="libdeep_ep.so broken"):
        wrapped(config)

    monkeypatch.setattr(
        builtins,
        "__import__",
        make_importer(ModuleNotFoundError("missing subdep", name="deep_ep_subdep")),
    )
    with pytest.raises(ModuleNotFoundError, match="missing subdep"):
        wrapped(config)


def test_verify_roundtrip_async_strategy_and_sync_option(monkeypatch):
    import importlib.util
    from dataclasses import dataclass
    from pathlib import Path

    script = (
        Path(__file__).resolve().parents[1]
        / "examples/megatron_bridge/qwen3_sft/verify_roundtrip.py"
    )
    spec = importlib.util.spec_from_file_location("_verify_roundtrip_test", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)

    @dataclass
    class FakeCheckpointConfig:
        async_strategy: str = "nvrx"

    # Core version drives auto strategy selection.
    monkeypatch.delenv("ROUNDTRIP_ASYNC_STRATEGY", raising=False)
    monkeypatch.setattr(mod, "version", lambda pkg: "0.20.1")
    assert mod._resolve_async_strategy(FakeCheckpointConfig) == "nvrx"
    monkeypatch.setattr(mod, "version", lambda pkg: "0.19.1")
    assert mod._resolve_async_strategy(FakeCheckpointConfig) == "mcore"

    # Explicit overrides and invalid values.
    monkeypatch.setenv("ROUNDTRIP_ASYNC_STRATEGY", "nvrx")
    assert mod._resolve_async_strategy(FakeCheckpointConfig) == "nvrx"
    monkeypatch.setenv("ROUNDTRIP_ASYNC_STRATEGY", "mcore")
    assert mod._resolve_async_strategy(FakeCheckpointConfig) == "mcore"
    monkeypatch.setenv("ROUNDTRIP_ASYNC_STRATEGY", "bogus")
    with pytest.raises(ValueError, match="ROUNDTRIP_ASYNC_STRATEGY"):
        mod._resolve_async_strategy(FakeCheckpointConfig)

    # Sync/async save toggle.
    monkeypatch.delenv("ROUNDTRIP_ASYNC_SAVE", raising=False)
    assert mod._resolve_async_save() is True
    monkeypatch.setenv("ROUNDTRIP_ASYNC_SAVE", "0")
    assert mod._resolve_async_save() is False
    monkeypatch.setenv("ROUNDTRIP_ASYNC_SAVE", "false")
    assert mod._resolve_async_save() is False
    monkeypatch.setenv("ROUNDTRIP_ASYNC_SAVE", "maybe")
    with pytest.raises(ValueError, match="ROUNDTRIP_ASYNC_SAVE"):
        mod._resolve_async_save()
