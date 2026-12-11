"""Megatron-Bridge 0.6.2 variants of the Qwen3-VL step/data/model patches.

CPU unit tests drive the 0.6.2 replacements with minimal stubs; the real-Bridge
check runs in a subprocess and is skipped unless Megatron-Bridge 0.6.2 imports.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import textwrap
import types

import pytest

from tests.conftest import integration_env

torch = pytest.importorskip("torch")

from training_musa_adaptor.patches.megatron_bridge import (  # noqa: E402
    qwen3_vl_data,
    qwen3_vl_model,
    qwen3_vl_step,
)

STEP = "megatron.bridge.models.qwen_vl.qwen3_vl_step"


# ---------------------------------------------------------------------------
# step: get_batch_from_iterator
# ---------------------------------------------------------------------------
class _Tensor:
    """Records .cuda() calls without a device."""

    def __init__(self, name):
        self.name, self.moved = name, False

    def cuda(self, non_blocking=False):
        self.moved = True
        return self


@pytest.mark.parametrize("first", [True, False])
def test_get_batch_062_moves_pixels_only_on_the_first_stage(first):
    visual = types.SimpleNamespace(
        pixel_values=_Tensor("px"),
        pixel_values_videos=_Tensor("vpx"),
        image_grid_thw=_Tensor("grid"),
        video_grid_thw=_Tensor("vgrid"),
        vision_token_positions=_Tensor("pos"),
    )
    batch = {
        "visual_inputs": visual,
        "input_ids": _Tensor("ids"),
        "position_ids": _Tensor("pos_ids"),
        "labels": _Tensor("labels"),
    }
    out = qwen3_vl_step.get_batch_from_iterator_062(
        iter([batch]), is_first_pp_stage=first, is_last_pp_stage=False
    )
    kept = {k: v is not None for k, v in vars(out["visual_inputs"]).items()}
    assert kept == {
        "pixel_values": first,
        "pixel_values_videos": first,
        "image_grid_thw": True,
        "video_grid_thw": True,
        "vision_token_positions": first,
    }
    assert out["labels"] is None and out["input_ids"].moved
    assert out["position_ids"].moved


@pytest.mark.parametrize("key", ["cu_seqlens", "cu_seqlens_q"])
def test_get_batch_062_keeps_upstream_rejection_of_collate_packing(key):
    batch = {"input_ids": _Tensor("ids"), key: _Tensor("cu")}
    with pytest.raises(ValueError, match="collate-time in-batch packing"):
        qwen3_vl_step.get_batch_from_iterator_062(
            iter([batch]), is_first_pp_stage=True, is_last_pp_stage=True
        )


# ---------------------------------------------------------------------------
# step: _pad_and_pack_qwen3_vl_step
# ---------------------------------------------------------------------------
@pytest.fixture
def stub_step_module(monkeypatch):
    import torch.nn.functional as F

    step = types.ModuleType(STEP)

    def pad2d(x, target_len, max_cap, pad_value):
        if x is None:
            return None
        return F.pad(x, (0, target_len - x.size(1)), value=pad_value)

    step.pad_or_truncate_2d_to_len = pad2d
    step.pad_or_truncate_attn_to_len = lambda m, target_len, max_cap: m
    step.pad_or_truncate_pos_to_len = lambda p, target_len, max_cap: p
    step.PackedSeqParams = lambda **kw: types.SimpleNamespace(**kw)
    monkeypatch.setitem(sys.modules, STEP, step)
    return step


def _pg(tp=1, cp=1):
    size = lambda n: types.SimpleNamespace(size=lambda: n)  # noqa: E731
    return types.SimpleNamespace(tp=size(tp), cp=size(cp))


@pytest.mark.parametrize(
    ("cur_len", "tp", "cp", "fp8", "force", "expected"),
    [
        (21, 1, 1, True, False, 32),  # lcm(1, 16)
        (21, 2, 1, False, False, 22),  # multiple of tp
        (21, 2, 2, False, False, 24),  # tp * cp * 2 under CP
        (21, 1, 1, False, True, 40),  # PP/EP: padded to seq_length
    ],
)
def test_pad_and_pack_062_matches_upstream_values_without_host_sync(
    stub_step_module, cur_len, tp, cp, fp8, force, expected
):
    tokens = torch.ones(3, cur_len, dtype=torch.long)
    out = qwen3_vl_step.pad_and_pack_qwen3_vl_step_062(
        tokens,
        tokens,
        tokens,
        None,
        None,
        _pg(tp, cp),
        use_fp8_padding=fp8,
        force_to_pad_to_seq_len=force,
        seq_length=40,
    )
    params = out[-1]
    assert out[0].shape == (3, expected)
    # upstream: cumsum of target_len per sample, max_seqlen = seqlens.max().item()
    cu = [0, expected, 2 * expected, 3 * expected]
    assert params.cu_seqlens_q.tolist() == cu and params.cu_seqlens_kv.tolist() == cu
    assert params.cu_seqlens_q_padded.tolist() == cu
    assert params.cu_seqlens_kv_padded.tolist() == cu
    # a host int, as .item() returned, now without reading the device back
    assert type(params.max_seqlen_q) is int and params.max_seqlen_q == expected
    assert params.max_seqlen_kv == expected and params.qkv_format == "thd"
    assert params.cu_seqlens_q.dtype == torch.int32


# ---------------------------------------------------------------------------
# data: JSON/HF null media normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "release,admitted",
    [
        ("0.6.1", False),
        ("0.6.2", True),
        ("0.6.3", True),
        ("0.7.0", True),
        ("0.7.1+vendor", True),
        ("0.8.0", False),
    ],
)
def test_qwen_collator_normalizes_preloaded_energon(
    engine, stub_module, monkeypatch, release, admitted
):
    from training_musa_adaptor._engine import compat

    def collate(examples, processor, *, enable_in_batch_packing):
        return examples, processor, enable_in_batch_packing

    monkeypatch.setattr(compat, "distribution_version", lambda name: release)
    data = "megatron.bridge.models.qwen_vl.data"
    owner = stub_module(f"{data}.collate_fn", qwen2_5_collate_fn=collate)
    energon = stub_module(f"{data}.energon", qwen2_5_collate_fn=collate)
    engine.register(
        p
        for p in qwen3_vl_data.PATCHES
        if p.target == f"{owner.__name__}:qwen2_5_collate_fn"
    )
    engine.install()
    (record,) = engine.report()["patches"]
    assert record["id"] == "megatron.bridge.qwen3-vl.data.null-media-fields.bridge062"
    assert energon.qwen2_5_collate_fn is owner.qwen2_5_collate_fn
    if not admitted:
        assert record["status"] == "skipped"
        assert record["detail"].startswith("version gate:")
        assert owner.qwen2_5_collate_fn is collate
        return

    assert record["status"] == "applied"
    examples = [
        {
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "/tmp/a.jpg", "text": None},
                        {"type": "text", "image": None, "text": "look", "video": None},
                    ],
                }
            ]
        }
    ]
    out, processor, packing = energon.qwen2_5_collate_fn(
        examples, "processor", enable_in_batch_packing=True
    )
    assert (processor, packing) == ("processor", True)
    assert out is not examples and out[0] is not examples[0]
    assert out[0]["conversation"][0]["content"] == [
        {"type": "image", "image": "/tmp/a.jpg"},
        {"type": "text", "text": "look"},
    ]
    assert examples[0]["conversation"][0]["content"][1]["image"] is None


# ---------------------------------------------------------------------------
# data: QwenVLTaskEncoder.batch / encode_batch (0.6.2 layout)
# ---------------------------------------------------------------------------
IMG, VID, START, END = 151655, 151656, 151652, 151653


@dataclasses.dataclass
class _Visual:
    pixel_values: object = None
    pixel_values_videos: object = None
    image_grid_thw: object = None
    video_grid_thw: object = None


@dataclasses.dataclass
class _Batch:
    input_ids: object
    position_ids: object
    visual_inputs: object = None
    cu_seqlens_q: object = None


def _encoder():
    tokenizer = types.SimpleNamespace(vision_start_token_id=START)
    return types.SimpleNamespace(
        hf_tokenizer=tokenizer, merge_size=2, image_token_id=IMG, video_token_id=VID
    )


def _sample_batch(packed=False):
    # one 2x4 image (2 merged tokens) in row 0, text only in row 1; pads are 0
    ids = torch.tensor(
        [[10, START, IMG, IMG, END, 11, 0], [12, 13, 14, 0, 0, 0, 0]], dtype=torch.long
    )
    visual = _Visual(image_grid_thw=torch.tensor([[1, 2, 4]]))
    position_ids = torch.arange(7).expand(2, 7).clone()
    return _Batch(ids, position_ids, visual, torch.tensor([0, 7]) if packed else None)


def test_batch_062_builds_mrope_ids_from_collated_grids():
    batch = _sample_batch()
    out = qwen3_vl_data.wrap_batch_062(lambda self, samples: batch)(_encoder(), [])
    expected = qwen3_vl_data.build_batch_position_ids(
        _sample_batch().input_ids.numpy(),
        torch.tensor([[1, 2, 4]]),
        None,
        spatial_merge_size=2,
        image_token_id=IMG,
        video_token_id=VID,
        vision_start_token_id=START,
    )
    assert out.position_ids.shape == (3, 2, 7)
    assert torch.equal(out.position_ids, torch.from_numpy(expected))
    # the image block shares one temporal id and spans 1x2 merged spatial positions
    assert out.position_ids[:, 0, 2].tolist() == [2, 2, 2]
    assert out.position_ids[:, 0, 3].tolist() == [2, 2, 3]


@pytest.mark.parametrize("case", ["packed", "rejected"])
def test_batch_062_keeps_upstream_ids_when_it_cannot_build_them(case):
    batch = _sample_batch(packed=case == "packed")
    if case == "rejected":
        # a second image block but one grid row: upstream get_rope_index fails too
        batch.input_ids[1, :4] = torch.tensor([START, IMG, IMG, END])
    original_ids = batch.position_ids.clone()
    out = qwen3_vl_data.wrap_batch_062(lambda self, samples: batch)(_encoder(), [])
    assert out is batch and torch.equal(out.position_ids, original_ids)


def test_encode_batch_062_adds_placeholder_coordinates_only():
    batch = _sample_batch()
    raw = {"input_ids": batch.input_ids, "visual_inputs": batch.visual_inputs}
    out = qwen3_vl_data.wrap_encode_batch_062(lambda self, b: dict(raw))(
        _encoder(), batch
    )
    visual = out["visual_inputs"]
    assert isinstance(visual, _Visual)  # a subclass: upstream fields unchanged
    assert visual.image_grid_thw is batch.visual_inputs.image_grid_thw
    assert visual.vision_token_positions.tolist() == [[0, 2], [0, 3]]
    assert visual.vision_token_positions.dtype == torch.long
    assert _Visual.__dataclass_fields__.keys() == {
        "pixel_values",
        "pixel_values_videos",
        "image_grid_thw",
        "video_grid_thw",
    }


@pytest.mark.parametrize("case", ["packed", "no_visual"])
def test_encode_batch_062_leaves_other_batches_untouched(case):
    batch = _sample_batch(packed=case == "packed")
    visual = None if case == "no_visual" else batch.visual_inputs
    raw = {"input_ids": batch.input_ids, "visual_inputs": visual}
    out = qwen3_vl_data.wrap_encode_batch_062(lambda self, b: raw)(_encoder(), batch)
    assert out["visual_inputs"] is visual


# ---------------------------------------------------------------------------
# model: integer deepstack indices only with the deepstack wrapper installed
# ---------------------------------------------------------------------------
def test_deepstack_indices_follow_the_installed_method():
    def upstream(self, hidden_states, visual_pos_masks, visual_embeds):
        return hidden_states

    wrapped = qwen3_vl_model.wrap_deepstack_process(upstream)

    def model_with(method):
        block = type("Block", (), {"_deepstack_process": method})()
        return types.SimpleNamespace(
            language_model=types.SimpleNamespace(decoder=block)
        )

    assert qwen3_vl_model._deepstack_takes_indices(model_with(wrapped)) is True
    assert qwen3_vl_model._deepstack_takes_indices(model_with(upstream)) is False
    assert qwen3_vl_model._deepstack_takes_indices(types.SimpleNamespace()) is False


def test_forward_062_is_marked_for_vision_token_positions():
    assert (
        qwen3_vl_model.qwen3_vl_forward_062._training_musa_adaptor_vision_token_positions
    )


# ---------------------------------------------------------------------------
# real Megatron-Bridge 0.6.2: encode_batch output survives worker pickling
# ---------------------------------------------------------------------------
VISUAL_062_SCRIPT = textwrap.dedent("""
    import pickle
    import torch
    import training_musa_adaptor as tma
    tma.install()
    import megatron.bridge
    if megatron.bridge.__version__ != "0.6.2":
        print("SKIP", megatron.bridge.__version__)
        raise SystemExit(0)
    from megatron.bridge.models.qwen_vl.data.energon import QwenVLTaskBatch, QwenVLTaskEncoder
    from megatron.bridge.training.utils.visual_inputs import GenericVisualInputs

    assert hasattr(QwenVLTaskEncoder.encode_batch, "__wrapped__")
    assert hasattr(QwenVLTaskEncoder.batch, "__wrapped__")
    enc = object.__new__(QwenVLTaskEncoder)
    enc.image_token_id, enc.video_token_id = 151655, 151656
    ids = torch.tensor([[1, 151652, 151655, 151655, 151653], [2, 151656, 3, 0, 0]])
    fields = {f.name: None for f in QwenVLTaskBatch.__dataclass_fields__.values()}
    fields.update(
        __keys__=["a", "b"], __subflavors__=[{}, {}], input_ids=ids,
        visual_inputs=GenericVisualInputs(image_grid_thw=torch.tensor([[1, 2, 4]])),
    )
    batch = QwenVLTaskBatch(**fields)
    raw = enc.encode_batch(batch)
    visual = pickle.loads(pickle.dumps(raw["visual_inputs"]))
    assert isinstance(visual, GenericVisualInputs)
    assert visual.vision_token_positions.tolist() == [[0, 2], [0, 3], [1, 1]]
    kwargs = visual.normalized_for_model()
    assert torch.equal(kwargs["vision_token_positions"], visual.vision_token_positions)
    print("VISUAL062_OK")
""")


def test_encode_batch_062_on_real_bridge():
    env = integration_env()
    probe = subprocess.run(
        [sys.executable, "-c", "import megatron.bridge"],
        env=env,
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        pytest.skip("Megatron-Bridge is not importable")
    run = subprocess.run(
        [sys.executable, "-c", VISUAL_062_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    if "SKIP" in run.stdout:
        pytest.skip("needs Megatron-Bridge 0.6.2: " + run.stdout.strip())
    assert "VISUAL062_OK" in run.stdout, json.dumps(run.stdout[-2000:])


# ---------------------------------------------------------------------------
# device: Qwen3VLModel.forward 0.6.2 variant vs upstream, forward and backward
# ---------------------------------------------------------------------------
_PARITY_WORKER = (
    __import__("pathlib")
    .Path(__file__)
    .with_name("qwen3_vl_forward062_parity_smoke.py")
)
_UPSTREAM = ",".join(
    (
        "megatron.bridge.qwen3-vl.model.forward.index-injection.bridge062",
        "megatron.bridge.qwen3-vl.deepstack.index-add",
    )
)


@pytest.mark.parametrize(
    ("case", "reference"),
    [("bshd", "bshd"), ("bshd_positions", "bshd"), ("packed", "packed")],
)
@pytest.mark.musa
def test_forward_062_matches_upstream_on_device(tmp_path, case, reference):
    env = integration_env()
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch, megatron.bridge as b; "
            "assert b.__version__ == '0.6.2' and torch.cuda.is_available()",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        pytest.skip("needs Megatron-Bridge 0.6.2 and a live MUSA device")
    results = {}
    # upstream cannot take vision_token_positions; it is compared with the same
    # inputs located by mask instead
    for name, run_case, disable in (
        ("patched", case, ""),
        ("upstream", reference, _UPSTREAM),
    ):
        run_env = dict(env, TRAINING_MUSA_ADAPTOR_DISABLE=disable)
        path = tmp_path / f"{name}.pt"
        run = subprocess.run(
            [sys.executable, str(_PARITY_WORKER), run_case, str(path)],
            env=run_env,
            capture_output=True,
            text=True,
            timeout=900,
        )
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]
        results[name] = torch.load(path)
    patched, upstream = results["patched"], results["upstream"]
    assert (patched["forward062"], patched["deepstack"]) == ("applied", "applied")
    assert (upstream["forward062"], upstream["deepstack"]) == ("skipped", "skipped")
    assert torch.equal(patched["loss"], upstream["loss"])
    assert patched["grads"].keys() == upstream["grads"].keys()
    for name, expected in upstream["grads"].items():
        # index_copy/index_add vs bool-mask assignment: identical arithmetic; the
        # word-embedding backward accumulates atomically (run-to-run ~1e-8)
        torch.testing.assert_close(
            patched["grads"][name], expected, rtol=1e-6, atol=1e-7, msg=name
        )
