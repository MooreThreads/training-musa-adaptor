"""Permanent CPU regression tests for review items R02-R17."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import re
import runpy
import shlex
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def _run_isolated_py(
    code: str, env_overrides: dict[str, str | None] | None = None
) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.pop("TORCH_DEVICE_BACKEND_AUTOLOAD", None)
    for k, v in (env_overrides or {}).items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


# ── R03: Decoupled backward recompute RNG replay (same-stage + cross-stage) ─


class _DropoutSubmodule(torch.nn.Module):
    def __init__(self, weight: torch.nn.Parameter) -> None:
        super().__init__()
        self.weight = weight
        self.drop = torch.nn.Dropout(p=0.5)

    def forward(self, encoder_inputs: torch.Tensor) -> torch.Tensor:
        return self.drop(self.weight * encoder_inputs)


class _DropoutEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, 32))
        self.modality_submodules = torch.nn.ModuleDict(
            {"images": _DropoutSubmodule(self.weight)}
        )


def test_r03_decoupled_same_stage_replays_rng_and_preserves_outer_rng():
    from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule import (
        BubbleScheduleEngine,
        ChunkLedger,
        GradDelivery,
        MicrobatchSpec,
        StepSchedule,
        TaskRuntimeState,
        validate_schedule,
    )

    model = _DropoutEncoder()
    engine = BubbleScheduleEngine()
    mb = 2
    spec = MicrobatchSpec(
        mb=mb,
        owner=0,
        forward_slot="aw0",
        decoupled=True,
        grad_delivery=GradDelivery("local"),
    )
    empty = tuple(
        MicrobatchSpec(mb=i, owner=0, empty=True, grad_delivery=GradDelivery("empty"))
        for i in range(mb)
    )
    engine.model = model
    engine.schedule = StepSchedule(stages=2, microbatches=3, specs=(*empty, spec))
    validate_schedule(engine.schedule)
    engine.transport = SimpleNamespace(stage=0, hidden=32, dev=torch.device("cpu"))
    engine.rows = [0, 0, 1]
    engine.enc_outs = [{}, {}, {}]
    engine.emb_dtype = torch.float32
    inputs = ({"images": torch.ones_like(model.weight)}, None)
    engine.deferred[mb] = inputs
    engine.bwd_inputs[mb] = inputs
    state = TaskRuntimeState(ledger=ChunkLedger(1))
    engine.tasks[mb] = state

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        engine._bubble_encode(mb)
        forward_output = engine.enc_outs[mb]["images"].detach().clone()
        post_fwd_rng = torch.random.get_rng_state().clone()
        state.ledger.receive()
        state.grad = torch.ones_like(forward_output)
        engine._run_chunk_backward(mb, 0, "test/decoupled_same_stage")
        post_bwd_rng = torch.random.get_rng_state().clone()

    assert torch.equal(model.weight.grad, forward_output)
    assert torch.equal(post_fwd_rng, post_bwd_rng)


def test_r03_decoupled_cross_stage_matches_grad_and_preserves_outer_rng():
    from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule import (
        BubbleScheduleEngine,
        ChunkLedger,
        GradDelivery,
        MicrobatchSpec,
        StepSchedule,
        TaskRuntimeState,
        validate_schedule,
    )

    mb = 2
    spec = MicrobatchSpec(
        mb=mb,
        owner=0,
        bwd_owner=1,
        forward_slot="aw0",
        decoupled=True,
        grad_delivery=GradDelivery("p3"),
    )
    empty = tuple(
        MicrobatchSpec(mb=i, owner=0, empty=True, grad_delivery=GradDelivery("empty"))
        for i in range(mb)
    )
    sched = StepSchedule(stages=2, microbatches=3, specs=(*empty, spec))
    validate_schedule(sched)

    model_s0 = _DropoutEncoder()
    eng_s0 = BubbleScheduleEngine()
    eng_s0._step_rng_seed = 424242
    eng_s0.model = model_s0
    eng_s0.schedule = sched
    eng_s0.transport = SimpleNamespace(stage=0, hidden=32, dev=torch.device("cpu"))
    eng_s0.rows = [0, 0, 1]
    eng_s0.enc_outs = [{}, {}, {}]
    eng_s0.emb_dtype = torch.float32
    eng_s0.deferred[mb] = ({"images": torch.ones_like(model_s0.weight)}, None)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(777)
        s0_before = torch.random.get_rng_state().clone()
        eng_s0._bubble_encode(mb)
        s0_after = torch.random.get_rng_state().clone()
        fwd_out = eng_s0.enc_outs[mb]["images"].detach().clone()

    assert torch.equal(s0_before, s0_after)

    model_s1 = _DropoutEncoder()
    eng_s1 = BubbleScheduleEngine()
    eng_s1._step_rng_seed = 424242
    eng_s1.model = model_s1
    eng_s1.schedule = sched
    eng_s1.transport = SimpleNamespace(stage=1, hidden=32, dev=torch.device("cpu"))
    eng_s1.rows = [0, 0, 1]
    eng_s1.enc_outs = [{}, {}, {}]
    eng_s1.emb_dtype = torch.float32
    eng_s1.bwd_inputs[mb] = ({"images": torch.ones_like(model_s1.weight)}, None)
    st1 = TaskRuntimeState(ledger=ChunkLedger(1))
    st1.ledger.receive()
    st1.grad = torch.ones_like(fwd_out)
    eng_s1.tasks[mb] = st1

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(999)
        s1_before = torch.random.get_rng_state().clone()
        eng_s1._run_chunk_backward(mb, 0, "test/decoupled_cross_stage")
        s1_after = torch.random.get_rng_state().clone()

    assert torch.equal(s1_before, s1_after)
    assert torch.equal(model_s1.weight.grad, fwd_out)


def test_r03_decoupled_multichunk_rejects_active_dropout():
    from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule import (
        BubbleScheduleEngine,
        GradDelivery,
        MicrobatchSpec,
        StepSchedule,
        validate_schedule,
    )

    model = _DropoutEncoder()
    eng = BubbleScheduleEngine()
    mb = 2
    spec = MicrobatchSpec(
        mb=mb,
        owner=0,
        forward_slot="aw0",
        decoupled=True,
        chunks=2,
        grad_delivery=GradDelivery("local"),
    )
    empty = tuple(
        MicrobatchSpec(mb=i, owner=0, empty=True, grad_delivery=GradDelivery("empty"))
        for i in range(mb)
    )
    eng.model = model
    eng.schedule = StepSchedule(stages=2, microbatches=3, specs=(*empty, spec))
    validate_schedule(eng.schedule)
    eng.transport = SimpleNamespace(stage=0, hidden=32, dev=torch.device("cpu"))
    eng.rows = [0, 0, 1]
    eng.enc_outs = [{}, {}, {}]
    eng.emb_dtype = torch.float32
    eng.deferred[mb] = ({"images": torch.ones_like(model.weight)}, None)

    with pytest.raises(ValueError, match="dropout"):
        eng._bubble_encode(mb)


# ── R04: Fan-out cross-microbatch alignment (forward + backward gradients) ─


def test_r04_fanout_unsliced_aligns_forward_pairs_and_backward_grads():
    from training_musa_adaptor.integrations.multi_modal_hetero.colocated_schedule import (
        _build_lm_microbatches,
        _concat_encoder_inputs,
        _reorder_for_fan_out,
    )

    def _grid(size: int, rank: int):
        pg = SimpleNamespace(size=lambda: size, rank=lambda: rank)
        return SimpleNamespace(dim_names=["dp"], get_pg=lambda dim: pg)

    pix0 = torch.tensor([0.0, 1.0], requires_grad=True)
    pix1 = torch.tensor([2.0, 3.0], requires_grad=True)
    batches = [
        {
            "input_ids": torch.tensor([[0], [1]]),
            "modality_inputs": {
                "images": {"vision": {"pixels": pix0.reshape(1, 2, 1)}}
            },
        },
        {
            "input_ids": torch.tensor([[2], [3]]),
            "modality_inputs": {
                "images": {"vision": {"pixels": pix1.reshape(1, 2, 1)}}
            },
        },
    ]

    enc_grid = _grid(1, 0)
    full_in = _concat_encoder_inputs(batches, "images")
    _reorder_for_fan_out(full_in, 2, enc_grid, _grid(2, 0))
    reordered = full_in["vision"]["pixels"]
    assert reordered.flatten().tolist() == [0.0, 2.0, 1.0, 3.0]

    weights = [10.0, 20.0, 30.0, 40.0]
    slot_grads = []
    for slot in range(2):
        llm_grid = _grid(2, slot)
        narrowed = reordered[:, slot * 2 : (slot + 1) * 2, :]
        detached = {"images": narrowed.detach().requires_grad_(True)}
        lm_mbs = _build_lm_microbatches(detached, batches, 2, enc_grid, llm_grid)
        pairs = [
            (
                int(mb["input_ids"].item()),
                int(mb["encoder_embeddings"]["images"].item()),
            )
            for mb in lm_mbs
        ]
        expected_pairs = [(0, 0), (2, 2)] if slot == 0 else [(1, 1), (3, 3)]
        assert pairs == expected_pairs
        loss = sum(
            weights[int(mb["input_ids"].item())]
            * mb["encoder_embeddings"]["images"].sum()
            for mb in lm_mbs
        )
        loss.backward()
        slot_grads.append(detached["images"].grad)

    gathered_grad = torch.cat(slot_grads, dim=1)
    torch.autograd.backward(reordered, grad_tensors=gathered_grad)
    assert pix0.grad.tolist() == [10.0, 20.0]
    assert pix1.grad.tolist() == [30.0, 40.0]


# ── R14: 9B FLOPs spec & unknown-model rejection ───────────────────────────


def test_r14_flops_spec_resolves_9b_and_rejects_unknown():
    examples_dir = str(
        Path(__file__).resolve().parents[2] / "examples/multi_modal_hetero"
    )
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)
    from vit_bubble.metrics.tflops import (
        QWEN35_9B_SPEC,
        QWEN35_27B_SPEC,
        QWEN35_35B_A3B_SPEC,
        resolve_flops_spec,
    )

    with (
        patch.dict(
            os.environ,
            {"DCVLM_RUN": "", "HF_MODEL": "Qwen3.5-9B", "VB_V2_TFLOPS_MODEL": ""},
        ),
        patch.object(
            sys, "argv", ["finetune_qwen35_vl.py", "--hf-model", "Qwen3.5-9B"]
        ),
    ):
        spec = resolve_flops_spec()
    assert spec == QWEN35_9B_SPEC
    assert (spec.num_layers, spec.hidden_size) == (32, 4096)
    assert resolve_flops_spec("27b") == QWEN35_27B_SPEC
    assert resolve_flops_spec("35b_a3b") == QWEN35_35B_A3B_SPEC

    with pytest.raises(ValueError, match="Unknown model FLOPs spec"):
        resolve_flops_spec("unknown-72b-model")


# ── R16: README 8-GPU benchmark command parses & matches nproc_per_node ───


def test_r16_readme_benchmark_command_parses_for_8_ranks(monkeypatch):
    examples_dir = _REPO_ROOT / "examples/multi_modal_hetero"
    readme = (examples_dir / "README.md").read_text()
    blocks = re.findall(r"```bash\s*\n(.*?)\n```", readme, re.S)
    blocks = [
        b
        for b in blocks
        if "run_colocated_bubble_benchmark.py" in b and "--nproc_per_node=" in b
    ]
    assert len(blocks) == 1
    tokens = shlex.split(blocks[0].replace("\\\n", " "))
    idx = next(
        i
        for i, t in enumerate(tokens)
        if Path(t).name == "run_colocated_bubble_benchmark.py"
    )
    ranks = int(
        next(t for t in tokens if t.startswith("--nproc_per_node=")).split("=")[1]
    )
    import argparse
    import ast

    script_path = examples_dir / "run_colocated_bubble_benchmark.py"
    if _has_module("megatron.core"):
        monkeypatch.syspath_prepend(str(examples_dir))
        parse = runpy.run_path(str(script_path))["parse_args"]
    else:
        tree = ast.parse(script_path.read_text(), filename=str(script_path))
        fn_node = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "parse_args"
        )
        ns: dict[str, object] = {"argparse": argparse}
        exec(
            compile(
                ast.Module(body=[fn_node], type_ignores=[]),
                str(script_path),
                "exec",
            ),
            ns,
        )
        parse = ns["parse_args"]
    err = io.StringIO()
    with (
        patch.object(
            sys, "argv", ["run_colocated_bubble_benchmark.py", *tokens[idx + 1 :]]
        ),
        contextlib.redirect_stderr(err),
    ):
        opts = parse()
    assert opts.pp * opts.dp * opts.tp * opts.cp == ranks


# ── R17: Upstream copyright header & project NOTICE ─────────────────────────


def test_r17_finetune_runner_retains_upstream_header_and_project_notice():
    runner = _REPO_ROOT / "examples/multi_modal_hetero/qwen35/finetune_qwen35_vl.py"
    header = "# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved."
    assert header in runner.read_text().splitlines()[:10]
    notice = (_REPO_ROOT / "NOTICE").read_text()
    assert "training-musa-adaptor" in notice
    assert "Copyright (c) 2026 Moore Threads Technology Co., Ltd." in notice
    assert "MIT License" in notice
    assert "third-party dependencies" in notice


# ── R11 & R13: Subprocess patch-lifecycle regressions (skip if no Bridge) ─


def test_r11_disabling_provider_init_skips_dataclass_fields_cleanly():
    if not _has_module("megatron.bridge"):
        pytest.skip("megatron.bridge is not importable")
    res = _run_isolated_py(
        """
        import dataclasses
        import training_musa_adaptor as tma
        tma.install()
        from megatron.bridge.models.megatron_mimo.megatron_mimo_provider import MegatronMIMOProvider
        recs = {r['id']: r for r in tma.report()['patches']}
        assert recs['multi_modal_hetero.bridge.mimo.provider.init']['status'] == 'skipped'
        assert recs['multi_modal_hetero.bridge.mimo.provider.dataclass_fields']['status'] == 'skipped'
        assert 'offload_colocated_encoders' not in {f.name for f in dataclasses.fields(MegatronMIMOProvider)}
        """,
        {
            "TRAINING_MUSA_ADAPTOR_DISABLE": "multi_modal_hetero.bridge.mimo.provider.init"
        },
    )
    assert res.returncode == 0, res.stderr + res.stdout


def test_r13_provider_uninstall_and_reinstall_clean_dataclass_fields():
    if not _has_module("megatron.bridge"):
        pytest.skip("megatron.bridge is not importable")
    res = _run_isolated_py(
        """
        import dataclasses
        import training_musa_adaptor as tma
        tma.install()
        from megatron.bridge.models.megatron_mimo.megatron_mimo_provider import MegatronMIMOProvider
        p = MegatronMIMOProvider(offload_colocated_encoders=True)
        assert p.offload_colocated_encoders is True
        p2 = dataclasses.replace(p)
        assert p2.offload_colocated_encoders is True
        tma.uninstall()
        assert 'offload_colocated_encoders' not in {f.name for f in dataclasses.fields(MegatronMIMOProvider)}
        dataclasses.replace(p)
        tma.install()
        assert 'offload_colocated_encoders' in {f.name for f in dataclasses.fields(MegatronMIMOProvider)}
        p3 = dataclasses.replace(p, offload_colocated_encoders=True)
        assert p3.offload_colocated_encoders is True
        """,
    )
    assert res.returncode == 0, res.stderr + res.stdout


# ── R08: Colocated eval completes and returns to next training iteration ──


def test_r08_colocated_eval_runs_and_returns_to_training():
    if not _has_module("megatron.bridge"):
        pytest.skip("megatron.bridge is not importable")
    res = _run_isolated_py(
        """
        from contextlib import ExitStack
        from types import SimpleNamespace as NS
        from unittest.mock import Mock, patch
        import torch
        import training_musa_adaptor as tma
        tma.install()
        from megatron.bridge.models.megatron_mimo.megatron_mimo_provider import MegatronMIMOProvider
        from megatron.bridge.training import eval as evaluation
        from megatron.bridge.training import megatron_mimo_parallel_utils as parallel
        from megatron.bridge.training import train_megatron_mimo as train
        from megatron.core.pipeline_parallel import p2p_communication
        from megatron.core.process_groups_config import ProcessGroupCollection
        from training_musa_adaptor.integrations.multi_modal_hetero import colocated_schedule as schedule

        class G:
            def __init__(self, sz, rk=0):
                self._s, self._r = sz, rk
            def size(self):
                return self._s
            def rank(self):
                return self._r

        pg = ProcessGroupCollection()
        pg.pp, pg.dp = G(2, 1), G(1, 0)
        g_lang = NS(get_pg=lambda d: G(1), rank_offset=0, size=2)
        g_img = NS(get_pg=lambda d: G(2), rank_offset=0, size=2)
        grids = {'language': g_lang, 'images': g_img}
        infra = NS(pg_collections={'language': pg, 'images': pg}, module_to_grid_map=grids)
        cfg = NS(
            model=MegatronMIMOProvider(),
            dataset=NS(seq_length=8, dataloader_type='single'),
            train=NS(train_iters=2, micro_batch_size=1, manual_gc=False, manual_gc_interval=0),
            validation=NS(
                eval_interval=1,
                start_eval_at_iter=None,
                eval_global_batch_size=1,
                eval_micro_batch_size=1,
                eval_iters=1,
            ),
            data_parallel_size=1,
            profiling=None,
            dist=NS(use_decentralized_pg=False),
            logger=NS(skip_train_metrics_log=True),
            checkpoint=NS(save=None, save_interval=0),
        )
        state = NS(
            cfg=cfg,
            timers=Mock(),
            train_state=NS(step=0, consumed_train_samples=0),
            tensorboard_logger=None,
            wandb_logger=None,
            mlflow_logger=None,
            comet_logger=None,
        )
        state.timers.return_value.elapsed.return_value = 0.0
        model = torch.nn.Linear(2, 2)
        model.config = NS()
        model.mimo_config = NS(module_to_grid_map=grids)
        eval_calls = []
        train_calls = []

        def fake_eval_sched(*a, **kw):
            assert kw['forward_only'] is True and kw['seq_length'] == 8 and model.training is False
            eval_calls.append(state.train_state.step)
            return [{'lm loss': (torch.tensor(2.0), torch.tensor(1.0))}]

        def fake_train_step(**kw):
            assert model.training is True
            train_calls.append(state.train_state.step)
            return ({}, 0, 0.0, 0)

        with ExitStack() as st:
            for t, a, v in (
                (schedule, 'colocated_forward_backward_with_pp', fake_eval_sched),
                (parallel, 'unwrap_megatron_mimo_model', lambda m: m),
                (p2p_communication, 'P2PCommunicator', Mock()),
                (train.dist, 'get_rank', lambda: 0),
                (train, 'get_num_microbatches', lambda: 1),
                (train, 'train_step_megatron_mimo', fake_train_step),
                (train, 'handle_profiling_step', Mock(return_value=None)),
                (train, 'handle_profiling_stop', Mock()),
                (train, 'checkpoint_and_decide_exit', Mock(return_value=False)),
                (train, 'maybe_run_manual_gc', Mock()),
                (evaluation, 'get_rerun_state_machine', Mock(return_value=Mock())),
            ):
                st.enter_context(patch.object(t, a, v))
            train.train_megatron_mimo(
                lambda it, m: None,
                model,
                None,
                {},
                iter([{}, {}]),
                iter([{}, {}]),
                state,
                infra,
                None,
                Mock(),
                pg,
                [],
            )
        assert train_calls == [0, 1] and eval_calls == [1, 2] and model.training is True
        """,
    )
    assert res.returncode == 0, res.stderr + res.stdout


# ── Review #2 regressions: metadata, contracts, bugs, uninstall hygiene, vit_bubble Engine ─


def test_r2_all_patches_have_maintenance_metadata():
    from training_musa_adaptor.patches.multi_modal_hetero import PATCHES

    assert len(PATCHES) == 28
    for p in PATCHES:
        assert p.rationale.strip(), f"Missing rationale on {p.id}"
        assert p.strategy.strip(), f"Missing strategy on {p.id}"
        assert p.upstream.strip(), f"Missing upstream on {p.id}"
        assert p.remove_when.strip(), f"Missing remove_when on {p.id}"
        assert p.version_gates, f"Missing version_gates on {p.id}"


def test_r2_finalize_rejects_missing_language_module():
    if not _has_module("megatron.bridge"):
        pytest.skip("megatron.bridge is not importable")
    res = _run_isolated_py(
        """
        import pytest
        import training_musa_adaptor as tma
        tma.install()
        from megatron.bridge.models.megatron_mimo.megatron_mimo_config import (
            MegatronMIMOParallelismConfig,
            ModuleParallelismConfig,
        )
        cfg = MegatronMIMOParallelismConfig(
            module_parallelisms={
                "images": ModuleParallelismConfig(tensor_model_parallel_size=1, data_parallel_size=4, rank_offset=0),
                "audio": ModuleParallelismConfig(tensor_model_parallel_size=1, data_parallel_size=4, rank_offset=0),
            }
        )
        with pytest.raises(ValueError, match="Language module 'language' must be in module_parallelisms"):
            cfg.finalize(4)
        """,
    )
    assert res.returncode == 0, res.stderr + res.stdout


def test_r2_mimo_model_forward_raises_not_implemented_on_unknown_mode():
    if not _has_module("megatron.core"):
        pytest.skip("megatron.core is not importable")
    res = _run_isolated_py(
        """
        import types
        import pytest
        import training_musa_adaptor as tma
        tma.install()
        from megatron.core.models.mimo.model.base import MimoModel
        stub = types.SimpleNamespace(role=types.SimpleNamespace(mode="some_future_mode"))
        with pytest.raises(NotImplementedError, match="some_future_mode"):
            MimoModel.forward(stub, input_ids=None)
        """,
    )
    assert res.returncode == 0, res.stderr + res.stdout


def test_r2_per_module_seeds_preserve_distinct_pp_stages():
    if not _has_module("megatron.bridge"):
        pytest.skip("megatron.bridge is not importable")
    res = _run_isolated_py(
        """
        import types
        import torch
        import training_musa_adaptor as tma
        tma.install()
        from megatron.bridge.models.megatron_mimo import build_model as bm

        class _G:
            def __init__(self, rank_of):
                self.rank_of = rank_of

        world = 8
        lang_pp_of = {r: r % 4 for r in range(world)}
        zeros = _G({r: 0 for r in range(world)})
        lang_pg = types.SimpleNamespace(tp=zeros, pp=_G(lang_pp_of), ep=zeros, expt_tp=zeros)
        img_pg = types.SimpleNamespace(tp=zeros, pp=zeros, ep=zeros, expt_tp=zeros)
        grid = lambda: types.SimpleNamespace(rank_offset=0, size=world, is_current_rank_in_grid=lambda: True)
        infra = types.SimpleNamespace(
            module_to_grid_map={"language": grid(), "images": grid()},
            pg_collections={"language": lang_pg, "images": img_pg},
        )
        class FakeDist:
            cur = 0
            @staticmethod
            def get_rank():
                return FakeDist.cur
            @staticmethod
            def get_group_rank(group, rank):
                return group.rank_of[rank]
        class FakeTP:
            @staticmethod
            def model_parallel_cuda_manual_seed(seed, **kw):
                pass
        saved = (bm.dist, bm.tensor_parallel)
        try:
            bm.dist, bm.tensor_parallel = FakeDist, FakeTP
            seeds = {}
            for r in range(world):
                FakeDist.cur = r
                bm._set_per_module_random_seeds(infra, seed=1234)
                seeds[r] = torch.initial_seed()
            assert [seeds[r] for r in range(world)] == [1234, 1334, 1434, 1534, 1234, 1334, 1434, 1534], seeds
        finally:
            bm.dist, bm.tensor_parallel = saved
        """,
    )
    assert res.returncode == 0, res.stderr + res.stdout


def test_r2_uninstall_zero_leaked_attrs_and_strict_signatures():
    if not _has_module("megatron.bridge"):
        pytest.skip("megatron.bridge is not importable")
    res = _run_isolated_py(
        """
        import importlib
        import inspect
        import sys
        import training_musa_adaptor as tma
        from training_musa_adaptor.patches.multi_modal_hetero import PATCHES

        tma.install()
        for m in sorted({p.module_name for p in PATCHES}):
            importlib.import_module(m)

        # Allowed signature extensions (backward-compatible optional trailing kwargs only)
        allowed_sig_extensions = {
            "multi_modal_hetero.mcore.mimo.comm.communicate",
            "multi_modal_hetero.bridge.mimo.provider.init",
        }
        unexpected_diffs = []
        for p in PATCHES:
            obj = sys.modules[p.module_name]
            for part in p.attr_name.split("."):
                obj = inspect.getattr_static(obj, part) if isinstance(obj, type) else getattr(obj, part)
            fn = obj.fget if isinstance(obj, property) else getattr(obj, "__func__", obj)
            if not callable(fn) or isinstance(fn, type):
                continue
            orig = getattr(fn, "__wrapped__", None)
            if orig is None:
                continue
            s_new = inspect.signature(fn, follow_wrapped=False)
            s_old = inspect.signature(orig, follow_wrapped=False)
            assert "*args" not in str(s_new) and "**kwargs" not in str(s_new) or "**kwargs" in str(s_old), (p.id, s_new)
            if list(s_new.parameters) != list(s_old.parameters):
                if p.id not in allowed_sig_extensions:
                    unexpected_diffs.append((p.id, str(s_old), str(s_new)))
        assert not unexpected_diffs, unexpected_diffs

        probe = {
            "megatron.core.models.mimo.model.base": ("MimoModel", ["encode_and_communicate"]),
            "megatron.core.models.mimo.comm.colocated_communicator": (
                "ColocatedBridgeCommunicator",
                ["gather_slot", "exchange_row_counts", "_validate_sample_alignment", "_validate_gather_order", "_build_fan_out_gather_groups"],
            ),
            "megatron.bridge.models.megatron_mimo.megatron_mimo_config": ("MegatronMIMOParallelismConfig", ["is_colocated", "_validate_colocated"]),
            "megatron.bridge.data.megatron_mimo.dp_utils": (None, ["encoder_image_range", "_balanced_bounds", "_drop_split_metadata", "IMAGES_PER_SAMPLE_KEY"]),
            "megatron.bridge.training.megatron_mimo_step": (None, ["colocated_language_forward_step", "prepare_colocated_microbatch", "_slice_batch_for_colocated"]),
            "megatron.bridge.training.train_megatron_mimo": (None, ["_colocated_three_phase", "set_colocated_bubble_engine"]),
            "megatron.bridge.training.megatron_mimo_parallel_utils": (None, ["is_colocated_infra"]),
        }
        for mod_name, (cls_name, names) in probe.items():
            holder = getattr(sys.modules[mod_name], cls_name) if cls_name else sys.modules[mod_name]
            leaked_before = [n for n in names if n in vars(holder)]
            assert not leaked_before, (mod_name, leaked_before)

        tma.uninstall()
        for mod_name, (cls_name, names) in probe.items():
            holder = getattr(sys.modules[mod_name], cls_name) if cls_name else sys.modules[mod_name]
            leaked_after = [n for n in names if n in vars(holder)]
            assert not leaked_after, (mod_name, leaked_after)
        rep = {r["id"]: r for r in tma.report()["patches"] if r["id"].startswith("multi_modal_hetero.")}
        still_applied = [pid for pid, rec in rep.items() if rec["status"] == "applied"]
        assert not still_applied, still_applied
        """,
    )
    assert res.returncode == 0, res.stderr + res.stdout


def test_r2_train_step_broadcast_sends_cpu_tensors():
    import inspect

    from training_musa_adaptor.patches.multi_modal_hetero import bridge_mimo_train

    src = inspect.getsource(bridge_mimo_train._patch_train_step_megatron_mimo)
    assert "v.detach().cpu()" in src
    assert "zero_token_step.detach().cpu()" in src


def test_r2_vit_bubble_ops_reversibility_and_script_lookup(tmp_path):
    examples_dir = str(
        Path(__file__).resolve().parents[2] / "examples/multi_modal_hetero"
    )
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)
    from vit_bubble import entry
    from vit_bubble.config import MusaOpsConfig
    from vit_bubble.musa_ops import patches

    from training_musa_adaptor.integrations.multi_modal_hetero import (
        colocated_schedule as cs,
    )

    # Verify explicit VB_TRAIN_SCRIPT resolution works even outside a repo checkout
    fake_script = tmp_path / "custom_train.py"
    fake_script.write_text("# stub\n", encoding="utf-8")
    with patch.dict(os.environ, {"VB_TRAIN_SCRIPT": str(fake_script)}):
        assert entry._resolve_train_script(tmp_path) == fake_script.resolve()

    # Verify schedule wrapper toggles colocated_schedule flag cleanly and uninstall resets it
    patches.uninstall_vit_bubble_ops()
    assert cs._FREE_MODALITY_INPUTS_AFTER_P1 is False
    patches.install_schedule_wrappers(MusaOpsConfig(free_modality_inputs_after_p1=True))
    assert cs._FREE_MODALITY_INPUTS_AFTER_P1 is True
    patches.uninstall_vit_bubble_ops()
    assert cs._FREE_MODALITY_INPUTS_AFTER_P1 is False
    assert patches.get_applied_vit_bubble_patch_ids() == ()


def test_r2_bypass_colocated_comms_skips_bridge_collectives():
    from training_musa_adaptor.integrations.multi_modal_hetero._mimo_ops import (
        bypass_colocated_comms,
        encode_and_communicate,
    )

    called = []

    class _FakeSubmodule:
        def forward(self, encoder_inputs):
            return encoder_inputs["x"] * 2.0

    class _FakeComm:
        def communicate(self, tensor, num_dest_rows=None):
            called.append(num_dest_rows)
            return tensor + 10.0

    model = SimpleNamespace(
        modality_submodules={"images": _FakeSubmodule()},
        colocated_comms={("images", "language"): _FakeComm()},
        special_token_ids={},
    )
    x = torch.tensor([[1.0, 2.0]])
    with bypass_colocated_comms(model):
        out = encode_and_communicate(model, {"images": {"x": x}})
    assert not called, "bypass_colocated_comms must skip colocated_comms"
    assert torch.equal(out["images"], x * 2.0)


# ── Review #3 regressions: no vit_bubble/2nd engine in src, encoder_tp, clean _mimo_ops, rebind, Utils ──


def test_r3_no_vit_bubble_or_second_engine_in_src():
    repo_root = Path(__file__).resolve().parents[2]
    mmh_src = repo_root / "src/training_musa_adaptor/patches/multi_modal_hetero"
    assert not (mmh_src / "vit_bubble").exists()
    assert (repo_root / "examples/multi_modal_hetero/vit_bubble/entry.py").is_file()
    for py_file in mmh_src.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "Engine(" not in content, f"Second Engine found in {py_file}"
        assert "vit_bubble" not in content, f"vit_bubble reference in {py_file}"

    vb_patches = (
        repo_root / "examples/multi_modal_hetero/vit_bubble/musa_ops/patches.py"
    ).read_text(encoding="utf-8")
    assert "training_musa_adaptor._engine" not in vb_patches
    assert "Engine(" not in vb_patches
    assert 'target="megatron.bridge.training.train_megatron_mimo:' not in vb_patches


def test_r3_validate_colocated_rejects_mismatched_encoder_tp(monkeypatch):
    import types

    from training_musa_adaptor.patches.multi_modal_hetero.bridge_mimo_model import (
        _validate_colocated,
    )

    if "megatron.core.models.mimo.config.role" not in sys.modules:
        role_mod = types.ModuleType("megatron.core.models.mimo.config.role")
        role_mod.MIMO_LANGUAGE_MODULE_KEY = "language"  # type: ignore[attr-defined]
        for mod_name in (
            "megatron",
            "megatron.core",
            "megatron.core.models",
            "megatron.core.models.mimo",
            "megatron.core.models.mimo.config",
        ):
            if mod_name not in sys.modules:
                monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
        monkeypatch.setitem(
            sys.modules, "megatron.core.models.mimo.config.role", role_mod
        )

    def _mp(tp=1, cp=1, pp=1, dp=1, offset=0):
        return SimpleNamespace(
            tensor_model_parallel_size=tp,
            context_parallel_size=cp,
            pipeline_model_parallel_size=pp,
            data_parallel_size=dp,
            rank_offset=offset,
            total_ranks=tp * cp * pp * dp,
        )

    # encoder TP=1 with language TP=2 is valid (DP broadcast syncs all replicas)
    _validate_colocated(
        SimpleNamespace(
            module_parallelisms={
                "language": _mp(tp=2, pp=2, dp=2),
                "images": _mp(tp=1, pp=1, dp=8),
            }
        ),
        world_size=8,
    )
    # encoder TP == language TP is valid (TP groups align)
    _validate_colocated(
        SimpleNamespace(
            module_parallelisms={
                "language": _mp(tp=2, pp=2, dp=2),
                "images": _mp(tp=2, pp=1, dp=4),
            }
        ),
        world_size=8,
    )
    # encoder TP=2 with language TP=1 must raise ValueError
    with pytest.raises(ValueError, match="tensor_model_parallel_size"):
        _validate_colocated(
            SimpleNamespace(
                module_parallelisms={
                    "language": _mp(tp=1, pp=4, dp=2),
                    "images": _mp(tp=2, pp=1, dp=4),
                }
            ),
            world_size=8,
        )


def test_r3_mimo_ops_has_no_test_mock_backdoors():
    import inspect

    from training_musa_adaptor.integrations.multi_modal_hetero import _mimo_ops

    src = inspect.getsource(_mimo_ops)
    assert "inspect.signature" not in src
    assert 'getattr(mimo_model, "encode_and_communicate"' not in src
    assert '"_apply_colocated_comms"' not in src


def test_r3_rebind_prefixes_narrowed_and_apply_colocated_comms_retired():
    from training_musa_adaptor.patches.multi_modal_hetero import PATCHES

    by_id = {p.id: p for p in PATCHES}
    assert "multi_modal_hetero.mcore.mimo.model.apply_colocated_comms" not in by_id
    assert "multi_modal_hetero.bridge.qwen3_vl.model.empty_vision" not in by_id
    assert len(by_id) == 28
    for pid, p in by_id.items():
        for prefix in p.rebind_prefixes:
            assert prefix != "megatron", f"Overly broad rebind_prefixes on {pid}"
    assert (
        by_id["multi_modal_hetero.bridge.data.dp_utils.slice_visual"].rebind_prefixes
        == ()
    )
    assert (
        by_id["multi_modal_hetero.bridge.training.train.train_step"].rebind_prefixes
        == ()
    )


def test_r3_mcore_test_utils_uses_megatron_lm_path_without_skip_fallback():
    import inspect

    from tests.multi_modal_hetero import _mcore_test_utils

    src = inspect.getsource(_mcore_test_utils)
    assert "MEGATRON_LM_PATH" in src
    assert "MEGATRON_LM_ROOT" not in src
    assert "pytest.skip" not in src
    assert hasattr(_mcore_test_utils._BuiltinMcoreUtils, "initialize_distributed")


def test_r4_rng_tracker_errors_propagate_and_states_restore(monkeypatch):
    import inspect
    import sys

    from training_musa_adaptor.integrations.multi_modal_hetero.bubble_schedule import (
        engine,
    )

    src = inspect.getsource(engine)
    assert "except Exception:" not in src

    orig_state = torch.Generator(device="cpu").manual_seed(42).get_state()

    class _FakeTracker:
        def __init__(self) -> None:
            self.states: dict[str, torch.Tensor] = {
                "model-parallel-rng": orig_state.clone()
            }
            self.fail_get = False
            self.fail_set = False

        def get_states(self) -> dict[str, torch.Tensor]:
            if self.fail_get:
                raise RuntimeError("boom-get")
            return dict(self.states)

        def set_states(self, states: dict[str, torch.Tensor]) -> None:
            if self.fail_set:
                raise RuntimeError("boom-set")
            self.states = dict(states)

    tracker = _FakeTracker()
    fake_mod = SimpleNamespace(get_cuda_rng_tracker=lambda: tracker)
    monkeypatch.setitem(sys.modules, "megatron.core.tensor_parallel.random", fake_mod)

    # Normal fork deterministically re-seeds inside block and restores outer state on exit.
    with engine._fork_rng_seed(1234, torch.device("cpu")):
        inner_state = tracker.states["model-parallel-rng"].clone()
        assert not torch.equal(inner_state, orig_state)
    assert torch.equal(tracker.states["model-parallel-rng"], orig_state)

    # get_states failure must propagate, not be silently swallowed.
    tracker.fail_get = True
    with pytest.raises(RuntimeError, match="boom-get"):
        engine._capture_rng_state(torch.device("cpu"))
    tracker.fail_get = False

    # set_states failure must propagate on both restore and fork.
    snap = engine._capture_rng_state(torch.device("cpu"))
    tracker.fail_set = True
    with pytest.raises(RuntimeError, match="boom-set"):
        engine._restore_rng_state(snap, torch.device("cpu"))
    with pytest.raises(RuntimeError, match="boom-set"):
        with engine._fork_rng_seed(5678, torch.device("cpu")):
            pass
