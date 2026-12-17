#!/usr/bin/env python3
"""Minimal deterministic MFSDPv2 precision alignment tool for Wan2.1-14B.

Modes:
  --prepare DIR   Download & extract the 128-sample public corpus (4 pinned parquets).
  --compare DIR   Verify hashes & compute MARE vs mfsdp_v2_500.csv (or --ref-run).
  (default)       Run bit-identical CPU-PCG64-initialized MFSDPv2 training (MUSA/CUDA).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import os
import re
import urllib.request
from pathlib import Path
from statistics import mean
from types import FunctionType, MethodType

REPO = "FastVideo/openvid-wantrack-processed-v2"
REV = "bc20cf3f498aa25c9084ec442cc0696a16b428f9"
PARQUETS = (
    ("c8b0bbd8492f72b7cf49cfec617b79e0a0386d99178c0c0883858317a1de01bc", 634_566_338),
    ("b517aa430561be512ce541007209519250c1fd1c10c2f59b9de3940bffd59078", 626_110_383),
    ("44c26fdc81b3468af23c541543e471f6670ac5c1181c5e72d864f6c1bc198b44", 632_643_136),
    ("38e0d92000af070c654805c16e96d74ca29948c4ae2faff2e640d82e970dc332", 630_764_445),
)
MANIFEST_SHA = "cd9d51ac38591a45017160828fa7fc649100147a3b5173863d0c83a30af00c14"
PREWRAP_SHA = "dc79d19eb19b857e4be4a86ec47da4e30b2a17fa5050a922f0db2318931010f1"
HASH0_R0 = "0a4b6db3931b49c0243080657ba774db28e483ec835807ed560d751f0f3f3bff"
HASH1_R0 = "f103b02ef259240f0f83c2aca6523264d7bf6473378b56fab25a56fb59bc2622"
INPUTS500_SHA = (
    "0542a56d5c49a013828f7a3de21cd8a4e825e331adb4f8d80c8b9c1e828e8ad8",
    "d629d7016fa9b76f4c39855b7ee3988b8a8bdc2bf688dc60984aa5d7fc0d57b3",
)
# Official AutoencoderKLWan latents_mean / latents_std (Wan2.1-T2V-14B-Diffusers).
LATENTS_MEAN = [
    float(x)
    for x in (
        "-0.7571 -0.7089 -0.9113 0.1075 -0.1745 0.9653 -0.1517 1.5508 "
        "0.4134 -0.0715 0.5517 -0.3632 -0.1922 -0.9497 0.2503 -0.2921"
    ).split()
]
LATENTS_STD = [
    float(x)
    for x in (
        "2.8184 1.4541 2.3275 2.6558 1.2196 1.7708 2.6052 2.0743 "
        "3.2687 2.1526 2.8652 1.5579 1.6382 1.1253 2.8251 1.916"
    ).split()
]
STEP_RE = re.compile(
    r"iteration\s+(\d+)/\s*\d+.*?lm loss:\s*([0-9eE.+-]+|nan|inf).*?"
    r"grad norm:\s*([0-9eE.+-]+|nan|inf).*?skipped iterations:\s*(\d+).*?"
    r"nan iterations:\s*(\d+)"
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(4 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _prepare(work_dir: Path, endpoint: str, skip_download: bool) -> int:
    import numpy as np
    import pyarrow.parquet as pq

    root = work_dir.expanduser().resolve()
    pub, corpus = root / "public_data", root / "corpus"
    pub.mkdir(parents=True, exist_ok=True)
    corpus.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "wan21-align/1.0"}
    if token := os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"

    rows = []
    cols = ["id"] + [
        k + s
        for k in ("vae_latent", "text_embedding")
        for s in ("_bytes", "_shape", "_dtype")
    ]
    base = f"{endpoint.rstrip('/')}/datasets/{REPO}/resolve/{REV}"
    sub = "shard000/combined_parquet_dataset/worker_0"
    for i, (want_sha, want_sz) in enumerate(PARQUETS):
        p = pub / f"chunk{i}.parquet"
        if not skip_download and not (
            p.exists() and p.stat().st_size == want_sz and _sha256(p) == want_sha
        ):
            url = f"{base}/{sub}/data_chunk_{i}.parquet?download=true"
            tmp = p.with_suffix(".part")
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r, tmp.open("wb") as out:
                while blk := r.read(4 << 20):
                    out.write(blk)
            tmp.replace(p)
            print(f"[ok] downloaded {p.name}", flush=True)
        if not p.is_file() or p.stat().st_size != want_sz or _sha256(p) != want_sha:
            raise RuntimeError(f"Checksum mismatch or missing: {p}")
        for batch in pq.ParquetFile(p).iter_batches(batch_size=1, columns=cols):
            (row,) = batch.to_pylist()
            arrays, start = {}, 0
            for k in ("vae_latent", "text_embedding"):
                buf, shp = row[k + "_bytes"], row[k + "_shape"]
                val = np.frombuffer(buf, dtype="<u2").reshape(shp)
                if k == "vae_latent":
                    start = (val.shape[1] - 4) // 2
                    val = val[:, start : start + 4]
                else:
                    val = val.reshape(-1, 4096)
                arrays[k] = np.ascontiguousarray(val)
            idx, d = len(rows), hashlib.sha256()
            for k, v in arrays.items():
                np.save(corpus / f"{idx}-{k}.npy", v, allow_pickle=False)
                d.update(str(v.shape).encode() + v.tobytes())
            rows.append({"id": str(row["id"]), "digest": d.hexdigest(), "start": start})

    raw = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    (corpus / "manifest.json").write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    if sha != MANIFEST_SHA:
        raise RuntimeError(f"manifest.json mismatch: {sha} != {MANIFEST_SHA}")
    print(f"[ok] corpus={corpus} samples={len(rows)} manifest_sha256={sha}")
    return 0


def _parse_log(run_dir: Path) -> dict[int, tuple[float, float]]:
    out: dict[int, tuple[float, float]] = {}
    for line in (run_dir / "train.log").read_text(errors="replace").splitlines():
        if m := STEP_RE.search(line):
            step, loss, grad = int(m[1]), float(m[2]), float(m[3])
            skip, nan = int(m[4]), int(m[5])
            if skip or nan or not (math.isfinite(loss) and math.isfinite(grad)):
                raise RuntimeError(f"Invalid step {step} in {run_dir / 'train.log'}")
            out[step] = (loss, grad)
    if sorted(out) != list(range(1, len(out) + 1)):
        raise RuntimeError(f"Expected contiguous steps 1..N in {run_dir / 'train.log'}")
    return out


def _compare(run_dir: Path, ref_csv: Path, ref_col: str, ref_run: Path | None) -> int:
    run_dir = run_dir.expanduser().resolve()
    run = _parse_log(run_dir)
    n, bad = len(run), False
    if ref_run is not None:
        ref_dir = ref_run.expanduser().resolve()
        ref = _parse_log(ref_dir)
        label = f"{run_dir.name} vs {ref_dir.name}"
        for tag in ("prewrap_hash", "hash.0", "hash.1"):
            a = [(run_dir / f"{tag}.rank{r}").read_text().strip() for r in range(8)]
            b = [(ref_dir / f"{tag}.rank{r}").read_text().strip() for r in range(8)]
            ok = sum(x == y for x, y in zip(a, b, strict=True))
            bad |= tag != "hash.1" and ok != 8
            print(f"[{'PASS' if ok == 8 else 'WARN'}] {tag} {ok}/8 match")
        ia = [_sha256(run_dir / f"inputs.rank{r}.jsonl") for r in range(8)]
        ib = [_sha256(ref_dir / f"inputs.rank{r}.jsonl") for r in range(8)]
        in_ok = sum(x == y for x, y in zip(ia, ib, strict=True)) == 8
        bad |= not in_ok
        print(f"[{'PASS' if in_ok else 'FAIL'}] inputs.rank*.jsonl")
    else:
        with ref_csv.open(encoding="utf-8", newline="") as f:
            ref = {
                int(r["step"]): (
                    float(r[f"{ref_col}_loss"]),
                    float(r[f"{ref_col}_grad_norm"]),
                )
                for r in csv.DictReader(f)
            }
        label = f"{run_dir.name} vs {ref_csv.name}:{ref_col}"
        pw = [(run_dir / f"prewrap_hash.rank{r}").read_text().strip() for r in range(8)]
        h0 = (run_dir / "hash.0.rank0").read_text().strip()
        h1 = (run_dir / "hash.1.rank0").read_text().strip()
        ins = [_sha256(run_dir / f"inputs.rank{r}.jsonl") for r in range(8)]
        pw_ok = all(x == PREWRAP_SHA for x in pw)
        h0_ok = h0 == HASH0_R0
        dp_ok = len(set(ins[:4])) == 1 and len(set(ins[4:])) == 1
        in_ok = dp_ok and (n != 500 or (ins[0], ins[4]) == INPUTS500_SHA)
        bad = not (pw_ok and h0_ok and in_ok)
        print(f"[{'PASS' if pw_ok else 'FAIL'}] prewrap_hash 8/8 ({pw[0][:16]})")
        print(f"[{'PASS' if h0_ok else 'FAIL'}] hash.0 rank0 ({h0[:16]})")
        print(f"[{'PASS' if h1 == HASH1_R0 else 'WARN'}] hash.1 rank0 ({h1[:16]})")
        print(
            f"[{'PASS' if in_ok else 'FAIL'}] inputs DP0={ins[0][:16]} DP1={ins[4][:16]}"
        )

    steps = sorted(set(run) & set(ref))
    print(f"=== {label} ({steps[0]}..{steps[-1]}) ===")
    for idx, name in ((0, "lm loss"), (1, "grad norm")):
        rels = [
            100.0 * abs(run[s][idx] - ref[s][idx]) / abs(ref[s][idx]) for s in steps
        ]
        sr = sorted(rels)
        p95 = sr[min(len(sr) - 1, round(0.95 * (len(sr) - 1)))]
        mx = max(rels)
        st = steps[rels.index(mx)]
        print(f"{name:9s}: MARE={mean(rels):.5f}%  P95={p95:.5f}%  Max={mx:.5f}% @{st}")
    return 1 if bad else 0


def _run(args: argparse.Namespace) -> int:
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    corpus_dir = args.corpus.expanduser().resolve()
    out_dir = args.output_path.expanduser().resolve()
    repo_root = Path(__file__).resolve().parents[4]
    if out_dir == repo_root or repo_root in out_dir.parents:
        raise SystemExit("Choose --output-path outside the adaptor repository.")
    if args.device == "musa":
        import training_musa_adaptor as tma

        tma.install()

    import numpy as np
    import torch
    from megatron.bridge.diffusion.data.wan.wan_energon_datamodule import (
        WanDatasetConfig,
    )
    from megatron.bridge.diffusion.models.wan.utils import patchify
    from megatron.bridge.diffusion.models.wan.wan_layer_spec import WanLayerWithAdaLN
    from megatron.bridge.diffusion.models.wan.wan_step import WanForwardStep
    from megatron.bridge.diffusion.recipes.wan.wan import wan_14b_pretrain_config
    from megatron.bridge.training.callbacks import Callback
    from megatron.bridge.training.pretrain import pretrain
    from megatron.core import parallel_state as ps
    from megatron.core.transformer.enums import AttnBackend

    seed, iters = args.seed, args.train_iters

    def _batches():
        manifest = json.loads((corpus_dir / "manifest.json").read_bytes())
        order = np.random.Generator(np.random.PCG64(seed)).permutation(len(manifest))
        mean_t = torch.tensor(LATENTS_MEAN, dtype=torch.float32).view(16, 1, 1, 1)
        std_t = torch.tensor(LATENTS_STD, dtype=torch.float32).view(16, 1, 1, 1)

        def read(sid: int, key: str) -> torch.Tensor:
            arr = np.load(corpus_dir / f"{sid}-{key}.npy", allow_pickle=False)
            return torch.from_numpy(arr).view(torch.bfloat16)

        step = 0
        while True:
            dp_rank = ps.get_data_parallel_rank()
            dp_size = ps.get_data_parallel_world_size()
            pair_index = step * dp_size + dp_rank
            sid = int(order[pair_index % len(order)])
            lat = ((read(sid, "vae_latent").float() - mean_t) / std_t).to(
                torch.bfloat16
            )
            _, f, h, w = lat.shape
            x = patchify([lat], (1, 2, 2))[0].unsqueeze(1)
            text = read(sid, "text_embedding")
            ctx = torch.zeros(512, 1, 4096, dtype=torch.bfloat16)
            ctx[: len(text), 0] = text
            q = torch.tensor([x.size(0)], dtype=torch.int32)
            k = torch.tensor([512], dtype=torch.int32)
            fp = hashlib.sha256(x.contiguous().view(torch.uint8).numpy())
            fp.update(ctx.view(torch.uint8).numpy())
            grid = torch.tensor([[f, h // 2, w // 2]], dtype=torch.int32)
            yield {
                "video_latents": x,
                "context_embeddings": ctx,
                "grid_sizes": grid,
                "loss_mask": torch.ones(x.shape[:2], dtype=torch.bfloat16),
                "seq_len_q": q,
                "seq_len_q_padded": q,
                "seq_len_kv": k,
                "seq_len_kv_padded": k,
                "video_metadata": {},
                "pair_index": pair_index,
                "pair_sample": fp.hexdigest(),
                "pair_dp_rank": dp_rank,
            }
            step += 1

    @dataclasses.dataclass(kw_only=True)
    class PairData(WanDatasetConfig):
        def build_datasets(self, context):
            return _batches(), _batches(), _batches()

    def paired_forward():
        step = WanForwardStep(mode="pretrain")
        flow = step.diffusion_pipeline
        orig, orig_sigma, draws = flow.step.__func__, flow.sample_timesteps, {}

        class NoiseSource:
            def __getattr__(self, key):
                return getattr(torch, key)

            def randn_like(self, x, *, dtype):
                rng = np.random.Generator(np.random.PCG64(seed + 2 * draws["index"]))
                noise = rng.standard_normal(tuple(x.shape), dtype=np.float32)
                draws["noise"] = hashlib.sha256(noise).hexdigest()
                return torch.from_numpy(noise).to(x.device)

        def sigma(batch_size, device):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(
                    seed + 2 * draws["index"] + 1
                )
                s, t, method = orig_sigma(batch_size, device=torch.device("cpu"))
            draws["sigma"], draws["timestep"] = s.tolist(), t.tolist()
            return s.to(device), t.to(device), method

        g = {**orig.__globals__, "torch": NoiseSource()}
        replay = FunctionType(
            orig.__code__, g, orig.__name__, orig.__defaults__, orig.__closure__
        )
        replay.__kwdefaults__ = orig.__kwdefaults__
        flow.sample_timesteps = sigma

        def run_step(self, model, batch, *a, **kw):
            draws.clear()
            draws.update(
                index=batch["pair_index"],
                sample=batch["pair_sample"],
                dp_rank=batch["pair_dp_rank"],
            )
            res = replay(self, model, batch, *a, **kw)
            with (out_dir / f"inputs.rank{os.environ['RANK']}.jsonl").open("a") as fp:
                print(json.dumps(draws, sort_keys=True), file=fp)
            return res

        flow.step = MethodType(run_step, flow)
        return step

    @torch.no_grad()
    def init_shared_random(models):
        rank, scaled = int(os.environ["RANK"]), 0.02 / math.sqrt(80.0)
        dev = torch.device(args.device, int(os.environ["LOCAL_RANK"]))
        named, digest = dict(models[0].named_parameters()), hashlib.sha256()
        for name in sorted(named):
            p = named[name]
            if not p.requires_grad:
                continue
            shape = tuple(p.shape)
            if rank == 0:
                k = hashlib.sha256(
                    f"wan21-mfsdp-init-v2:{seed}:{name}".encode()
                ).digest()
                rng = np.random.Generator(
                    np.random.PCG64(int.from_bytes(k[:8], "little"))
                )
                if not name.startswith("decoder.layers.") and "modulation" not in name:
                    w_name = name[:-5] + ".weight" if name.endswith(".bias") else name
                    bound = 1.0 / math.sqrt(math.prod(named[w_name].shape[1:]))
                    arr = rng.uniform(-bound, bound, size=shape).astype(np.float32)
                    cpu = torch.from_numpy(arr).to(p.dtype).contiguous()
                elif name.endswith(".bias"):
                    cpu = torch.zeros(shape, dtype=p.dtype)
                elif p.ndim == 1:
                    cpu = torch.ones(shape, dtype=p.dtype)
                else:
                    if "modulation" in name:
                        std = 1.0 / math.sqrt(shape[-1])
                    elif name.endswith(("linear_proj.weight", "linear_fc2.weight")):
                        std = scaled
                    else:
                        std = 0.02
                    arr = rng.standard_normal(shape, dtype=np.float32) * np.float32(std)
                    cpu = torch.from_numpy(arr).to(p.dtype).contiguous()
                buf = cpu.to(device=dev)
            else:
                buf = torch.empty(shape, dtype=p.dtype, device=dev)
            torch.distributed.broadcast(buf, src=0)
            p.copy_(buf.to(device=p.device))
            v = cpu if rank == 0 else buf.cpu().contiguous()
            del buf
            meta = f"{name}{shape}{p.dtype}".encode()
            digest.update(meta + v.view(torch.uint8).numpy().tobytes())
        (out_dir / f"prewrap_hash.rank{rank}").write_text(digest.hexdigest() + "\n")
        return models

    class Audit(Callback):
        completed = 0

        def _snap(self, ctx, step_idx: int):
            m = ctx.model[0]
            while hasattr(m, "module"):
                m = m.module
            h = hashlib.sha256()
            for name, p in sorted(m.named_parameters()):
                if not p.requires_grad:
                    continue
                loc = p.to_local() if hasattr(p, "to_local") else p
                loc = loc.detach().reshape(-1).cpu().contiguous()
                if loc.numel():
                    meta = f"{name}{tuple(loc.shape)}{loc.dtype}".encode()
                    h.update(meta + loc.view(torch.uint8).numpy().tobytes())
            (out_dir / f"hash.{step_idx}.rank{os.environ['RANK']}").write_text(
                h.hexdigest() + "\n"
            )

        def on_train_start(self, ctx):
            if torch.distributed.get_rank() == 0:
                from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import (
                    FsdpModule,
                )

                layers = [
                    x
                    for x in ctx.model[0].modules()
                    if isinstance(x, WanLayerWithAdaLN)
                ]
                n_fsdp = sum(isinstance(x, FsdpModule) for x in layers)
                print(
                    f"[wan] MFSDPv2 WanLayerWithAdaLN units={n_fsdp}/{len(layers)}",
                    flush=True,
                )
            self._snap(ctx, 0)

        def on_train_step_end(self, ctx):
            self.completed += 1
            if ctx.skipped_iter:
                raise RuntimeError(f"Skipped update at step {self.completed}")
            if self.completed in (1, iters):
                self._snap(ctx, self.completed)

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = wan_14b_pretrain_config()
    m = cfg.model
    m.tensor_model_parallel_size = m.pipeline_model_parallel_size = 1
    m.context_parallel_size, m.sequence_parallel = 4, False
    m.recompute_granularity, m.recompute_method, m.recompute_num_layers = (
        "full",
        "uniform",
        1,
    )
    m.attention_backend, m.qkv_format = AttnBackend.flash, "thd"
    m.bias_activation_fusion, m.apply_rope_fusion = False, True
    m.gradient_accumulation_fusion = False
    m.bf16 = cfg.optimizer.bf16 = True
    m.params_dtype, m.seq_length = torch.bfloat16, 14400
    m.register_pre_wrap_hook(init_shared_random)
    cfg.ddp.use_megatron_fsdp = cfg.dist.use_megatron_fsdp = True
    cfg.ddp.megatron_fsdp_version = 2
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.ddp.use_distributed_optimizer = cfg.optimizer.use_distributed_optimizer = False
    cfg.ddp.nccl_ub, cfg.ddp.suggested_communication_unit_size = False, 0
    cfg.dataset = PairData(
        path=str(corpus_dir),
        seq_length=14400,
        micro_batch_size=1,
        global_batch_size=2,
        num_workers=0,
    )
    cfg.train.train_iters, cfg.train.global_batch_size = iters, 2
    cfg.train.micro_batch_size, cfg.train.eval_iters = 1, None
    cfg.validation.eval_iters = 0
    cfg.checkpoint.load = cfg.checkpoint.save = cfg.checkpoint.pretrained_checkpoint = (
        None
    )
    cfg.logger.log_interval, cfg.logger.tensorboard_dir = 1, str(out_dir / "tb")
    cfg.rng.seed = 1234
    pretrain(config=cfg, forward_step_func=paired_forward(), callbacks=[Audit()])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Wan2.1-14B MFSDPv2 alignment tool.")
    ap.add_argument("--prepare", type=Path, help="Prepare 128-sample corpus into DIR.")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument(
        "--hf-endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    )
    ap.add_argument("--compare", type=Path, help="Verify & compare a run directory.")
    ap.add_argument(
        "--ref-csv", type=Path, default=Path(__file__).with_name("mfsdp_v2_500.csv")
    )
    ap.add_argument("--ref-col", choices=("h20_a", "h20_b", "s5000"), default="h20_a")
    ap.add_argument(
        "--ref-run", type=Path, help="Compare against a live reference run."
    )
    ap.add_argument(
        "--device",
        choices=("musa", "cuda"),
        default=os.environ.get("PAIR_DEVICE", "musa"),
    )
    ap.add_argument(
        "--corpus",
        type=Path,
        default=Path(p) if (p := os.environ.get("PAIR_CORPUS")) else None,
    )
    ap.add_argument(
        "--output-path",
        type=Path,
        default=Path(p) if (p := os.environ.get("PAIR_OUT")) else None,
    )
    ap.add_argument(
        "--train-iters", type=int, default=int(os.environ.get("PAIR_ITERS", "10"))
    )
    ap.add_argument(
        "--seed", type=int, default=int(os.environ.get("PAIR_SEED", "20261217"))
    )
    args = ap.parse_args()
    if args.prepare:
        return _prepare(args.prepare, args.hf_endpoint, args.skip_download)
    if args.compare:
        return _compare(args.compare, args.ref_csv, args.ref_col, args.ref_run)
    if not args.corpus or not args.output_path:
        ap.error("Provide --corpus and --output-path (or use --prepare / --compare).")
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
