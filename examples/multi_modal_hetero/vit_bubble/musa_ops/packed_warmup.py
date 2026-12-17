"""Serialize packed TileLang GDN compilation on rank 0 before distributed training.

Prevents 16 ranks from racing on cold TileLang disk cache writes when running
DCVLM 8K B20 packed sequences, without pinning third-party kernel source hashes.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def _publish_atomic(path: Path, record: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(path)


def _warm_packed_gdn(pack_id: int = 1920) -> None:
    """Compile packed TileLang GDN forward+backward kernels for representative shapes."""
    import torch
    import torch.nn.functional as F
    from torch_musa_op_extension.attention import gated_delta_net
    from vit_bubble.data.cached_loader import PackedCache
    from vit_bubble.data.packed_runtime import packing_metadata, wrap_gdn

    out = Path(os.environ["DCVLM_WARM_OUT"])
    cache = PackedCache(os.environ["DCVLM_CACHE"])
    _, info = cache.pack(pack_id)
    packed_offsets = [
        int(x)
        for x in packing_metadata(info["lengths"])["cu_seqlens_q_padded"].tolist()
    ]
    expected_h = int(os.environ.get("GDN_HEADS", "48")) // int(
        os.environ.get("TP", "1")
    )
    run = wrap_gdn(functools.partial(gated_delta_net, backend="tilelang"))
    device = torch.device("musa", 0)
    torch.musa.set_device(device)

    receipts = []
    for offsets, norm in ((packed_offsets, False), ([0, 63, 8192], False)):
        gen = torch.Generator(device="cpu").manual_seed(1234)
        q, k, v = [
            (
                torch.randn(
                    (1, 8192, expected_h, 128), generator=gen, dtype=torch.bfloat16
                )
                * 0.05
            )
            .to(device)
            .requires_grad_()
            for _ in range(3)
        ]
        g = (
            (
                -F.softplus(
                    torch.randn(
                        (1, 8192, expected_h), generator=gen, dtype=torch.float32
                    )
                )
            )
            .to(device)
            .requires_grad_()
        )
        beta = (
            (
                0.1
                + 0.8
                * torch.sigmoid(
                    torch.randn(
                        (1, 8192, expected_h), generator=gen, dtype=torch.bfloat16
                    )
                )
            )
            .to(device)
            .requires_grad_()
        )
        dy = (
            torch.randn((1, 8192, expected_h, 128), generator=gen, dtype=torch.bfloat16)
            * 1e-3
        ).to(device)
        cu = torch.tensor(offsets, dtype=torch.int32, device=device)

        t0 = time.monotonic()
        y, _ = run(
            q,
            k,
            v,
            g,
            beta,
            scale=None,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=norm,
            cu_seqlens=cu,
        )
        grads = torch.autograd.grad(y, (q, k, v, g, beta), dy)
        torch.musa.synchronize()
        if not all(torch.isfinite(x).all().item() for x in (y, *grads)):
            raise RuntimeError(
                f"Non-finite packed GDN warmup output for offsets len={len(offsets)}"
            )
        elapsed = time.monotonic() - t0
        receipts.append({"offsets_len": len(offsets), "seconds": round(elapsed, 2)})
        del y, grads, q, k, v, g, beta, dy, cu
        torch.musa.empty_cache()

    _publish_atomic(
        out / "DONE.json",
        {"status": "warm_complete", "pack_id": pack_id, "cases": receipts},
    )


def warm_before_training() -> None:
    """Compile packed TileLang GDN kernels once on rank 0 while other ranks wait."""
    from vit_bubble.config import is_musa_runtime

    if not is_musa_runtime():
        return
    startup_raw = os.environ.get("DCVLM_B20_PACKED_STARTUP", "").strip()
    if not startup_raw:
        return
    out = Path(startup_raw)
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        ready = out / "ready.json"
        if not ready.is_file():
            try:
                env = dict(
                    os.environ,
                    DCVLM_WARM_OUT=str(out),
                    PYTHONPATH=os.pathsep.join(map(str, sys.path)),
                )
                with (out / "warmup.log").open("wb") as logf:
                    rc = subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            "-m",
                            "vit_bubble.musa_ops.packed_warmup",
                            "--child",
                        ],
                        env=env,
                        stdout=logf,
                        stderr=subprocess.STDOUT,
                        check=False,
                    ).returncode
                if rc != 0:
                    raise RuntimeError(
                        f"Packed GDN warmup failed with rc={rc}; see {out / 'warmup.log'}"
                    )
                _publish_atomic(
                    ready, {"status": "ok", "cache": env.get("TILELANG_CACHE_DIR", "")}
                )
            except Exception as exc:
                _publish_atomic(out / "error.json", {"error": repr(exc)})
                raise

    deadline = time.monotonic() + 1800
    while not (out / "ready.json").is_file():
        if (out / "error.json").is_file():
            raise RuntimeError((out / "error.json").read_text())
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for rank-0 packed GDN warmup")
        time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true", required=True)
    parser.parse_args()
    _warm_packed_gdn()
