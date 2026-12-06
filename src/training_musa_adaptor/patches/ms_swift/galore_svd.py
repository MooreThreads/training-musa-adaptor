"""Route GaLore's SVD through numpy when the vendor torch lacks LAPACK.

swift.optimizers.galore.galore_projector.GaLoreProjector.get_orthogonal_matrix
decomposes the projected gradient with ``torch.linalg.svd`` (the only svd
call in the whole swift package).  The vendor MUSA torch build compiles
without LAPACK — ``torch._C.has_lapack`` is False and ``torch.__config__``
lists no LAPACK entry — and ``_linalg_svd`` is registered on the MUSA backend
(torch_musa RegisterMUSA.cpp:3761) but dispatches to the same LAPACK-less ATen
CPU stub (BatchLinearAlgebraKernel.cpp:1116 ``TORCH_CHECK(LAPACK, ...)``), so
the call raises ``RuntimeError: svd: LAPACK library not found in
compilation`` on both CPU and MUSA tensors and every GaLore optimizer step
dies.  Host numpy ships its own LAPACK-backed ``numpy.linalg.svd``,
independent of the vendor torch build.  The replacement mirrors the upstream
preamble (fp32 working copy, dtype bookkeeping), decomposes a host copy with
numpy, and rebuilds the same A/B matrices on the weights' device with the
original dtype — the contract project() relies on, because it multiplies the
result against the gradient in the same call the matrix is produced.
"""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch

__all__ = ["PATCHES"]

_MODULE = "swift.optimizers.galore.galore_projector"


def replace_get_orthogonal_matrix(original: Any) -> Any:
    """Fallback factory for ``GaLoreProjector.get_orthogonal_matrix``."""

    import torch

    # Build-level metadata, constant for the process; no kernel is executed.
    # A missing attribute is not evidence of a missing LAPACK: keep upstream.
    if getattr(torch._C, "has_lapack", True):
        return None
    try:
        import numpy
    except ImportError:
        # No host fallback either: keep the honest LAPACK failure.
        return None

    @functools.wraps(original)
    def get_orthogonal_matrix(self, weights, rank, type):
        # Upstream preamble verbatim: fp32 working copy and dtype bookkeeping
        # stay on the parameter's own device (including the torch.float
        # comparison all audited releases use).
        module_params = weights
        if module_params.data.dtype != torch.float:
            float_data = False
            original_type = module_params.data.dtype
            matrix = module_params.data.float()
        else:
            float_data = True
            matrix = module_params.data
        if matrix.device.type not in ("cpu", "musa"):
            # Unaudited device stacks keep the upstream behaviour verbatim.
            return original(self, weights, rank, type)
        # Host SVD: .cpu() is unavoidable (numpy computes on the host only)
        # and a no-op view on CPU tensors; numpy.linalg.svd fulfils the same
        # factorisation contract as torch.linalg.svd:
        # matrix == U @ diag(s) @ Vh with orthonormal U columns and Vh rows.
        u, _s, vh = numpy.linalg.svd(matrix.cpu().numpy(), full_matrices=False)
        U = torch.from_numpy(u)
        Vh = torch.from_numpy(vh)
        # Upstream returns every matrix on the weights' device with the
        # original dtype (float32 input keeps float32): project() multiplies
        # the result against the gradient in the same call, so a host-only
        # result would be a device mismatch on first use.
        if type == "right":
            B = Vh[:rank, :].to(matrix.device)
            if not float_data:
                B = B.type(original_type)
            return B
        if type == "left":
            A = U[:, :rank].to(matrix.device)
            if not float_data:
                A = A.type(original_type)
            return A
        if type == "full":
            A = U[:, :rank].to(matrix.device)
            B = Vh[:rank, :].to(matrix.device)
            if not float_data:
                A = A.type(original_type)
                B = B.type(original_type)
            return [A, B]
        raise ValueError("type should be left, right or full")

    return get_orthogonal_matrix


_GATES = ("ms-swift >=4.0.0,<4.7.0",)
_UPSTREAM = (
    "swift/optimizers/galore/galore_projector.py: GaLoreProjector."
    "get_orthogonal_matrix(self, weights, rank, type) is byte-identical "
    "(md5 b3e4410881 on the extracted method) across every audited release: "
    "v4.0.0 (5e853413, def 73 / svd 85), v4.1.0 (5b40cf2b, 73/85), v4.2.0 "
    "(73b97df1, 73/85), v4.3.0 (2d3694fb, 73/85), v4.4.0 (0bf4560c, 73/85), "
    "v4.5.0 (074cacc1, 73/85), v4.5.3 (faed594c, 73/85) from release sdists "
    "(109-line file, exactly one linalg.svd call) and the v4.6.1 checkout at "
    "tag v4.6.1 (58808cc, def 105 / svd 117, 141-line file after project() "
    "gained a gap-recalculation branch; project() md5 a5987f6720 in "
    "v4.0.0-v4.5.3, 8ba9a0b1b0 in v4.6.1). v3.12.6 (8773ecd0) carries the "
    "same byte-identical method at swift/trainers/optimizers/galore/"
    "galore_projector.py — the 4.0 restructure moved the module to "
    "swift/optimizers/galore/, so 4.0.0 is the lower bound where this "
    "target path exists. project() is the only caller (7 call sites, "
    "type='right'/'left'/'full', identical in every audited release), "
    "reached from GaLoreAdamW/GaLoreAdafactor step under @torch.no_grad(); "
    "get_orthogonal_matrix has no other reference in the swift package. "
    "project() multiplies the returned matrix against the gradient in the "
    "same call it is produced, which is why the replacement returns every "
    "matrix on the weights' device. The svd failure: this stack's vendor "
    "torch (2.9.0.post1, musa build 50300) compiles without LAPACK — "
    "torch._C.has_lapack is False and torch.__config__.show() lists no "
    "LAPACK entry — while torch_musa RegisterMUSA.cpp:3761 registers "
    "_linalg_svd on the MUSA backend routing to the LAPACK-less ATen CPU "
    "stub (BatchLinearAlgebraKernel.cpp:1116), so torch.linalg.svd raises "
    "'RuntimeError: svd: LAPACK library not found in compilation' on both "
    "CPU and MUSA tensors; the 4.6.1 baseline shows 3 hits in "
    "tests.train.test_galore_checkpoint.TestGaLoreCheckpoint "
    "(test_cpu_resume, test_cpu_mapped_checkpoint_resumes_on_cuda, "
    "test_unprojected_state_and_legacy_projector, phaseB round), and numpy "
    "1.26.4 in the target venv ships its own LAPACK-backed svd. v4.6.1 is "
    "the tail tag of the 4.6 line (upstream ls-remote); <4.7.0 is an "
    "unaudited conservative boundary. torch/torch_musa clauses are not "
    "declared: the LAPACK contract is exact build metadata probed by the "
    "factory (torch._C.has_lapack), narrower than any version range; a "
    "build with LAPACK keeps the original path untouched."
)

PATCHES = (
    AttrPatch(
        id="ms-swift.galore-projector.svd-numpy-fallback",
        target=f"{_MODULE}:GaLoreProjector.get_orthogonal_matrix",
        replace=replace_get_orthogonal_matrix,
        version_gates=_GATES,
        rationale=(
            "GaLoreProjector.get_orthogonal_matrix decomposes the projected "
            "gradient with torch.linalg.svd; the vendor MUSA torch build "
            "compiles without LAPACK and the MUSA _linalg_svd registration "
            "routes to the same LAPACK-less ATen stub, so every GaLore "
            "optimizer step raises 'RuntimeError: svd: LAPACK library not "
            "found in compilation' on both CPU and MUSA tensors."
        ),
        strategy=(
            "Replace the whole method with a host-numpy equivalent: keep "
            "the upstream preamble verbatim (fp32 working copy, dtype "
            "bookkeeping), decompose a host copy with numpy.linalg.svd "
            "(host numpy ships its own LAPACK, independent of the vendor "
            "torch build), and rebuild the same A/B matrices with the "
            "upstream shapes on the weights' device and original dtype — "
            "project() consumes the result against the gradient in the "
            "same call, so that device/dtype round-trip is part of the "
            "preserved contract. .cpu() is unavoidable (numpy computes on "
            "the host only) and no-ops on CPU inputs; the copies happen "
            "once per update_proj_gap refresh (default every 200 steps), "
            "not per optimizer step. Device types other than cpu/musa fall "
            "through to the original implementation. The factory applies "
            "only when the running torch build reports no LAPACK "
            "(torch._C.has_lapack is build metadata, probed without any "
            "kernel execution) and numpy imports; LAPACK builds and "
            "numpy-less environments keep the original path untouched."
        ),
        upstream=_UPSTREAM,
        remove_when=(
            "Remove when the vendor MUSA torch build enables LAPACK "
            "(torch._C.has_lapack true — the factory then rejects itself "
            "already) and tests/train/test_galore_checkpoint.py passes "
            "with the patch disabled in a fresh process; or when swift "
            "stops decomposing GaLore matrices with torch.linalg.svd. "
            "Retire on a disabled-patch rerun, not on upstream release "
            "notes."
        ),
    ),
)
