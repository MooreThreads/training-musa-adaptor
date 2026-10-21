"""Recover GGUF's real version only when its distribution owns the import."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch

# HF targets/callers match v5.16.1; public Torch operations and unchanged
# DeepSpeed partitioner re-audited on the 2.9.0.post1 image. <2.9.1 remains
# a conservative review boundary; see IMAGE_VERSION_GATE_AUDIT_2026-10-19.md.


def replace_package_probe(original: Any) -> Any:
    """Recover GGUF's distribution version while the probe maps names only.

    v5.17.0 replaced the ``PACKAGE_DISTRIBUTION_MAPPING``-only lookup with
    ``_candidate_distribution_names``, which always retries the import name, so
    the probe reports the real 0.19.0 version by itself and this wrapper is
    excluded from that line (see ``upstream``/``version_gates``).
    """
    import importlib.metadata
    import importlib.util
    from pathlib import Path

    @functools.wraps(original)
    def available(pkg_name, return_version=False):
        result = original(pkg_name, return_version=return_version)
        if pkg_name != "gguf" or not return_version or result != (True, "N/A"):
            return result
        spec = importlib.util.find_spec("gguf")
        if spec is None or spec.origin is None:
            return result
        try:
            distribution = importlib.metadata.distribution("gguf")
        except importlib.metadata.PackageNotFoundError:
            return result
        origin = Path(spec.origin).resolve()
        if not any(
            Path(str(distribution.locate_file(file))).resolve() == origin
            for file in distribution.files or ()
        ):
            return result
        return True, distribution.version

    return available


PATCHES = (
    AttrPatch(
        id="transformers.gguf.distribution-version",
        target="transformers.utils.import_utils:_is_package_available",
        replace=replace_package_probe,
        version_gates=(
            "transformers >=5.16.1,<5.17",
            "gguf ==0.19.0",
            "torch_musa >=2.7.1,<2.9.1,!=2.8.*",
        ),
        rationale="GGUF is installed with version 0.19.0 but absent from packages_distributions; on the 5.16 line the probe maps distribution names only, and without a module __version__ it returns N/A, making its version comparison raise during collection and loading.",
        strategy="After the original probe reports importable GGUF with N/A version, recover the actual distribution version only when a recorded distribution file resolves to the imported module's origin. Preserve other packages, valid versions, missing/unowned modules and all non-metadata exceptions; no fake version, import alias or test skip.",
        upstream="HF _is_package_available audited at 5.15.1/5.16.1/5.17.0/5.18.0/5.19.0; 5.17.0 adds _candidate_distribution_names, which retries the plain import name after the mapping misses, so the real GGUF distribution version resolves upstream and this patch is excluded from >=5.17. Local probe on the 5.19.0 stack returns (True, '0.19.0') while PACKAGE_DISTRIBUTION_MAPPING still lacks 'gguf'.",
        remove_when="Removed from 5.17.0 on: upstream resolves the real GGUF distribution version despite the missing package-map entry (verified with the local 0.19.0 distribution). Keep only for the 5.16 line; verify current/minimum-version rejection and shadow-module ownership when retiring it there.",
    ),
)
