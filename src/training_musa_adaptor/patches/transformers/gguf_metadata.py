"""Recover GGUF's real version only when its distribution owns the import."""

from __future__ import annotations

import functools
from typing import Any

from ..._engine import AttrPatch


def replace_package_probe(original: Any) -> Any:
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
        version_gates=("transformers ==5.16.1", "gguf ==0.19.0", "torch_musa ==2.7.1"),
        rationale="GGUF is installed with version 0.19.0 but absent from packages_distributions; without module __version__, the HF probe returns N/A and its version comparison raises during collection and loading.",
        strategy="After the original probe reports importable GGUF with N/A version, recover the actual distribution version only when a recorded distribution file resolves to the imported module's origin. Preserve other packages, valid versions, missing/unowned modules and all non-metadata exceptions; no fake version, import alias or test skip.",
        upstream="HF _is_package_available/is_gguf_available checked at 5.15.1/5.16.1/5.17.0; Python importlib.metadata distribution files and GGUF 0.19.0 install ownership verified locally. Exact tested stack only.",
        remove_when="Remove when upstream resolves the real GGUF distribution version despite a missing package map entry; verify current/minimum-version rejection and shadow-module ownership without the patch.",
    ),
)
