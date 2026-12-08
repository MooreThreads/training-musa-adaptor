"""Expose versions and the Core package from selected source checkouts."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path


def _checkout_version(package_info: Path) -> str:
    """Read literal release fields without importing either framework or running git."""
    names = ("MAJOR", "MINOR", "PATCH", "PRE_RELEASE")
    fields = {}
    for node in ast.parse(package_info.read_text(), filename=str(package_info)).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in names:
                fields[target.id] = ast.literal_eval(node.value)
    for name in names:
        if name not in fields:
            raise ValueError(f"{name} not found in {package_info}")
    return (
        f"{fields['MAJOR']}.{fields['MINOR']}.{fields['PATCH']}{fields['PRE_RELEASE']}"
    )


def mcore_version(ml: Path) -> str:
    return _checkout_version(ml / "megatron/core/package_info.py")


def bridge_version(bridge: Path) -> str:
    return _checkout_version(bridge / "src/megatron/bridge/package_info.py")


def write_dist_info(
    dest: Path, version: str, distribution: str = "megatron-core"
) -> Path:
    """Expose a source checkout to importlib.metadata in a runner-owned directory."""
    info = dest / f"{distribution.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {distribution}\nVersion: {version}\n"
    )
    return dest


def make_shim(ml: Path | None, dest: Path, bridge: Path | None = None) -> Path:
    """Return a path containing source metadata and, when requested, Core's package.

    Bridge's src is put on PYTHONPATH by the caller. Its examples and tools must
    take precedence over the identically named packages in a Core checkout.
    """
    if ml is None and bridge is None:
        raise ValueError("a Core or Bridge checkout is required")
    version = mcore_version(ml) if ml is not None else "installed"
    if bridge is not None:
        release = bridge_version(bridge)
        # A reused launcher output may refer to another release. importlib.metadata
        # must see just the selected pair instead of two distributions of one name.
        dest = dest / f"bridge-{release}_core-{version}"
        write_dist_info(dest, release, "megatron-bridge")
        # Bridge 0.7.1's scripts is a namespace. A regular installed package
        # such as verl/scripts otherwise wins even when Bridge comes first on
        # PYTHONPATH, breaking the upstream recipe tests' scripts.common imports.
        upstream_scripts = bridge / "scripts"
        if (upstream_scripts / "common/benchmark_parallelism.py").is_file() and not (
            upstream_scripts / "__init__.py"
        ).exists():
            package = dest / "scripts"
            package.mkdir(exist_ok=True)
            (package / "__init__.py").write_text(
                "from pkgutil import extend_path\n"
                "__path__ = extend_path(__path__, __name__)\n"
            )
    if ml is not None:
        write_dist_info(dest, version)
        target = (ml / "megatron").resolve()
        link = dest / "megatron"
        if link.is_symlink() and link.resolve() != target:
            link.unlink()
        if not link.is_symlink():
            link.symlink_to(target, target_is_directory=True)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ml", type=Path)
    parser.add_argument("--bridge", type=Path)
    args = parser.parse_args()
    print(make_shim(args.ml, args.out, args.bridge).resolve())
