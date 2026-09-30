"""Helpers that let a Megatron-LM source checkout look installed.

Megatron-Core is loaded from source (PYTHONPATH), so pip knows nothing about it and
the adaptor's version gates -- which read distribution metadata -- cannot see its
version.  Two small directories fix that without installing anything:

* ``write_dist_info``  a ``megatron_core-<ver>.dist-info`` holding only METADATA;
* ``make_shim``        that dist-info plus a ``megatron`` link to the checkout's
                       package.  Putting the whole checkout on the path would also
                       expose its ``examples/`` and ``tools/`` packages and shadow
                       Megatron-Bridge's own, so Bridge runs use the shim instead.
"""

from __future__ import annotations

import re
from pathlib import Path


def mcore_version(ml: Path) -> str:
    """Version reported by the checkout's ``megatron/core/package_info.py``."""
    src = (ml / "megatron" / "core" / "package_info.py").read_text()

    def field(name: str) -> str:
        m = re.search(rf"^{name}\s*=\s*['\"]?([^'\"\n]*)['\"]?", src, re.M)
        if m is None:
            raise ValueError(f"{name} not found in {ml}/megatron/core/package_info.py")
        return m.group(1).strip()

    return f"{field('MAJOR')}.{field('MINOR')}.{field('PATCH')}{field('PRE_RELEASE')}"


def write_dist_info(dest: Path, version: str) -> Path:
    """Create ``dest/megatron_core-<version>.dist-info/METADATA``; return ``dest``."""
    info = dest / f"megatron_core-{version}.dist-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: megatron-core\nVersion: {version}\n"
    )
    return dest


def make_shim(ml: Path, dest: Path) -> Path:
    """Create ``dest`` with a ``megatron`` link and the dist-info; return ``dest``."""
    write_dist_info(dest, mcore_version(ml))
    link = dest / "megatron"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to((ml / "megatron").resolve())
    return dest
