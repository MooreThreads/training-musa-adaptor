"""PEP 517 build backend: setuptools plus the site-bootstrap ``.pth``.

``pyproject.toml`` selects this module as the build backend with
``backend-path = ["."]``, so it lives in the repository root.  Every hook
this module does not define resolves to :mod:`setuptools.build_meta`
itself through the module-level ``__getattr__`` (PEP 562):
``build_wheel`` and friends pass through untouched, which keeps the
regular wheel path exactly as ``setup.py`` defines it -- its ``build_py``
subclass copies ``src/training_musa_adaptor.pth`` into the wheel root.

The single override is ``build_editable``.  setuptools' PEP 660
``editable_wheel`` command for this src layout uses the ``_StaticPth``
strategy: the editable wheel carries only the ``__editable__`` path line
and never collects build outputs, so editable installs used to miss the
wheel-root bootstrap line -- the interpreter-startup environment
translation in ``src/training_musa_adaptor/_site_bootstrap.py``
(CUDA-style knob names -> MUSA-stack names, ``MUSA_HOME`` completion,
the ``TORCHADA_FORCE_CUDA_AVAILABLE=1`` default) never ran for them.
This hook appends the shipped ``.pth`` to the built editable wheel's
root -- pip unpacks it into site-packages next to the ``__editable__``
line -- and registers it in ``RECORD`` so ``pip uninstall`` removes it
again.

Only public contracts are used: the PEP 517 hook signature, the wheel
zip layout and the ``RECORD`` row format.  Nothing reaches into
setuptools' private ``editable_wheel`` internals, so any setuptools that
can produce a PEP 660 editable wheel (>= 64, per ``pyproject.toml``)
works here.  ``MANIFEST.in`` must keep shipping ``build_backend.py``
next to ``pyproject.toml`` or sdist installs cannot import their own
backend.
"""

from __future__ import annotations

import base64
import hashlib
import os
import zipfile
from pathlib import Path
from typing import Any

from setuptools import build_meta as _backend

_HERE = Path(__file__).resolve().parent
_PTH_NAME = "training_musa_adaptor.pth"
_PTH_SOURCE = _HERE / "src" / _PTH_NAME


def __getattr__(name: str) -> Any:
    # PEP 562: every hook setuptools.build_meta defines passes through.
    return getattr(_backend, name)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    # PEP 517: the caller passes the output directory and expects the
    # built wheel's basename back (positional or keyword, like pip).
    result = _backend.build_editable(
        wheel_directory, config_settings, metadata_directory
    )
    if os.path.isabs(result):
        wheel_path = Path(result)
    else:
        wheel_path = Path(wheel_directory, result)
    _inject_pth(wheel_path)
    return str(result)


def _inject_pth(wheel_path: Path) -> None:
    """Append the bootstrap ``.pth`` to a wheel, ``RECORD`` included."""
    pth_data = _PTH_SOURCE.read_bytes()
    with zipfile.ZipFile(wheel_path) as zf:
        names = zf.namelist()
        if _PTH_NAME in names:
            # Idempotent: never a second copy or a second RECORD row.
            return
        contents = {name: zf.read(name) for name in names}
    record_names = [name for name in contents if name.endswith(".dist-info/RECORD")]
    if not record_names:
        # Without a RECORD row the .pth could never be uninstalled; refuse
        # to ship an incomplete wheel instead of failing at install time.
        raise RuntimeError(f"no .dist-info/RECORD in {wheel_path.name}")
    digest_bytes = base64.urlsafe_b64encode(hashlib.sha256(pth_data).digest())
    digest = digest_bytes.rstrip(b"=").decode("ascii")
    record = contents[record_names[0]]
    if record and not record.endswith(b"\n"):
        record += b"\n"
    record += f"{_PTH_NAME},sha256={digest},{len(pth_data)}\n".encode("ascii")
    contents[record_names[0]] = record
    contents[_PTH_NAME] = pth_data
    tmp_path = wheel_path.parent / (wheel_path.name + ".tmp")
    with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in contents.items():
            zf.writestr(name, data)
    os.replace(tmp_path, wheel_path)
