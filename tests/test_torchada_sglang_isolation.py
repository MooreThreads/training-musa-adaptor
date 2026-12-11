"""torchada is imported without pulling in sglang's transformers monkeypatches.

torchada's import-time flash_attn patch imports ``sgl_kernel``; the MUSA
``sgl_kernel`` imports ``sglang``, whose import rewrites transformers globally.
``backends.torch_cuda._import_torchada_without_sglang`` keeps that chain out of
training processes. The module-level checks run in fresh interpreters with
stand-in packages, so a torchada/sglang already loaded in the test process
cannot interfere.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests.conftest import integration_env

SRC = str(Path(__file__).resolve().parents[1] / "src")

# Mirrors torchada 0.1.103 _patch_flash_attn: real sgl_kernel if importable,
# else a stub package; then the flash_attn submodule entry.
FAKE_TORCHADA = """
import sys, types
try:
    import sgl_kernel  # noqa: F401
except ImportError:
    stub = types.ModuleType("sgl_kernel")
    stub.__path__ = []
    sys.modules["sgl_kernel"] = stub
fa = types.ModuleType("flash_attn_interface")
fa.flash_attn_varlen_func = lambda *a: "fa"
sys.modules["sgl_kernel"].flash_attn = fa
sys.modules["sgl_kernel.flash_attn"] = fa
"""
FAKE_SGL_KERNEL = "import sglang  # the MUSA build's utils import sglang\nREAL = True\n"
FAKE_SGLANG = "import sys\nsys.modules['transformers_patched_by_sglang'] = True\n"
BROKEN_TORCHADA = "raise ImportError('broken torchada build', name='torchada')\n"


def _run(tmp_path, body, packages=("torchada", "sgl_kernel", "sglang"), torchada=None):
    sources = {
        "torchada": torchada or FAKE_TORCHADA,
        "sgl_kernel": FAKE_SGL_KERNEL,
        "sglang": FAKE_SGLANG,
    }
    for name in packages:
        package = tmp_path / name
        package.mkdir()
        (package / "__init__.py").write_text(sources[name])
    script = textwrap.dedent("""
        import sys
        sys.path[:0] = [{tmp!r}, {src!r}]
        from training_musa_adaptor.backends import torch_cuda
        """).format(tmp=str(tmp_path), src=SRC) + textwrap.dedent(body)
    run = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout


def test_sglang_is_not_imported_and_sgl_kernel_stays_importable(tmp_path):
    out = _run(
        tmp_path,
        """
        torchada = torch_cuda._import_torchada_without_sglang()
        assert torchada.__name__ == "torchada"
        assert "sglang" not in sys.modules and "transformers_patched_by_sglang" not in sys.modules
        assert "sgl_kernel" not in sys.modules            # torchada's stub parent dropped
        from sgl_kernel.flash_attn import flash_attn_varlen_func
        assert flash_attn_varlen_func() == "fa"           # torchada's entry kept
        assert not any(type(f).__name__ == "_MissingSglKernel" for f in sys.meta_path)
        import sgl_kernel                                 # a later explicit import
        assert sgl_kernel.REAL and "sglang" in sys.modules
        assert sys.modules["sgl_kernel.flash_attn"].flash_attn_varlen_func() == "fa"
        print("OK")
        """,
    )
    assert out.strip() == "OK"


@pytest.mark.parametrize("preloaded", ["sglang", "sgl_kernel"])
def test_nothing_is_blocked_once_sglang_is_loaded(tmp_path, preloaded):
    out = _run(
        tmp_path,
        f"""
        import {preloaded}
        torch_cuda._import_torchada_without_sglang()
        import sgl_kernel
        assert getattr(sgl_kernel, "REAL", False)         # torchada used the real package
        print("OK")
        """,
    )
    assert out.strip() == "OK"


def test_missing_torchada_raises_and_cleans_up(tmp_path):
    out = _run(
        tmp_path,
        """
        try:
            torch_cuda._import_torchada_without_sglang()
        except ImportError as exc:
            assert exc.name == "torchada", exc
        else:
            raise AssertionError("expected ImportError")
        assert not any(type(f).__name__ == "_MissingSglKernel" for f in sys.meta_path)
        import sgl_kernel
        assert sgl_kernel.REAL
        print("OK")
        """,
        torchada=BROKEN_TORCHADA,
    )
    assert out.strip() == "OK"


# ---------------------------------------------------------------------------
# the real vendor packages: activation keeps sglang out of the process
# ---------------------------------------------------------------------------
_REAL = """
import sys
import torch
from training_musa_adaptor.backends import torch_cuda
torch_cuda.apply()  # the adaptor's own activation imports torchada
torchada = sys.modules["torchada"]
print("RESULT", torchada.is_patched(), "sglang" in sys.modules, torch.cuda.is_available())
"""


@pytest.mark.musa
def test_real_activation_does_not_import_sglang():
    env = integration_env()
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch, torch_musa, importlib.util as u; "
            "assert torch.musa.is_available() and u.find_spec('torchada') "
            "and u.find_spec('sgl_kernel')",
        ],
        env=dict(
            env, TRAINING_MUSA_ADAPTOR_AUTOLOAD="0", TORCH_DEVICE_BACKEND_AUTOLOAD="0"
        ),
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        pytest.skip("needs a live MUSA device with torchada and sgl_kernel installed")
    # The deployed bootstrap guarantees TORCHADA_FORCE_CUDA_AVAILABLE=1 via
    # setdefault; availability routing belongs to torchada's switch now, not
    # to apply() itself, so make the deployed contract explicit here.
    run = subprocess.run(
        [sys.executable, "-c", _REAL],
        env=dict(env, TORCHADA_FORCE_CUDA_AVAILABLE="1"),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    line = next(x for x in run.stdout.splitlines() if x.startswith("RESULT"))
    assert line.split()[1:] == ["True", "False", "True"], line
