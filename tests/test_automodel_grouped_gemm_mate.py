"""Offline and MUSA contracts for opt-in MATE grouped GEMM patches."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from training_musa_adaptor._engine import AttrPatch, Engine
from training_musa_adaptor.ops import grouped_gemm
from training_musa_adaptor.patches import PATCHES as DEFAULT_PATCHES
from training_musa_adaptor.patches.automodel import grouped_gemm_mate


def _make_fake_tensor_types():
    import torch

    class _FakeTensor:
        def __init__(
            self,
            shape: tuple[int, ...],
            strides: tuple[int, ...],
            *,
            dtype=torch.bfloat16,
            device_type: str = "musa",
            device_index: int = 0,
            ptr: int = 4096,
            contiguous: bool = True,
        ) -> None:
            self.shape = shape
            self._strides = strides
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = SimpleNamespace(type=device_type, index=device_index)
            self._ptr = ptr
            self._contiguous = contiguous

        def stride(self, dim: int) -> int:
            return self._strides[dim]

        def data_ptr(self) -> int:
            return self._ptr

        def is_contiguous(self) -> bool:
            return self._contiguous

    class _FakeParam(_FakeTensor):
        pass

    class _FakeSubclass(_FakeTensor):
        pass

    return _FakeTensor, _FakeParam, _FakeSubclass


def _load_moe_worker_module():
    worker_path = (
        Path(__file__).resolve().parents[1] / "examples/automodel/moe_worker.py"
    )
    spec = importlib.util.spec_from_file_location("_tma_test_moe_worker", worker_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_opt_in_patches_excluded_from_default_suite_and_have_no_cross_module_requires():
    default_ids = {patch.id for patch in DEFAULT_PATCHES}
    for patch_id in grouped_gemm_mate.PATCH_IDS:
        assert patch_id not in default_ids

    assert len(grouped_gemm_mate.PATCHES) == 2
    for patch in grouped_gemm_mate.PATCHES:
        assert isinstance(patch, AttrPatch)
        assert patch.requires == ()
        assert "mate >=0.2.8,<0.2.9" in patch.version_gates

    # Engine registration must succeed without cross-module requires errors.
    fresh = Engine()
    fresh.register(grouped_gemm_mate.PATCHES)
    fresh.uninstall()

    # Both ops/grouped_gemm.py and patches/automodel/grouped_gemm_mate.py stay stdlib-only at top level.
    heavy = {"torch", "torch_musa", "torchada", "mate", "nemo_automodel"}
    for module in (grouped_gemm, grouped_gemm_mate):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                roots = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                roots = {(node.module or "").split(".")[0]}
            else:
                continue
            assert not (roots & heavy), f"{module.__name__} imported {roots & heavy}"


def test_mate_mubin_gemm_ready_statuses_errors_verify_disabled_and_caching(
    monkeypatch, stub_module, caplog
):
    calls: list[object] = []

    def _install_mate(query_fn) -> None:
        calls.clear()
        grouped_gemm.clear_mubin_ready_cache()
        stub_module("mate")
        stub_module("mate.artifacts", get_active_mubin_artifacts_status=query_fn)

    def _make_query(status: str):
        def _query(modules):
            calls.append(modules)
            if isinstance(modules, str):
                raise ValueError(f"Unknown MATE MUBIN module {modules[0]!r}")
            return ("/tmp/mubin", "wheel", [("gemm", status, "/tmp/mubin/gemm")])

        return _query

    monkeypatch.delenv("MATE_MUBIN_VERIFY_DISABLED", raising=False)
    _install_mate(_make_query("Downloaded"))
    assert grouped_gemm.mate_mubin_gemm_ready() is True
    assert grouped_gemm.mate_mubin_gemm_ready() is True
    assert calls == [("gemm",)]

    for status in ("Missing", "Incomplete", "Metadata only"):
        _install_mate(_make_query(status))
        assert grouped_gemm.mate_mubin_gemm_ready() is False
        assert calls == [("gemm",)]

    # Unexpected runtime errors (e.g. PermissionError) must propagate and never poison the cache.
    should_fail = {"flag": True}

    def _flaky_query(modules):
        calls.append(modules)
        if should_fail["flag"]:
            raise PermissionError("unreadable mubin cache")
        return ("/tmp/mubin", "cache", [("gemm", "Downloaded", "/tmp/mubin/gemm")])

    _install_mate(_flaky_query)
    with pytest.raises(PermissionError, match="unreadable mubin cache"):
        grouped_gemm.mate_mubin_gemm_ready()
    should_fail["flag"] = False
    assert grouped_gemm.mate_mubin_gemm_ready() is True
    assert calls == [("gemm",), ("gemm",)]

    # MATE_MUBIN_VERIFY_DISABLED=1 keeps local file presence active but logs an explicit warning.
    grouped_gemm._warned.discard("mate-mubin-verify-disabled")
    monkeypatch.setenv("MATE_MUBIN_VERIFY_DISABLED", "1")
    _install_mate(_make_query("Downloaded"))
    with caplog.at_level(logging.WARNING, logger="training_musa_adaptor"):
        assert grouped_gemm.mate_mubin_gemm_ready() is True
    assert "SHA-256 integrity verification was skipped" in caplog.text

    # Broken internal mate submodules during `import mate` or `from mate.artifacts`
    # must propagate and never poison the cache; once repaired, readiness recovers.
    grouped_gemm.clear_mubin_ready_cache()
    stub_module("mate")
    monkeypatch.setitem(sys.modules, "mate.artifacts", None)
    with pytest.raises(ModuleNotFoundError):
        grouped_gemm.mate_mubin_gemm_ready()
    _install_mate(_make_query("Downloaded"))
    assert grouped_gemm.mate_mubin_gemm_ready() is True

    import builtins

    real_import = builtins.__import__
    internal_missing = {"flag": True}

    def _broken_mate_init(name, *args, **kwargs):
        if name == "mate" and internal_missing["flag"]:
            raise ModuleNotFoundError(
                "No module named 'mate._internal'", name="mate._internal"
            )
        return real_import(name, *args, **kwargs)

    grouped_gemm.clear_mubin_ready_cache()
    monkeypatch.setattr(builtins, "__import__", _broken_mate_init)
    with pytest.raises(ModuleNotFoundError, match="mate._internal"):
        grouped_gemm.mate_mubin_gemm_ready()
    internal_missing["flag"] = False
    monkeypatch.setattr(builtins, "__import__", real_import)
    _install_mate(_make_query("Downloaded"))
    assert grouped_gemm.mate_mubin_gemm_ready() is True

    # Missing optional top-level mate package falls back cleanly to False without raising.
    monkeypatch.delenv("MATE_MUBIN_VERIFY_DISABLED", raising=False)
    grouped_gemm.clear_mubin_ready_cache()
    monkeypatch.setitem(sys.modules, "mate", None)
    monkeypatch.setitem(sys.modules, "mate.artifacts", None)
    assert grouped_gemm.mate_mubin_gemm_ready() is False
    grouped_gemm.clear_mubin_ready_cache()


@pytest.mark.parametrize(
    "version, status, expected",
    [
        (None, None, ("'mate' is not installed", "mate >=0.2.8,<0.2.9")),
        ("0.2.9", None, ("mate 0.2.9", ">=0.2.8,<0.2.9")),
        ("0.2.8.post2", "Missing", ("Missing", "mate-mubin", "local cache")),
        ("0.2.8.post2", "Incomplete", ("Incomplete", "mate-mubin", "local cache")),
        (
            "0.2.8.post2",
            "Metadata only",
            ("Metadata only", "mate-mubin", "local cache"),
        ),
        ("0.2.8.post2", "", ("not reported", "mate-mubin", "local cache")),
    ],
)
def test_missing_or_incomplete_mubin_skips_cleanly_and_require_fails_closed(
    monkeypatch, engine, stub_module, version, status, expected
):
    from training_musa_adaptor import activation

    versions = {"nemo-automodel": "0.8.0", "torch-musa": "2.13.0", "mate": version}
    monkeypatch.setattr(
        "training_musa_adaptor._engine.compat.distribution_version",
        versions.__getitem__,
    )
    calls = []

    def query(modules):
        calls.append(modules)
        rows = [("gemm", status, "/tmp/mubin/gemm")] if status else []
        return "/tmp/mubin", "cache", rows

    if version is None:
        monkeypatch.setitem(sys.modules, "mate", None)
    else:
        stub_module("mate")
        stub_module("mate.artifacts", get_active_mubin_artifacts_status=query)

    def _orig_grouped_mm(*args, **kwargs):
        return ("native", args, kwargs)

    original_ops = frozenset((object(),))
    torch_mod = stub_module("torch", _grouped_mm=_orig_grouped_mm)
    ac_mod = stub_module(
        "nemo_automodel.components.distributed.activation_checkpointing",
        _SELECTIVE_AC_MATMUL_OPS=original_ops,
    )
    for name in ("apply", "is_applied", "report"):
        monkeypatch.setattr(activation, name, getattr(engine, name))
    grouped_gemm.clear_mubin_ready_cache()
    try:
        engine.register(grouped_gemm_mate.PATCHES)
        engine.install()
        if version != "0.2.9":
            assert grouped_gemm_mate.replace_grouped_mm(_orig_grouped_mm) is None
            assert grouped_gemm_mate.replace_selective_ac_ops(original_ops) is None
        with pytest.raises(ValueError) as excinfo:
            grouped_gemm_mate.require_mate_patches()
        message = str(excinfo.value)
        assert "--mate-grouped-mm" in message and "torch._grouped_mm" in message
        for text in expected:
            assert message.count(text) == 1, message
        if status is not None:
            assert ("/tmp/mubin/gemm" if status else "/tmp/mubin") in message
        for row in engine.report()["patches"]:
            assert row["status"] == "skipped" and row["id"] in message
            assert expected[0] in row["detail"]
        assert calls == ([("gemm",)] if status is not None else [])
        assert torch_mod._grouped_mm is _orig_grouped_mm
        assert ac_mod._SELECTIVE_AC_MATMUL_OPS is original_ops
    finally:
        grouped_gemm.clear_mubin_ready_cache()


def test_require_mate_patches_reports_partial_activation(monkeypatch):
    from training_musa_adaptor import activation

    missing = grouped_gemm_mate.SELECTIVE_AC_ID
    monkeypatch.setattr(activation, "apply", lambda ids: None)
    monkeypatch.setattr(activation, "is_applied", lambda pid: pid != missing)
    monkeypatch.setattr(
        activation,
        "report",
        lambda: {
            "patches": [
                {"id": missing, "status": "skipped", "detail": "disabled by config"}
            ]
        },
    )
    with pytest.raises(ValueError) as excinfo:
        grouped_gemm_mate.require_mate_patches()
    message = str(excinfo.value)
    assert (
        missing in message and "skipped" in message and "disabled by config" in message
    )
    assert "mate-mubin" not in message and "not installed" not in message


def test_pending_before_ac_import_apply_no_device_probe_and_exact_uninstall_restore(
    monkeypatch, engine, fake_package
):
    import torch

    monkeypatch.setattr(grouped_gemm_mate, "mate_mubin_gemm_ready", lambda: True)
    # Patch install/apply must never probe device capability eagerly.
    monkeypatch.setattr(
        grouped_gemm,
        "_device_supports_mp31",
        lambda _idx: (_ for _ in ()).throw(AssertionError("unexpected device probe")),
    )
    saved_native = grouped_gemm._native_grouped_mm
    try:
        torch_mod_name = fake_package(
            "fake_mate_torch_live",
            "def _grouped_mm(*args, **kwargs):\n    return ('native', args, kwargs)\n",
        )
        ac_mod_name = fake_package(
            "fake_mate_ac_live",
            "import torch\n"
            "_SELECTIVE_AC_MATMUL_OPS = frozenset((torch.ops.aten._grouped_mm.default,))\n",
        )
        # Import torch stub first, keep selective-AC stub unimported to verify pending state.
        torch_mod = importlib.import_module(torch_mod_name)
        orig_fn = torch_mod._grouped_mm

        engine.register(
            [
                AttrPatch(
                    id=grouped_gemm_mate.GROUPED_MM_ID,
                    target=f"{torch_mod_name}:_grouped_mm",
                    replace=grouped_gemm_mate.replace_grouped_mm,
                ),
                AttrPatch(
                    id=grouped_gemm_mate.SELECTIVE_AC_ID,
                    target=f"{ac_mod_name}:_SELECTIVE_AC_MATMUL_OPS",
                    replace=grouped_gemm_mate.replace_selective_ac_ops,
                ),
            ]
        )
        engine.install()

        before_ac = {row["id"]: row["status"] for row in engine.report()["patches"]}
        assert before_ac[grouped_gemm_mate.GROUPED_MM_ID] == "applied"
        assert before_ac[grouped_gemm_mate.SELECTIVE_AC_ID] == "pending"
        assert getattr(torch_mod._grouped_mm, grouped_gemm.MARKER, False) is True

        # apply() imports the deferred selective-AC target and activates the second patch.
        engine.apply(grouped_gemm_mate.PATCH_IDS)
        ac_mod = sys.modules[ac_mod_name]
        after_ac = {row["id"]: row["status"] for row in engine.report()["patches"]}
        assert after_ac[grouped_gemm_mate.GROUPED_MM_ID] == "applied"
        assert after_ac[grouped_gemm_mate.SELECTIVE_AC_ID] == "applied"
        assert grouped_gemm.selective_ac_fwd_op() in ac_mod._SELECTIVE_AC_MATMUL_OPS
        assert torch.ops.aten._grouped_mm.default in ac_mod._SELECTIVE_AC_MATMUL_OPS

        # Unknown keywords (including mat_a/mat_b) pass straight through to the original callable.
        assert torch_mod._grouped_mm(mat_a=1, mat_b=2, offs=3) == (
            "native",
            (),
            {"mat_a": 1, "mat_b": 2, "offs": 3},
        )
        assert torch_mod._grouped_mm(1, 2, unexpected=3) == (
            "native",
            (1, 2),
            {"unexpected": 3},
        )

        # uninstall() restores both attributes to their exact original objects.
        engine.uninstall()
        assert torch_mod._grouped_mm is orig_fn
        assert ac_mod._SELECTIVE_AC_MATMUL_OPS == frozenset(
            (torch.ops.aten._grouped_mm.default,)
        )
    finally:
        grouped_gemm._native_grouped_mm = saved_native


def test_supports_mate_grouped_mm_window_mp31_alignment_and_native_kwargs(monkeypatch):
    import torch

    FakeTensor, FakeParam, FakeSubclass = _make_fake_tensor_types()

    # Real torch.Tensor / nn.Parameter class check excludes subclasses.
    class _SubTensor(torch.Tensor):
        pass

    plain = torch.empty((8, 16), dtype=torch.bfloat16)
    param = torch.nn.Parameter(torch.empty((2, 16, 32), dtype=torch.bfloat16))
    sub = plain.as_subclass(_SubTensor)
    assert grouped_gemm._is_plain_tensor_or_param(plain, torch) is True
    assert grouped_gemm._is_plain_tensor_or_param(param, torch) is True
    assert grouped_gemm._is_plain_tensor_or_param(sub, torch) is False
    # Real CPU tensors are always rejected.
    offs_cpu = torch.tensor([4, 8], dtype=torch.int32)
    assert grouped_gemm.supports_mate_grouped_mm(plain, param, offs_cpu) == (
        False,
        False,
    )

    # Full stride / pointer / layout / architecture matrix using fake MUSA descriptors.
    monkeypatch.setattr(
        grouped_gemm,
        "_is_plain_tensor_or_param",
        lambda t, _torch: type(t) in (FakeTensor, FakeParam),
    )
    monkeypatch.setattr(grouped_gemm, "_device_supports_mp31", lambda idx: idx == 0)

    def _a(m=16, k=64, strides=None, **kw):
        return FakeTensor((m, k), strides or (k, 1), **kw)

    def _b(e=4, k=64, n=128, strides=None, cls=FakeParam, **kw):
        return cls((e, k, n), strides or (k * n, n, 1), **kw)

    def _offs(e=4, **kw):
        kw.setdefault("dtype", torch.int32)
        return FakeTensor((e,), (1,), **kw)

    # Accepted on MP31+ (device 0): contiguous Tensor/Parameter, transposed view, W[::2], 0-row input.
    assert grouped_gemm.supports_mate_grouped_mm(_a(), _b(), _offs()) == (True, False)
    assert grouped_gemm.supports_mate_grouped_mm(
        _a(), _b(strides=(128 * 64, 1, 64)), _offs()
    ) == (True, True)
    assert grouped_gemm.supports_mate_grouped_mm(
        _a(), _b(strides=(2 * 64 * 128, 128, 1)), _offs()
    ) == (True, False)
    assert grouped_gemm.supports_mate_grouped_mm(_a(m=0, ptr=2), _b(), _offs()) == (
        True,
        False,
    )

    # Rejected on pre-MP31 architecture (device 1 mocked as non-MP31).
    assert grouped_gemm.supports_mate_grouped_mm(
        _a(device_index=1), _b(device_index=1), _offs(device_index=1)
    ) == (False, False)

    # Rejected: subclass (DTensor/FakeTensor), cross-device, wrong dtype, bias, out_dtype!=bf16.
    assert grouped_gemm.supports_mate_grouped_mm(
        _a(), _b(cls=FakeSubclass), _offs()
    ) == (False, False)
    assert grouped_gemm.supports_mate_grouped_mm(_a(), _b(device_index=1), _offs()) == (
        False,
        False,
    )
    assert grouped_gemm.supports_mate_grouped_mm(
        _a(dtype=torch.float16), _b(dtype=torch.float16), _offs()
    ) == (False, False)
    assert grouped_gemm.supports_mate_grouped_mm(
        _a(), _b(), _offs(), bias=_a(m=4, k=128)
    ) == (False, False)
    assert grouped_gemm.supports_mate_grouped_mm(
        _a(), _b(), _offs(), out_dtype=torch.float32
    ) == (False, False)

    # Rejected: 2B pointer offset, (0, 1) broadcast stride, N=66, overlapping experts, unaligned b_s0.
    assert grouped_gemm.supports_mate_grouped_mm(_a(ptr=4098), _b(), _offs()) == (
        False,
        False,
    )
    assert grouped_gemm.supports_mate_grouped_mm(_a(), _b(ptr=4098), _offs()) == (
        False,
        False,
    )
    assert grouped_gemm.supports_mate_grouped_mm(_a(strides=(0, 1)), _b(), _offs()) == (
        False,
        False,
    )
    assert grouped_gemm.supports_mate_grouped_mm(_a(), _b(n=66), _offs()) == (
        False,
        False,
    )
    assert grouped_gemm.supports_mate_grouped_mm(
        _a(), _b(n=66, strides=(66 * 64, 1, 64)), _offs()
    ) == (False, False)
    assert grouped_gemm.supports_mate_grouped_mm(
        _a(), _b(strides=(0, 128, 1)), _offs()
    ) == (False, False)
    assert grouped_gemm.supports_mate_grouped_mm(
        _a(), _b(e=1, strides=(2, 128, 1)), _offs(e=1)
    ) == (False, False)
    assert grouped_gemm.supports_mate_grouped_mm(
        _a(), _b(), _offs(contiguous=False)
    ) == (False, False)

    # Native Python call-contract parser uses ("input", "mat2", "offs", "bias", "out_dtype").
    assert grouped_gemm._parse_grouped_mm_args(("a", "b"), {"offs": "o"}) == (
        "a",
        "b",
        "o",
        None,
        None,
    )
    assert grouped_gemm._parse_grouped_mm_args(
        (), {"input": "a", "mat2": "b", "offs": "o"}
    ) == ("a", "b", "o", None, None)
    assert grouped_gemm._parse_grouped_mm_args(
        ("a",), {"mat2": "b", "offs": "o", "out_dtype": "bf16"}
    ) == ("a", "b", "o", None, "bf16")
    assert (
        grouped_gemm._parse_grouped_mm_args(
            (), {"mat_a": "a", "mat_b": "b", "offs": "o"}
        )
        is None
    )
    assert grouped_gemm._parse_grouped_mm_args(("a",), {"mat_b": "b"}) is None
    assert grouped_gemm._parse_grouped_mm_args(("a", "b"), {"input": "dup"}) is None
    assert grouped_gemm._parse_grouped_mm_args(("a", "b"), {"mat2": "dup"}) is None
    assert grouped_gemm._parse_grouped_mm_args(("a", "b"), {"extra": 1}) is None
    assert grouped_gemm._parse_grouped_mm_args(("a",), {}) is None

    # Meta and functorch-wrapped tensors must fail the plain-tensor gate without
    # calling data_ptr().
    meta_a = torch.empty((8, 16), device="meta", dtype=torch.bfloat16)
    meta_b = torch.empty((2, 16, 16), device="meta", dtype=torch.bfloat16)
    meta_o = torch.empty((2,), device="meta", dtype=torch.int32)
    assert grouped_gemm.supports_mate_grouped_mm(meta_a, meta_b, meta_o) == (
        False,
        False,
    )

    cpu_a = torch.randn((8, 16), dtype=torch.bfloat16)
    cpu_b = torch.randn((2, 16, 16), dtype=torch.bfloat16)
    cpu_o = torch.tensor([4, 8], dtype=torch.int32)
    seen_wrapper: list[tuple[bool, bool]] = []

    def _probe_vmap(x):
        seen_wrapper.append(grouped_gemm.supports_mate_grouped_mm(x, cpu_b, cpu_o))
        return x

    torch.func.vmap(_probe_vmap)(cpu_a.unsqueeze(0))
    assert seen_wrapper == [(False, False)]

    seen_grad: list[tuple[bool, bool]] = []

    def _probe_grad(x):
        seen_grad.append(grouped_gemm.supports_mate_grouped_mm(x, cpu_b, cpu_o))
        return x.sum()

    torch.func.grad(_probe_grad)(cpu_a)
    assert seen_grad == [(False, False)]

    seen_jvp: list[tuple[bool, bool]] = []

    def _probe_jvp(x):
        seen_jvp.append(grouped_gemm.supports_mate_grouped_mm(x, cpu_b, cpu_o))
        return x

    torch.func.jvp(_probe_jvp, (cpu_a,), (torch.ones_like(cpu_a),))
    assert seen_jvp == [(False, False)]


def test_moe_worker_mate_preflight_conflict_and_readonly_home_defaults(
    tmp_path, monkeypatch
):
    pytest.importorskip("yaml")
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "examples/automodel/run_moe.sh"
    recipe_file = tmp_path / "moe_recipe.yaml"
    recipe_file.write_text(
        "recipe: TrainFinetuneRecipeForNextTokenPrediction\n"
        "model:\n"
        "  backend:\n"
        "    attn: sdpa\n"
        "    linear: torch\n"
        "    rms_norm: torch_fp32\n"
        "    rope_fusion: false\n"
        "    experts: torch_mm\n"
        "distributed:\n"
        "  strategy: fsdp2\n"
        "  ep_size: 4\n",
        encoding="utf-8",
    )
    env = dict(
        os.environ,
        PYTHON=sys.executable,
        NPROC_PER_NODE="4",
        PYTHONPATH=str(repo_root / "src"),
        PYTHON_EXEC="/nonexistent/host/python",
    )

    default_run = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(recipe_file),
            "--dispatcher",
            "torch",
            "--preflight",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert default_run.returncode == 0, default_run.stdout + default_run.stderr
    default_payload = json.loads(default_run.stdout)
    assert default_payload["mate_grouped_mm_enabled"] is False
    assert default_payload["required_mate_patches"] == []

    opt_in_run = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(recipe_file),
            "--dispatcher",
            "torch",
            "--mate-grouped-mm",
            "--preflight",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert opt_in_run.returncode == 0, opt_in_run.stdout + opt_in_run.stderr
    opt_in_payload = json.loads(opt_in_run.stdout)
    assert opt_in_payload["mate_grouped_mm_enabled"] is True
    assert opt_in_payload["required_mate_patches"] == list(grouped_gemm_mate.PATCH_IDS)

    # Conflict with experts=torch must fail before framework import.
    torch_experts_recipe = tmp_path / "moe_torch_experts.yaml"
    torch_experts_recipe.write_text(
        recipe_file.read_text(encoding="utf-8").replace(
            "experts: torch_mm", "experts: torch"
        ),
        encoding="utf-8",
    )
    conflict_run = subprocess.run(
        [
            "bash",
            str(script),
            "--config",
            str(torch_experts_recipe),
            "--dispatcher",
            "torch",
            "--mate-grouped-mm",
            "--preflight",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert conflict_run.returncode != 0
    assert "--mate-grouped-mm requires experts='torch_mm'" in conflict_run.stderr

    # Read-only HOME cache helper sets defaults while preserving explicit user settings.
    import tempfile

    worker = _load_moe_worker_module()
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setenv("HOME", "/dev/null/readonly_home")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "user_triton"))
    monkeypatch.setenv("MATE_MUBIN_NO_DOWNLOAD", "")
    for key in (
        "TORCHINDUCTOR_CACHE_DIR",
        "TILELANG_CACHE_DIR",
        "TILELANG_TMP_DIR",
        "MATE_WORKSPACE_BASE",
    ):
        monkeypatch.delenv(key, raising=False)
    worker._configure_readonly_home_caches(mate_grouped_mm=True)
    assert os.environ["TRITON_CACHE_DIR"] == str(tmp_path / "user_triton")
    assert os.environ["MATE_MUBIN_NO_DOWNLOAD"] == "1"
    for key in (
        "TORCHINDUCTOR_CACHE_DIR",
        "TILELANG_CACHE_DIR",
        "TILELANG_TMP_DIR",
        "MATE_WORKSPACE_BASE",
    ):
        assert os.environ[key].startswith(str(tmp_path))

    # When model.backend is completely omitted from YAML (e.g. models whose constructor
    # defaults experts='torch' when backend is None), explicit --mate-grouped-mm must
    # forward --model.backend.experts torch_mm to the native recipe.
    omitted_backend_recipe = tmp_path / "moe_omitted_backend.yaml"
    omitted_backend_recipe.write_text(
        "recipe: TrainFinetuneRecipeForNextTokenPrediction\n"
        "distributed:\n"
        "  strategy: fsdp2\n"
        "  ep_size: 1\n",
        encoding="utf-8",
    )
    captured_argvs: list[list[str]] = []
    fake_recipe_mod = ModuleType("nemo_automodel.recipes.llm.train_ft")
    fake_recipe_mod.main = lambda: captured_argvs.append(list(sys.argv))
    monkeypatch.setitem(sys.modules, fake_recipe_mod.__name__, fake_recipe_mod)
    monkeypatch.setattr(worker, "install_patches", lambda *a, **kw: False)
    monkeypatch.setattr(worker.tma, "is_applied", lambda pid: True)
    monkeypatch.setattr(worker.grouped_gemm_mate, "require_mate_patches", lambda: None)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)

    orig_argv = list(sys.argv)
    try:
        assert (
            worker.main(["--config", str(omitted_backend_recipe), "--mate-grouped-mm"])
            == 0
        )
        assert worker.main(["--config", str(omitted_backend_recipe)]) == 0
        assert (
            worker.main(
                [
                    "--config",
                    str(recipe_file),
                    "--world-size",
                    "4",
                    "--local-world-size",
                    "4",
                    "--dispatcher",
                    "torch",
                    "--mate-grouped-mm",
                ]
            )
            == 0
        )
    finally:
        sys.argv = orig_argv

    assert captured_argvs[0][-2:] == ["--model.backend.experts", "torch_mm"]
    assert "--model.backend.experts" not in captured_argvs[1]
    assert "--model.backend.experts" not in captured_argvs[2]


_MUSA_COLD_START_SMOKE_SCRIPT = """
import torch

try:
    import torch_musa  # noqa: F401
except ImportError:
    raise SystemExit(77)

if not hasattr(torch, "musa") or not torch.musa.is_available():
    raise SystemExit(77)

if tuple(torch.musa.get_device_capability(0)) < (3, 1):
    raise SystemExit(77)

from training_musa_adaptor.ops import grouped_gemm
if not grouped_gemm.mate_mubin_gemm_ready():
    raise SystemExit(77)

import training_musa_adaptor as tma
from training_musa_adaptor.patches import automodel
from training_musa_adaptor.patches.automodel import grouped_gemm_mate

orig_grouped_mm = torch._grouped_mm
suites = {patch.id: "automodel" for patch in grouped_gemm_mate.PATCHES}
automodel.install(
    external_patches=grouped_gemm_mate.PATCHES,
    patch_suites=suites,
)

# Before activation_checkpointing imports, selective-ac patch must stay pending.
statuses_before = {row["id"]: row["status"] for row in tma.report()["patches"]}
assert statuses_before[grouped_gemm_mate.GROUPED_MM_ID] == "applied", statuses_before
assert statuses_before[grouped_gemm_mate.SELECTIVE_AC_ID] == "pending", statuses_before

grouped_gemm_mate.require_mate_patches()
from nemo_automodel.components.distributed import activation_checkpointing as ac_mod

assert grouped_gemm.selective_ac_fwd_op() in ac_mod._SELECTIVE_AC_MATMUL_OPS

# Cold-start backward on a fresh process with NO prior native backward warmup:
# MUST pass an explicit contiguous grad_out so .contiguous() is a no-op and
# MATE dgrad is truly the first kernel launched on the fresh autograd thread.
device = torch.device("musa")
gen = torch.Generator(device="cpu").manual_seed(11)
x_frozen = (
    torch.randn((24, 64), generator=gen, dtype=torch.float32)
    .to(device=device, dtype=torch.bfloat16)
    .requires_grad_(True)
)
w_frozen = torch.nn.Parameter(
    (torch.randn((4, 64, 128), generator=gen, dtype=torch.float32) * 0.02).to(
        device=device, dtype=torch.bfloat16
    ),
    requires_grad=False,
)
offs = torch.tensor([6, 6, 18, 24], device=device, dtype=torch.int32)
y_frozen = torch._grouped_mm(x_frozen, w_frozen, offs=offs)
assert "grouped_mm_mate_fwd" in type(y_frozen.grad_fn).__name__
grad_frozen = torch.ones_like(y_frozen)
assert grad_frozen.is_contiguous()
y_frozen.backward(grad_frozen)
assert x_frozen.grad is not None and torch.isfinite(x_frozen.grad).all().item()
assert w_frozen.grad is None

# Separate zero-stride gradient test via .sum().backward().
x_zero_stride = x_frozen.detach().clone().requires_grad_(True)
y_zero_stride = torch._grouped_mm(x_zero_stride, w_frozen, offs=offs)
y_zero_stride.sum().backward()
assert torch.equal(x_zero_stride.grad, x_frozen.grad)

# Real Torch 2.13 native keyword contract checks on S5000.
y_kw_both = torch._grouped_mm(input=x_zero_stride, mat2=w_frozen, offs=offs)
assert "grouped_mm_mate_fwd" in type(y_kw_both.grad_fn).__name__
assert torch.equal(y_kw_both, y_frozen)

y_kw_mat2 = torch._grouped_mm(x_zero_stride, mat2=w_frozen, offs=offs)
assert "grouped_mm_mate_fwd" in type(y_kw_mat2.grad_fn).__name__
assert torch.equal(y_kw_mat2, y_frozen)

for bad_call in (
    lambda: torch._grouped_mm(mat_a=x_zero_stride, mat_b=w_frozen, offs=offs),
    lambda: torch._grouped_mm(x_zero_stride, mat_b=w_frozen, offs=offs),
    lambda: torch._grouped_mm(x_zero_stride, w_frozen, input=x_zero_stride, offs=offs),
):
    try:
        bad_call()
    except TypeError:
        pass
    else:
        raise AssertionError("invalid keyword call did not raise native TypeError")

# Trainable transposed nn.Parameter view (no double transpose in wgrad).
x_train = x_frozen.detach().clone().requires_grad_(True)
w_base = torch.nn.Parameter(
    (torch.randn((4, 128, 64), generator=gen, dtype=torch.float32) * 0.02).to(
        device=device, dtype=torch.bfloat16
    ),
    requires_grad=True,
)
y_train = torch._grouped_mm(x_train, w_base.transpose(-2, -1), offs=offs)
grad_y = (torch.randn_like(y_train.float()) * 0.1).to(torch.bfloat16)
y_train.backward(grad_y)
assert x_train.grad is not None and w_base.grad is not None
assert w_base.grad.shape == w_base.shape
assert torch.equal(w_base.grad[1], torch.zeros_like(w_base.grad[1]))

# Reference check after uninstall restores exact original bindings.
tma.uninstall()
assert torch._grouped_mm is orig_grouped_mm
assert grouped_gemm.selective_ac_fwd_op() not in ac_mod._SELECTIVE_AC_MATMUL_OPS

x_ref = x_train.detach().clone().requires_grad_(True)
w_ref = torch.nn.Parameter(w_base.detach().clone(), requires_grad=True)
y_ref = torch._grouped_mm(x_ref, w_ref.transpose(-2, -1), offs=offs)
y_ref.backward(grad_y)
assert torch.allclose(y_train, y_ref, atol=2e-2, rtol=2e-2)
assert torch.allclose(x_train.grad, x_ref.grad, atol=2e-2, rtol=2e-2)
assert torch.equal(w_base.grad, w_ref.grad)
"""


@pytest.mark.musa
def test_musa_cold_start_explicit_grad_native_kwargs_and_uninstall_restore(tmp_path):
    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("requires torch_musa and a visible MUSA device")
    if importlib.util.find_spec("nemo_automodel") is None:
        pytest.skip("requires nemo_automodel on PYTHONPATH")

    repo_root = Path(__file__).resolve().parents[1]
    pythonpath = [str(repo_root / "src")]
    if os.environ.get("PYTHONPATH"):
        pythonpath.append(os.environ["PYTHONPATH"])

    # Path under /dev/null stays unwritable even when tests execute as uid 0.
    env = dict(
        os.environ,
        HOME="/dev/null/readonly_home",
        PYTHONDONTWRITEBYTECODE="1",
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="0",
        TORCHADA_FORCE_CUDA_AVAILABLE="0",
        TORCHADA_DISABLE_OP_OVERRIDE_multinomial="1",
        # Allow Inductor's async compile workers to autoload torch_musa while
        # keeping TMA autoload disabled for explicit automodel.install().
        TORCH_DEVICE_BACKEND_AUTOLOAD="1",
        MATE_MUBIN_NO_DOWNLOAD="1",
        MATE_WORKSPACE_BASE=str(tmp_path / "mate_ws"),
        TILELANG_CACHE_DIR=str(tmp_path / "tilelang"),
        TILELANG_TMP_DIR=str(tmp_path / "tilelang" / "tmp"),
        TRITON_CACHE_DIR=str(tmp_path / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(tmp_path / "inductor"),
        TORCHINDUCTOR_COMPILE_THREADS="1",
        PYTHONPATH=os.pathsep.join(pythonpath),
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", _MUSA_COLD_START_SMOKE_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode == 77:
        pytest.skip(
            "requires a visible MP31+ MUSA device with complete offline mate-mubin"
        )
    assert proc.returncode == 0, proc.stdout + proc.stderr


_MUSA_WORKER_READONLY_HOME_SCRIPT = """
import importlib
import importlib.util
import sys
from pathlib import Path

worker_path = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("_tma_ro_moe_worker", worker_path)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)

# Rely solely on moe_worker's own read-only HOME cache defaults (no external cache env vars).
worker._configure_readonly_home_caches(mate_grouped_mm=True)
worker.install_patches("torch", mate_grouped_mm=True)

import torch
try:
    import torch_musa  # noqa: F401
except ImportError:
    raise SystemExit(77)

if not hasattr(torch, "musa") or not torch.musa.is_available():
    raise SystemExit(77)

from training_musa_adaptor.ops import grouped_gemm
if not grouped_gemm.mate_mubin_gemm_ready():
    raise SystemExit(77)

import training_musa_adaptor as tma
from training_musa_adaptor.patches.automodel import grouped_gemm_mate

importlib.import_module("nemo_automodel.recipes.llm.train_ft")
assert tma.is_applied("automodel.import-boundary.device-compat")
grouped_gemm_mate.require_mate_patches()
for patch_id in grouped_gemm_mate.PATCH_IDS:
    assert tma.is_applied(patch_id), tma.report()
"""


@pytest.mark.musa
def test_musa_moe_worker_readonly_home_without_preseeded_cache_vars(tmp_path):
    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("requires torch_musa and a visible MUSA device")
    if importlib.util.find_spec("nemo_automodel") is None:
        pytest.skip("requires nemo_automodel on PYTHONPATH")

    repo_root = Path(__file__).resolve().parents[1]
    worker_path = repo_root / "examples/automodel/moe_worker.py"
    pythonpath = [str(repo_root / "src")]
    if os.environ.get("PYTHONPATH"):
        pythonpath.append(os.environ["PYTHONPATH"])

    env = dict(os.environ)
    for key in (
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "TILELANG_CACHE_DIR",
        "TILELANG_TMP_DIR",
        "MATE_WORKSPACE_BASE",
        "MATE_MUBIN_NO_DOWNLOAD",
    ):
        env.pop(key, None)
    env.update(
        HOME="/dev/null/readonly_home",
        TMPDIR=str(tmp_path),
        PYTHONDONTWRITEBYTECODE="1",
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="0",
        TORCHADA_FORCE_CUDA_AVAILABLE="0",
        TORCHADA_DISABLE_OP_OVERRIDE_multinomial="1",
        # Allow Inductor's async compile workers to autoload torch_musa while
        # keeping TMA autoload disabled for explicit automodel.install().
        TORCH_DEVICE_BACKEND_AUTOLOAD="1",
        PYTHONPATH=os.pathsep.join(pythonpath),
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            _MUSA_WORKER_READONLY_HOME_SCRIPT,
            str(worker_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode == 77:
        pytest.skip(
            "requires a visible MP31+ MUSA device with complete offline mate-mubin"
        )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _run_musa_mate_subprocess(
    tmp_path: Path, script: str, *, timeout: int = 180
) -> None:
    if importlib.util.find_spec("torch_musa") is None:
        pytest.skip("requires torch_musa and a visible MUSA device")
    if importlib.util.find_spec("nemo_automodel") is None:
        pytest.skip("requires nemo_automodel on PYTHONPATH")

    repo_root = Path(__file__).resolve().parents[1]
    pythonpath = [str(repo_root / "src")]
    if os.environ.get("PYTHONPATH"):
        pythonpath.append(os.environ["PYTHONPATH"])

    env = dict(
        os.environ,
        HOME="/dev/null/readonly_home",
        PYTHONDONTWRITEBYTECODE="1",
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="0",
        TORCHADA_FORCE_CUDA_AVAILABLE="0",
        TORCHADA_DISABLE_OP_OVERRIDE_multinomial="1",
        # Allow Inductor's async compile workers to autoload torch_musa while
        # keeping TMA autoload disabled for explicit automodel.install().
        TORCH_DEVICE_BACKEND_AUTOLOAD="1",
        MATE_MUBIN_NO_DOWNLOAD="1",
        MATE_WORKSPACE_BASE=str(tmp_path / "mate_ws"),
        TILELANG_CACHE_DIR=str(tmp_path / "tilelang"),
        TILELANG_TMP_DIR=str(tmp_path / "tilelang" / "tmp"),
        TRITON_CACHE_DIR=str(tmp_path / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(tmp_path / "inductor"),
        TORCHINDUCTOR_COMPILE_THREADS="1",
        PYTHONPATH=os.pathsep.join(pythonpath),
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode == 77:
        pytest.skip(
            "requires a visible MP31+ MUSA device with complete offline mate-mubin"
        )
    assert proc.returncode == 0, proc.stdout + proc.stderr


_MUSA_COLD_START_TRAINABLE_SCRIPT = """
import torch

try:
    import torch_musa  # noqa: F401
except ImportError:
    raise SystemExit(77)

if not hasattr(torch, "musa") or not torch.musa.is_available():
    raise SystemExit(77)

if tuple(torch.musa.get_device_capability(0)) < (3, 1):
    raise SystemExit(77)

from training_musa_adaptor.ops import grouped_gemm
if not grouped_gemm.mate_mubin_gemm_ready():
    raise SystemExit(77)

from training_musa_adaptor.patches import automodel
from training_musa_adaptor.patches.automodel import grouped_gemm_mate

automodel.install(
    external_patches=grouped_gemm_mate.PATCHES,
    patch_suites={p.id: "automodel" for p in grouped_gemm_mate.PATCHES},
)
grouped_gemm_mate.require_mate_patches()

# Fresh process with zero native backward warmup: trainable nn.Parameter + explicit contiguous grad.
device = torch.device("musa")
gen = torch.Generator(device="cpu").manual_seed(29)
x = (
    torch.randn((48, 64), generator=gen, dtype=torch.float32)
    .to(device=device, dtype=torch.bfloat16)
    .requires_grad_(True)
)
w = torch.nn.Parameter(
    (torch.randn((4, 64, 128), generator=gen, dtype=torch.float32) * 0.02).to(
        device=device, dtype=torch.bfloat16
    ),
    requires_grad=True,
)
offs = torch.tensor([12, 12, 32, 48], device=device, dtype=torch.int32)
for _ in range(5):
    x.grad = None
    w.grad = None
    y = torch._grouped_mm(x, w, offs=offs)
    assert "grouped_mm_mate_fwd" in type(y.grad_fn).__name__
    dy = torch.ones_like(y)
    assert dy.is_contiguous()
    y.backward(dy)
    assert x.grad is not None and torch.isfinite(x.grad).all().item()
    assert w.grad is not None and torch.isfinite(w.grad).all().item()
    assert torch.equal(w.grad[1], torch.zeros_like(w.grad[1]))
"""


@pytest.mark.musa
def test_musa_cold_start_trainable_parameter_explicit_grad(tmp_path):
    _run_musa_mate_subprocess(tmp_path, _MUSA_COLD_START_TRAINABLE_SCRIPT)


_MUSA_ALIGNMENT_ROUTING_DETERMINISM_SCRIPT = """
import torch

try:
    import torch_musa  # noqa: F401
except ImportError:
    raise SystemExit(77)

if not hasattr(torch, "musa") or not torch.musa.is_available():
    raise SystemExit(77)

if tuple(torch.musa.get_device_capability(0)) < (3, 1):
    raise SystemExit(77)

from training_musa_adaptor.ops import grouped_gemm
if not grouped_gemm.mate_mubin_gemm_ready():
    raise SystemExit(77)

from torch._subclasses.fake_tensor import FakeTensorMode
from torch.profiler import ProfilerActivity, profile
from training_musa_adaptor.patches import automodel
from training_musa_adaptor.patches.automodel import grouped_gemm_mate

automodel.install(
    external_patches=grouped_gemm_mate.PATCHES,
    patch_suites={p.id: "automodel" for p in grouped_gemm_mate.PATCHES},
)
grouped_gemm_mate.require_mate_patches()
native_gmm = grouped_gemm._native_grouped_mm
device = torch.device("musa")
gen = torch.Generator(device="cpu").manual_seed(77)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    denom = bf.norm().item()
    if denom == 0.0:
        return (af - bf).abs().max().item()
    return ((af - bf).norm() / denom).item()


# 1) 16B alignment counterexamples & subclass passthrough match native contract verbatim.
M, K, N, E = 32, 64, 128, 4
x_wide = (torch.randn((M, K + 8), generator=gen) * 0.1).to(
    device=device, dtype=torch.bfloat16
)
w_ok = (torch.randn((E, K, N), generator=gen) * 0.02).to(
    device=device, dtype=torch.bfloat16
)
offs4 = torch.tensor([8, 16, 24, 32], device=device, dtype=torch.int32)
x_ok = x_wide[:, :K].contiguous().detach().requires_grad_(True)

x_2b = x_wide.view(-1)[1 : M * K + 1].view(M, K).detach().requires_grad_(True)
assert x_2b.data_ptr() % 16 == 2
try:
    torch._grouped_mm(x_2b, w_ok, offs=offs4)
except RuntimeError as exc:
    assert "16 bytes" in str(exc), str(exc)
else:
    raise AssertionError("2-byte misaligned pointer should fail via native passthrough")

x_bcast = x_wide[:1, :K].expand(M, K).detach().requires_grad_(True)
assert x_bcast.stride() == (0, 1)
try:
    torch._grouped_mm(x_bcast, w_ok, offs=offs4)
except RuntimeError as exc:
    assert "Invalid strides" in str(exc), str(exc)
else:
    raise AssertionError("(0, 1) stride should fail via native passthrough")

w_n66 = (torch.randn((E, K, 66), generator=gen) * 0.02).to(
    device=device, dtype=torch.bfloat16
)
try:
    torch._grouped_mm(x_ok, w_n66, offs=offs4)
except RuntimeError as exc:
    assert "16 bytes" in str(exc), str(exc)
else:
    raise AssertionError("contiguous N=66 should fail via native passthrough")

w_n66_t_base = (torch.randn((E, 66, K), generator=gen) * 0.02).to(
    device=device, dtype=torch.bfloat16
)
y_n66_t = torch._grouped_mm(x_ok, w_n66_t_base.transpose(-2, -1), offs=offs4)
assert y_n66_t.shape == (M, 66)
assert y_n66_t.stride() == (72, 1), y_n66_t.stride()
assert type(y_n66_t.grad_fn).__name__ == "GroupedMmBackward0"

class _SubTensor(torch.Tensor):
    pass

x_sub = x_ok.detach().as_subclass(_SubTensor)
assert grouped_gemm.supports_mate_grouped_mm(x_sub, w_ok, offs4) == (False, False)
with FakeTensorMode():
    fx = torch.empty((16, 64), device=device, dtype=torch.bfloat16)
    fw = torch.empty((4, 64, 128), device=device, dtype=torch.bfloat16)
    fo = torch.tensor([4, 8, 12, 16], device=device, dtype=torch.int32)
    assert grouped_gemm.supports_mate_grouped_mm(fx, fw, fo) == (False, False)

# 2) All-zero 64-row padding and 0-row empty input.
offs_zero = torch.zeros(E, device=device, dtype=torch.int32)
x_pad64 = torch.randn((64, K), device=device, dtype=torch.bfloat16, requires_grad=True)
w_pad64 = torch.nn.Parameter(w_ok.detach().clone(), requires_grad=True)
y_pad64 = torch._grouped_mm(x_pad64, w_pad64, offs=offs_zero)
assert "grouped_mm_mate_fwd" in type(y_pad64.grad_fn).__name__
y_pad64.backward(torch.ones_like(y_pad64))
assert torch.equal(w_pad64.grad, torch.zeros_like(w_pad64.grad))

x_empty = torch.empty((0, K), device=device, dtype=torch.bfloat16, requires_grad=True)
w_empty = torch.nn.Parameter(w_ok.detach().clone(), requires_grad=True)
y_empty = torch._grouped_mm(x_empty, w_empty, offs=offs_zero)
assert y_empty.shape == (0, N)
y_empty.backward(torch.empty_like(y_empty))
assert x_empty.grad.shape == (0, K)
assert torch.equal(w_empty.grad, torch.zeros_like(w_empty.grad))

# 3) Routing & layout parity (kernel-aware: bitwise on same gm1 path, rel_l2 <= 2e-4 on native fallback).
# Warmup MATE launchers before profiling kernel selection.
_xw = torch.randn((32, 256), device=device, dtype=torch.bfloat16, requires_grad=True)
_ww = torch.nn.Parameter(
    torch.randn((4, 256, 512), device=device, dtype=torch.bfloat16) * 0.02
)
_yw = torch._grouped_mm(_xw, _ww, offs=offs4)
_yw.backward(torch.ones_like(_yw))
torch.musa.synchronize()

cases = [
    ("all_active_tight", [123, 384, 511, 256], (4, 256, 512), False, False, True),
    ("all_active_transposed", [123, 384, 511, 256], (4, 512, 256), True, False, True),
    ("single_active_of_4", [0, 0, 192, 0], (4, 256, 512), False, False, True),
    ("single_expert_e1", [192], (1, 256, 512), False, False, True),
    ("middle_empty", [123, 0, 511, 256], (4, 256, 512), False, False, False),
    ("w_step2_4active", [123, 384, 511, 256], (8, 256, 512), False, True, False),
]
for name, counts, wshape, transposed, step2, expect_native_gm1 in cases:
    m_rows = sum(counts)
    k_dim = wshape[2] if transposed else wshape[1]
    x0 = (torch.randn((m_rows, k_dim), generator=gen) * 0.1).to(
        device=device, dtype=torch.bfloat16
    )
    w0 = (torch.randn(wshape, generator=gen) * 0.02).to(
        device=device, dtype=torch.bfloat16
    )
    offs = torch.tensor(counts, device=device, dtype=torch.int32).cumsum(
        0, dtype=torch.int32
    )

    x_m = x0.detach().clone().requires_grad_(True)
    w_m = torch.nn.Parameter(w0.detach().clone(), requires_grad=True)
    wb_m = w_m[::2] if step2 else (w_m.transpose(-2, -1) if transposed else w_m)
    y_m = torch._grouped_mm(x_m, wb_m, offs=offs)
    assert "grouped_mm_mate_fwd" in type(y_m.grad_fn).__name__, name
    dy = (torch.randn(y_m.shape, generator=gen) * 0.1).to(
        device=device, dtype=torch.bfloat16
    )
    y_m.backward(dy)

    x_n = x0.detach().clone().requires_grad_(True)
    w_n = torch.nn.Parameter(w0.detach().clone(), requires_grad=True)
    wb_n = w_n[::2] if step2 else (w_n.transpose(-2, -1) if transposed else w_n)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.MUSA]) as p_nfwd:
        y_n = native_gmm(x_n, wb_n, offs=offs)
    torch.musa.synchronize()
    y_n.backward(dy)

    native_hit_gm1 = any("gm1_" in ev.name for ev in p_nfwd.events())
    assert native_hit_gm1 == expect_native_gm1, (name, native_hit_gm1)

    # wgrad always shares native path -> exact bitwise equality across all cases.
    assert torch.equal(w_m.grad, w_n.grad), name
    if step2:
        assert torch.equal(w_m.grad[1::2], torch.zeros_like(w_m.grad[1::2])), name
    for e_idx, cnt in enumerate(counts):
        if cnt == 0:
            slot = e_idx * 2 if step2 else e_idx
            assert torch.equal(w_m.grad[slot], torch.zeros_like(w_m.grad[slot])), (
                name,
                e_idx,
            )

    if native_hit_gm1:
        assert torch.equal(y_m, y_n), name
        assert torch.equal(x_m.grad, x_n.grad), name
    else:
        assert _rel_l2(y_m, y_n) <= 2e-4, (name, _rel_l2(y_m, y_n))
        assert _rel_l2(x_m.grad, x_n.grad) <= 2e-4, (name, _rel_l2(x_m.grad, x_n.grad))

# 4) 10x bitwise self-determinism on middle-empty + transposed parameter.
m_det = 890
x_det = (torch.randn((m_det, 256), generator=gen) * 0.1).to(
    device=device, dtype=torch.bfloat16
)
w_det = (torch.randn((4, 512, 256), generator=gen) * 0.02).to(
    device=device, dtype=torch.bfloat16
)
offs_det = torch.tensor([123, 123, 634, 890], device=device, dtype=torch.int32)
dy_det = (torch.randn((m_det, 512), generator=gen) * 0.1).to(
    device=device, dtype=torch.bfloat16
)
ref_y = ref_dx = ref_dw = None
for run_idx in range(10):
    xi = x_det.detach().clone().requires_grad_(True)
    wi = torch.nn.Parameter(w_det.detach().clone(), requires_grad=True)
    yi = torch._grouped_mm(xi, wi.transpose(-2, -1), offs=offs_det)
    yi.backward(dy_det)
    if ref_y is None:
        ref_y, ref_dx, ref_dw = yi, xi.grad, wi.grad
    else:
        assert torch.equal(yi, ref_y), f"fwd nondeterministic at run {run_idx}"
        assert torch.equal(xi.grad, ref_dx), f"dgrad nondeterministic at run {run_idx}"
        assert torch.equal(wi.grad, ref_dw), f"wgrad nondeterministic at run {run_idx}"
"""


@pytest.mark.musa
def test_musa_alignment_counterexamples_routing_layouts_and_determinism(tmp_path):
    _run_musa_mate_subprocess(tmp_path, _MUSA_ALIGNMENT_ROUTING_DETERMINISM_SCRIPT)


_MUSA_SAC_LORA_BIAS_MUPTI_SCRIPT = """
import torch

try:
    import torch_musa  # noqa: F401
except ImportError:
    raise SystemExit(77)

if not hasattr(torch, "musa") or not torch.musa.is_available():
    raise SystemExit(77)

if tuple(torch.musa.get_device_capability(0)) < (3, 1):
    raise SystemExit(77)

from training_musa_adaptor.ops import grouped_gemm
if not grouped_gemm.mate_mubin_gemm_ready():
    raise SystemExit(77)

from torch.profiler import ProfilerActivity, profile
from torch.utils.checkpoint import checkpoint
import training_musa_adaptor as tma
from training_musa_adaptor.patches import automodel
from training_musa_adaptor.patches.automodel import (
    grouped_gemm_mate,
    public_torch_bias,
)

external = (*public_torch_bias.PATCHES, *grouped_gemm_mate.PATCHES)
automodel.install(
    external_patches=external,
    patch_suites={p.id: "automodel" for p in external},
)
grouped_gemm_mate.require_mate_patches()

from nemo_automodel.components._peft.lora_experts import GroupedExpertsLoRA
from nemo_automodel.components.distributed import activation_checkpointing as ac_mod
from nemo_automodel.components.models.common.utils import BackendConfig
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.experts import GroupedExperts

assert tma.is_applied("automodel.moe.torch-empty-gather")

device = torch.device("musa")
gen = torch.Generator(device="cpu").manual_seed(101)
native_gmm = grouped_gemm._native_grouped_mm


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    denom = bf.norm().item()
    if denom == 0.0:
        return (af - bf).abs().max().item()
    return ((af - bf).norm() / denom).item()


def _bf16_max_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    def _ordered(t: torch.Tensor) -> torch.Tensor:
        u = t.contiguous().view(torch.uint16).to(torch.int32)
        return torch.where((u & 0x8000) != 0, 0x8000 - u, u)

    return int((_ordered(a) - _ordered(b)).abs().max().item())


def _assert_composite_fallback_close(
    label: str, actual: torch.Tensor, expected: torch.Tensor
) -> None:
    rel_l2 = _rel_l2(actual, expected)
    max_abs = (actual.float() - expected.float()).abs().max().item()
    assert rel_l2 <= 5e-4 and max_abs <= 1e-4, (label, rel_l2, max_abs)
    if actual.dtype is torch.bfloat16 and expected.dtype is torch.bfloat16:
        max_ulp = _bf16_max_ulp(actual, expected)
        assert max_ulp <= 2, (label, rel_l2, max_abs, max_ulp)


def _summarize_grouped_mm_phases(prof) -> dict:
    events = list(prof.events())
    child_ids = {
        id(child)
        for ev in events
        for child in (getattr(ev, "cpu_children", ()) or ())
    }
    phases = {
        phase: {"calls": 0, "gm1_nn": 0, "gm1_nt": 0, "fallback": 0, "wgrad_tn": 0, "d2h": 0}
        for phase in ("forward", "recompute", "dgrad", "wgrad")
    }
    seen = set()

    def _collect(root, bucket):
        stack = [root]
        visited = set()
        while stack:
            node = stack.pop()
            nid = id(node)
            if nid in visited:
                continue
            visited.add(nid)
            for kernel in getattr(node, "kernels", ()) or ():
                low = str(getattr(kernel, "name", "")).lower()
                if "memcpy dtoh" in low or "device to host" in low:
                    bucket["d2h"] += 1
                elif "gm1_nn" in low:
                    bucket["gm1_nn"] += 1
                elif "gm1_nt" in low:
                    bucket["gm1_nt"] += 1
                elif "ssgemm_tn" in low:
                    bucket["wgrad_tn"] += 1
                elif "ssgemm_nn" in low or "ssgemm_nt" in low:
                    bucket["fallback"] += 1
            stack.extend(getattr(node, "cpu_children", ()) or ())

    def _walk(node, in_bwd_engine, in_grouped_bwd):
        name = str(getattr(node, "name", ""))
        next_bwd = in_bwd_engine or ("autograd::engine::evaluate_function" in name)
        next_gbwd = in_grouped_bwd or (
            name == "GroupedMmBackward0"
            or "GeneratedBackwardFor_tma_automodel_grouped_mm_mate_fwd" in name
        )
        if name == "tma_automodel::grouped_mm_mate_fwd":
            if id(node) not in seen:
                seen.add(id(node))
                phase = "recompute" if next_bwd else "forward"
                phases[phase]["calls"] += 1
                _collect(node, phases[phase])
            return
        if name == "tma_automodel::grouped_mm_mate_dgrad":
            if id(node) not in seen:
                seen.add(id(node))
                phases["dgrad"]["calls"] += 1
                _collect(node, phases["dgrad"])
            return
        if name == "aten::_grouped_mm":
            if id(node) not in seen:
                seen.add(id(node))
                shapes = getattr(node, "input_shapes", None) or ()
                if next_gbwd:
                    is_wgrad = len(shapes) >= 2 and len(shapes[0]) == 2 and len(shapes[1]) == 2
                    phase = "wgrad" if is_wgrad else "dgrad"
                elif next_bwd:
                    phase = "recompute"
                else:
                    phase = "forward"
                phases[phase]["calls"] += 1
                _collect(node, phases[phase])
            return
        for child in getattr(node, "cpu_children", ()) or ():
            _walk(child, next_bwd, next_gbwd)

    for ev in events:
        if id(ev) not in child_ids:
            _walk(ev, False, False)
    return phases


def _summarize_events(prof) -> dict:
    events = prof.events()
    gm1_nn = 0
    gm1_nt = 0
    fallback_nn_nt = 0
    wgrad_tn = 0
    d2h = 0
    bwd_nodes = []
    for ev in events:
        name = ev.name
        low = name.lower()
        if "generatedbackwardfor_tma_automodel_grouped_mm_mate_fwd" in low:
            bwd_nodes.append(name)
        if "memcpy dtoh" in low or "device to host" in low:
            d2h += 1
        elif "gm1_nn" in low:
            gm1_nn += 1
        elif "gm1_nt" in low:
            gm1_nt += 1
        elif "ssgemm_tn" in low:
            wgrad_tn += 1
        elif "ssgemm_nn" in low or "ssgemm_nt" in low:
            fallback_nn_nt += 1
    return {
        "gm1_nn": gm1_nn,
        "gm1_nt": gm1_nt,
        "fallback_nn_nt": fallback_nn_nt,
        "wgrad_tn": wgrad_tn,
        "d2h": d2h,
        "bwd_nodes": bwd_nodes,
    }


def _make_moe_cfg(*, expert_bias: bool) -> MoEConfig:
    return MoEConfig(
        n_routed_experts=4,
        n_shared_experts=0,
        n_activated_experts=2,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="softmax",
        route_scale=1.0,
        dim=128,
        inter_dim=256,
        moe_inter_dim=256,
        norm_topk_prob=False,
        expert_bias=expert_bias,
        expert_activation="swiglu",
        dtype=torch.bfloat16,
    )


# 1) Single-card MUPTI audit: 0-row empty, middle-empty trainable, middle-empty frozen.
x_w = (torch.randn((890, 256), generator=gen) * 0.1).to(
    device=device, dtype=torch.bfloat16
).requires_grad_(True)
w_w = torch.nn.Parameter(
    (torch.randn((4, 256, 512), generator=gen) * 0.02).to(
        device=device, dtype=torch.bfloat16
    ),
    requires_grad=True,
)
offs_mid = torch.tensor([123, 123, 634, 890], device=device, dtype=torch.int32)
# Warmup launchers outside profiler.
_y0 = torch._grouped_mm(x_w, w_w, offs=offs_mid)
_y0.backward(torch.ones_like(_y0))
x_w.grad = None
w_w.grad = None
torch.musa.synchronize()

# 1a) 0-row empty input -> 0 GEMM kernels and 0 D2H in both fwd and bwd.
x_e0 = torch.empty((0, 256), device=device, dtype=torch.bfloat16, requires_grad=True)
w_e0 = torch.nn.Parameter(w_w.detach().clone(), requires_grad=True)
offs_z = torch.zeros(4, device=device, dtype=torch.int32)
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.MUSA]) as p_e0_fwd:
    y_e0 = torch._grouped_mm(x_e0, w_e0, offs=offs_z)
torch.musa.synchronize()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.MUSA]) as p_e0_bwd:
    y_e0.backward(torch.empty_like(y_e0))
torch.musa.synchronize()
s_e0_fwd = _summarize_events(p_e0_fwd)
s_e0_bwd = _summarize_events(p_e0_bwd)
assert s_e0_fwd["gm1_nn"] == 0 and s_e0_fwd["fallback_nn_nt"] == 0 and s_e0_fwd["d2h"] == 0, s_e0_fwd
assert (
    s_e0_bwd["gm1_nt"] == 0
    and s_e0_bwd["fallback_nn_nt"] == 0
    and s_e0_bwd["wgrad_tn"] == 0
    and s_e0_bwd["d2h"] == 0
), s_e0_bwd

# 1b) Middle-empty trainable single projection -> fwd: 1 gm1_nn, 0 fallback, 0 D2H;
#     bwd: recompute == 0, dgrad: 1 gm1_nt, 0 D2H; wgrad: 1 call, 3 wgrad_tn, 1 D2H.
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.MUSA], record_shapes=True
) as p_mid_fwd:
    y_mid = torch._grouped_mm(x_w, w_w, offs=offs_mid)
torch.musa.synchronize()
dy_mid = torch.ones_like(y_mid)
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.MUSA], record_shapes=True
) as p_mid_bwd:
    y_mid.backward(dy_mid)
torch.musa.synchronize()
s_mid_fwd = _summarize_events(p_mid_fwd)
s_mid_bwd = _summarize_events(p_mid_bwd)
assert s_mid_fwd["gm1_nn"] == 1 and s_mid_fwd["fallback_nn_nt"] == 0 and s_mid_fwd["d2h"] == 0, s_mid_fwd
assert (
    s_mid_bwd["gm1_nn"] == 0
    and s_mid_bwd["gm1_nt"] == 1
    and s_mid_bwd["fallback_nn_nt"] == 0
    and s_mid_bwd["wgrad_tn"] == 3
    and s_mid_bwd["d2h"] == 1
    and len(s_mid_bwd["bwd_nodes"]) > 0
), s_mid_bwd
p_mid_fwd_phases = _summarize_grouped_mm_phases(p_mid_fwd)
p_mid_bwd_phases = _summarize_grouped_mm_phases(p_mid_bwd)
assert p_mid_fwd_phases["forward"] == {
    "calls": 1,
    "gm1_nn": 1,
    "gm1_nt": 0,
    "fallback": 0,
    "wgrad_tn": 0,
    "d2h": 0,
}, p_mid_fwd_phases
assert p_mid_bwd_phases["recompute"]["calls"] == 0, p_mid_bwd_phases
assert p_mid_bwd_phases["dgrad"] == {
    "calls": 1,
    "gm1_nn": 0,
    "gm1_nt": 1,
    "fallback": 0,
    "wgrad_tn": 0,
    "d2h": 0,
}, p_mid_bwd_phases
assert p_mid_bwd_phases["wgrad"] == {
    "calls": 1,
    "gm1_nn": 0,
    "gm1_nt": 0,
    "fallback": 0,
    "wgrad_tn": 3,
    "d2h": 1,
}, p_mid_bwd_phases

# 1c) Frozen weight single projection -> fwd: 0 D2H; bwd: 1 gm1_nt, 0 wgrad, 0 D2H.
x_frz = x_w.detach().clone().requires_grad_(True)
w_frz = torch.nn.Parameter(w_w.detach().clone(), requires_grad=False)
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.MUSA]) as p_frz_fwd:
    y_frz = torch._grouped_mm(x_frz, w_frz, offs=offs_mid)
torch.musa.synchronize()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.MUSA]) as p_frz_bwd:
    y_frz.backward(dy_mid)
torch.musa.synchronize()
s_frz_fwd = _summarize_events(p_frz_fwd)
s_frz_bwd = _summarize_events(p_frz_bwd)
assert s_frz_fwd["gm1_nn"] == 1 and s_frz_fwd["d2h"] == 0, s_frz_fwd
assert (
    s_frz_bwd["gm1_nt"] == 1
    and s_frz_bwd["wgrad_tn"] == 0
    and s_frz_bwd["d2h"] == 0
), s_frz_bwd

# 2) Real GroupedExperts with trainable expert_bias + public_torch_bias (expert 1 empty)
#    plus same-input native numerical parity check.
experts_bias = GroupedExperts(
    _make_moe_cfg(expert_bias=True),
    backend=BackendConfig(dispatcher="torch", experts="torch_mm"),
).to(device=device, dtype=torch.bfloat16)
with torch.no_grad():
    for param in experts_bias.parameters():
        param.copy_(
            (torch.randn(param.shape, generator=gen) * 0.02).to(
                device=device, dtype=torch.bfloat16
            )
        )
x_exp = (torch.randn((32, 128), generator=gen) * 0.1).to(
    device=device, dtype=torch.bfloat16
).requires_grad_(True)
mask_exp = torch.ones(32, device=device, dtype=torch.bool)
probs_exp = torch.full((32, 2), 0.5, device=device, dtype=torch.float32, requires_grad=True)
idx_mid_empty = torch.tensor([[0, 2], [2, 3]] * 16, device=device, dtype=torch.long)
dy_exp = (torch.randn((32, 128), generator=gen) * 0.1).to(
    device=device, dtype=torch.bfloat16
)

y_bias = experts_bias(x_exp, mask_exp, probs_exp, idx_mid_empty)
y_bias.backward(dy_exp)
mate_bias_grads = {
    "y": y_bias.detach().clone(),
    "dx": x_exp.grad.detach().clone(),
    "dp": probs_exp.grad.detach().clone(),
    "dw1": experts_bias.gate_and_up_projs.grad.detach().clone(),
    "dw2": experts_bias.down_projs.grad.detach().clone(),
    "db1": experts_bias.gate_up_proj_bias.grad.detach().clone(),
    "db2": experts_bias.down_proj_bias.grad.detach().clone(),
}
assert torch.isfinite(mate_bias_grads["dx"]).all().item()
assert torch.equal(
    mate_bias_grads["db1"][1], torch.zeros_like(mate_bias_grads["db1"][1])
)
assert torch.equal(
    mate_bias_grads["db2"][1], torch.zeros_like(mate_bias_grads["db2"][1])
)
assert mate_bias_grads["db1"][0].abs().max().item() > 0.0
assert mate_bias_grads["db2"][0].abs().max().item() > 0.0

# Same-input native reference for expert_bias.
experts_bias.zero_grad()
x_exp_ref = x_exp.detach().clone().requires_grad_(True)
probs_exp_ref = probs_exp.detach().clone().requires_grad_(True)
mate_gmm = torch._grouped_mm
torch._grouped_mm = native_gmm
try:
    y_bias_ref = experts_bias(x_exp_ref, mask_exp, probs_exp_ref, idx_mid_empty)
    y_bias_ref.backward(dy_exp)
finally:
    torch._grouped_mm = mate_gmm
ref_bias_grads = {
    "y": y_bias_ref.detach(),
    "dx": x_exp_ref.grad.detach(),
    "dp": probs_exp_ref.grad.detach(),
    "dw1": experts_bias.gate_and_up_projs.grad.detach(),
    "dw2": experts_bias.down_projs.grad.detach(),
    "db1": experts_bias.gate_up_proj_bias.grad.detach(),
    "db2": experts_bias.down_proj_bias.grad.detach(),
}
for key in mate_bias_grads:
    _assert_composite_fallback_close(
        f"expert_bias.{key}", mate_bias_grads[key], ref_bias_grads[key]
    )

# 3) Real GroupedExpertsLoRA (r=8/seed=318 and r=16/seed=83):
#    - all-active routing (both hit gm1): exact bitwise equality vs native;
#    - middle-empty routing (native fallback): composite ULP/abs/rel_l2 bounds,
#      0 base wgrad calls, only 4 LoRA wgrad calls, and MUPTI phase attribution.
idx_all = torch.tensor([[0, 1], [2, 3]] * 16, device=device, dtype=torch.long)
orig_wgrad_fn = grouped_gemm._call_native_wgrad
wgrad_shapes: list[tuple[int, int, int]] = []

def _spy_wgrad(mat_a, grad_out, offs):
    res = orig_wgrad_fn(mat_a, grad_out, offs)
    wgrad_shapes.append(tuple(int(d) for d in res.shape))
    return res

grouped_gemm._call_native_wgrad = _spy_wgrad
try:
    for rank, lora_seed in ((8, 318), (16, 83)):
        base_exp = GroupedExperts(
            _make_moe_cfg(expert_bias=False),
            backend=BackendConfig(dispatcher="torch", experts="torch_mm"),
        ).to(device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            for param in base_exp.parameters():
                param.copy_(
                    (torch.randn(param.shape, generator=gen) * 0.02).to(
                        device=device, dtype=torch.bfloat16
                    )
                )
        # Seed both host and MUSA RNG so GroupedExpertsLoRA's native lora_A init is deterministic.
        torch.manual_seed(lora_seed)
        torch.musa.manual_seed_all(lora_seed)
        lora_exp = GroupedExpertsLoRA(
            base_exp, lora_dim=rank, alpha=rank * 2, lora_dtype=torch.bfloat16
        )
        with torch.no_grad():
            lora_exp.lora_gate_and_up_B.copy_(
                (torch.randn(lora_exp.lora_gate_and_up_B.shape, generator=gen) * 0.01).to(
                    device=device, dtype=torch.bfloat16
                )
            )
            lora_exp.lora_down_B.copy_(
                (torch.randn(lora_exp.lora_down_B.shape, generator=gen) * 0.01).to(
                    device=device, dtype=torch.bfloat16
                )
            )
        x_l = (torch.randn((32, 128), generator=gen) * 0.1).to(
            device=device, dtype=torch.bfloat16
        ).requires_grad_(True)
        p_l = torch.full((32, 2), 0.5, device=device, dtype=torch.float32, requires_grad=True)
        dy_l = (torch.randn((32, 128), generator=gen) * 0.1).to(
            device=device, dtype=torch.bfloat16
        )

        # 3a) All-active routing: both native and MATE hit gm1 -> exact bitwise parity.
        y_all_m = lora_exp(x_l, mask_exp, p_l, idx_all)
        y_all_m.backward(dy_l)
        mate_all_vals = {
            "y": y_all_m.detach().clone(),
            "dx": x_l.grad.detach().clone(),
            "dp": p_l.grad.detach().clone(),
            "up_A": lora_exp.lora_gate_and_up_A.grad.detach().clone(),
            "up_B": lora_exp.lora_gate_and_up_B.grad.detach().clone(),
            "dn_A": lora_exp.lora_down_A.grad.detach().clone(),
            "dn_B": lora_exp.lora_down_B.grad.detach().clone(),
        }
        lora_exp.zero_grad()
        x_all_r = x_l.detach().clone().requires_grad_(True)
        p_all_r = p_l.detach().clone().requires_grad_(True)
        torch._grouped_mm = native_gmm
        try:
            y_all_r = lora_exp(x_all_r, mask_exp, p_all_r, idx_all)
            y_all_r.backward(dy_l)
        finally:
            torch._grouped_mm = mate_gmm
        ref_all_vals = {
            "y": y_all_r.detach(),
            "dx": x_all_r.grad.detach(),
            "dp": p_all_r.grad.detach(),
            "up_A": lora_exp.lora_gate_and_up_A.grad.detach(),
            "up_B": lora_exp.lora_gate_and_up_B.grad.detach(),
            "dn_A": lora_exp.lora_down_A.grad.detach(),
            "dn_B": lora_exp.lora_down_B.grad.detach(),
        }
        for key in mate_all_vals:
            assert torch.equal(mate_all_vals[key], ref_all_vals[key]), (
                f"lora_r{rank}_all_active",
                key,
            )

        # 3b) Middle-empty routing (native fallback) with 0 base wgrad check.
        lora_exp.zero_grad()
        x_l = x_l.detach().clone().requires_grad_(True)
        p_l = p_l.detach().clone().requires_grad_(True)
        wgrad_shapes.clear()
        y_l = lora_exp(x_l, mask_exp, p_l, idx_mid_empty)
        y_l.backward(dy_l)
        assert lora_exp.gate_and_up_projs.grad is None
        assert lora_exp.down_projs.grad is None
        # Only the 4 LoRA adapters (dim containing rank) trigger native wgrad; 0 base wgrad!
        assert len(wgrad_shapes) == 4, (rank, wgrad_shapes)
        assert all(rank in shape[1:] for shape in wgrad_shapes), (rank, wgrad_shapes)
        mate_lora_vals = {
            "y": y_l.detach().clone(),
            "dx": x_l.grad.detach().clone(),
            "dp": p_l.grad.detach().clone(),
            "up_A": lora_exp.lora_gate_and_up_A.grad.detach().clone(),
            "up_B": lora_exp.lora_gate_and_up_B.grad.detach().clone(),
            "dn_A": lora_exp.lora_down_A.grad.detach().clone(),
            "dn_B": lora_exp.lora_down_B.grad.detach().clone(),
        }
        for name in ("up_A", "up_B", "dn_A", "dn_B"):
            g = mate_lora_vals[name]
            assert torch.isfinite(g).all().item()
            assert g[0].abs().max().item() > 0.0
            assert torch.equal(g[1], torch.zeros_like(g[1]))

        # Same-input native reference for GroupedExpertsLoRA middle-empty routing.
        lora_exp.zero_grad()
        x_l_ref = x_l.detach().clone().requires_grad_(True)
        p_l_ref = p_l.detach().clone().requires_grad_(True)
        torch._grouped_mm = native_gmm
        try:
            y_l_ref = lora_exp(x_l_ref, mask_exp, p_l_ref, idx_mid_empty)
            y_l_ref.backward(dy_l)
        finally:
            torch._grouped_mm = mate_gmm
        ref_lora_vals = {
            "y": y_l_ref.detach(),
            "dx": x_l_ref.grad.detach(),
            "dp": p_l_ref.grad.detach(),
            "up_A": lora_exp.lora_gate_and_up_A.grad.detach(),
            "up_B": lora_exp.lora_gate_and_up_B.grad.detach(),
            "dn_A": lora_exp.lora_down_A.grad.detach(),
            "dn_B": lora_exp.lora_down_B.grad.detach(),
        }
        for key in mate_lora_vals:
            _assert_composite_fallback_close(
                f"lora_r{rank}_seed{lora_seed}.{key}",
                mate_lora_vals[key],
                ref_lora_vals[key],
            )

        if rank == 16:
            lora_exp.zero_grad()
            x_l2 = x_l.detach().clone().requires_grad_(True)
            p_l2 = p_l.detach().clone().requires_grad_(True)
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.MUSA],
                record_shapes=True,
            ) as p_lfwd:
                y_l2 = lora_exp(x_l2, mask_exp, p_l2, idx_mid_empty)
            torch.musa.synchronize()
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.MUSA],
                record_shapes=True,
            ) as p_lbwd:
                y_l2.backward(dy_l)
            torch.musa.synchronize()
            lfwd = _summarize_grouped_mm_phases(p_lfwd)
            lbwd = _summarize_grouped_mm_phases(p_lbwd)
            # 6 grouped_mm projections (2 frozen base + 4 LoRA):
            # fwd: 6 gm1_nn, 0 fallback, 0 D2H;
            # bwd: recompute == 0, dgrad: 6 gm1_nt, 0 fallback, 0 D2H;
            #      wgrad: only 4 calls (4 trainable LoRA adapters, 12 tn GEMMs, 4 D2H; 0 base wgrad!).
            assert lfwd["forward"] == {
                "calls": 6,
                "gm1_nn": 6,
                "gm1_nt": 0,
                "fallback": 0,
                "wgrad_tn": 0,
                "d2h": 0,
            }, lfwd
            assert lbwd["recompute"]["calls"] == 0, lbwd
            assert lbwd["dgrad"] == {
                "calls": 6,
                "gm1_nn": 0,
                "gm1_nt": 6,
                "fallback": 0,
                "wgrad_tn": 0,
                "d2h": 0,
            }, lbwd
            assert lbwd["wgrad"] == {
                "calls": 4,
                "gm1_nn": 0,
                "gm1_nt": 0,
                "fallback": 0,
                "wgrad_tn": 12,
                "d2h": 4,
            }, lbwd
finally:
    grouped_gemm._call_native_wgrad = orig_wgrad_fn

# 4) Real Selective AC save/recompute parity via NeMo's own make_selective_checkpoint_context_fn
#    (observing _maybe_trace_selective_ac_decision directly, plus negative control and numeric parity).
experts_sac = GroupedExperts(
    _make_moe_cfg(expert_bias=False),
    backend=BackendConfig(dispatcher="torch", experts="torch_mm"),
).to(device=device, dtype=torch.bfloat16)
with torch.no_grad():
    for param in experts_sac.parameters():
        param.copy_(
            (torch.randn(param.shape, generator=gen) * 0.02).to(
                device=device, dtype=torch.bfloat16
            )
        )
idx_all = torch.tensor([[0, 1], [2, 3]] * 16, device=device, dtype=torch.long)
dy_sac = (torch.randn((32, 128), generator=gen) * 0.1).to(
    device=device, dtype=torch.bfloat16
)


def _measure_sac() -> tuple[list[str], int, int, dict[str, torch.Tensor]]:
    # Warmup real NeMo SAC context outside profiler.
    x_s = x_exp.detach().clone().requires_grad_(True)
    p_s = probs_exp.detach().clone().requires_grad_(True)
    y0 = checkpoint(
        experts_sac,
        x_s,
        mask_exp,
        p_s,
        idx_all,
        use_reentrant=False,
        context_fn=ac_mod.make_selective_checkpoint_context_fn(),
    )
    y0.backward(dy_sac)
    experts_sac.zero_grad()
    torch.musa.synchronize()

    decisions: list[str] = []
    orig_trace = ac_mod._maybe_trace_selective_ac_decision

    def _spy_trace(func, decision, is_alternating, *, is_recompute):
        if not is_recompute and "grouped_mm" in str(func):
            decisions.append(decision.name)
        return orig_trace(func, decision, is_alternating, is_recompute=is_recompute)

    x_s = x_exp.detach().clone().requires_grad_(True)
    p_s = probs_exp.detach().clone().requires_grad_(True)
    ac_mod._maybe_trace_selective_ac_decision = _spy_trace
    try:
        y = checkpoint(
            experts_sac,
            x_s,
            mask_exp,
            p_s,
            idx_all,
            use_reentrant=False,
            context_fn=ac_mod.make_selective_checkpoint_context_fn(),
        )
        torch.musa.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.MUSA]) as p_bwd:
            y.backward(dy_sac)
        torch.musa.synchronize()
    finally:
        ac_mod._maybe_trace_selective_ac_decision = orig_trace

    summary = _summarize_events(p_bwd)
    vals = {
        "y": y.detach().clone(),
        "dx": x_s.grad.detach().clone(),
        "dp": p_s.grad.detach().clone(),
        "dw1": experts_sac.gate_and_up_projs.grad.detach().clone(),
        "dw2": experts_sac.down_projs.grad.detach().clone(),
    }
    experts_sac.zero_grad()
    return decisions, summary["gm1_nn"], summary["gm1_nt"], vals


mate_dec, mate_rec_nn, mate_dgrad_nt, mate_sac_vals = _measure_sac()
assert mate_dec == ["MUST_SAVE", "PREFER_RECOMPUTE"], mate_dec
assert mate_rec_nn == 1 and mate_dgrad_nt == 2, (mate_rec_nn, mate_dgrad_nt)

# Negative control: removing our op from _SELECTIVE_AC_MATMUL_OPS doubles recompute to 2.
saved_sac_set = ac_mod._SELECTIVE_AC_MATMUL_OPS
ac_mod._SELECTIVE_AC_MATMUL_OPS = saved_sac_set - frozenset(
    (grouped_gemm.selective_ac_fwd_op(),)
)
try:
    neg_dec, neg_rec_nn, neg_dgrad_nt, _ = _measure_sac()
finally:
    ac_mod._SELECTIVE_AC_MATMUL_OPS = saved_sac_set
assert neg_dec == ["PREFER_RECOMPUTE", "PREFER_RECOMPUTE"], neg_dec
assert neg_rec_nn == 2 and neg_dgrad_nt == 2, (neg_rec_nn, neg_dgrad_nt)

# 5) Normal mixed routing (active + masked/non-local tail) through moe_permute_zerosync + MATE:
#    verify zero-D2H forward/dgrad and exact numerical parity vs zerosync + native torch._grouped_mm.
mask_mixed = torch.ones(32, device=device, dtype=torch.bool)
mask_mixed[::4] = False
idx_mixed = torch.tensor(
    [[0, 1], [2, 3], [0, 3], [1, 2]] * 8, device=device, dtype=torch.long
)
experts_sac.zero_grad()
x_zm = x_exp.detach().clone().requires_grad_(True)
p_zm = probs_exp.detach().clone().requires_grad_(True)
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.MUSA], record_shapes=True
) as p_zm_fwd:
    y_zm = experts_sac(x_zm, mask_mixed, p_zm, idx_mixed)
torch.musa.synchronize()
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.MUSA], record_shapes=True
) as p_zm_bwd:
    y_zm.backward(dy_sac)
torch.musa.synchronize()
zm_fwd_phases = _summarize_grouped_mm_phases(p_zm_fwd)
zm_bwd_phases = _summarize_grouped_mm_phases(p_zm_bwd)
assert zm_fwd_phases["forward"] == {
    "calls": 2,
    "gm1_nn": 2,
    "gm1_nt": 0,
    "fallback": 0,
    "wgrad_tn": 0,
    "d2h": 0,
}, zm_fwd_phases
assert zm_bwd_phases["dgrad"] == {
    "calls": 2,
    "gm1_nn": 0,
    "gm1_nt": 2,
    "fallback": 0,
    "wgrad_tn": 0,
    "d2h": 0,
}, zm_bwd_phases
assert zm_bwd_phases["wgrad"]["calls"] == 2 and zm_bwd_phases["wgrad"]["wgrad_tn"] >= 2, zm_bwd_phases
mate_zm_vals = {
    "y": y_zm.detach().clone(),
    "dx": x_zm.grad.detach().clone(),
    "dp": p_zm.grad.detach().clone(),
    "dw1": experts_sac.gate_and_up_projs.grad.detach().clone(),
    "dw2": experts_sac.down_projs.grad.detach().clone(),
}
experts_sac.zero_grad()
x_zn = x_exp.detach().clone().requires_grad_(True)
p_zn = probs_exp.detach().clone().requires_grad_(True)
mate_gmm_saved = torch._grouped_mm
torch._grouped_mm = native_gmm
try:
    y_zn = experts_sac(x_zn, mask_mixed, p_zn, idx_mixed)
    y_zn.backward(dy_sac)
finally:
    torch._grouped_mm = mate_gmm_saved
ref_zm_vals = {
    "y": y_zn.detach().clone(),
    "dx": x_zn.grad.detach().clone(),
    "dp": p_zn.grad.detach().clone(),
    "dw1": experts_sac.gate_and_up_projs.grad.detach().clone(),
    "dw2": experts_sac.down_projs.grad.detach().clone(),
}
for key in mate_zm_vals:
    assert torch.equal(mate_zm_vals[key], ref_zm_vals[key]), ("zerosync_mixed", key)

# 5b) Extreme / inf invalid tail rows through moe_permute_zerosync + MATE (zero NaNs, parity with native).
idx_zbad = torch.tensor(
    [[0, 1], [4, 5], [0, 3], [1, 2]] * 8, device=device, dtype=torch.long
)
x_zbad_base = x_exp.detach().clone()
x_zbad_base[::4] = 1e38
x_zbad_base[1::4] = float("inf")
p_zbad_base = probs_exp.detach().clone()
p_zbad_base[::4] = float("inf")
p_zbad_base[1::4] = float("nan")
dy_zbad = dy_sac.detach().clone()
dy_zbad[::4] = float("inf")
dy_zbad[1::4] = float("inf")
with torch.no_grad():
    saved_w1 = experts_sac.gate_and_up_projs.detach().clone()
    experts_sac.gate_and_up_projs.mul_(100.0)
try:
    experts_sac.zero_grad()
    x_zbm = x_zbad_base.clone().requires_grad_(True)
    p_zbm = p_zbad_base.clone().requires_grad_(True)
    y_zbm = experts_sac(x_zbm, mask_mixed, p_zbm, idx_zbad)
    y_zbm.backward(dy_zbad)
    mate_zbad = {
        "y": y_zbm.detach().clone(),
        "dx": x_zbm.grad.detach().clone(),
        "dp": p_zbm.grad.detach().clone(),
        "dw1": experts_sac.gate_and_up_projs.grad.detach().clone(),
        "dw2": experts_sac.down_projs.grad.detach().clone(),
    }
    experts_sac.zero_grad()
    x_zbn = x_zbad_base.clone().requires_grad_(True)
    p_zbn = p_zbad_base.clone().requires_grad_(True)
    torch._grouped_mm = native_gmm
    try:
        y_zbn = experts_sac(x_zbn, mask_mixed, p_zbn, idx_zbad)
        y_zbn.backward(dy_zbad)
    finally:
        torch._grouped_mm = mate_gmm_saved
    ref_zbad = {
        "y": y_zbn.detach().clone(),
        "dx": x_zbn.grad.detach().clone(),
        "dp": p_zbn.grad.detach().clone(),
        "dw1": experts_sac.gate_and_up_projs.grad.detach().clone(),
        "dw2": experts_sac.down_projs.grad.detach().clone(),
    }
    for key in mate_zbad:
        assert torch.isfinite(mate_zbad[key]).all(), ("zerosync_bad_mate", key)
        assert torch.equal(mate_zbad[key], ref_zbad[key]), ("zerosync_bad_parity", key)
finally:
    with torch.no_grad():
        experts_sac.gate_and_up_projs.copy_(saved_w1)

# Native reference after uninstall matches MATE save/recompute counts and numerics identically.
tma.uninstall()
nat_dec, nat_rec_nn, nat_dgrad_nt, nat_sac_vals = _measure_sac()
assert nat_dec == mate_dec, (nat_dec, mate_dec)
assert (nat_rec_nn, nat_dgrad_nt) == (mate_rec_nn, mate_dgrad_nt)
for key in mate_sac_vals:
    assert torch.equal(mate_sac_vals[key], nat_sac_vals[key]), ("sac", key)
"""


@pytest.mark.musa
def test_musa_selective_ac_lora_bias_and_mupti_audit(tmp_path):
    _run_musa_mate_subprocess(tmp_path, _MUSA_SAC_LORA_BIAS_MUPTI_SCRIPT)


_MUSA_BACKWARD_GUARDS_FUNC_HIGHER_ORDER_SCRIPT = """
import gc
import weakref
import torch

try:
    import torch_musa  # noqa: F401
except ImportError:
    raise SystemExit(77)

if not hasattr(torch, "musa") or not torch.musa.is_available():
    raise SystemExit(77)

if tuple(torch.musa.get_device_capability(0)) < (3, 1):
    raise SystemExit(77)

from training_musa_adaptor.ops import grouped_gemm
if not grouped_gemm.mate_mubin_gemm_ready():
    raise SystemExit(77)

import training_musa_adaptor as tma
from training_musa_adaptor.patches import automodel
from training_musa_adaptor.patches.automodel import grouped_gemm_mate

native_gmm = torch._grouped_mm
automodel.install(
    external_patches=grouped_gemm_mate.PATCHES,
    patch_suites={p.id: "automodel" for p in grouped_gemm_mate.PATCHES},
)
grouped_gemm_mate.require_mate_patches()

device = torch.device("musa")
gen = torch.Generator(device="cpu").manual_seed(131)
x0 = torch.randn((24, 64), generator=gen, dtype=torch.float32).to(
    device=device, dtype=torch.bfloat16
)
w0 = (torch.randn((4, 64, 128), generator=gen, dtype=torch.float32) * 0.02).to(
    device=device, dtype=torch.bfloat16
)
c0 = torch.randn((24, 128), generator=gen, dtype=torch.float32).to(
    device=device, dtype=torch.bfloat16
)
offs = torch.tensor([6, 6, 18, 24], device=device, dtype=torch.int32)

# 1) Misaligned grad_out (both contiguous and transposed, ptr % 16 == 2):
#    must NOT invoke MATE dgrad kernel and must match native 16B alignment error.
raw_contig = torch.ones((24 * 128 + 1,), device=device, dtype=torch.bfloat16)
grad_mis_contig = raw_contig[1:].view(24, 128)
assert grad_mis_contig.is_contiguous() and grad_mis_contig.data_ptr() % 16 == 2

raw_trans = torch.ones((128 * 24 + 1,), device=device, dtype=torch.bfloat16)
grad_mis_trans = raw_trans[1:].view(128, 24).transpose(0, 1)
assert not grad_mis_trans.is_contiguous() and grad_mis_trans.data_ptr() % 16 == 2

for bad_grad in (grad_mis_contig, grad_mis_trans):
    for wreq in (True, False):
        xn = x0.clone().requires_grad_(True)
        wn = w0.clone().requires_grad_(wreq)
        try:
            native_gmm(xn, wn, offs=offs).backward(bad_grad)
        except RuntimeError as exc:
            assert "16 bytes" in str(exc), str(exc)
        else:
            raise AssertionError("native accepted misaligned grad_out")

        xm = x0.clone().requires_grad_(True)
        wm = w0.clone().requires_grad_(wreq)
        try:
            ym = torch._grouped_mm(xm, wm, offs=offs)
            assert "grouped_mm_mate_fwd" in type(ym.grad_fn).__name__
            ym.backward(bad_grad)
        except RuntimeError as exc:
            assert "16 bytes" in str(exc), str(exc)
            assert "MUSA_ERROR_INVALID_VALUE" not in str(exc), str(exc)
        else:
            raise AssertionError("MATE accepted misaligned grad_out")

# Aligned contiguous and aligned transposed grad_out match native bitwise.
grad_aligned_trans = (
    torch.randn((128, 24), generator=gen, dtype=torch.float32)
    .to(device=device, dtype=torch.bfloat16)
    .transpose(0, 1)
)
assert not grad_aligned_trans.is_contiguous() and grad_aligned_trans.data_ptr() % 16 == 0
for ok_grad in (c0, grad_aligned_trans):
    xn = x0.clone().requires_grad_(True)
    wn = w0.clone().requires_grad_(True)
    yn = native_gmm(xn, wn, offs=offs)
    yn.backward(ok_grad)

    xm = x0.clone().requires_grad_(True)
    wm = w0.clone().requires_grad_(True)
    ym = torch._grouped_mm(xm, wm, offs=offs)
    assert "grouped_mm_mate_fwd" in type(ym.grad_fn).__name__
    ym.backward(ok_grad)
    assert torch.equal(ym, yn)
    assert torch.equal(xm.grad, xn.grad)
    assert torch.equal(wm.grad, wn.grad)

# 2) Conditional save_for_backward: frozen W allows inplace mutation of X & frees
#    intermediate activation immediately; frozen X allows inplace mutation of W.
xn = x0.clone().requires_grad_(True)
wn = w0.clone().requires_grad_(False)
yn = native_gmm(xn, wn, offs=offs)
with torch.no_grad():
    xn.add_(1.0)
yn.backward(c0)

xm = x0.clone().requires_grad_(True)
wm = w0.clone().requires_grad_(False)
ym = torch._grouped_mm(xm, wm, offs=offs)
with torch.no_grad():
    xm.add_(1.0)
ym.backward(c0)
assert torch.equal(xm.grad, xn.grad)

xn2 = x0.clone().requires_grad_(False)
wn2 = w0.clone().requires_grad_(True)
yn2 = native_gmm(xn2, wn2, offs=offs)
with torch.no_grad():
    wn2.add_(1.0)
yn2.backward(c0)

xm2 = x0.clone().requires_grad_(False)
wm2 = w0.clone().requires_grad_(True)
ym2 = torch._grouped_mm(xm2, wm2, offs=offs)
with torch.no_grad():
    wm2.add_(1.0)
ym2.backward(c0)
assert torch.equal(wm2.grad, wn2.grad)

# Intermediate activation lifetime proof: frozen W must not retain intermediate h.
leaf = x0.clone().requires_grad_(True)
w_frozen = w0.clone().requires_grad_(False)
h = leaf + 1.0
ref_h = weakref.ref(h)
y_life = torch._grouped_mm(h, w_frozen, offs=offs)
del h
gc.collect()
assert ref_h() is None, "frozen-weight grouped_mm retained unnecessary input activation"
y_life.backward(c0)
assert leaf.grad is not None and torch.isfinite(leaf.grad).all().item()

# Empty-row frozen-W / frozen-X paths need no saved tensors.
x_empty = torch.empty((0, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
w_empty_frozen = w0.clone().requires_grad_(False)
y_empty = torch._grouped_mm(x_empty, w_empty_frozen, offs=torch.zeros(4, device=device, dtype=torch.int32))
y_empty.backward(torch.empty((0, 128), device=device, dtype=torch.bfloat16))
assert x_empty.grad.shape == (0, 64)
assert w_empty_frozen.grad is None

# 3) torch.func.grad / vmap / jvp parity with native on Torch-MUSA 2.13.
gx_n, gw_n = torch.func.grad(
    lambda a, b: (native_gmm(a, b, offs=offs) * c0).sum(), argnums=(0, 1)
)(x0, w0)
gx_m, gw_m = torch.func.grad(
    lambda a, b: (torch._grouped_mm(a, b, offs=offs) * c0).sum(), argnums=(0, 1)
)(x0, w0)
assert torch.equal(gx_m, gx_n)
assert torch.equal(gw_m, gw_n)

xb = x0.unsqueeze(0).expand(2, -1, -1).contiguous()
vo_n = torch.func.vmap(lambda a: native_gmm(a, w0, offs=offs))(xb)
vo_m = torch.func.vmap(lambda a: torch._grouped_mm(a, w0, offs=offs))(xb)
assert torch.equal(vo_m, vo_n)

for fn in (native_gmm, torch._grouped_mm):
    try:
        torch.func.jvp(
            lambda a, b: fn(a, b, offs=offs),
            (x0, w0),
            (torch.ones_like(x0), torch.ones_like(w0)),
        )
    except NotImplementedError:
        pass
    else:
        raise AssertionError("expected native NotImplementedError for forward AD jvp")

# 4) Higher-order autograd (create_graph=True) parity with native.
g_dx = torch.randn((24, 64), generator=gen, dtype=torch.float32).to(
    device=device, dtype=torch.bfloat16
)
g_dw = torch.randn((4, 64, 128), generator=gen, dtype=torch.float32).to(
    device=device, dtype=torch.bfloat16
)

xn = x0.clone().requires_grad_(True)
wn = w0.clone().requires_grad_(True)
yn = native_gmm(xn, wn, offs=offs)
dx_n = torch.autograd.grad(yn, xn, grad_outputs=c0, create_graph=True)[0]
d2w_n = torch.autograd.grad(dx_n, wn, grad_outputs=g_dx)[0]

xm = x0.clone().requires_grad_(True)
wm = w0.clone().requires_grad_(True)
ym = torch._grouped_mm(xm, wm, offs=offs)
assert "grouped_mm_mate_fwd" in type(ym.grad_fn).__name__
dx_m = torch.autograd.grad(ym, xm, grad_outputs=c0, create_graph=True)[0]
d2w_m = torch.autograd.grad(dx_m, wm, grad_outputs=g_dx)[0]
assert torch.equal(d2w_m, d2w_n)

xn = x0.clone().requires_grad_(True)
wn = w0.clone().requires_grad_(True)
yn = native_gmm(xn, wn, offs=offs)
dw_n = torch.autograd.grad(yn, wn, grad_outputs=c0, create_graph=True)[0]
d2x_n = torch.autograd.grad(dw_n, xn, grad_outputs=g_dw)[0]

xm = x0.clone().requires_grad_(True)
wm = w0.clone().requires_grad_(True)
ym = torch._grouped_mm(xm, wm, offs=offs)
dw_m = torch.autograd.grad(ym, wm, grad_outputs=c0, create_graph=True)[0]
d2x_m = torch.autograd.grad(dw_m, xm, grad_outputs=g_dw)[0]
assert torch.equal(d2x_m, d2x_n)

# Empty-row (M=0) higher-order autograd (create_graph=True) parity with native.
x_e0 = torch.empty((0, 64), device=device, dtype=torch.bfloat16)
c_e0 = torch.empty((0, 128), device=device, dtype=torch.bfloat16)
offs_e0 = torch.zeros((4,), device=device, dtype=torch.int32)
g_dx_e0 = torch.empty((0, 64), device=device, dtype=torch.bfloat16)

xn = x_e0.clone().requires_grad_(True)
wn = w0.clone().requires_grad_(True)
yn = native_gmm(xn, wn, offs=offs_e0)
dx_en = torch.autograd.grad(yn, xn, grad_outputs=c_e0, create_graph=True)[0]
d2w_en = torch.autograd.grad(dx_en, wn, grad_outputs=g_dx_e0)[0]

xm = x_e0.clone().requires_grad_(True)
wm = w0.clone().requires_grad_(True)
ym = torch._grouped_mm(xm, wm, offs=offs_e0)
assert "grouped_mm_mate_fwd" in type(ym.grad_fn).__name__
dx_em = torch.autograd.grad(ym, xm, grad_outputs=c_e0, create_graph=True)[0]
d2w_em = torch.autograd.grad(dx_em, wm, grad_outputs=g_dx_e0)[0]
assert torch.equal(d2w_em, d2w_en)
assert torch.equal(d2w_em, torch.zeros_like(w0))

xn = x_e0.clone().requires_grad_(True)
wn = w0.clone().requires_grad_(True)
yn = native_gmm(xn, wn, offs=offs_e0)
dw_en = torch.autograd.grad(yn, wn, grad_outputs=c_e0, create_graph=True)[0]
d2x_en = torch.autograd.grad(dw_en, xn, grad_outputs=g_dw)[0]

xm = x_e0.clone().requires_grad_(True)
wm = w0.clone().requires_grad_(True)
ym = torch._grouped_mm(xm, wm, offs=offs_e0)
dw_em = torch.autograd.grad(ym, wm, grad_outputs=c_e0, create_graph=True)[0]
d2x_em = torch.autograd.grad(dw_em, xm, grad_outputs=g_dw)[0]
assert torch.equal(d2x_em, d2x_en)
assert d2x_em.shape == (0, 64)

# 5) Minimal real GroupedExperts step (use_torch_mm=True) hitting MATE + optimizer update.
from nemo_automodel.components.models.common.utils import BackendConfig
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.experts import GroupedExperts

moe_cfg = MoEConfig(
    dim=64,
    inter_dim=128,
    moe_inter_dim=128,
    n_routed_experts=4,
    n_shared_experts=0,
    n_activated_experts=2,
    n_expert_groups=1,
    n_limited_groups=1,
    train_gate=True,
    gate_bias_update_factor=0.0,
    score_func="softmax",
    route_scale=1.0,
    aux_loss_coeff=0.0,
    norm_topk_prob=False,
    expert_bias=False,
    router_bias=False,
    expert_activation="swiglu",
    dtype=torch.bfloat16,
)
experts = GroupedExperts(moe_cfg, BackendConfig(experts="torch_mm", dispatcher="torch")).to(
    device=device, dtype=torch.bfloat16
)
assert experts.use_torch_mm is True
opt = torch.optim.SGD(experts.parameters(), lr=0.01)
x_step = torch.randn((16, 64), generator=gen, dtype=torch.float32).to(
    device=device, dtype=torch.bfloat16
).requires_grad_(True)
mask_step = torch.ones((16,), device=device, dtype=torch.bool)
probs_step = torch.full((16, 2), 0.5, device=device, dtype=torch.float32, requires_grad=True)
idx_step = torch.tensor([[i % 4, (i + 1) % 4] for i in range(16)], device=device, dtype=torch.long)

seen_mate_fwd = 0
orig_fwd_op = torch.ops.tma_automodel.grouped_mm_mate_fwd
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
    y_step = experts(x_step, mask_step, probs_step, idx_step)
    y_step.backward(torch.ones_like(y_step))
    opt.step()
for evt in prof.key_averages():
    if "grouped_mm_mate_fwd" in evt.key:
        seen_mate_fwd += evt.count
assert seen_mate_fwd >= 2, f"expected GroupedExperts to hit MATE fwd, saw {seen_mate_fwd}"
tma.uninstall()
"""


@pytest.mark.musa
def test_musa_dgrad_alignment_frozen_inplace_torch_func_and_higher_order(tmp_path):
    _run_musa_mate_subprocess(tmp_path, _MUSA_BACKWARD_GUARDS_FUNC_HIGHER_ORDER_SCRIPT)


_MUSA_LOW_CAPABILITY_FALLBACK_SCRIPT = """
import torch

try:
    import torch_musa  # noqa: F401
except ImportError:
    raise SystemExit(77)

if not hasattr(torch, "musa") or not torch.musa.is_available():
    raise SystemExit(77)

from training_musa_adaptor.ops import grouped_gemm
if not grouped_gemm.mate_mubin_gemm_ready():
    raise SystemExit(77)

import training_musa_adaptor as tma
from training_musa_adaptor.patches import automodel
from training_musa_adaptor.patches.automodel import grouped_gemm_mate

native_gmm = torch._grouped_mm
automodel.install(
    external_patches=grouped_gemm_mate.PATCHES,
    patch_suites={p.id: "automodel" for p in grouped_gemm_mate.PATCHES},
)
grouped_gemm_mate.require_mate_patches()

# If running on actual pre-MP31 hardware, exercise it directly; on MP31+ hardware,
# simulate an MP22 device capability report to verify the runtime fallback contract.
orig_cap = torch.musa.get_device_capability
if tuple(orig_cap(0)) >= (3, 1):
    torch.musa.get_device_capability = lambda idx=0: (2, 2)
    grouped_gemm.clear_device_capability_cache()

try:
    device = torch.device("musa")
    gen = torch.Generator(device="cpu").manual_seed(173)
    x = torch.randn((24, 64), generator=gen, dtype=torch.float32).to(
        device=device, dtype=torch.bfloat16
    )
    w = (torch.randn((4, 64, 128), generator=gen, dtype=torch.float32) * 0.02).to(
        device=device, dtype=torch.bfloat16
    )
    dy = torch.randn((24, 128), generator=gen, dtype=torch.float32).to(
        device=device, dtype=torch.bfloat16
    )
    offs = torch.tensor([6, 12, 18, 24], device=device, dtype=torch.int32)

    xn = x.clone().requires_grad_(True)
    wn = w.clone().requires_grad_(True)
    yn = native_gmm(xn, wn, offs=offs)
    yn.backward(dy)

    xm = x.clone().requires_grad_(True)
    wm = w.clone().requires_grad_(True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        ym = torch._grouped_mm(xm, wm, offs=offs)
        assert "grouped_mm_mate" not in type(ym.grad_fn).__name__, type(ym.grad_fn).__name__
        ym.backward(dy)
    mate_hits = sum(
        evt.count for evt in prof.key_averages() if "grouped_mm_mate" in evt.key
    )
    assert mate_hits == 0, f"pre-MP31 device unexpectedly hit MATE op: {mate_hits}"
    assert torch.equal(ym, yn)
    assert torch.equal(xm.grad, xn.grad)
    assert torch.equal(wm.grad, wn.grad)
finally:
    torch.musa.get_device_capability = orig_cap
    grouped_gemm.clear_device_capability_cache()
    tma.uninstall()
"""


@pytest.mark.musa
def test_musa_low_capability_device_falls_back_to_native(tmp_path):
    _run_musa_mate_subprocess(tmp_path, _MUSA_LOW_CAPABILITY_FALLBACK_SCRIPT)
