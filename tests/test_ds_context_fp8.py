"""Release boundaries of the extended-context and delayed FP8 repairs."""

import pytest

from training_musa_adaptor._engine import compat
from training_musa_adaptor.patches import PATCHES


@pytest.mark.parametrize(
    "patch_id,package,low,high",
    [
        ("transformers.moe.grouped-mm-alignment", "transformers", "5.16", "5.20"),
        ("deepspeed.comm.mccl-local-rank-binding", "deepspeed", "0.19.7", "0.21"),
        ("deepspeed.zero3.ulysses-fetch-stream", "deepspeed", "0.19.3", "0.21"),
        ("deepspeed.fp16.fused-adam-initial-state", "deepspeed", "0.19.8", "0.21"),
        ("deepspeed.fp16.fused-adam-backward-scale", "deepspeed", "0.19.8", "0.21"),
        *[
            ("transformer_engine.fp8." + name, "transformer-engine", "2.20", "2.21")
            for name in (
                "delayed-support",
                "delayed-autocast",
                "tensorwise-quantize",
                "tensorwise-bias-gradient",
                "tensorwise-gemm-input",
            )
        ],
    ],
)
def test_gate(monkeypatch, patch_id, package, low, high):
    patch = next(p for p in PATCHES if p.id == patch_id)
    includes_vendor_gate = package in (
        "transformer-engine",
        "transformers",
    ) or patch_id in (
        "deepspeed.comm.mccl-local-rank-binding",
        "deepspeed.zero3.ulysses-fetch-stream",
    )
    cases = [
        (low + "rc1", "2.13", [package]),
        (low + "+local", "2.13.0.post1", []),
        (high, "2.13", [package]),
        (low, "2.14", ["torch-musa"] if includes_vendor_gate else []),
        (low, "2.13rc1", ["torch-musa"] if includes_vendor_gate else []),
    ]
    if package == "deepspeed":
        cases.append(("0.20.3+vendor", "2.13.0.post1", []))
    for version, vendor, rejected in cases:
        versions = {package: version, "torch-musa": vendor}
        monkeypatch.setattr(
            compat,
            "distribution_version",
            lambda name, versions=versions: versions[name.replace("_", "-")],
        )
        reasons = []
        for gate in patch.version_gates:
            blocked, reason = compat.check_version_gate(gate)
            if blocked:
                assert "does not match" in reason
                reasons.append(reason.split()[0].replace("_", "-"))
        assert reasons == rejected


def test_delayed_fp8_selection_depends_on_loaded_provider(stub_module):
    from types import SimpleNamespace

    from training_musa_adaptor.patches.transformer_engine import (
        delayed_scaling as patches,
    )

    core = SimpleNamespace()
    stub_module("torch", musa=object(), _C=SimpleNamespace(_has_cuda=False))
    stub_module("transformer_engine", common=SimpleNamespace(_TE_LIB_CTYPES=core))

    def cpu_capability():
        return False, "native capability"

    assert patches.replace_support(cpu_capability) is None
    core.nvte_grouped_mudnn_gemm = lambda: None
    assert patches.replace_support(cpu_capability)() == (False, "native capability")
    assert patches.replace_support(lambda device: True) is None


def test_unrelated_tensorwise_recipe_keeps_native_reason(monkeypatch):
    from threading import Thread
    from unittest.mock import Mock

    from training_musa_adaptor.patches.transformer_engine import (
        delayed_scaling as patches,
    )

    monkeypatch.setattr(patches, "_matches", lambda *args: True)
    native = Mock(return_value=(False, "native reason"))
    check = patches.replace_support(native)
    assert check() == (False, "native reason")
    results = []
    token = patches._entering.set(True)
    try:
        assert check() == (True, "")
        thread = Thread(target=lambda: results.append(check()))
        thread.start()
        thread.join()
    finally:
        patches._entering.reset(token)
    assert results == [(False, "native reason")]


def test_autocast_exception_restores_recipe_scope(monkeypatch):
    import sys
    from types import SimpleNamespace

    from training_musa_adaptor.patches.transformer_engine import (
        delayed_scaling as patches,
    )

    class DelayedScaling:
        fp8_format = "HYBRID"
        fp8_dpa = False
        fp8_mha = False
        backward_override = None

    monkeypatch.setattr(patches, "_matches", lambda *args: True)
    monkeypatch.setattr(patches, "_verified_device", lambda index: True)
    monkeypatch.setitem(
        sys.modules,
        "transformer_engine.common.recipe",
        SimpleNamespace(
            DelayedScaling=DelayedScaling,
            Format=SimpleNamespace(HYBRID="HYBRID", E4M3="E4M3"),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            compiler=SimpleNamespace(is_compiling=lambda: False),
            musa=SimpleNamespace(
                is_available=lambda: True,
                current_device=lambda: 0,
                is_current_stream_capturing=lambda: False,
            ),
        ),
    )
    check = patches.replace_support(lambda: (False, "native"))
    ctx = SimpleNamespace(_recipe=DelayedScaling(), _enabled=True, _graph=False)
    observed = []

    def native_enter(self):
        observed.append(check())
        if not self._graph:
            nested = SimpleNamespace(**vars(self))
            nested._graph = True
            enter(nested)
            assert check() == (True, "")
            raise RuntimeError("native error")

    enter = patches.replace_autocast_enter(native_enter)
    with pytest.raises(RuntimeError, match="native error"):
        enter(ctx)
    assert observed == [(True, ""), (False, "native")]
    assert check() == (False, "native")


def test_mccl_binding_preserves_native_paths_and_init_errors(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from training_musa_adaptor.patches import deepspeed as patches

    running = False
    calls = []

    def init_process_group(
        backend, *, timeout, init_method, rank, world_size, device_id
    ):
        calls.append((backend, timeout, init_method, rank, world_size, device_id))
        raise RuntimeError("MCCL initialization failed")

    dist = SimpleNamespace(
        init_process_group=init_process_group, is_initialized=lambda: running
    )
    accelerator = SimpleNamespace(device_name=lambda: "musa")
    modules = {
        "torch": SimpleNamespace(
            musa=object(),
            _C=SimpleNamespace(),
            distributed=dist,
            device=lambda kind, index: (kind, index),
        ),
        "deepspeed.accelerator": SimpleNamespace(get_accelerator=lambda: accelerator),
        "deepspeed.comm.torch": SimpleNamespace(known_world_size=lambda size: size),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    native = Mock(return_value="native result")
    assert patches.replace_mccl_local_binding(lambda self, backend: None) is None

    def setup(self, backend, timeout, init_method, rank, world_size):
        return native(self, backend, timeout, init_method, rank, world_size)

    wrapper = patches.replace_mccl_local_binding(setup)
    monkeypatch.setenv("LOCAL_RANK", "1")
    for backend, size, ready, kind in (
        ("gloo", 4, False, "musa"),
        ("nccl", 1, False, "musa"),
        ("mccl", None, False, "musa"),
        ("mccl", 4, True, "musa"),
        ("nccl", 4, False, "cuda"),
    ):
        running = ready
        accelerator.device_name = Mock(return_value=kind)
        args = (object(), backend, 12, "env://", 3, size)
        assert wrapper(*args) == "native result"
        native.assert_called_with(*args)
    assert not calls
    native.reset_mock()
    accelerator.device_name = lambda: "musa"
    with pytest.raises(RuntimeError, match="MCCL initialization failed"):
        wrapper(object(), "mccl", 12, "env://", 3, 4)
    assert calls == [("mccl", 12, "env://", 3, 4, ("musa", 1))]
    native.assert_not_called()


@pytest.mark.musa
@pytest.mark.integration
def test_fp8_resume_in_fresh_workers(tmp_path):
    import os
    import subprocess
    import sys
    from importlib import metadata
    from pathlib import Path

    if os.environ.get("TMA_RUN_INTEGRATION") != "1":
        pytest.skip("two-rank delayed FP8 integration")
    try:
        te = metadata.version("transformer-engine")
        metadata.version("torch-musa")
        metadata.version("deepspeed")
    except metadata.PackageNotFoundError as exc:
        pytest.skip(f"missing integration dependency {exc}")
    from packaging.specifiers import SpecifierSet

    if te not in SpecifierSet(">=2.20,<2.21"):
        pytest.skip("requires TE 2.20")
    script = Path(__file__).with_name("deepspeed_delayed_fp8_smoke.py")
    env = dict(
        os.environ,
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="1",
        TORCH_DEVICE_BACKEND_AUTOLOAD="1",
    )
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(script.resolve().parents[1] / "src"), env.get("PYTHONPATH")))
    )
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch,torch_musa; raise SystemExit(0 if torch.musa.device_count()>=2 and all('S5000' in torch.musa.get_device_name(i).split() for i in (0,1)) else 77)",
        ],
        env=env,
        timeout=60,
    )
    if probe.returncode == 77:
        pytest.skip("two visible S5000 devices required")
    probe.check_returncode()
    for phase in ("save", "resume"):
        if phase == "resume":
            # TE's legacy delayed-scaling state is pickled. Only opt in for
            # the checkpoint these test workers just generated in tmp_path.
            env["NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE"] = "1"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=2",
                str(script),
                phase,
                str(tmp_path),
            ],
            env=env,
            cwd=tmp_path,
            timeout=180,
            check=True,
        )
