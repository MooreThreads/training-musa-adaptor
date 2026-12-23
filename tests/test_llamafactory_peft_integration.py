"""Exercise both LF entry orders. Run as a module for strict acceptance."""

import json
import os
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import pytest
from packaging.specifiers import SpecifierSet
from packaging.version import Version

_ORDERS = ("lf-first", "torch-first")
_TRANSFORMERS = ("5.16.1", "5.17.0")
_EXPECTED = "TMA_LF_EXPECTED_TRANSFORMERS"


def _stack():
    """Read versions and module locations without importing the frameworks."""
    stack = {}
    for name in (
        "llamafactory",
        "transformers",
        "peft",
        "trl",
        "torch",
        "torch-musa",
        "training-musa-adaptor",
    ):
        release = version(name)
        spec = find_spec(name.replace("-", "_"))
        stack[name] = [release, spec.origin if spec else None]
    return stack


def _unsupported(stack, expected):
    versions = {name: info[0] for name, info in stack.items()}
    if expected is not None and versions["transformers"] != expected:
        return f"Expected transformers=={expected}, found {versions['transformers']}"
    if not (
        Version(versions["llamafactory"]).public == "0.9.5"
        and versions["peft"] == "0.21.0"
        and Version(versions["transformers"]).public in _TRANSFORMERS
        and Version(versions["trl"]).public == "0.29.1"
        and SpecifierSet(">=2.13,<2.14").contains(
            versions["torch-musa"], prereleases=True
        )
    ):
        return f"Unsupported LF / PEFT 0.21.0 test stack: {versions}"
    return None


@pytest.mark.musa
@pytest.mark.integration
@pytest.mark.parametrize("order", _ORDERS)
def test_lf_peft_021_entry(order, tmp_path):
    expected = os.environ.get(_EXPECTED)
    if expected is not None and expected not in _TRANSFORMERS:
        pytest.fail(f"{_EXPECTED} must be one of {_TRANSFORMERS}, got {expected!r}")
    unavailable = pytest.fail if expected is not None else pytest.skip
    if os.environ.get("TMA_RUN_INTEGRATION") != "1":
        unavailable("LF integration requires TMA_RUN_INTEGRATION=1 and a MUSA device")
    try:
        parent = _stack()
    except PackageNotFoundError as exc:
        unavailable(str(exc))

    # conftest disables backend discovery in the pytest process.
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="1")
    for key in ("DISABLE_VERSION_CHECK", "DS_ACCELERATOR", "USE_V1"):
        env.pop(key, None)
    result = tmp_path / "result.json"
    subprocess.run(
        [sys.executable, "-I", __file__, "--worker", order, str(result)],
        input=json.dumps(parent),
        text=True,
        env=env,
        check=True,
        timeout=180,
    )
    outcome = json.loads(result.read_text())
    if outcome["unsupported"] is not None:
        unavailable(outcome["unsupported"])
    assert outcome["passed"] == order


def _exercise(order):
    assert "torch" not in sys.modules and "llamafactory" not in sys.modules
    if order == "lf-first":
        from llamafactory.train.tuner import run_exp

    import torch

    assert torch.musa.is_available(), "requires a visible MUSA device"
    from llamafactory.extras import misc
    from transformers.utils.versions import require_version

    with pytest.raises(ImportError, match=r"peft>=0\.18\.0,<=0\.20\.0"):
        require_version("peft>=0.18.0,<=0.20.0")

    # In the LF-first case the trainer has already checked dependencies. Replay
    # that check to observe the binding without preloading torch on that path.
    assert misc.require_version is require_version
    with patch.object(misc, "require_version", wraps=require_version) as checked:
        if order == "lf-first":
            misc.check_dependencies()
        else:
            from llamafactory.train.tuner import run_exp

    assert callable(run_exp)
    requirements = [call.args[0] for call in checked.call_args_list]
    assert "peft==0.21.0" in requirements
    assert "datasets>=2.16.0,<=4.0.0" in requirements
    assert "accelerate>=1.3.0,<=1.15.0" in requirements
    with pytest.raises(ImportError, match=r"peft>=0\.22\.0"):
        misc.check_version("peft>=0.22.0", mandatory=True)

    import training_musa_adaptor as tma

    report = tma.report()
    assert report["detected_framework"] == "llamafactory"
    assert any(
        row["id"] == "llamafactory.version.transformers-5.16.1"
        and row["status"] == "applied"
        for row in report["patches"]
    )


def _worker(order, result):
    parent = json.load(sys.stdin)
    child = _stack()
    differences = [
        f"{name}: pytest={parent[name]}, worker={actual}"
        for name, actual in child.items()
        if parent[name] != actual
    ]
    if differences:
        raise RuntimeError("Dependency mismatch:\n" + "\n".join(differences))
    reason = _unsupported(child, os.environ.get(_EXPECTED))
    if reason is None:
        _exercise(order)
    Path(result).write_text(
        json.dumps({"unsupported": reason, "passed": order if reason is None else None})
    )


def _acceptance():
    """A zero pytest status alone also allows skips and partial selection."""
    if _EXPECTED not in os.environ:
        raise SystemExit(f"Set {_EXPECTED} to the target Transformers version")
    passed = set()

    class Results:
        def pytest_runtest_logreport(self, report):
            if report.when == "call" and report.passed:
                passed.add(report.nodeid.rsplit("::", 1)[-1])

    rc = pytest.main([__file__, "-q", *sys.argv[1:]], plugins=[Results()])
    if rc:
        raise SystemExit(rc)
    required = {f"test_lf_peft_021_entry[{order}]" for order in _ORDERS}
    if passed != required:
        raise SystemExit(f"Expected both LF entry orders to pass, got {sorted(passed)}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        _worker(*sys.argv[2:])
    else:
        _acceptance()
