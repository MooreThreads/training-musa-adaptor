"""Offline AutoModel source and import-boundary contracts."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from training_musa_adaptor.backends import automodel_support as _source


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "unpacked_distribution"
    package = root / "nemo_automodel"
    package.mkdir(parents=True)
    origin = package / "__init__.py"
    origin.write_text("def example(): return 7\n")
    return root, origin


def run_process(root, code, *, cwd=None):
    environment = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="0",
        PYTHONPATH=os.pathsep.join(
            [str(root), str(Path(__file__).resolve().parents[1] / "src")]
        ),
    )
    return subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=environment,
        cwd=root if cwd is None else cwd,
        capture_output=True,
        text=True,
    )


def test_fresh_root_and_target(checkout):
    root, _ = checkout
    code = """
import importlib.util, sys
import training_musa_adaptor as tma
from training_musa_adaptor._engine import Engine, HookPatch
from training_musa_adaptor.backends import automodel_support as s
assert not any(name in sys.modules for name in ('torch', 'torch_musa', 'torchada', 'nemo_automodel'))
def verify():
    assert 'example' not in vars(sys.modules['nemo_automodel'])
    s.activate(s.at_root_boundary())
engine = Engine()
engine.register([HookPatch(id='test.root', trigger='nemo_automodel', run=verify, undo=s.clear)])
engine.install()
importlib.util.find_spec('nemo_automodel')
assert not s.owns_device()
import nemo_automodel
assert 'automodel_source' not in tma.report()
assert s.require_target(nemo_automodel.example, 'nemo_automodel:example')
try:
    s.require_target(verify, 'nemo_automodel:example')
except RuntimeError:
    pass
else:
    raise AssertionError('foreign target accepted')
engine.uninstall()
from unittest.mock import patch
import pytest
with patch.object(s, 'visible_musa', return_value=True), pytest.raises(RuntimeError, match='requires'):
    s.require_target(nemo_automodel.example, 'nemo_automodel:example')
assert not s.owns_device() and 'automodel_source' not in tma.report()
"""
    proc = run_process(root, code)
    assert proc.returncode == 0, proc.stderr


def test_source_contract_accepts_symlinked_checkout(checkout, tmp_path):
    real_root, _ = checkout
    linked_root = tmp_path / "linked_checkout"
    linked_root.symlink_to(real_root, target_is_directory=True)
    proc = run_process(
        linked_root,
        """
from pathlib import Path
from training_musa_adaptor._engine import Engine, HookPatch
from training_musa_adaptor.backends import automodel_support as s
def verify():
    s.activate(s.at_root_boundary())
engine = Engine()
engine.register([HookPatch(id='test.root', trigger='nemo_automodel', run=verify, undo=s.clear)])
engine.install()
import nemo_automodel
assert 'linked_checkout' in Path(nemo_automodel.__file__).parts
assert s.require_target(nemo_automodel.example, 'nemo_automodel:example')
engine.uninstall()
""",
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr


def test_explicit_selection_requires_root(checkout):
    root, _ = checkout
    (root / "selection.toml").write_text(
        '[patches]\nonly=["automodel.rng.seed.musa"]\n'
    )
    proc = run_process(
        root,
        'from training_musa_adaptor.patches import automodel; automodel.install("selection.toml")',
    )
    assert proc.returncode != 0 and _source.ROOT_HOOK in proc.stderr


def test_late_install_rejected(checkout):
    root, _ = checkout
    (root / "selection.toml").write_text('[patches]\nonly=["automodel"]\n')
    proc = run_process(
        root,
        'import nemo_automodel; from training_musa_adaptor.patches import automodel; automodel.install("selection.toml")',
    )
    assert proc.returncode and "fresh process" in proc.stderr


def test_foreign_submodule_rejected(checkout, monkeypatch):
    import importlib.util
    from types import ModuleType

    root, origin = checkout
    source = root
    spec = importlib.util.spec_from_file_location("nemo_automodel", origin)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "nemo_automodel", module)
    spec.loader.exec_module(module)
    _source.activate(source)
    try:
        mixed = ModuleType("nemo_automodel.foreign")
        mixed.__file__ = __file__
        monkeypatch.setitem(sys.modules, mixed.__name__, mixed)
        with pytest.raises(RuntimeError, match="origin"):
            _source.require_target(module.example, "nemo_automodel:example")
    finally:
        _source.clear()


def test_rejected_whitelist_leaves_no_watcher(checkout):
    root, _ = checkout
    (root / "selection.toml").write_text(
        '[patches]\nonly=["automodel.rng.seed.musa"]\n'
    )
    proc = run_process(
        root,
        """
import sys
import training_musa_adaptor as t
from training_musa_adaptor.patches import automodel
try:
    automodel.install("selection.toml")
except Exception as error:
    assert "automodel.import-boundary.device-compat" in str(error)
else:
    raise AssertionError("invalid selection accepted")
assert not t.is_applied()
assert t.report()['config'] == {'frozen': False}
assert not any(getattr(f, "__training_musa_adaptor_import_watcher__", False) for f in sys.meta_path)
""",
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("alias_first", [False, True])
def test_installed_models_alias(alias_first):
    import importlib.util

    spec = importlib.util.find_spec("nemo_automodel")
    if spec is None or not spec.origin:
        pytest.skip("requires the AutoModel package")
    root = Path(spec.origin).parents[1]
    proc = run_process(
        root,
        f"""
import importlib, sys
from types import ModuleType
from pathlib import Path
import nemo_automodel as nemo
from training_musa_adaptor._engine import Engine, HookPatch
from training_musa_adaptor.backends import automodel_support as s
s.activate(Path(nemo.__file__).resolve().parents[1])
def check():
    assert s.require_target(nemo.__getattr__, 'nemo_automodel:__getattr__')
engine = Engine()
canonical = 'nemo_automodel.components.models'
alias = 'nemo_automodel.models'
engine.register([HookPatch(id='test.nested', trigger=canonical, run=check)])
engine.install()
names = [alias, canonical] if {alias_first} else [canonical, alias]
assert importlib.import_module(names[0]) is importlib.import_module(names[1])
child = '.deepseek_v3'
assert importlib.import_module(alias+child) is importlib.import_module(canonical+child)
check()
for name, obj in ((alias, ModuleType(alias)), (alias+'.foreign', nemo), ('nemo_automodel.models_other', sys.modules[canonical])):
    old = sys.modules.get(name)
    sys.modules[name] = obj
    try:
        check()
    except RuntimeError as error:
        assert 'origin' in str(error)
    else:
        raise AssertionError('unexpected module accepted: ' + name)
    finally:
        if old is None:
            del sys.modules[name]
        else:
            sys.modules[name] = old
engine.uninstall()
""",
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("backend", ["missing", "invisible", "visible", "broken"])
def test_device_guard_on_non_git_package(tmp_path, backend):
    package = tmp_path / "nemo_automodel"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from pathlib import Path\nPath(__file__).with_name('executed').touch()\n"
        "def example(): return 7\n"
    )
    (tmp_path / "torch.py").write_text("")
    if backend != "missing":
        code = (
            "raise ImportError('failed to load native backend')"
            if backend == "broken"
            else f"import torch, types\ntorch.musa = types.SimpleNamespace(is_available=lambda: {backend == 'visible'})"
        )
        (tmp_path / "torch_musa.py").write_text(code)
    proc = run_process(
        tmp_path,
        f"""
import importlib.util, sys
from unittest.mock import patch
import os
os.environ.pop('TORCHADA_DISABLE_OP_OVERRIDE_multinomial', None)
from training_musa_adaptor._engine import Engine, HookPatch
from training_musa_adaptor.patches.automodel.platform import prepare_device
from training_musa_adaptor.backends import automodel_support as s
engine = Engine()
engine.register([HookPatch(id='test.device', trigger='nemo_automodel', run=prepare_device)])
engine.install()
find = importlib.util.find_spec
with patch.object(importlib.util, 'find_spec', side_effect=lambda n: None if {backend == 'missing'} and n == 'torch_musa' else find(n)):
    import nemo_automodel as m
    assert not s.require_target(m.example, 'nemo_automodel:example')
    assert m.example() == 7 and not s.owns_device() and 'torchada' not in sys.modules
""",
    )
    assert (package / "executed").exists() == (backend in ("missing", "invisible"))
    if backend in ("missing", "invisible"):
        assert proc.returncode == 0, proc.stderr
    else:
        expected = (
            "TORCHADA_DISABLE_OP_OVERRIDE_multinomial"
            if backend == "visible"
            else "failed to load native backend"
        )
        assert proc.returncode and expected in proc.stderr


def test_preflight_retry_and_external_lifecycle(checkout):
    root, _ = checkout
    source = r"""
from pathlib import Path
import sys
import training_musa_adaptor as t
from training_musa_adaptor.patches import automodel
import pytest
patch = t.AttrPatch(id='project.tune', target='job:limit', replace=lambda _: 5)
Path('job.py').write_text('limit = 2')
path = Path('selection.toml')
initial = t.report()
for batch, config in (([patch, patch], 'project.tune'), ([patch], 'missing.id'), ([patch], 'project.tune')):
    path.write_text('[patches]\nonly=["'+config+'"]\n')
    with pytest.raises((ValueError, t.ConfigError)):
        automodel.install(str(path), external_patches=batch)
    assert t.report() == initial
    assert not any(getattr(f, '__training_musa_adaptor_import_watcher__', False) for f in sys.meta_path)
path.write_text('[patches]\nonly=["automodel.import-boundary.device-compat","project"]\n')
automodel.install(str(path), external_patches=[patch], patch_suites={patch.id:'project'})
assert 'job' not in sys.modules
import job
assert job.limit==5 and t.is_applied(patch.id)
with pytest.raises(RuntimeError, match="fresh process"):
    automodel.install(str(path))
t.uninstall()
assert job.limit==2
with pytest.raises(RuntimeError, match="fresh process"):
    automodel.install(str(path))
"""
    proc = run_process(root, source)
    assert proc.returncode == 0, proc.stderr


def test_changed_call_contract_names_target():
    def initialize_distributed(backend, new_required_argument):
        pass

    initialize_distributed.__qualname__ = "initialize_distributed"
    with pytest.raises(RuntimeError, match="test.module:initialize_distributed"):
        _source._check_call(
            initialize_distributed, "test.module:initialize_distributed"
        )

    def valid_legacy(backend, timeout_minutes=1):
        pass

    valid_legacy.__qualname__ = "initialize_distributed"
    _source._check_call(valid_legacy, "test.module:initialize_distributed")

    def valid_with_kwonly(backend, timeout_minutes=1, *, legacy_nccl=False):
        pass

    valid_with_kwonly.__qualname__ = "initialize_distributed"
    _source._check_call(valid_with_kwonly, "test.module:initialize_distributed")

    def invalid_positional_legacy_nccl(backend, timeout_minutes=1, legacy_nccl=False):
        pass

    invalid_positional_legacy_nccl.__qualname__ = "initialize_distributed"
    with pytest.raises(RuntimeError, match="test.module:initialize_distributed"):
        _source._check_call(
            invalid_positional_legacy_nccl, "test.module:initialize_distributed"
        )


def test_external_generator_cannot_miss_root_boundary(checkout):
    root, _ = checkout
    code = """
import training_musa_adaptor as tma
from training_musa_adaptor.patches import automodel
import pytest
def declarations():
    import nemo_automodel
    yield tma.AttrPatch(id="project.tune", target="job:limit", replace=lambda original: 5)

before = tma.report()
with pytest.raises(RuntimeError, match="already imported"):
    automodel.install(external_patches=declarations())
assert tma.report() == before
"""
    proc = run_process(root, code)
    assert proc.returncode == 0, proc.stderr


def test_activation_failure_requires_fresh_process(checkout):
    root, _ = checkout
    path = root / "selection.toml"
    path.write_text(
        '[patches]\nonly=["automodel.import-boundary.device-compat","project.external"]\n'
    )
    proc = run_process(
        root,
        """
from unittest.mock import patch
import pytest
import training_musa_adaptor as tma
from training_musa_adaptor import activation
from training_musa_adaptor.patches import automodel
failure = ValueError("injected activation failure")
external = tma.AttrPatch(id="project.external", target="job:limit", replace=lambda _: 1)
with patch.object(activation, "install", side_effect=failure):
    with pytest.raises(RuntimeError, match="fresh process") as error:
        automodel.install("selection.toml", external_patches=[external])
assert error.value.__cause__ is failure
with pytest.raises(RuntimeError, match="fresh process"):
    automodel.install("selection.toml")
""",
    )
    assert proc.returncode == 0, proc.stderr
