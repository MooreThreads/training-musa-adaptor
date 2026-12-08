# 契约要点: 版本比较使用 packaging SpecifierSet (prereleases=True 显式): rc/dev 参与比较——"2.0rc1 >=2.0" 被拒绝, post/dev 不等于裸 release;
# 语法校验跟随 packaging(~=、==2.0rc1 合法, <2.* 非法); 不存在全局忽略开关;
# module_source_contains 返回 True/False/None(未知), 源码探针不执行目标子模块;
# Hook 门控在 exec 边界评估; 不可解析的安装版本字符串从 check_version_gate
# 抛出 InvalidVersion.
"""Declarative gates must be deterministic and safe before target resolution."""

import importlib
import sys
from types import SimpleNamespace

import pytest
from packaging.version import InvalidVersion

from training_musa_adaptor._engine import AttrPatch, Engine, HookPatch
from training_musa_adaptor._engine import compat as _compat


@pytest.mark.parametrize(
    "installed,bound,blocked",
    [
        ("2.0", "==2.0.0", False),
        ("2.0.0", "<=2.0", False),
        ("2.0.0.1", ">2.0.0", False),
        ("2.0.0+vendor", "==2.0", False),
        # packaging (prereleases=True): an rc is BELOW its release -- the old
        # numeric-release comparison zero-padded (2,0) and let it pass.
        ("2.0rc1", ">=2.0", True),
        # post/dev releases are not the bare release under PEP 440 either
        # (old numeric comparison treated them as equal).
        ("2.0.post1", "==2", True),
        ("2.0.dev1+vendor.1", "==2", True),
    ],
)
def test_release_comparison(monkeypatch, installed, bound, blocked):
    monkeypatch.setattr(_compat, "distribution_version", lambda name: installed)
    assert _compat.check_version_gate("vendor " + bound)[0] is blocked


def test_prerelease_versions_participate_in_comparison(monkeypatch):
    # The task's canonical example: megatron-core 0.16.1rc1 is inside
    # ">=0.14,<0.17" because prereleases are explicitly included.
    monkeypatch.setattr(_compat, "distribution_version", lambda name: "0.16.1rc1")
    assert not _compat.check_version_gate("megatron-core >=0.14,<0.17")[0]
    # An rc below the floor does not get rounded up to it.
    monkeypatch.setattr(_compat, "distribution_version", lambda name: "0.14rc1")
    assert _compat.check_version_gate("megatron-core >=0.14,<0.17")[0]
    # An rc clearly inside the range passes (0.16.9rc3 < 0.17).
    monkeypatch.setattr(_compat, "distribution_version", lambda name: "0.16.9rc3")
    assert not _compat.check_version_gate("megatron-core >=0.14,<0.17")[0]
    # packaging subtlety: "<0.17" excludes even 0.17's own prereleases.
    monkeypatch.setattr(_compat, "distribution_version", lambda name: "0.17rc1")
    assert _compat.check_version_gate("megatron-core >=0.14,<0.17")[0]


@pytest.mark.parametrize("installed", ["unknown", "2..0"])
def test_unparseable_installed_version_raises_loudly(monkeypatch, installed):
    """Invalid installed versions propagate instead of silently skipping."""
    monkeypatch.setattr(_compat, "distribution_version", lambda name: installed)
    with pytest.raises(InvalidVersion):
        _compat.check_version_gate("vendor <2.1")


@pytest.mark.parametrize(
    "spec",
    [
        "vendor >=2junk",
        "vendor <2.*",  # .* is only legal with ==/!= in packaging
        "vendor >=2..0",
        "vendor >>2.0",
        "vendor",  # no operator at all
    ],
)
def test_invalid_gate_syntax_rejected(spec):
    with pytest.raises(ValueError):
        _compat.validate_version_gates((spec,))


@pytest.mark.parametrize(
    "spec",
    [
        "vendor ~=2.0",  # compatible-release operator: valid packaging syntax now
        "vendor ==2.0rc1",  # pinning a prerelease is expressible
        "vendor >=2.0,<2.1",
        "vendor !=2.0",
    ],
)
def test_packaging_gate_syntax_accepted(spec):
    name, _specifier = _compat.parse_version_gate(spec)
    assert name == "vendor"
    _compat.validate_version_gates((spec,))


def test_gate_distribution_names_are_normalized():
    assert (
        _compat.parse_version_gate("Transformer.Engine >=2.0")[0]
        == "transformer-engine"
    )
    assert _compat.parse_version_gate("torch_musa <3")[0] == "torch-musa"


@pytest.mark.parametrize("patch_type", [AttrPatch, HookPatch])
def test_gate_validation_shared(patch_type):
    args = (
        dict(target="example:value", replace=lambda x: x)
        if patch_type is AttrPatch
        else dict(trigger="example", run=lambda: None)
    )
    with pytest.raises(ValueError):
        patch_type("invalid", version_gates=["vendor"], **args)


def test_blocked_gate_does_not_resolve_removed_target(engine, stub_module, monkeypatch):
    monkeypatch.setattr(_compat, "distribution_version", lambda name: "3.0")
    module = stub_module("gate_removed")
    engine.register(
        [
            AttrPatch(
                "removed",
                "gate_removed:OldClass.method",
                lambda x: pytest.fail("must not run"),
                version_gates=("vendor <3",),
            )
        ]
    )
    engine.install()
    assert engine.report()["patches"][0]["status"] == "skipped"
    assert not hasattr(module, "OldClass")


def test_source_probe_handles_top_level_module(tmp_path, monkeypatch):
    source = tmp_path / "probe.py"
    source.write_text("MARKER = True\n")

    def fake_find_spec(name, path=None, target=None):
        if name != "probe":
            return None
        return SimpleNamespace(origin=str(source), submodule_search_locations=None)

    # the probe resolves via find_spec_without_watchers (never executes code)
    import training_musa_adaptor._engine.imports as _imports

    monkeypatch.setattr(_imports, "find_spec_without_watchers", fake_find_spec)
    monkeypatch.setattr(_compat, "find_spec_without_watchers", fake_find_spec)
    assert _compat.module_source_contains("probe", "MARKER") is True
    assert _compat.module_source_contains("probe", "ABSENT") is False
    # contract: True/False/None -- a flat module has no submodule path,
    # so a child probe is a straightforward "absent" (False), not "unknown".
    assert _compat.module_source_contains("probe.child", "MARKER") is False


def test_source_probe_never_executes_the_target_module(
    tmp_path, monkeypatch, tracked_modules
):
    """Source probes resolve paths without executing parent or target bodies."""
    package = tmp_path / "gate_source_probe"
    package.mkdir()
    (package / "__init__.py").write_text(
        "raise RuntimeError('parent must not execute')\n"
    )
    (package / "child.py").write_text(
        "MARKER = 1\nraise RuntimeError('child must not execute')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    tracked_modules.add("gate_source_probe")

    assert _compat.module_source_contains("gate_source_probe.child", "MARKER") is True
    assert "gate_source_probe" not in sys.modules
    assert "gate_source_probe.child" not in sys.modules
    assert _compat.module_source_contains("gate_source_probe.child", "ABSENT") is False
    # a genuinely absent submodule file is False, not "unknown" (None)
    assert (
        _compat.module_source_contains("gate_source_probe.missing", "MARKER") is False
    )


def test_missing_metadata_keeps_target_policy(monkeypatch):
    monkeypatch.setattr(_compat, "distribution_version", lambda name: None)
    assert not _compat.check_version_gate("vendor >=2")[0]


def test_gated_chain_dependencies_and_reinstall(engine, stub_module, monkeypatch):
    monkeypatch.setattr(_compat, "distribution_version", lambda name: "3.0")
    module = stub_module("gate_chain", value=1, consumer=1)
    patches = [
        AttrPatch("consumer", "gate_chain:consumer", lambda old: 9, requires=("old",)),
        AttrPatch(
            "old",
            "gate_chain:value",
            lambda old: old + 10,
            version_gates=("vendor <3",),
        ),
        AttrPatch("always", "gate_chain:value", lambda old: old * 2),
    ]
    engine.register(patches)
    engine.install()
    assert (module.value, module.consumer) == (2, 1)
    assert "requires" in engine.report()["patches"][0]["detail"]
    engine.uninstall()
    assert (module.value, module.consumer) == (1, 1)

    # there is no IGNORE_VERSION_GATES override.  A changed environment
    # is re-evaluated by a fresh engine (config freezes once per engine).
    monkeypatch.setattr(_compat, "distribution_version", lambda name: "2.5")
    second = Engine()
    try:
        second.register(patches)
        second.install()
        assert (module.value, module.consumer) == (22, 9)
        second.uninstall()
        assert (module.value, module.consumer) == (1, 1)
    finally:
        second.uninstall()


def test_hook_gate_rechecked_for_each_engine(engine, fake_package, monkeypatch):
    """Each engine evaluates gates against metadata at its import boundary."""
    calls = []

    def make_hook(trigger):
        return HookPatch(
            "hook",
            trigger,
            lambda: calls.append("run"),
            undo=lambda: calls.append("undo"),
            version_gates=("vendor <3",),
        )

    monkeypatch.setattr(_compat, "distribution_version", lambda name: "3")
    # Both modules are written up front: a file created after the first
    # import would be invisible to the FileFinder's directory cache.
    first_mod = fake_package("gate_hook_first", "")
    second_mod = fake_package("gate_hook_second", "")
    engine.register([make_hook(first_mod)])
    engine.install()
    importlib.import_module(first_mod)
    assert calls == []  # gate blocked at the exec boundary
    assert engine.report()["patches"][0]["status"] == "skipped"
    engine.uninstall()

    monkeypatch.setattr(_compat, "distribution_version", lambda name: "2")
    second = Engine()
    try:
        second.register([make_hook(second_mod)])
        second.install()
        importlib.import_module(second_mod)
        second.uninstall()
        assert calls == ["run", "undo"]
    finally:
        second.uninstall()


def test_metadata_not_cached(monkeypatch):
    versions = iter(["2", "3"])
    monkeypatch.setattr(_compat, "distribution_version", lambda name: next(versions))
    assert not _compat.check_version_gate("vendor <3")[0]
    assert _compat.check_version_gate("vendor <3")[0]


def test_hook_metadata_failure_is_reported(engine, fake_package, monkeypatch):
    def broken_metadata(name):
        raise OSError("metadata unreadable")

    monkeypatch.setattr(_compat, "distribution_version", broken_metadata)
    name = fake_package("gate_error", "")
    engine.register(
        [
            HookPatch(
                "broken",
                name,
                lambda: pytest.fail("must not run"),
                version_gates=("vendor <3",),
            )
        ]
    )
    engine.install()
    with pytest.raises(OSError, match="metadata unreadable"):
        importlib.import_module(name)
    assert engine.report()["patches"][0]["status"] == "failed"
    assert "metadata unreadable" in engine.report()["patches"][0]["detail"]


#: Release versions the variant gates were source-checked against, plus the
#: 0.17 boundary cases: the core_v0.17.0 tag reports 0.17.0rc0 (same commit as
#: core_v0.17.0rc0) and nightly builds before it report 0.17.0rc0.devN.
_CHECKED_CORE_VERSIONS = (
    "0.16.1",
    "0.17.0rc0.dev5",
    "0.17.0rc0",
    "0.17.0",
    "0.17.1",
    "0.18.0",
    "0.19.1",
    # core_v0.20.1, the newest source-checked release line; <0.21 is the
    # check boundary.
    "0.20.1",
)

#: Families whose (family-base, version) tiles deliberately have no owner.
#: All three previously unowned 0.20.1 families now have audited .core20
#: variants (megatron.moe.permutation.unfused-musa.core20,
#: megatron.moe.unpermutation.unfused-musa.core20, and
#: megatron.embeddings.rope-fusion.unfused-fallback.core20).
_CONFIRMED_BREAK_NO_OWNER: dict[str, tuple[str, ...]] = {}


def test_registered_variant_families_tile_the_checked_core_versions():
    """A patch id and its ``.coreNN`` variants form one family; exactly one
    member applies per checked megatron-core version (no gap, no overlap),
    except tiles listed in ``_CONFIRMED_BREAK_NO_OWNER`` where the newest
    member's contract was source-confirmed broken and no successor variant
    exists yet (expected zero owners). A ``<0.17``/``>=0.17`` pair would
    leave 0.17.0rc0 with no member."""
    import re
    from collections import defaultdict

    from packaging.specifiers import SpecifierSet

    from training_musa_adaptor.patches import PATCHES

    families = defaultdict(list)
    for patch in PATCHES:
        families[re.sub(r"\.core\d+$", "", patch.id)].append(patch)
    families = {base: members for base, members in families.items() if len(members) > 1}
    assert len(families) >= 7
    for base, members in families.items():
        for version in _CHECKED_CORE_VERSIONS:
            owners = [
                patch.id
                for patch in members
                for gate in patch.version_gates
                if gate.startswith("megatron-core ")
                and SpecifierSet(gate.split(" ", 1)[1], prereleases=True).contains(
                    version
                )
            ]
            expected = 0 if version in _CONFIRMED_BREAK_NO_OWNER.get(base, ()) else 1
            assert len(owners) == expected, (base, version, owners, expected)


@pytest.mark.parametrize("version", ["0.19.1", "0.20.0", "0.20.1", "0.21.0"])
def test_core20_selects_the_audited_contract_for_each_variant(version):
    from packaging.specifiers import SpecifierSet

    from training_musa_adaptor.patches import PATCHES

    core19_suffixes = {
        "megatron.te.attention.capability-dispatch": "",
        "megatron.fsdp.premul-sum.device-prescale": "",
        "megatron.moe.permutation.unfused-musa": ".core17",
        "megatron.moe.unpermutation.unfused-musa": ".core17",
        "megatron.embeddings.rope-fusion.unfused-fallback": ".core19",
    }
    for base, previous in core19_suffixes.items():
        active = {
            patch.id
            for patch in PATCHES
            if patch.id == base or patch.id.startswith(base + ".core")
            for gate in patch.version_gates
            if gate.startswith("megatron-core ")
            and version in SpecifierSet(gate.split(" ", 1)[1])
        }
        if version == "0.19.1":
            assert active == {base + previous}
        elif version == "0.21.0":
            assert not active
        else:
            assert active == {base + ".core20"}


@pytest.mark.parametrize(
    "version,allowed",
    [
        ("0.12.9", False),
        ("0.13.0", True),
        ("0.16.1", True),
        ("0.17.0rc0", False),
        ("0.19.1+5be962670", False),
    ],
)
def test_checkout_version_gates_real_checkpoint_patch(
    engine, stub_module, monkeypatch, version, allowed
):
    from dataclasses import replace
    from unittest.mock import Mock

    from training_musa_adaptor.patches.megatron.checkpointing import PATCHES

    monkeypatch.setattr(_compat, "distribution_version", lambda name: None)
    stub_module("megatron.core", __version__=version)
    original, replacement = object(), object()
    # Newer Core really has no such method: the gate must run before resolution.
    writer = type("FileSystemWriterAsync", (), {})
    if allowed:
        writer.write_preloaded_data_multiproc = original
    stub_module("checkout_writer", FileSystemWriterAsync=writer)
    factory = Mock(return_value=replacement)
    spec = next(p for p in PATCHES if p.id == "megatron.dist-ckpt.no-fork-writer")
    engine.register(
        [
            replace(
                spec,
                target="checkout_writer:FileSystemWriterAsync.write_preloaded_data_multiproc",
                replace=factory,
            )
        ]
    )
    engine.install()
    record = engine.report()["patches"][0]
    if allowed:
        assert record["status"] == "applied"
        factory.assert_called_once_with(original)
        assert writer.write_preloaded_data_multiproc is replacement
    else:
        assert record["status"] == "skipped"
        assert "does not match" in record["detail"]
        assert "megatron.core.__version__" in record["detail"]
        assert version in record["detail"]
        factory.assert_not_called()
        assert not hasattr(writer, "write_preloaded_data_multiproc")


def test_checkout_fallback_preserves_missing_target_error(
    engine, stub_module, monkeypatch
):
    from training_musa_adaptor._engine.errors import PatchTargetMissing

    monkeypatch.setattr(_compat, "distribution_version", lambda name: None)
    stub_module("megatron.core", __version__="0.16.1")
    stub_module("checkout_missing")
    engine.register(
        [
            AttrPatch(
                "missing",
                "checkout_missing:removed",
                lambda old: old,
                version_gates=("megatron-core >=0.13,<0.17",),
            )
        ]
    )
    with pytest.raises(PatchTargetMissing):
        engine.install()
    assert engine.report()["patches"][0]["status"] == "failed"


def test_loaded_version_does_not_override_distribution_metadata(
    stub_module, monkeypatch
):
    monkeypatch.setattr(_compat, "distribution_version", lambda name: "0.19.1")
    stub_module("megatron.core", __version__="0.16.1")
    blocked, detail = _compat.check_version_gate("megatron-core <0.17")
    assert blocked and "0.19.1" in detail
    assert "__version__" not in detail


def test_checkout_version_is_rechecked_without_import_or_lazy_getattr(
    fake_package, stub_module, monkeypatch
):
    monkeypatch.setattr(_compat, "distribution_version", lambda name: None)
    name = fake_package("unloaded_source", "raise AssertionError('must not import')")
    gate = name + " <3"
    assert not _compat.check_version_gate(gate)[0]
    assert name not in sys.modules
    module = stub_module(name)
    module.__getattr__ = lambda attr: pytest.fail("must not evaluate lazy attributes")
    assert not _compat.check_version_gate(gate)[0]
    module.__version__ = "3.0"
    assert _compat.check_version_gate(gate)[0]
    module.__version__ = "2.0"
    assert not _compat.check_version_gate(gate)[0]
    module.__version__ = "invalid"
    with pytest.raises(InvalidVersion):
        _compat.check_version_gate(gate)


def test_checkout_version_blocks_hook_before_exec(
    engine, fake_package, stub_module, monkeypatch
):
    monkeypatch.setattr(_compat, "distribution_version", lambda name: None)
    stub_module("megatron.core", __version__="0.19.1")
    name = fake_package("checkout_hook_consumer", "value = 1")
    engine.register(
        [
            HookPatch(
                "old-hook",
                name,
                lambda: pytest.fail("must not run"),
                version_gates=("megatron-core <0.17",),
            )
        ]
    )
    engine.install()
    assert importlib.import_module(name).value == 1
    record = engine.report()["patches"][0]
    assert record["status"] == "skipped"
    assert "megatron.core.__version__" in record["detail"]


def test_source_shim_reports_the_selected_bridge_and_core(tmp_path):
    import json
    import os
    import runpy
    import subprocess
    import sys
    from pathlib import Path

    helper = Path(__file__).resolve().parents[1] / "scripts/ut_sweep/mcore_shim.py"
    shim = runpy.run_path(str(helper))
    core = tmp_path / "core"
    bridge = tmp_path / "bridge"
    core_pkg = core / "megatron/core"
    bridge_pkg = bridge / "src/megatron/bridge"
    for pkg, minor, patch in ((core_pkg, 20, 1), (bridge_pkg, 6, 2)):
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").touch()
        (pkg / "package_info.py").write_text(
            f'MAJOR=0\nMINOR={minor}\nPATCH={patch}\nPRE_RELEASE=""\n'
        )
    for repo in (bridge, core):
        examples = repo / "examples"
        examples.mkdir()
        (examples / "__init__.py").write_text(f"origin={repo.name!r}")
    installed = tmp_path / "installed"
    shim["write_dist_info"](installed, "0.19.1")
    shim["write_dist_info"](installed, "0.4.2", "megatron-bridge")
    root = tmp_path / "out"
    old = shim["make_shim"](core, root, bridge)
    (bridge_pkg / "package_info.py").write_text(
        'MAJOR=0\nMINOR=7\nPATCH=1\nPRE_RELEASE=""\n'
    )
    new = shim["make_shim"](core, root, bridge)
    assert old != new
    assert (new / "megatron").resolve() == core_pkg.parent
    assert shim["make_shim"](core, root, bridge) == new
    check = (
        "import importlib.metadata as md, json, examples, megatron.core, megatron.bridge; "
        "print(json.dumps([md.version('megatron-core'), md.version('megatron-bridge'), "
        "megatron.core.__file__, megatron.bridge.__file__, examples.origin]))"
    )
    paths = (bridge / "src", new, bridge, installed)
    out = subprocess.check_output(
        [sys.executable, "-S", "-c", check],
        cwd=tmp_path,
        text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, paths))},
    )
    core_v, bridge_v, core_file, bridge_file, examples_owner = json.loads(out)
    assert (core_v, bridge_v, examples_owner) == ("0.20.1", "0.7.1", "bridge")
    assert Path(core_file).resolve().parent == core_pkg
    assert Path(bridge_file).resolve().parent == bridge_pkg
    assert not (shim["make_shim"](None, root, bridge) / "megatron").exists()
    assert shim["make_shim"](core, root / "core-only") == root / "core-only"


@pytest.mark.parametrize(
    "release,admitted",
    [
        ("0.4.1", False),
        ("0.4.2", True),
        ("0.6.2", True),
        ("0.7.1+vendor", True),
        ("0.8.0", False),
    ],
)
def test_bridge071_shared_contract_keeps_the_legacy_range(
    monkeypatch, stub_module, release, admitted
):
    from training_musa_adaptor.patches.megatron_bridge import BRIDGE_THROUGH_071

    monkeypatch.setattr(_compat, "distribution_version", lambda name: None)
    stub_module("megatron.bridge", __version__=release)
    blocked, _ = _compat.check_version_gate(BRIDGE_THROUGH_071[0])
    assert (not blocked) == admitted


def test_bridge_sweep_resolves_checkout_scripts_before_an_installed_package(tmp_path):
    import os
    import runpy
    import subprocess
    import sys
    from pathlib import Path

    runner = Path(__file__).resolve().parents[1] / "scripts/ut_sweep/mcore_shim.py"
    bridge = tmp_path / "release"
    info = bridge / "src/megatron/bridge/package_info.py"
    info.parent.mkdir(parents=True)
    info.write_text("MAJOR=0\nMINOR=7\nPATCH=1\nPRE_RELEASE=''\n")
    common = bridge / "scripts/common/benchmark_parallelism.py"
    common.parent.mkdir(parents=True)
    common.write_text("SOURCE = 'bridge'\n")
    foreign = tmp_path / "foreign/scripts"
    foreign.mkdir(parents=True)
    (foreign / "__init__.py").touch()
    (foreign / "unrelated.py").write_text("SOURCE = 'foreign'\n")
    meta = runpy.run_path(str(runner))["make_shim"](None, tmp_path / "shim", bridge)
    env = dict(
        os.environ, PYTHONPATH=os.pathsep.join(map(str, [meta, bridge, foreign.parent]))
    )
    subprocess.run(
        [
            sys.executable,
            "-BS",
            "-c",
            "from scripts.common.benchmark_parallelism import SOURCE; assert SOURCE == 'bridge'; "
            "from scripts.unrelated import SOURCE; assert SOURCE == 'foreign'",
        ],
        cwd=tmp_path,
        env=env,
        check=True,
    )
