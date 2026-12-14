# 要点: `import training_musa_adaptor` 不自动 install——显式 install()/uninstall()
# 才装/卸 watcher; 自动通道只有 torch.backends entry point, 默认按框架触发（包内置
# [activation] on-framework + frameworks 白名单, 任一命中即激活, 如同 AUTOLOAD=1;
# 包内置文件缺失时源码内置默认 force）; AUTOLOAD=0 只关自动通道（含侦测；显式 API
# 不受影响）; eager=False 只装 watcher、配置延迟到首个相关边界冻结, automatic 通道
# 守卫式观察 import torch 自身完成并在该点补齐已加载 torch.* 目标; 自动通道初始化
# 失败只记录不抛; 子进程不注入 PYTHONPATH.
"""Public activation and entry-point loading, isolated from unit registries."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest


def _run(script, **switches):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("TRAINING_MUSA_ADAPTOR_")
    }
    env.update(switches)
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    completed = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_explicit_import_never_installs_anything():
    _run("""
        import sys
        import training_musa_adaptor as m
        assert 'torch' not in sys.modules
        assert 'megatron' not in sys.modules
        from training_musa_adaptor import activation
        # importing the package alone installs no watcher.
        assert not activation.ENGINE._installed
        assert not any(
            getattr(f, '__training_musa_adaptor_import_watcher__', False)
            for f in sys.meta_path
        )
        m.install()
        assert activation.ENGINE._installed
        m.uninstall()
        assert not activation.ENGINE._installed
        assert not any(
            getattr(f, '__training_musa_adaptor_import_watcher__', False)
            for f in sys.meta_path
        )
    """)


def test_autoload_entrypoint_waits_for_allowlisted_framework_by_default():
    """With no switch set, torch bootstrap waits for Bridge/ms-swift."""
    _run("""
        import sys
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()
        assert not activation.ENGINE._installed
        assert any(
            getattr(f, '__training_musa_adaptor_framework_detector__', False)
            for f in sys.meta_path
        )
        assert not activation.bootstrap_errors
        assert activation.ENGINE.config.autoload_enabled() is True
        assert activation.ENGINE.config.bootstrap_autoload() == "on-framework"
        m.install()  # explicit activation does not depend on the channel
        assert activation.ENGINE._installed
        m.uninstall()
    """)


def test_source_default_when_file_lacks_activation(tmp_path):
    """Without a packaged [activation] section the built-in source default
    applies: install at the end of `import torch`, no framework detection."""
    sparse = tmp_path / "sparse.toml"
    sparse.write_text("[patches]\ndisable = []\n")
    _run(f"""
        import sys
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        from training_musa_adaptor._engine import config as config_module

        # A site-packages .pth (every wheel install, and manually-enabled
        # editable venvs) resolved [activation] at interpreter startup
        # through the process engine; clear that cached answer so the
        # redirected packaged source below takes effect.
        activation.ENGINE.config.reset_for_tests()
        config_module._packaged_config_path = lambda: {str(sparse)!r}
        m.torch_backend_autoload()
        assert activation.ENGINE._installed
        assert activation.ENGINE.config.bootstrap_autoload() == "force"
        assert activation.ENGINE.config.bootstrap_frameworks() == ()
        assert not any(
            getattr(f, '__training_musa_adaptor_framework_detector__', False)
            for f in sys.meta_path
        )
        assert not activation.bootstrap_errors
        m.uninstall()
    """)


def test_suite_discovery_does_not_load_runtime_dependencies():
    _run("""
        import sys
        from training_musa_adaptor.__main__ import main
        from training_musa_adaptor import activation
        assert main(['list', '--suites']) == 0
        assert main(['list', '--suite', 'torch_ops']) == 0
        for name in ('torch', 'packaging', 'transformers', 'megatron', 'triton'):
            assert name not in sys.modules, name
        assert not activation.ENGINE._installed
        assert not activation.ENGINE.config.frozen
    """)


@pytest.mark.parametrize("detector_first", [False, True])
def test_explicit_install_then_autoload_keeps_only_active_watcher(detector_first):
    _run(f"""
        import importlib.util
        import pathlib
        import sys
        import tempfile
        import training_musa_adaptor as m
        from training_musa_adaptor import activation

        if {detector_first!r}:
            m.torch_backend_autoload()
        m.install()
        watcher = activation.ENGINE._watcher
        # Models the torch.backends entry point after explicit install().
        m.torch_backend_autoload()
        m.torch_backend_autoload()
        assert activation.ENGINE._installed
        assert sys.meta_path.count(watcher) == 1
        assert not any(
            getattr(f, '__training_musa_adaptor_framework_detector__', False)
            for f in sys.meta_path
        )
        assert not activation.bootstrap_errors

        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            bridge = root / 'megatron' / 'bridge'
            bridge.mkdir(parents=True)
            (root / 'megatron' / '__init__.py').write_text('')
            (bridge / '__init__.py').write_text('value = 23\\n')
            sys.path.insert(0, directory)
            assert importlib.util.find_spec('megatron.bridge') is not None
            import megatron.bridge
            assert megatron.bridge.value == 23
        m.uninstall()
        assert watcher not in sys.meta_path
        """)


def test_autoload_detects_ms_swift_at_real_module_boundary():
    _run("""
        import pathlib
        import sys
        import tempfile
        import training_musa_adaptor as m
        from training_musa_adaptor import activation

        m.torch_backend_autoload()
        root = pathlib.Path(tempfile.mkdtemp())
        package = root / "swift"
        package.mkdir()
        (package / "__init__.py").write_text("value = 17\\n")
        sys.path.insert(0, str(root))
        assert not activation.ENGINE._installed
        import swift
        assert swift.value == 17
        assert activation.detected_framework == "ms-swift"
        assert activation.ENGINE._installed
        assert not any(
            getattr(f, "__training_musa_adaptor_framework_detector__", False)
            for f in sys.meta_path
        )
        m.uninstall()
        """)


@pytest.mark.parametrize("framework_first", [True, False])
def test_packaged_allowlist_detects_lf_in_both_import_orders(tmp_path, framework_first):
    package = tmp_path / "llamafactory"
    package.mkdir()
    (package / "__init__.py").write_text("value = 42\n")
    _run(f"""
        import importlib, sys
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        sys.path.insert(0, {str(tmp_path)!r})
        if {framework_first!r}:
            import llamafactory
            m.torch_backend_autoload()
        else:
            m.torch_backend_autoload()
            assert not activation.ENGINE.is_installed
            assert importlib.util.find_spec('llamafactory') is not None
            assert not activation.ENGINE.is_installed
            import llamafactory
        assert llamafactory.value == 42
        assert activation.detected_framework == 'llamafactory'
        assert activation.ENGINE.is_installed and not activation.bootstrap_errors
        m.uninstall()
        """)


def test_autoload_detects_megatron_bridge_child_boundary():
    _run("""
        import pathlib
        import sys
        import tempfile
        import training_musa_adaptor as m
        from training_musa_adaptor import activation

        m.torch_backend_autoload()
        root = pathlib.Path(tempfile.mkdtemp())
        bridge = root / "megatron" / "bridge"
        bridge.mkdir(parents=True)
        (root / "megatron" / "__init__.py").write_text("")
        (bridge / "__init__.py").write_text("")
        (bridge / "training.py").write_text("value = 23\\n")
        sys.path.insert(0, str(root))
        import megatron.bridge.training as training
        assert training.value == 23
        assert activation.detected_framework == "megatron-bridge"
        assert activation.ENGINE._installed
        assert not any(
            getattr(f, "__training_musa_adaptor_framework_detector__", False)
            for f in sys.meta_path
        )
        m.uninstall()
        """)


def test_autoload_entrypoint_installs_only_the_watcher():
    _run(
        """
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()
        assert activation.ENGINE._installed
        # eager=False: config parsing is deferred to the first relevant
        # import boundary so `import torch` stays light.
        assert not activation.ENGINE._config_ready
        assert not activation.bootstrap_errors
        m.uninstall()
        """,
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="1",
    )


def test_autoload_force_patches_torch_targets_at_torch_completion():
    """AUTOLOAD=1 with a real ``import torch``: the guarded completion of
    torch's own load patches the already-loaded torch-level targets right
    away -- no framework import is needed to unfreeze the configuration."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("TRAINING_MUSA_ADAPTOR_")
    }
    env["TRAINING_MUSA_ADAPTOR_AUTOLOAD"] = "1"
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "1"
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
                import torch
                from training_musa_adaptor import activation
                from training_musa_adaptor._engine.compat import (
                    check_version_gate, module_source_contains,
                )

                assert activation.ENGINE._installed
                assert activation.ENGINE._config_ready
                assert not activation.bootstrap_errors
                report = activation.report()
                assert 'bootstrap_errors' not in report
                records = {record['id']: record for record in report['patches']}
                record = records['torch.ops.sdpa.flash-head256-local-fa3']
                fn = torch.nn.functional.scaled_dot_product_attention
                code = getattr(fn, '__code__', None)
                wrapped = code is not None and code.co_filename.endswith('sdpa_flash.py')
                expected_skip = None
                for gate in record['version_gates']:
                    blocked, detail = check_version_gate(gate)
                    if blocked:
                        expected_skip = 'version gate: ' + detail
                        break
                else:
                    if not module_source_contains(
                        'flash_attn_3.interface',
                        'from mate.mha_interface import (',
                        'return mate_flash_attn_varlen_func(',
                    ):
                        expected_skip = 'patch declined to run'
                if expected_skip is None:
                    assert record['status'] == 'applied', record['detail']
                    assert wrapped
                else:
                    assert (record['status'], record['detail']) == ('skipped', expected_skip)
                    assert not wrapped
                """),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_entrypoint_load_honours_autoload_switch():
    _run(
        """
        import sys
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()
        assert not activation.ENGINE._installed
        assert not any(
            getattr(f, "__training_musa_adaptor_framework_detector__", False)
            for f in sys.meta_path
        )
        m.install()  # explicit activation still works with the channel off
        assert activation.ENGINE._installed
        m.uninstall()
        """,
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="0",
    )


def test_entrypoint_catches_install_failure():
    _run(
        """
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        def fail(**kwargs): raise RuntimeError('test failure')
        activation.ENGINE.install = fail
        m.torch_backend_autoload()  # must not break `import torch`
        assert not activation.ENGINE._installed
        assert activation.bootstrap_errors
        assert activation.bootstrap_errors[0]['type'] == 'RuntimeError'
        assert 'test failure' in activation.bootstrap_errors[0]['message']
    """,
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="1",
    )


def test_file_autoload_off_disables_automatic_channel(tmp_path):
    """[activation] autoload = "off" in a user file turns the automatic
    channel off whatever the frameworks list; the explicit API stays
    available."""
    config = tmp_path / "off.toml"
    config.write_text('[activation]\nautoload = "off"\nframeworks = []\n')
    _run(
        """
        import sys
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()
        assert activation.ENGINE.config.bootstrap_autoload() == "off"
        assert not activation.ENGINE._installed
        assert not activation._registered
        assert not any(
            getattr(f, "__training_musa_adaptor_framework_detector__", False)
            for f in sys.meta_path
        )
        assert not activation.bootstrap_errors
        m.install()  # explicit activation is never switched off
        assert activation.ENGINE._installed
        m.uninstall()
        """,
        TRAINING_MUSA_ADAPTOR_CONFIG=str(config),
    )


def test_file_off_is_absolute_even_with_inherited_whitelist(tmp_path):
    """A user file with only ``autoload = "off"`` turns the channel fully
    off; the inherited framework whitelist stays resolvable but inert (it is
    consulted only by "on-framework")."""
    config = tmp_path / "off-only.toml"
    config.write_text('[activation]\nautoload = "off"\n')
    _run(
        """
        import sys
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()
        assert activation.ENGINE.config.bootstrap_autoload() == "off"
        assert (
            activation.ENGINE.config.bootstrap_frameworks()
            == ("ms-swift", "megatron-bridge", "llamafactory")
        )
        assert not activation.ENGINE._installed
        assert not any(
            getattr(f, "__training_musa_adaptor_framework_detector__", False)
            for f in sys.meta_path
        )
        assert not activation.bootstrap_errors
        """,
        TRAINING_MUSA_ADAPTOR_CONFIG=str(config),
    )


def test_empty_framework_whitelist_under_on_framework_is_equivalent_to_off(tmp_path):
    """An empty [activation] frameworks under the inherited on-framework mode
    could never activate; it resolves to "off" (dormant, no error)."""
    config = tmp_path / "no-frameworks.toml"
    config.write_text("[activation]\nframeworks = []\n")
    _run(
        """
        import sys
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()
        assert activation.ENGINE.config.bootstrap_autoload() == "off"
        assert not activation.ENGINE._installed
        assert not activation._registered
        assert activation._detector is None
        assert not any(
            getattr(f, "__training_musa_adaptor_framework_detector__", False)
            for f in sys.meta_path
        )
        assert not activation.bootstrap_errors
        """,
        TRAINING_MUSA_ADAPTOR_CONFIG=str(config),
    )


def test_framework_whitelist_is_configurable(tmp_path):
    """[activation] frameworks selects which frameworks can activate."""
    config = tmp_path / "swift-only.toml"
    config.write_text('[activation]\nframeworks = ["ms-swift"]\n')
    _run(
        """
        import pathlib
        import sys
        import tempfile
        import training_musa_adaptor as m
        from training_musa_adaptor import activation

        m.torch_backend_autoload()
        root = pathlib.Path(tempfile.mkdtemp())
        bridge = root / "megatron" / "bridge"
        bridge.mkdir(parents=True)
        (root / "megatron" / "__init__.py").write_text("")
        (bridge / "__init__.py").write_text("")
        # Create both fake packages before any import: the first import
        # caches root's directory listing in its FileFinder, and a package
        # created afterwards within the same timestamp-granularity window
        # is invisible to it (ModuleNotFoundError). Only the import
        # boundary matters; the module body stays inert.
        (root / "swift").mkdir()
        (root / "swift" / "__init__.py").write_text("value = 17\\n")
        sys.path.insert(0, str(root))
        import megatron.bridge  # not allowlisted: the channel stays dormant
        assert not activation.ENGINE._installed
        assert activation.detected_framework is None
        assert activation._detector._installed
        import swift
        assert activation.detected_framework == "ms-swift"
        assert activation.ENGINE._installed
        assert not activation.bootstrap_errors
        m.uninstall()
        """,
        TRAINING_MUSA_ADAPTOR_CONFIG=str(config),
    )


def test_env_autoload_beats_file(tmp_path):
    """TRAINING_MUSA_ADAPTOR_AUTOLOAD overrides activation.autoload."""
    config = tmp_path / "off.toml"
    config.write_text('[activation]\nautoload = "off"\n')
    _run(
        """
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()
        assert activation.ENGINE._installed
        assert activation.ENGINE.config.bootstrap_autoload() == "force"
        assert not activation.bootstrap_errors
        m.uninstall()
        """,
        TRAINING_MUSA_ADAPTOR_CONFIG=str(config),
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="1",
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("1", "force"), ("force", "force"), ("0", "off"), ("off", "off")],
)
def test_env_autoload_accepts_mode_words_and_aliases(tmp_path, raw, expected):
    """The env switch shares the file field's vocabulary, with 0/1 as
    off/force aliases."""
    config = tmp_path / "off.toml"
    config.write_text('[activation]\nautoload = "off"\n')
    _run(
        f"""
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()
        assert activation.ENGINE.config.bootstrap_autoload() == {expected!r}
        if {expected!r} == "force":
            assert activation.ENGINE._installed
            m.uninstall()
        else:
            assert not activation.ENGINE._installed
        assert not activation.bootstrap_errors
        """,
        TRAINING_MUSA_ADAPTOR_CONFIG=str(config),
        TRAINING_MUSA_ADAPTOR_AUTOLOAD=raw,
    )


def test_env_autoload_on_framework_arms_detection_with_file_whitelist(tmp_path):
    """AUTOLOAD=on-framework overrides an off file and waits on the layered
    framework whitelist."""
    config = tmp_path / "off.toml"
    config.write_text('[activation]\nautoload = "off"\n')
    _run(
        """
        import sys
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()
        assert activation.ENGINE.config.bootstrap_autoload() == "on-framework"
        assert not activation.ENGINE._installed
        assert any(
            getattr(f, "__training_musa_adaptor_framework_detector__", False)
            for f in sys.meta_path
        )
        assert not activation.bootstrap_errors
        """,
        TRAINING_MUSA_ADAPTOR_CONFIG=str(config),
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="on-framework",
    )


def test_env_autoload_on_framework_without_whitelist_is_off(tmp_path):
    """AUTOLOAD=on-framework with an empty layered whitelist is vacuous and
    resolves to "off", exactly as the file-side rule."""
    config = tmp_path / "no-whitelist.toml"
    config.write_text("[activation]\nframeworks = []\n")
    _run(
        """
        import sys
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()
        assert activation.ENGINE.config.bootstrap_autoload() == "off"
        assert not activation.ENGINE._installed
        assert activation._detector is None
        assert not any(
            getattr(f, "__training_musa_adaptor_framework_detector__", False)
            for f in sys.meta_path
        )
        assert not activation.bootstrap_errors
        """,
        TRAINING_MUSA_ADAPTOR_CONFIG=str(config),
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="on-framework",
    )


@pytest.mark.parametrize("value", ["sometimes", "auto", "detect"])
def test_invalid_activation_records_bootstrap_error(tmp_path, value):
    """A broken [activation] section must not break `import torch`."""
    config = tmp_path / "broken.toml"
    config.write_text(f'[activation]\nautoload = "{value}"\n')
    _run(
        """
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()  # must not raise
        assert not activation.ENGINE._installed
        assert not activation._registered
        assert activation.bootstrap_errors
        assert activation.bootstrap_errors[0]["type"] == "ConfigError"
        assert "activation.autoload" in activation.bootstrap_errors[0]["message"]
        assert activation._detector is None
        """,
        TRAINING_MUSA_ADAPTOR_CONFIG=str(config),
    )


def test_env_autoload_auto_is_invalid():
    """The retired AUTOLOAD=auto value must not reach `import torch` as an
    exception; the switch accepts force/off/on-framework and 0/1 only."""
    _run(
        """
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()  # must not raise
        assert not activation.ENGINE._installed
        assert not activation._registered
        assert activation._detector is None
        assert activation.bootstrap_errors
        first = activation.bootstrap_errors[0]
        assert first["type"] == "ConfigError"
        assert "AUTOLOAD" in first["message"]
        """,
        TRAINING_MUSA_ADAPTOR_AUTOLOAD="auto",
    )


def test_unknown_framework_name_is_config_error(tmp_path):
    config = tmp_path / "unknown-framework.toml"
    config.write_text('[activation]\nframeworks = ["some-other-framework"]\n')
    _run(
        """
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()  # must not raise
        assert not activation.ENGINE._installed
        assert not activation._registered
        assert activation.bootstrap_errors
        first = activation.bootstrap_errors[0]
        assert first["type"] == "ConfigError"
        assert "frameworks" in first["message"]
        assert activation._detector is None
        """,
        TRAINING_MUSA_ADAPTOR_CONFIG=str(config),
    )


def test_megatron_titan_arms_provider_even_when_autoload_off(tmp_path):
    """Provider selection is orthogonal to the channel mode: the entry point
    arms the external provider's own startup switch even with autoload=off,
    without installing anything."""
    config = tmp_path / "titan-off.toml"
    config.write_text(
        '[activation]\nautoload = "off"\nmegatron_patches = "megatron-musa-titan"\n'
    )
    provider_dir = tmp_path / "megatron-musa-titan"
    provider_dir.mkdir()
    _run(
        """
        import os
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()
        assert not activation.ENGINE._installed
        assert not activation._registered
        assert not activation.bootstrap_errors
        assert activation.report()["megatron_patches"] == "megatron-musa-titan"
        assert os.environ["PRETRAIN_MUSA_PATCH_AT_STARTUP"] == "1"
        """,
        TRAINING_MUSA_ADAPTOR_CONFIG=str(config),
        PYTHONPATH=str(provider_dir),
    )


def test_megatron_titan_preserves_preset_provider_switch(tmp_path):
    """The provider's startup switch is armed with setdefault: a value the
    process already set is never overwritten."""
    config = tmp_path / "titan-preset.toml"
    config.write_text('[activation]\nmegatron_patches = "megatron-musa-titan"\n')
    provider_dir = tmp_path / "megatron-musa-titan"
    provider_dir.mkdir()
    _run(
        """
        import os
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()
        assert not activation.bootstrap_errors
        assert os.environ["PRETRAIN_MUSA_PATCH_AT_STARTUP"] == "0"
        """,
        TRAINING_MUSA_ADAPTOR_CONFIG=str(config),
        PYTHONPATH=str(provider_dir),
        PRETRAIN_MUSA_PATCH_AT_STARTUP="0",
    )


def test_megatron_titan_without_pythonpath_records_error(tmp_path):
    """Delegating without the provider on PYTHONPATH must not break
    `import torch`: the failure is recorded, the channel stays inert, and
    the saved error blocks the explicit channel."""
    config = tmp_path / "titan-missing.toml"
    config.write_text('[activation]\nmegatron_patches = "megatron-musa-titan"\n')
    _run(
        """
        import os
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()  # must not raise
        assert not activation.ENGINE._installed
        assert not activation._registered
        assert activation._detector is None
        assert activation.bootstrap_errors
        first = activation.bootstrap_errors[0]
        assert first["type"] == "ConfigError"
        assert "PYTHONPATH" in first["message"]
        assert "PRETRAIN_MUSA_PATCH_AT_STARTUP" not in os.environ
        try:
            m.install()
            raise AssertionError("install() must surface the saved error")
        except Exception as exc:
            assert "PYTHONPATH" in str(exc)
        """,
        TRAINING_MUSA_ADAPTOR_CONFIG=str(config),
        PYTHONPATH="",
    )


@pytest.mark.parametrize("value", ["sometimes", "titan", "adaptor;"])
def test_invalid_megatron_patches_value_records_bootstrap_error(tmp_path, value):
    """An unknown provider name must not break `import torch`."""
    config = tmp_path / "bad-provider.toml"
    config.write_text(f'[activation]\nmegatron_patches = "{value}"\n')
    _run(
        """
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()  # must not raise
        assert not activation.ENGINE._installed
        assert not activation._registered
        assert activation._detector is None
        assert activation.bootstrap_errors
        first = activation.bootstrap_errors[0]
        assert first["type"] == "ConfigError"
        assert "megatron_patches" in first["message"]
        """,
        TRAINING_MUSA_ADAPTOR_CONFIG=str(config),
    )


def test_removed_miles_field_is_unknown(tmp_path):
    """The retired [activation] miles field is an unknown-field error."""
    config = tmp_path / "miles.toml"
    config.write_text('[activation]\nmiles = "allow"\n')
    _run(
        """
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()  # must not raise
        assert not activation.ENGINE._installed
        assert not activation._registered
        assert activation.bootstrap_errors
        first = activation.bootstrap_errors[0]
        assert first["type"] == "ConfigError"
        assert "miles" in first["message"]
        assert activation._detector is None
        """,
        TRAINING_MUSA_ADAPTOR_CONFIG=str(config),
    )


def test_detector_ignores_unrelated_modules():
    _run("""
        import pathlib
        import sys
        import tempfile
        import training_musa_adaptor as m
        from training_musa_adaptor import activation

        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / 'unrelated.py').write_text(
                "raise AssertionError('the detector must not import unrelated modules')\\n"
            )
            (root / 'swift.py').write_text('value = 17\\n')
            sys.path.insert(0, directory)
            m.torch_backend_autoload()
            import swift
            assert swift.value == 17
            assert 'unrelated' not in sys.modules
            assert activation.ENGINE._installed
            assert activation.detected_framework == 'ms-swift'
            assert not activation.bootstrap_errors
            m.uninstall()
        """)
