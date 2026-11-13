# 要点: `import training_musa_adaptor` 不自动 install——显式 install()/uninstall()
# 才装/卸 watcher; 自动通道只有 torch.backends entry point, 默认关闭, 由
# TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 开启; eager=False 只装 watcher、配置延迟到首个
# 相关边界冻结; 禁用的激活完全不触碰引擎; 子进程不注入 PYTHONPATH(包已安装).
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
        assert activation.ENGINE.config.autoload_mode() == "auto"
        m.install()  # explicit activation does not depend on the channel
        assert activation.ENGINE._installed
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
    _run(
        f"""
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
        """
    )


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
        assert activation.detected_framework == "ms_swift"
        assert activation.ENGINE._installed
        assert not any(
            getattr(f, "__training_musa_adaptor_framework_detector__", False)
            for f in sys.meta_path
        )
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
        assert activation.detected_framework == "megatron_bridge"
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


def test_entrypoint_load_honours_autoload_switch():
    _run(
        """
        import training_musa_adaptor as m
        from training_musa_adaptor import activation
        m.torch_backend_autoload()
        assert not activation.ENGINE._installed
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


def test_disabled_activation_never_touches_the_engine(monkeypatch):
    """TRAINING_MUSA_ADAPTOR_ENABLED=0 is a hard exit: install()/apply()
    return before registering, scheduling or touching the watcher."""
    from training_musa_adaptor import activation

    monkeypatch.setenv("TRAINING_MUSA_ADAPTOR_ENABLED", "0")

    def forbidden(*args, **kwargs):
        pytest.fail("disabled activation touched the engine")

    monkeypatch.setattr(activation.ENGINE, "install", forbidden)
    monkeypatch.setattr(activation.ENGINE, "apply", forbidden)
    activation.install()
    activation.apply(("megatron.te.attention.capability-dispatch",))
    assert not activation.ENGINE._installed
