"""Checked Core 0.20.1 determinism-fixture restoration for the torch 2.9 MUSA stack."""

import functools
import hashlib
import inspect
import json
import os
import sys
from importlib import metadata
from pathlib import Path

_FIXTURE = "tests.unit_tests.test_utilities"
_SOURCES = {
    "_snapshot_torch_settings": "70a92d06e51902ecfc6413cb4384fa7be503f29d66c084df62a67c31298f6711",
    "_restore_torch_settings": "856024fcb87d600de4665da4c64ebe98ea9a910b8bea1de549e024a7cd4bd4a3",
}


def _checked_restore(module, backends):
    original = module._restore_torch_settings

    @functools.wraps(original)
    def restore(settings):
        if not backends.flags_frozen():
            return original(settings)
        # common_utils freezes bare setters when imported for get_cycles_per_ms.
        # Use the same bracket as torch.backends.cudnn.flags while Core restores
        # its saved settings. The test itself runs under the original guard.
        with backends.__allow_nonbracketed_mutation():
            original(settings)
        if not backends.flags_frozen() or module._snapshot_torch_settings() != settings:
            raise AssertionError("Core failed to restore the captured PyTorch settings")
        error_file = os.environ.get("TORCHELASTIC_ERROR_FILE")
        if error_file:
            with (Path(error_file).parent / "torch-settings-restore.jsonl").open(
                "a"
            ) as stream:
                print(
                    json.dumps({"restored": True, "frozen_before_after": True}),
                    file=stream,
                )

    return restore


def pytest_collection_finish(session):
    module = sys.modules.get(_FIXTURE)
    if module is None:
        return
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    for name, spec in (
        ("megatron-core", ">=0.20.1,<0.20.2"),
        ("torch-musa", ">=2.9,<2.14"),
    ):
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            return
        if not SpecifierSet(spec, prereleases=True).contains(
            Version(actual), prereleases=True
        ):
            return
    for name, expected in _SOURCES.items():
        try:
            source = inspect.getsource(getattr(module, name, None))
        except (OSError, TypeError):
            return
        if hashlib.sha256(source.encode()).hexdigest() != expected:
            return

    original = module._restore_torch_settings
    restore = _checked_restore(module, sys.modules["torch"].backends)
    module._restore_torch_settings = restore

    def undo():
        if module._restore_torch_settings is restore:
            module._restore_torch_settings = original

    session.config.add_cleanup(undo)
