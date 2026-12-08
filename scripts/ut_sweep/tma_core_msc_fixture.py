"""Prepare Core 0.20.1's local object-store fixture for its MSC reader test."""

import hashlib
import json
import os
from pathlib import Path

import pytest

_TEST = "tests/unit_tests/data/test_bin_reader.py"
_TEST_DIGEST = "745b00734a637d4bb9b1d66c7d57083adf06b227b2bf468d2c31fb1c5d4fa29a"
_RESOURCES = {
    "__LOCAL_GPT2_VOCAB": (
        "gpt2-vocab.json",
        "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
    ),
    "__LOCAL_GPT2_MERGE": (
        "gpt2-merges.txt",
        "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    ),
}


@pytest.fixture(autouse=True)
def prepare_msc_reader(request, monkeypatch):
    item = request.node
    if (
        item.name != "test_bin_reader"
        or not item.path.as_posix().endswith("/" + _TEST)
        or hashlib.sha256(item.path.read_bytes()).hexdigest() != _TEST_DIGEST
    ):
        yield
        return

    from megatron.core import msc_utils

    # The upstream fixture supplies filesystem-backed clients for both MSC and S3.
    # Enable its real optional package for the lifetime of this one reader test.
    package = msc_utils.msc
    if package is None or not getattr(package, "__file__", None):
        yield
        return
    helper = item.module.gpt2_vocab
    namespace = helper.__globals__
    resource_root = Path("/opt/data/tokenizers/megatron")
    resolved = {}
    for variable, (filename, digest) in _RESOURCES.items():
        existing = namespace.get(variable)
        candidate = resource_root / filename
        if (
            existing
            and not Path(existing).is_file()
            and candidate.is_file()
            and hashlib.sha256(candidate.read_bytes()).hexdigest() == digest
        ):
            monkeypatch.setitem(namespace, variable, str(candidate))
            resolved[filename] = digest
    feature = msc_utils.MultiStorageClientFeature
    previous = feature.is_enabled()
    feature.enable()
    try:
        error_file = os.environ.get("TORCHELASTIC_ERROR_FILE")
        if error_file:
            (Path(error_file).parent / "msc-reader-fixture.json").write_text(
                json.dumps(
                    {
                        "enabled_before": previous,
                        "package": package.__file__,
                        "local_tokenizer_assets": resolved,
                    }
                )
            )
        yield
    finally:
        if not previous:
            feature.disable()
