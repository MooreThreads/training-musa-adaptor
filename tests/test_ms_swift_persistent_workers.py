"""ms-swift 4.5.3 persistent-worker reset when the loader has no workers."""

from dataclasses import replace

import pytest

from training_musa_adaptor.patches.ms_swift import persistent_workers as patch


class _Workers:
    def __init__(self, workers, persistent):
        self.dataloader_num_workers = workers
        self.dataloader_persistent_workers = persistent


def test_zero_workers_clears_persistent_flag():
    import types

    logs = []

    def post_init(self):
        self.resolved = True

    post_init.__globals__["logger"] = types.SimpleNamespace(info=logs.append)
    built = patch.replace_post_init(post_init)

    zero = _Workers(0, True)
    built(zero)
    assert zero.resolved is True
    assert zero.dataloader_persistent_workers is False
    assert logs == [
        "Setting args.dataloader_persistent_workers: False because dataloader_num_workers is 0."
    ]

    positive = _Workers(2, True)
    built(positive)
    assert positive.dataloader_persistent_workers is True

    explicit = _Workers(0, False)
    built(explicit)
    assert explicit.dataloader_persistent_workers is False
    assert len(logs) == 1


def test_wraps_audited_signature():
    def post_init(self):
        return None

    wrapped_post = patch.replace_post_init(post_init)
    assert wrapped_post.__code__.co_varnames[:1] == ("self",)
    assert wrapped_post.__code__.co_argcount == 1


@pytest.mark.parametrize(
    ("distribution", "version", "allowed"),
    [
        ("ms-swift", "4.5.2", False),
        ("ms-swift", "4.5.3", True),
        ("ms-swift", "4.5.3rc0", False),
        ("ms-swift", "4.6.0rc1", False),
        ("ms-swift", "4.6.0", False),
        ("ms-swift", "4.6.1", False),
        ("ms-swift", "4.5.3+musa", True),
        ("torch", "2.13.0", True),
        ("torch-musa", "2.7.1", True),
    ],
)
def test_registration_gate_and_reversible_bindings(
    engine, stub_module, monkeypatch, distribution, version, allowed
):
    from training_musa_adaptor._engine import compat

    class _Arguments:
        class TrainArgumentsMixin:
            def __post_init__(self):
                raise AssertionError("gate test must not execute post_init")

    original = _Arguments.TrainArgumentsMixin.__post_init__
    arguments = stub_module(
        "swift_arguments_gate", TrainArgumentsMixin=_Arguments.TrainArgumentsMixin
    )
    versions = {
        "ms-swift": "4.5.3",
        "torch": "2.13.0.post1",
        "torch-musa": "2.13.0.post1",
    }
    versions[distribution] = version
    monkeypatch.setattr(compat, "distribution_version", versions.get)
    renamed = []
    for item in patch.PATCHES:
        target = item.target.replace("swift.trainers.arguments", "swift_arguments_gate")
        renamed.append(replace(item, target=target, rebind_prefixes=()))
    engine.register(renamed)
    engine.install()
    records = engine.report()["patches"]
    assert [record["status"] for record in records] == [
        "applied" if allowed else "skipped"
    ]
    if not allowed:
        assert all("does not match" in record["detail"] for record in records)
    bound = arguments.TrainArgumentsMixin.__post_init__
    if allowed:
        assert bound is not original
        assert bound.__wrapped__ is original
    else:
        assert bound is original
    engine.uninstall()
    assert arguments.TrainArgumentsMixin.__post_init__ is original
