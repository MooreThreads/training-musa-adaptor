"""Diagnostics expose declarations without activating the runtime."""

import pytest

from training_musa_adaptor import activation
from training_musa_adaptor.__main__ import main
from training_musa_adaptor.patches import PATCH_SUITES, PATCHES, SUITES


def test_list_preserves_registry_order(capsys):
    assert main(["list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split("\t")[0] for line in lines] == [p.id for p in PATCHES]
    assert not activation.ENGINE._installed


def test_list_suites_matches_selectable_domains(capsys):
    assert main(["list", "--suites"]) == 0
    rows = dict(line.split("\t") for line in capsys.readouterr().out.splitlines())
    assert set(rows) == set(SUITES)
    assert sum(map(int, rows.values())) == len(PATCHES)
    assert not activation.ENGINE._installed


@pytest.mark.parametrize("suite", SUITES)
def test_list_suite_filters_without_reordering(suite, capsys):
    assert main(["list", "--suite", suite]) == 0
    ids = [line.split("\t")[0] for line in capsys.readouterr().out.splitlines()]
    assert ids == [p.id for p in PATCHES if PATCH_SUITES[p.id] == suite]


def test_unknown_suite_is_an_actionable_command_error(capsys):
    assert main(["list", "--suite", "unknown"]) == 2
    output = capsys.readouterr()
    assert not output.out
    assert "unknown suite 'unknown'" in output.err
    assert "list --suites" in output.err
