#!/usr/bin/env python3
"""Make nvidia-modelopt optional in a Bridge source checkout."""
from __future__ import annotations

import argparse
from pathlib import Path

from training_musa_adaptor.patches.megatron_bridge.modelopt_optional import optionalize_pyproject


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--in-place', action='store_true')
    parser.add_argument('pyproject', type=Path)
    args = parser.parse_args()
    before = args.pyproject.read_text()
    after, requirement = optionalize_pyproject(before)
    print(f'{args.pyproject}: nvidia-modelopt {requirement} -> [project.optional-dependencies].modelopt')
    if args.in_place:
        args.pyproject.write_text(after)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
