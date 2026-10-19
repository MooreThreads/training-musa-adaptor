#!/usr/bin/env bash
# Level 2（git push）与 CI：完整静态检查 + 类型检查。
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/ci/_resource_limits.sh

ruff check src tests scripts/ci/check_docs.py
black --check --quiet src tests scripts/ci/check_docs.py
isort --check-only src tests scripts/ci/check_docs.py
mypy          # 配置见 pyproject.toml [tool.mypy]（python3.10, src, ignore_missing_imports）
python3 scripts/ci/check_docs.py

# 接入 C/C++ 原生扩展时在此加入：
# clang-format --dry-run --Werror $(git ls-files '*.c' '*.h' '*.cu')
