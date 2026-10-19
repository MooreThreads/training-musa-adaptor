#!/usr/bin/env bash
# Level 1（git commit）：快速静态检查，控制在几秒内。
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/ci/_resource_limits.sh

ruff check src tests scripts/ci/check_docs.py
black --check --quiet src tests scripts/ci/check_docs.py
isort --check-only src tests scripts/ci/check_docs.py
python3 scripts/ci/check_docs.py
