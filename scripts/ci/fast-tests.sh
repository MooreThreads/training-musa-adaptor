#!/usr/bin/env bash
# 日常快速检查：显式文件列表的快速核心（引擎、生命周期、激活、站点环境引导、
# 构建后端、版本门控、补丁独立性、台账、导入顺序、调用签名），不依赖 MUSA 设备
# 与完整框架栈。
# 注意：这是全量测试的子集，通过不代表完整 UT 通过；完整验证仍用
# unit-tests.sh / pre-push.sh（仍收集整个 tests，无 marker 过滤）。
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/ci/_resource_limits.sh

exec python3 -m pytest \
    tests/test_engine.py \
    tests/test_engine_lifecycle.py \
    tests/test_activation.py \
    tests/test_site_bootstrap.py \
    tests/test_build_backend.py \
    tests/test_version_gates.py \
    tests/test_patch_independence.py \
    tests/test_ledger.py \
    tests/test_inflight_imports.py \
    tests/test_patch_signatures.py \
    tests/test_inductor_benchmark_device.py \
    tests/test_torch_compiler_markstep.py \
    tests/test_ms_swift_gradient_fusion.py \
    tests/test_ms_swift_attention_backend.py \
    tests/test_ms_swift_galore_svd.py \
    tests/test_ms_swift_dummy_optim.py \
    tests/test_ms_swift_channel_loss.py \
    tests/test_ms_swift_persistent_workers.py \
    -q "$@"
