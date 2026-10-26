# 新镜像 MATE 0.2.8 / flash-attn 2.8.3.post2 补丁核查（2026-10-26）

[当前逐 ID 状态](../PATCH_LEDGER.md) · [证据归档](README.md)

## 栈与方法

worker35020 上 RC5 的更新版镜像：Python 3.12.13、torch / torch_musa 2.9.0.post1、TE 2.13.0+4d33acc2、
flash-attn 2.8.3.post2（`backends/musa.py` SHA256 `a65b91d2…`）、flash-attn-3 0.2.8+musa、
MATE 0.2.8、tilelang-musa 0.1.12+musa.4、apache-tvm-ffi 0.1.11.post1+musa.1、
triton 3.2.0、transformers 4.57.0（HF 相关核查另装 5.16.1 到独立目录，镜像未改）。
RC5 旧版镜像（2026-10-16，`v2.2.0-rc5-20261016`：flash-attn 2.8.3.post1 / MATE 0.2.4 /
tilelang-musa 0.1.12+musa.2）不再支持。

所有数值对照为 CPU FP64 独立参考，单卡 MTT S5000，adaptor 关闭（`TRAINING_MUSA_ADAPTOR_ENABLED=0`，
断言 `training_musa_adaptor` 未加载）复现原生行为，再以 `tma.apply`/`install()` 验证补丁。
源码差异以 vendor 仓库 `kuae-release-2.8.3-post1` 的 `a132846`（台账原 SHA `b7fef210…`）
对照安装的 post2；`flash_attn_interface.py` 无差异。
原始脚本与日志：`/ipfs/jingyuan/megatron_bridge_training_suit/runs/fa_mate_recheck_20261026/`。

## 原生行为（adaptor 关闭）

| 问题 | post1 / 0.2.4 | post2 / 0.2.8 |
|---|---|---|
| FA dense D256 GQA 16/2 反向 | dQ 1.0389、dK/dV 8.6–40.5、毒化后 NaN | **完全相同**，未修 |
| FA 功能矩阵（softcap、window、dropout、varlen 不等长 causal、varlen head32） | 6 项拒绝 | 6 项拒绝，未变 |
| FA dense 不等长 Q/K causal | 拒绝（a132846） | 原生右下 mask：head dim 8–128（8 的倍数）×Sq<Sk/Sq>Sk/decode×GQA 8/2×BF16/FP16 共 144 组通过；**4/12 等非 8 倍数宽度报 `head_size should be a multiple of 8`** |
| TE `(-1,0)` 是否命中 MATE | 否（进 muDNN 报错） | **是**（`should_use_mate_varlen` 原生接受 causal+(-1,0)）；D256 GQA THD 前反向、no_grad 与 checkpoint 重算通过 |
| MATE backward 编译 | 需 `tvm.tir` 与 `T.copy(barrier=)` 补丁 | 不再 `from tvm import tir`，直接 `T.tma_copy`；清空缓存后 D128/144/160→128/192/192→128/256 前反向全部通过 |
| MATE dense BSHD D256 GQA | 正确 | 正确（≤3.9e-3） |
| MATE sink 梯度 | None | **仍为 None**（backward 只返回 dq/dk/dv） |
| 原生 SDPA Flash-only D256 | 拒绝 | 仍拒绝（`Invalid backend configuration for musa!`）；FA3 0.2.8 D256 GQA 前反向正确 |
| TE 2.13 硬写 `use_flash_attention = True` | 存在 | 4d33acc2 仍存在（`dot_product_attention.py:1428`）；FA 版本仍固定 2.5.0 |

新问题：MATE 0.2.8 `backend="auto"` 对等宽 ≤128 与 QK192/V128 选择可下载的 MUBIN 内核，
固定的 `flash_attention/cb447fa7…/kernel_map.json` 在 `dl.mthreads.com` 返回 404，
直接 RuntimeError（前向 `flash_attention`、反向 `flash_attention_bwd` 均如此）。
显式 `backend="mutlass", bwd_backend="tilelang"` 数值正确。FA 只把 D256 交给 MATE，不受影响。

根因是打包错误，不是网络：集群与本地工作站访问同一 URL 都得到仓库服务器的
`File not found`。MATE 0.2.8 的构建提交（`mate/_build_meta.py` 的 `__git_version__`）为
`537c521e…`，仓库发布在 `flash_attention/537c521e…/` 与 `flash_attention_bwd/537c521e…/`，
两份 `kernel_map.json` 的 sha256 与 `artifacts.py` 固定的 `01ccb88b…` / `4dcaadc2…` 完全一致；
只是 `artifacts.py` 固定的目录名写成了未发布的 `cb447fa7…`。`flash_mla/615267cf…`、
`sage_attention/107d06a0…` 同样 404，`gemm/fbd1a6df…` 正常。

离线绕过（不改 MATE、保留其 sha256 校验）：把 `537c521e…` 的 `kernel_map.json` 与
`mubin/<kernel_name>.o` 镜像到 `<dir>/<module>/cb447fa7…/`，设
`MATE_MUBIN_DIR=<dir>`、`MATE_MUBIN_NO_DOWNLOAD=1`。集群已镜像 flash_attention / flash_attention_bwd
（各 32 个内核）到 `/ipfs/jingyuan/megatron_bridge_training_suit/dependencies/mate028_mubin/`；
`backend="auto"` 下等宽 64、128 与 QK192/V128 的 MUBIN 前反向对 CPU FP64 通过（≤4.6e-3）。
本包仍对 0.2.8 显式请求 mutlass / tilelang，因为未设置该目录的环境仍会失败。

## 补丁决策

| ID | 决策 | 依据 |
|---|---|---|
| `flash-attn.varlen-causal-window.musa` | **删除** | post2 原生修复；`tests/flash_varlen_window_smoke.py` 改为原生回归 |
| `mate.tilelang.backward-tir-import` 与 6 个 `mate.tilelang.backward-copy-barrier.*` | **删除** | MATE 0.2.8 原生使用已安装 DSL |
| `flash-attn.dense-gqa.native-mate.musa` | 门控改为 `flash-attn ==2.8.3.post2`、`mate ==0.2.8`；MATE 源码指纹换为 0.2.8 的 `bwd_backend` 与 backward 分发；调用显式 mutlass / tilelang | post2 bug 未变；0.2.4 指纹在 0.2.8 已不存在，只放宽门控会静默拒绝 |
| `transformers.flash-attention.fa2-dense-unequal.musa` | **保留**，门控改为 post2，`_BACKEND_SHA` 改为 `a65b91d2…` | post2 仍拒绝非 8 倍数宽度；HF 5.16.1 下 4/12 宽度 smoke 在关闭本补丁时失败 |
| `transformers.flash-attention.fa2-features.musa` | 门控改为 post2（共用新 SHA） | 功能矩阵未变 |
| `torch.ops.sdpa.flash-head256-local-fa3` | flash-attn-3 / MATE 门控改为 `>=0.2.4,<0.2.9,!=0.2.7` | 0.2.8 源码标记不变、数值正确；0.2.7 未审计，继续排除 |
| `ops/attention.py` mate 候选 | D256 发行范围 `>=0.2.4,<0.2.9,!=0.2.5,!=0.2.6,!=0.2.7`；144–192 反向 `>=0.2.5,<0.2.9`；0.2.8 显式 mutlass / tilelang | 否则 0.2.8 上 TE dense D256 失去 mate 候选；QK192/V128 在 auto 下会撞 MUBIN 404 |
| `mate.attention.learnable-sink-gradient` | 门控收窄为 `mate >=0.2.3,<0.2.8` | 原包装签名不含 0.2.8 新参数 |
| `mate.attention.learnable-sink-gradient.mate028` | **新增**独立变体，`mate >=0.2.8,<0.2.9`、torch/torch_musa `>=2.9.0,<2.9.1` | 0.2.8 签名新增 `return_max_logits`、`bwd_backend`；请求 max logits 或 MUBIN backward 时原样委派 |

Python 3.12 下 `python_compat` 的 typing backport 会因名称已存在自动拒绝，不需修改。

## 验证

全部在上述新镜像、单卡 MTT S5000 上执行（adaptor 以 `PYTHONPATH=src` 加载，未安装进镜像）。

| 检查 | 结果 |
|---|---|
| 定向单元测试（flash_gqa、fa2_unequal、mate_sink、attention_ops、sdpa_flash256、patch_signatures、image_version_gates、flash_attention_probes、ledger、transformers_flash_loader） | 969 passed、3 skipped（HF 5.16/5.17 专用 backport，镜像为 4.57） |
| 其中设备用例 `test_real_flash256`（含 graph capture）、`test_real_te_attention_with_head_dim_256_runs_on_mate` | 通过 |
| `flash_gqa_smoke.py`（dense-gqa，D256/D128、重算、确定性） | 24 PASS |
| `flash_varlen_window_smoke.py`（原生 (-1,0)，no_grad + checkpoint） | 4 PASS |
| `mate_sink_smoke.py`（0.2.8 变体：dense、packed、窗口、两种 sink-only） | passed |
| HF 5.16.1 `fa2_unequal_smoke.py` BF16 / FP16 | 各 11 PASS |
| HF 5.16.1 `fa2_unequal_capture_smoke.py` BF16 / FP16 | 各 16 PASS |
| HF 5.16.1 `fa2_features_smoke.py` | 25 PASS |
| ruff 0.16.8、black 23.12.1（全仓）、isort、`check_docs.py` | 通过 |
| 全量 `scripts/ci/unit-tests.sh`（改动中间版本） | 63 failed / 4189 passed / 48 skipped；同 63 项在未改动的 b7bd890 上重跑 62 项同样失败（新镜像环境：transformers 4.57、ms-swift、未安装的自动加载入口等），唯一差异 `test_ledger` 已修复 |

删除 `fa2-dense-unequal` 的尝试被否决：关闭该补丁时 HF 5.16.1 smoke 在宽度 4/12 失败
（`head_size should be a multiple of 8`），故保留。

## 限制

- 仅单卡算子 / 入口级验证，未跑端到端训练。
- HF 路径在独立目录的 transformers 5.16.1 上验证；镜像自带 4.57.0 不在任何 HF 补丁门控内。
- MATE 0.2.5–0.2.7 未在本轮测量，相应门控保持排除。
- MUBIN 404 为厂商发布问题，本包只在自身调用点绕开，其他直接调用 MATE `auto` 的代码仍会失败。
