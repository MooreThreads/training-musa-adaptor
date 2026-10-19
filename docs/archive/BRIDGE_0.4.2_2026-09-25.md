> 新基础镜像 `v2.2.0-rc5-20261016` 请先读 [RC5 依赖核对与训练 SOP](MEGATRON_BRIDGE_RC5_QWEN_EXAMPLE_2026-10-19.md)。
> 下文版本与结果保留为历史记录；RC5 已有的 torchada / MATE / TileLang / TVM FFI 不按旧清单降级或重复重装。

# 2026-09-25 Megatron-Bridge 0.4.2 on Megatron-Core 0.19：验证记录

本记录是 [PATCH_LEDGER](../PATCH_LEDGER.md) 中 Megatron-Bridge 套件（`megatron_bridge`）与
`torch.cuda.compat-layer` 新增两项（OOM observer 别名、TF32 对齐）的证据来源。源码核对、
单元测试、上游单测全量对照与 Qwen3-VL-32B 训练对齐分开登记；训练入口只验收了下文这一条
路径（Qwen3-VL + 预加载 VLM 数据），energon 数据路径、profiler 插件与其他模型不在其内。

## 环境

| 项目 | 值 |
|---|---|
| 主机 / 容器 | worker35020 / `jy_2.1.7_dev`，8 × MTT S5000 |
| Python / torch / torch_musa | 3.10.12 / 2.7.1.post1 / 2.7.1.post1 |
| MT-TE / mate / transformers / torchada | 2.0.0+1dfcd675 / 0.2.3 / 4.57.0+musa / 0.1.86 |
| Megatron-Core | `Megatron-LM-core_v0.19.0` 源码树（`package_info` 0.19.1），经仅含 `megatron` 软链的目录上 `PYTHONPATH`，另附 `megatron_core-0.19.1.dist-info` 供门控读取 |
| Megatron-Bridge | 0.4.2 源码树（`/ipfs/jingyuan/new_mbridge/Megatron-Bridge-0.4.2`），`PYTHONPATH` 指向 `src`，**无发行元数据**，未修改 |
| 本包 | 分支 `mbridge-v0.4.2-dev`（自 `v0.19.0-dev` d2a471a），隔离 venv，旧引擎 megatron-musa-patch 在该 venv 内不可见 |

nvrx（需 glibc 2.39）、transformers 5 系列模型（NemotronH）未安装，按环境缺口登记，与旧仓库
Bridge 轮次相同。

## 上游单测全量方法

与 megatron-musa-patch 的 Bridge 轮次同一方法（脚本复制到仓库外任务目录，未改动原报告目录）：
`tests/unit_tests`（去掉 `diffusion`）214 个文件，每个文件一个 pytest 进程、2 卡、`-m "not
pleasefixme"`、900 s 上限，4 个 worker 并行，端口冲突文件自动串行重跑。对照基准为旧仓库
`musa-test-report/bridge-0.4.2/dev/round3`（仅设备层两项修复）与 `round5-swiftport`
（再加全部 Bridge 功能补丁），两轮结果相同：4773 passed / 71 failed / 19 error。

## 结果

| 轮次 | 代码 | passed | failed | error | 相对旧 round3/round5 |
|---|---|---:|---:|---:|---|
| B0 | `v0.19.0-dev` d2a471a（无 Bridge 专项改动） | 4767 | 77 | 19 | 6 条回归，0 条修复 |
| B1 | 本分支（设备层两项 + 20 个 Bridge 补丁） | 4773 | 71 | 19 | 与旧 round5 逐条相同：0 回归、0 修复、无文件状态变化；相对 B0 修复 6 条、0 回归 |

B0 的 6 条回归正是设备层缺口：`training/utils/test_train_utils.py::TestStartMemoryHistoryRecording`
5 条（`torch._C._cuda_attach_out_of_memory_observer` 在 MUSA 构建与 torchada 中都不存在）与
`models/qwen_vl/modelling_qwen3_vl/test_rope.py::test_qwen3_vl_text_rotary_embedding` 1 条
（torch_musa 忽略标准 TF32 开关且默认开启，RoPE 角度误差 0.342）。

B1 余下 94 条失败/错误与旧仓库 Bridge 轮次逐条相同，均为已登记的非本包问题：nvrx 需 glibc 2.39
（32）、transformers 4.57 无 NemotronH（29）、MT-TE 2.0 缺少 TE≥2.7 API（19）、verl 的 `scripts`
包遮蔽（6）、core 0.19 相对 Bridge 固定的 0.17.1 的差异（3）、测试断言 `device.type == "cuda"`（2）、
multi-storage-client（2）、发行 tarball 检查（1）。结果目录：任务目录 `bridge/B0-d2a471a/`、
`bridge/B1-wt/`。

## 本包测试

| 项目 | 结果 |
|---|---|
| `bash scripts/ci/lint.sh` | 退出码 0（ruff / black / isort / mypy 46 文件） |
| `pytest tests`（设备隐藏） | 767 passed；失败与错误集合与 `main` 逐条相同 |
| `test_torch_cuda.py -k "oom or tf32"`（设备可见） | 10 passed（含真实 OOM 触发与 fp32 RoPE 角度两项设备用例） |
| `test_megatron_bridge.py`（`TMA_RUN_INTEGRATION=1`，真实 Bridge 0.4.2） | 38 passed：20 个补丁在真实 Bridge 上全部 applied、视觉形状缓存与上游逐位一致、MUSA RoPE 与 patch-embed 数值对照 |

## 设计说明

- Bridge 以源码树加载时没有 `megatron-bridge` 元数据，`>=0.4.2,<0.4.3` 门控不作判定；携带上游
  函数重写体的补丁以 0.4.2 源码的 sha256 守卫（`_compat.source_digest_matches`），不一致即拒绝。
- 实现与注册同在 `patches/megatron_bridge/*.py`，torch/numpy 只在函数内导入；类型注解经
  `TYPE_CHECKING` 引入。需要的 `nn.Conv3d` 子类在首次使用时构建，并以模块级 `__getattr__`
  暴露，保证 pickle/深拷贝。
- `EnergonProvider` 与 `pad_or_truncate_pos_to_len` 被 Bridge 其他模块按名导入（前者 3 处、后者
  `qwen3_vl_step.py` 与 `training/vlm_step.py`），显式声明 `rebind_prefixes=("megatron.bridge",)`；
  其余目标在调用时查找，不需要别名修复。

## Qwen3-VL-32B LLaVA-Pretrain bf16 训练对齐

与 megatron-musa-patch 的 Bridge 精度对齐（`musa-test-report/bridge-0.4.2/oldbridge-ab`）同一脚本、
同一 HF 权重、同一数据与配置，只把 MUSA 适配换成本包，另跑一轮 50 步重复作噪声基线。启动脚本与
训练脚本复制到任务目录 `bridge/ab/`，仅改解释器（本分支 92e9a63 的非可编辑安装 venv）、加
`megatron_core-0.19.1.dist-info`、关闭旧引擎（`MEGATRON_MUSA_PATCH=0`、`_AUTOLOAD=0`）；
原报告目录未改动。

| 项目 | 值 |
|---|---|
| 模型 / 数据 | Qwen3-VL-32B-Instruct（HF 权重）/ LLaVA-Pretrain，`PreloadedVLMConversationProvider` |
| 并行与批 | 8 卡，TP1 PP8（首/末 stage 4/6 层），MBS 2，GBS 64，SEQ 2048 |
| 精度与优化器 | bf16（`ENABLE_FP8=0`），LR = MIN_LR = 1e-6，warmup 10，优化器 CPU offload 0.4 |
| 其他 | full/uniform 重算 1 层，LLM/ViT/aligner 全部可训练，`checkpoint.save=null` |
| 轮次 | `tma_200_r1`（200 步）、`tma_50_r2`（50 步重复），均退出码 0，无 skipped / nan 迭代 |

对照（只读引用旧日志）：old = Bridge dev-v0.4.1 + Core 0.16.1 + megatron-lm-musa-patch rc2；
new = Bridge 0.4.2 + Core 0.19 + megatron-musa-patch（本包移植的来源）；两者各有 200 步与 50 步重复。
进程内补丁报告：67 applied / 21 skipped / 11 pending / 0 failed。本路径上生效的 Bridge 补丁为
Qwen3-VL 模型、视觉、step、RoPE、patch-embed 与 mrope-3d padding 共 14 个；两个 task-encoder、
两个 energon chatml 与 profiler 补丁不在该路径上（pending），`energon.provider.optional-test-loader`
已应用但本路径未使用 energon。

### loss（逐步相对差 |b−a|/a 的均值 / 最大值）

| 区间 | old 自身重复 | new 自身重复 | 本包自身重复 | old vs new | new vs 本包 | old vs 本包 |
|---|---|---|---|---|---|---|
| 1–50 | 0.400% / 3.953% | 0.699% / 9.957% | 0.146% / 0.692% | 0.932% / 11.289% | 0.891% / 10.755% | 0.483% / 4.048% |
| 26–50 | 0.171% / 0.327% | 0.231% / 0.526% | 0.175% / 0.692% | 0.286% / 0.888% | 0.216% / 0.502% | 0.294% / 0.879% |
| 1–200 | — | — | — | 0.484% / 11.289% | 0.384% / 10.755% | 0.329% / 4.048% |
| 51–200 | — | — | — | 0.334% / 1.109% | 0.216% / 0.674% | 0.278% / 1.253% |

- 第 1 步（相同权重与批次的纯前向）：本包两轮与 new 两轮均为 6.059510，old 为 6.037337；
  第 2 步本包与 new 同为 5.868074，此后按 bf16 非确定性发散。
- 最大单步差出现在 warmup 结束后的陡降段（第 15 步：new 自身重复 −10.0%，本包 −10.8%，
  old −10.1%，均相对 `new_200_r1`），与噪声基线同量级。
- 区间均值 191–200 步：old 2.3664，new 2.3600，本包 2.3624；51 步以后本包与 new 的差低于
  old 与 new 之间的差，无系统性偏移。

### 步时（第 11 步起，ms）

| 轮次 | 均值 | 标准差 | 最小 | 最大 |
|---|---:|---:|---:|---:|
| old_200_r1 | 22024 | 603 | 21201 | 24088 |
| new_200_r1 | 22369 | 740 | 21454 | 24578 |
| 本包 tma_200_r1 | 22183 | 599 | 21492 | 24623 |
| old_50_r2 | 22476 | 644 | 21427 | 23925 |
| new_50_r2 | 22930 | 671 | 21793 | 24578 |
| 本包 tma_50_r2 | 22966 | 778 | 21766 | 24576 |

结论：本包在该路径上与 megatron-musa-patch 的 0.19 适配在 loss 与步时上一致，差异处于同栈
run-to-run 噪声范围内。日志、驱动与分析脚本：任务目录 `bridge/ab/`（`tma_200_r1.log`、
`tma_50_r2.log`、`run_ab.sh`、`analyse_tma.py`）。
