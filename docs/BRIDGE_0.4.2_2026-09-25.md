# 2026-09-25 Megatron-Bridge 0.4.2 on Megatron-Core 0.19：验证记录

本记录是 [PATCH_LEDGER](PATCH_LEDGER.md) 中 Megatron-Bridge 套件（`megatron_bridge`）与
`torch.cuda.compat-layer` 新增两项（OOM observer 别名、TF32 对齐）的证据来源。源码核对、
单元测试与上游单测全量对照分开登记；本页不代表 Bridge 的完整训练入口已验收。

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
