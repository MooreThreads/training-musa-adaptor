# 上游测试批量验证

[测试指南](../../docs/testing.md) · [兼容性](../../docs/compatibility.md)

这些脚本在指定的 Megatron-Core / Megatron-Bridge 源码 checkout 上逐文件运行上游单测，
保存命令、版本、原始日志和结果。它们用于专用设备验收，不属于常规 CPU CI，
也不会把历史失败数量当作允许的新失败预算。

## 环境准备

使用相互匹配的 MUSA、torchada、TE 和目标框架依赖，预先准备上游测试所需数据和可选测试包。
Megatron 的 fixture 可能使用 `/opt/data`，具体内容以被测 checkout 的 conftest 为准。
按实际测试安装 pytest-mock、ModelOpt 等依赖；不要靠批量升级厂商栈解决导入错误。

在开始前确认设备空闲。默认 Megatron runner 使用 8 卡；Bridge 使用四组双卡。
输出目录放在源码仓库外，Bridge worker 在隔离工作目录中运行，避免上游 fixture 清理当前目录。
历史镜像准备方法及验证结果见[环境记录](../../docs/archive/UPSTREAM_SWEEP_2026-09-30.md)。

## 运行

从本仓库根目录执行，路径替换为实际 checkout：

```bash
python3 scripts/ut_sweep/sweep_megatron.py \
  --ml /path/to/Megatron-LM \
  --engine new --out /path/to/results/megatron

python3 scripts/ut_sweep/sweep_bridge.py \
  --bridge /path/to/Megatron-Bridge --ml /path/to/Megatron-LM \
  --engine new --out /path/to/results/bridge
```

`--engine new` 启用 training-musa-adaptor；`--engine none` 运行脚本定义的无适配器对照环境。
两组实验仍需核对实际导入、其他 entry point 和运行配置，不能仅凭参数名认定环境完全相同。

| 参数 | 用途 |
|---|---|
| `--python` | 指定解释器，默认当前解释器 |
| `--only` | 按测试文件路径子串筛选 |
| `--list` | 从文件读取测试路径，相对被测源码根目录 |
| `--limit` | 限制文件数 |
| `--timeout` | 单文件超时，默认 900 秒 |
| `--force` | 重跑已经有结果的文件 |
| Bridge `--groups` / `--workers` | 配置设备组与并发 worker |
| Megatron `--env` | 添加该轮运行的 KEY=VALUE 环境项 |

完整参数以各脚本 `--help` 为准。已完成文件默认跳过；续跑时保持软件和配置一致，
更换版本或配置应使用新的输出目录。例：

```bash
python3 scripts/ut_sweep/sweep_megatron.py \
  --ml /path/to/Megatron-LM --engine new \
  --only unit_tests/test_basic.py --out /path/to/results/basic
```

## 运行机制

- Core 版本元数据由指定 checkout 的 `package_info.py` 生成，避免拿安装环境中另一份版本进行门控。
- Bridge 只通过 shim 暴露 Core 的 `megatron` 包，防止 Core 的 `examples / tools` 遮蔽 Bridge 同名包。
- Bridge 默认排除 diffusion 文件和 `pleasefixme` marker；这部分不能计入已完成验证。
- Bridge 对检测到的端口冲突文件做串行重跑，保留原记录。
- 超时和退出阶段卡住会被终止并记录。pytest 打出通过汇总不代表分布式 teardown 正常。

## 读取结果

```text
<out>/
├── manifest.json           命令、版本、引擎与文件范围
├── results/<slug>.json     退出码、耗时、计数与失败摘要
├── results/<slug>.log      pytest 输出
└── logs/ 或 scratch/       原始运行日志与 worker 工作目录
```

分析时分别记录 passed、failed、error、skipped、timeout 和未运行范围。
对比相同 node ID 的原始 outcome、触发路径和环境，再判断是否回归；总通过数相近不构成等价证据。
端口冲突重试成功与首次运行失败均保留，不覆盖原记录。

发现导入失败先核对实际解释器、模块路径、版本和依赖；数值或执行失败保留输入、随机种子和
完整 traceback。结果回填[逐 ID 台账](../../docs/PATCH_LEDGER.md)时，仅更新本轮真实覆盖的范围。
