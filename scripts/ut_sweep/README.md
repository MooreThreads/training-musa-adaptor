# 上游测试批量验证

[测试指南](../../docs/testing.md) · [兼容性](../../docs/compatibility.md)

这两个脚本逐文件运行上游单元测试，适合在专用 MUSA 设备上做适配和回归验证。
从[试跑一个文件](#运行)开始，再按[完整流程](#完整一轮的标准流程)扩大范围。
**脚本退出 0 仅表示批处理结束**，请核对[每个文件的结果](#读取结果)。

| 脚本 | 默认执行方式 | 默认范围 |
|---|---|---|
| [Megatron-Core](sweep_megatron.py) | 每个文件启动一次 8 进程 torchrun，文件间串行 | `tests/unit_tests/` 下的 `test_*.py`，排除 `experimental` 用例 |
| [Megatron-Bridge](sweep_bridge.py) | 每个文件启动一个 pytest 进程，默认四组双卡并行 | 同一测试目录，自动搜索时排除 `diffusion/`，始终排除 `pleasefixme` 用例 |

Core 可用 `--experimental` 单独跑源码含 `mark.experimental` 的文件中的实验用例。
Bridge 可用 `--list` 显式指定 diffusion 文件，但仍会排除 `pleasefixme`。要补跑这些用例，
请在隔离工作目录复用 Bridge worker 的解释器、版本 shim、`PYTHONPATH` 和可见设备，
将 [worker 命令](sweep_bridge.py)中的 `-m "not pleasefixme"` 换成 `-m pleasefixme` 单独执行。
上游其他测试目录、被排除或跳过的用例应另列。

## 环境准备

使用相互匹配的 MUSA、torchada、TE 和目标框架依赖，预先准备上游测试所需数据和可选测试包。
Megatron 的 fixture 可能使用 `/opt/data`，具体内容以被测 checkout 的 conftest 为准。
按实际测试安装 pytest-mock、ModelOpt 等依赖；不要靠批量升级厂商栈解决导入错误。

先确认已获分配的设备空闲。同一台机器的多个容器共用 8 张卡时，串行安排各轮，
每轮开始前用 `mthreads-gmi` 确认 8 张卡显存占用为 0 且无残留进程。
输出目录放在源码仓库外，Bridge worker
在隔离工作目录中运行，避免上游 fixture 清理当前目录。
历史镜像准备方法（2026-09-30 轮）、RC5（torch_musa 2.9.0、TE 2.13）依赖补齐（2026-10-20 轮）
与 2026-10-21 轮结果判读的结论已并入[台账](../../docs/PATCH_LEDGER.md)。

Bridge 0.7.1 的 Slurm conversion wrapper 使用 `git rev-parse --show-toplevel` 解析挂载目录。
运行 `conversion/launcher/test_slurm_examples.py` 时应使用有 Git 元数据的源码工作树。
验证发行版 tarball 时，可将归档解压到单独目录，校验文件后用 `git init` 初始化该目录，
再以 `--bridge` 选中它。

## 运行

从本仓库根目录执行，替换源码和结果路径。先用 `--only` 试跑一个文件，
检查 `manifest.json` 中的文件数，并确认有实际通过的用例且没有超时。

```bash
python3 scripts/ut_sweep/sweep_megatron.py \
  --ml /path/to/Megatron-LM --engine new \
  --only unit_tests/test_basic.py --out /path/to/results/pilot-core

python3 scripts/ut_sweep/sweep_bridge.py \
  --bridge /path/to/Megatron-Bridge --ml /path/to/Megatron-LM --engine new \
  --only training/utils/test_train_utils.py --workers 1 --groups '0,1' \
  --out /path/to/results/pilot-bridge
```

`--engine new` 把脚本所在仓库的 `src/` 加入子进程的 `PYTHONPATH`，
由测试工具 [`tma_pytest`](tma_pytest.py) 负责激活 TMA。上游代码无需改动，
这一路径不验证发行包的自动激活。
`--engine none` 使用原生 pytest，并设 `TRAINING_MUSA_ADAPTOR_AUTOLOAD=0`。
两种模式都会先清除继承的 `TRAINING_MUSA_ADAPTOR*` 环境变量。
做对照时核对实际导入路径、其他入口、测试 fixture 和环境设置。

| 参数 | 用途 |
|---|---|
| `--python` | 指定解释器，默认当前解释器 |
| `--only` | 按测试文件路径子串筛选 |
| `--list` | 从文件读取测试路径，相对被测源码根目录 |
| `--limit` | 限制文件数 |
| `--timeout` | 单文件超时，默认 900 秒 |
| `--force` | 重跑并覆盖已有结果。保留原始证据时使用新的输出目录 |
| Bridge `--groups` / `--workers` | 配置设备组与并发 worker |
| 两个 runner 的 `--extra-pythonpath` | 为 worker 添加独立的测试依赖目录，可重复指定。所选 Bridge、Core 与适配器源码优先。 |
| Core `--env` | 追加 `KEY=VALUE` 环境项，可重复指定，在清理继承的 TMA 变量之后生效 |

完整参数见各脚本的 `--help`。即使上轮失败或超时，已有结果文件也会默认跳过。
续跑时保持软件和配置一致，更换版本或配置时使用新目录。

## 完整一轮的标准流程

固定 TMA 与上游源码快照，记录提交、工作区差异、版本和影响本轮的环境设置。
下面示例适用于已提交的 TMA 版本。若要验证工作区改动，请另存实际参与测试的源码。
分享记录前检查包来源、路径和日志，移除凭据等敏感信息。

```bash
SRC=/path/to/training-musa-adaptor
ML=/path/to/Megatron-LM
BR=/path/to/Megatron-Bridge
R=$(mktemp -d /tmp/tma-upstream.XXXXXX)
A="$R/adapter"
mkdir "$A"
git -C "$SRC" rev-parse HEAD > "$R/adapter_source.txt"
git -C "$SRC" archive HEAD | tar -x -C "$A"
python3 -m pip freeze > "$R/packages.txt"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTEST_ADDOPTS
```

在 `"$A"` 目录用上节命令试跑，确认设备、用例和环境符合预期，再在同一 shell 运行默认范围。
以下命令共用同一组 8 张卡，按顺序执行。

```bash
python3 "$A/scripts/ut_sweep/sweep_bridge.py" --bridge "$BR" --ml "$ML" --engine new --out "$R/bridge"
python3 "$A/scripts/ut_sweep/sweep_megatron.py" --ml "$ML" --engine new --out "$R/core"
```

运行前记录被测 Core / Bridge 源码文件的 SHA256，结束后重新计算，确认测试没有改写上游源码
（2026-10-21 的 3893 个文件前后一致）。可用 `nohup` 后台运行，并按 `results/*.json` 数量是否增长判断停滞；
单个文件可能运行到 `--timeout`，停滞阈值要大于它。RC5 上 Core 364 个文件合计约 6.3 小时，
Bridge 214 个文件的单文件耗时合计约 1.2 小时。

对比两轮时，按同一 node ID 逐条比较 outcome 与失败信息。超时或 abort 的文件可能只留下部分用例结果，
不能把缺失记录当作上一轮通过。怀疑回归的文件用 `--list` 和更长的 `--timeout`（如 1800）
单独复跑多次，确认概率后再下结论。

## 运行机制

Core 0.20.1 的 runner 默认在上游 conftest 加载前按 torchrun 的 `LOCAL_RANK` 绑定 MUSA 设备。
结果中的 `worker_devices` 记录 rank、逻辑设备及可见卡掩码。传入
`--env TMA_SWEEP_BIND_LOCAL_RANK=0` 可对照未绑定的启动方式。
`--upstream-fixtures` 只关闭下述 Core 测试插件，设备绑定和 Gloo 设置需分别核对。

- 两个 runner 都接受可重复的 `--extra-pythonpath DIR`。各 worker 按参数顺序在源码后加载这些隔离依赖，绝对路径同时记入 `manifest.json`。例如，Core 的数据预处理 UT 可传入按其 `uv.lock` 准备的 `gigatoken` 包目录。
- Core 版本元数据由指定 checkout 的 `package_info.py` 生成，避免拿安装环境中另一份版本进行门控。
- Core 0.20.1 的 MFSDP v2 [分配器插件](tma_core_mfsdp_allocator.py)核对[测试文件](tma_core_mfsdp_files.py)、fixture 和版本，仅为 MUSA 普通分配绕过 fixture 的 NCCL 分配器选择。图捕获、DBuffer、重叠通信等文件按用例判断，要求对称内存的用例保留上游初始化。设备网格、分片、反向、内存断言和清理由上游执行。各 rank 在 `mfsdp-ordinary-allocator.jsonl` 记录实际设备。
- Core 0.20.1 的 `data/test_bin_reader.py` 使用本地对象存储 fixture。插件为该用例启用已安装的 MSC，在原始 GitLab runner 词表缺失时复用 `/opt/data/tokenizers/megatron` 下经 SHA-256 校验的 GPT2 词表，随后恢复状态。用 `--upstream-fixtures` 可运行原始环境配置。
- Core 0.20.1 的 hash-router checkpoint 文件在设置 TP 拓扑前先对共享目录执行分布式 barrier。逐文件运行时，sweep 通过 Core 自己的 `Utils.initialize_distributed()` 建立默认通信组。原始用例自行执行 TP1 ↔ TP8 保存、加载和映射表比对，原始 session fixture 释放通信组。`--upstream-fixtures` 可复现全新进程里的原始初始化顺序。
- 对 `tests/unit_tests/determinism/` 和同样导入确定性测试工具的 `tests/unit_tests/resharding/test_copy_services.py`，Core 的 `--engine new` 启用已核验的 fixture 恢复逻辑。`torch.testing._internal.common_utils` 冻结后端配置后，Core 0.20.1 的清理函数需要在 PyTorch 的配置上下文内恢复先前设置。插件核对清理源码及 torch / torch-musa 版本，逐项检查设置与冻结状态，并将成功的恢复写入各 rank 的 `torch-settings-restore.jsonl`。通过 `--upstream-fixtures` 可复现上游直接写入冻结配置的行为；该参数与实际 worker 命令均有记录。
- Core 0.20.1 的 `training/test_param_norm.py` 和 `transformer/moe/test_aux_loss.py` 会在同一进程内反复重建 Gloo 子组。8 卡 S5000 上各有一次捕获到单个 rank 的 `connectFullMesh: Connection closed by peer`，其他 rank 等待后续集合通信。适配模式对这两个文件默认采用 PyTorch 的 `TORCH_GLOO_LAZY_INIT=1` 按需建连，原始整文件分别完成 14 passed / 3 skipped 和 74 passed。已有环境值和 `--env TORCH_GLOO_LAZY_INIT=0` 优先，每个文件的结果记录实际值。
- Bridge runner 与两个 Qwen-VL 示例从所选 Bridge 的 `src/megatron/bridge/package_info.py` 读取发行版本。shim 按 Bridge/Core 版本组合生成元数据，并仅暴露 Core 的 `megatron` 包。版本门控与实际导入的源码一致，Bridge 的 `examples` 和 `tools` 也可以正常导入。
- Bridge 多组并行时，若日志出现 `EADDRINUSE`，先将原始结果和日志复制到 `results_port_collision/`，再用第一组设备串行重跑。
- 超时和退出阶段卡住会被终止并记录。pytest 打出通过汇总不代表分布式 teardown 正常。

## 读取结果

```text
<out>/
├── manifest.json           命令、版本、引擎与文件范围
├── results/<slug>.json     退出码、耗时、计数与失败摘要
├── results/<slug>.log      pytest 输出
└── logs/ 或 scratch/       原始运行日志与 worker 工作目录
```

在新输出目录中，比对 `manifest.json` 的 `files` 与实际结果数量，根据 `path` 核对目标文件。逐个检查
`results/*.json` 的 `rc`、`timed_out`、`teardown_hang`、`counts` 和 `summary`。
独立记录 passed、failed、error、skipped、timeout 和未运行范围。
Core 的摘要来自 rank 0，需另外检查 `worker_exit_statuses` 和各 rank 的原始记录。
即使所有 rank 的 pytest 已退出 0，torchrun 清理阶段挂起也可能留下
`rc=0` 和 `teardown_hang=true`。

Bridge 只保存文件摘要和文本日志，`teardown_hang` 固定为 `false`，退出挂起需结合超时与日志判断。
如需逐例对照，在试跑前通过 `--extra-pythonpath` 和 `PYTEST_PLUGINS` 加载独立的 pytest 记录插件。
按 worker 和文件分开记录收集清单、`pytest_collectreport` 和 `pytest_runtest_logreport`，
每条记录立即写盘，先确认中断后仍能区分已执行和未执行的用例。

Core 的每个 rank 在 torchrun 日志目录写入 `pytest-outcomes.jsonl`，记录用例的 call 结果，以及 setup、teardown 或收集阶段的跳过和失败。
首个失败保存在 `pytest-first-failure.log`，正常走完 pytest 时还会写入 `pytest-exit.json`。
Core runner 使用 Python 原生 traceback，避免 pytest 在错误路径打印分片参数时再次发起设备操作。
MUSA 驱动产生的设备转储默认落在该测试的日志目录，可以通过 `--env MUSA_COREDUMP_FILE=...` 指定位置。
对比相同 node ID 的原始 outcome、触发路径和环境，再判断是否回归；总通过数相近不构成等价证据。
历史失败数量不能作为允许新增失败的预算。

发现导入失败先核对实际解释器、模块路径、版本和依赖；数值或执行失败保留输入、随机种子和
完整 traceback。结果回填[逐 ID 台账](../../docs/PATCH_LEDGER.md)时，仅更新本轮真实覆盖的范围。

## 已知的不稳定文件

以下现象在 RC5 上已定位（2026-10-21 轮），判读时不要直接计为回归：

| 文件 | 现象 | 原因 |
|---|---|---|
| `training/test_param_norm.py` | 约一半概率在第 7 个用例死锁直到超时，无 traceback | 用例间重建 Gloo 组时部分 rank `connectFullMesh ... Connection closed by peer`，其余 rank 等待建组；与适配器、环境变量、网卡无关 |
| `distributed/test_reduce_scatter_with_fp32_accumulation.py` | 时而超时、时而 PASS | 各 rank 失败的用例不同，集合通信错位挂死 |
| `dist_checkpointing/test_layer_wise_optimizer.py` | 默认 900 s 下偶尔超时 | 正常运行约 850 s，复跑用 `--timeout 1800` |
| `a2a_overlap/*`、`distributed/mfsdp_v1/*` 的 FP8 参数 | 后续非 FP8 用例连带失败、abort 或挂起 | FP8 用例使 rank 分叉；FP8 不在当前支持范围 |

## 定位无报错的挂死

分布式用例在 `try` 中抛异常后，`finally` 里的 `Utils.destroy_model_parallel()` 会进入 barrier；
其他 rank 若还在别的集合操作上，就形成互锁，异常要到用例结束才会打印，因此日志里没有错误。

1. 用 `py-spy dump --pid <worker pid>` 查看每个 rank 的 Python 栈。各 rank 停在**不同**的集合操作上
   （例如一部分在 `barrier`、一部分在 `new_group`）时，需进一步核对是否发生互锁。
   `--locals` 可查看参数化取值。
2. 在 barrier 前把每个 rank 当前的异常落盘。下面的插件放在仓库外的目录，追加到 `PYTHONPATH`，
   并给 pytest 加 `-p capture_exc`；它只包装测试工具函数，不修改上游测试：

```python
"""capture_exc.py: record the exception each rank carries into destroy_model_parallel."""
import os
import sys
import traceback


def pytest_configure(config):
    from tests.unit_tests.test_utilities import Utils

    original = Utils.destroy_model_parallel
    path = os.path.join(os.environ.get("EXC_CAPTURE_DIR", "."), f"rank{os.environ.get('RANK')}.log")

    def destroy_model_parallel():
        etype, value, tb = sys.exc_info()
        if etype is not None:
            with open(path, "a") as fh:
                fh.write("".join(traceback.format_exception(etype, value, tb)))
        return original()

    Utils.destroy_model_parallel = staticmethod(destroy_model_parallel)
```

直接运行单个文件时，沿用 runner 的命令形式（在被测 Core 根目录、8 卡）：

```bash
# RUNNER_PYTHONPATH 使用本轮 Core worker 的实际设置，输出目录需预先创建。
EXC_CAPTURE_DIR=/path/to/capture PYTHONPATH="${RUNNER_PYTHONPATH:?}:/path/to/plugin_dir" \
  timeout 600 python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m tma_pytest tests/unit_tests/training/test_param_norm.py -o addopts= -q -p capture_exc
```

runner 的 `PYTHONPATH` 可从运行中 worker 的 `/proc/<pid>/environ` 读取，
或按 `manifest.json` 的 `env_overrides` 重建。
