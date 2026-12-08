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
历史镜像准备方法（2026-09-30 轮）、RC5（torch_musa 2.9.0、TE 2.13）依赖补齐（2026-10-20 轮）
与最近一轮全量结果判读（2026-10-21 轮）的结论已并入[台账](../../docs/PATCH_LEDGER.md)。
同一台机器的多个容器共用 8 张卡时必须串行占卡：每轮开始前确认 `mthreads-gmi` 显示 8 张卡显存为 0 且无残留进程。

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
| 两个 runner 的 `--extra-pythonpath` | 为 worker 添加独立的测试依赖目录，可重复指定。所选 Bridge、Core 与适配器源码优先。 |
| Megatron `--env` | 添加该轮运行的 KEY=VALUE 环境项 |

完整参数以各脚本 `--help` 为准。已完成文件默认跳过；续跑时保持软件和配置一致，
更换版本或配置应使用新的输出目录。例：

```bash
python3 scripts/ut_sweep/sweep_megatron.py \
  --ml /path/to/Megatron-LM --engine new \
  --only unit_tests/test_basic.py --out /path/to/results/basic
```

MFSDP v2 的普通分配用例在本地分配器上运行。图捕获、DBuffer 和通信重叠文件按原始测试参数选择 fixture；请求对称内存的用例继续执行上游的分配器初始化。

Core 0.20.1 的 runner 在加载上游 conftest 之前按 torchrun 的 `LOCAL_RANK` 绑定 MUSA 设备。每个结果的 `worker_devices` 记录 rank、逻辑设备及可见卡掩码。对照实验可传 `--env TMA_SWEEP_BIND_LOCAL_RANK=0` 重放未绑定的启动方式。

## 完整一轮的标准流程

runner 从**脚本所在仓库**的 `src` 导入适配器（`--engine new`），不读取已安装的发行包。
要验证某个适配器版本，应从该版本的快照目录运行脚本，而不是从会继续修改的工作区运行。
runner 继承启动 shell 的环境，`manifest.json` 只记录适配器相关变量，因此要从干净的 shell 启动并另存环境。

```bash
SRC=/path/to/training-musa-adaptor          # 待验证的适配器 checkout
ML=/path/to/Megatron-LM                     # 被测 Core 源码
BR=/path/to/Megatron-Bridge                 # 被测 Bridge 源码
R=/path/to/results/upstream_$(date +%Y%m%d)  # 新目录，不复用
mkdir -p "$R/adapter"
(cd "$SRC" && git rev-parse HEAD && git status --short) > "$R/adapter_source.txt"
(cd "$SRC" && tar cf - --exclude=.git --exclude=__pycache__ .) | (cd "$R/adapter" && tar xf -)
pip freeze > "$R/packages.txt"; env | sort > "$R/env.txt"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTEST_ADDOPTS MUSA_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
A="$R/adapter"

# 1. pilot：各跑一个文件，确认有 passed 且未超时，再开始全量
python3 "$A/scripts/ut_sweep/sweep_megatron.py" --ml "$ML" --engine new \
  --only unit_tests/test_basic.py --timeout 300 --out "$R/pilot-core"
python3 "$A/scripts/ut_sweep/sweep_bridge.py" --bridge "$BR" --ml "$ML" --engine new \
  --only training/utils/test_train_utils.py --workers 1 --groups '0,1' --timeout 300 --out "$R/pilot-bridge"

# 2. 全量：Bridge 四组双卡并行，Core 8 卡串行
python3 "$A/scripts/ut_sweep/sweep_bridge.py" --bridge "$BR" --ml "$ML" --engine new --out "$R/bridge"
python3 "$A/scripts/ut_sweep/sweep_megatron.py" --ml "$ML" --engine new --out "$R/core"
```

全量前记录被测 Core / Bridge 源码文件的 SHA256，结束后重新计算，确认测试没有改写上游源码
（2026-10-21 的 3893 个文件前后一致）。用 `nohup` 后台运行，并按 `results/*.json` 数量是否增长判断停滞；
单个文件可能运行到 `--timeout`，停滞阈值要大于它。RC5 上 Core 364 个文件合计约 6.3 小时，
Bridge 214 个文件的单文件耗时合计约 1.2 小时。

对比两轮时，同一 node ID 逐条比较 outcome 与失败信息；一轮中超时或 abort 的文件没有逐用例结果，
它在下一轮出现的失败不是“新增回归”。怀疑回归的文件用 `--list` 和更长的 `--timeout`（如 1800）
单独复跑多次，确认概率后再下结论。

## 运行机制

- 两个 runner 都接受可重复的 `--extra-pythonpath DIR`。各 worker 按参数顺序在源码后加载这些隔离依赖，绝对路径同时记入 `manifest.json`。例如，Core 的数据预处理 UT 可传入按其 `uv.lock` 准备的 `gigatoken` 包目录。
- Core 版本元数据由指定 checkout 的 `package_info.py` 生成，避免拿安装环境中另一份版本进行门控。
- Core 0.20.1 的 MFSDP v2 普通分配用例覆盖参数、checkpoint、内存统计、gather/scatter、流水线及专家并行。S5000 的适配模式核对这六个测试文件及 fixture 源码，只在该 fixture 为 MUSA 本地参数选择分配器时绕过 CUDA 的 NCCL 设置。原来的设备网格、分片、反向、内存断言和清理均由上游执行。每个 rank 在 `mfsdp-ordinary-allocator.jsonl` 记录实际设备。`--upstream-fixtures` 可复现原始分配器选择。
- Core 0.20.1 的 `data/test_bin_reader.py` 使用本地对象存储 fixture。插件为该用例启用已安装的 MSC，在原始 GitLab runner 词表缺失时复用 `/opt/data/tokenizers/megatron` 下经 SHA-256 校验的 GPT2 词表，随后恢复状态。用 `--upstream-fixtures` 可运行原始环境配置。
- Core 0.20.1 的 hash-router checkpoint 文件在设置 TP 拓扑前先对共享目录执行分布式 barrier。逐文件运行时，sweep 通过 Core 自己的 `Utils.initialize_distributed()` 建立默认通信组。原始用例自行执行 TP1 ↔ TP8 保存、加载和映射表比对，原始 session fixture 释放通信组。`--upstream-fixtures` 可复现全新进程里的原始初始化顺序。
- 对 `tests/unit_tests/determinism/` 和同样导入确定性测试工具的 `tests/unit_tests/resharding/test_copy_services.py`，Core 的 `--engine new` 启用已核验的 fixture 恢复逻辑。`torch.testing._internal.common_utils` 冻结后端配置后，Core 0.20.1 的清理函数需要在 PyTorch 的配置上下文内恢复先前设置。插件核对清理源码及 torch / torch-musa 版本，逐项检查设置与冻结状态，并将成功的恢复写入各 rank 的 `torch-settings-restore.jsonl`。通过 `--upstream-fixtures` 可复现上游直接写入冻结配置的行为；该参数与实际 worker 命令均有记录。
- Core 0.20.1 的 `training/test_param_norm.py` 和 `transformer/moe/test_aux_loss.py` 会在同一进程内反复重建 Gloo 子组。8 卡 S5000 上各有一次捕获到单个 rank 的 `connectFullMesh: Connection closed by peer`，其他 rank 等待后续集合通信。适配模式对这两个文件默认采用 PyTorch 的 `TORCH_GLOO_LAZY_INIT=1` 按需建连，原始整文件分别完成 14 passed / 3 skipped 和 74 passed。已有环境值和 `--env TORCH_GLOO_LAZY_INIT=0` 优先，每个文件的结果记录实际值。
- Bridge runner 与两个 Qwen-VL 示例从所选 Bridge 的 `src/megatron/bridge/package_info.py` 读取发行版本。shim 按 Bridge/Core 版本组合生成元数据，并仅暴露 Core 的 `megatron` 包。版本门控与实际导入的源码一致，Bridge 的 `examples` 和 `tools` 也可以正常导入。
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
Core 的每个 rank 在 torchrun 日志目录写入 `pytest-outcomes.jsonl`，记录用例的 call 结果，以及 setup、teardown 或收集阶段的跳过和失败。
首个失败保存在 `pytest-first-failure.log`，正常走完 pytest 时还会写入 `pytest-exit.json`。
Core runner 使用 Python 原生 traceback，避免 pytest 在错误路径打印分片参数时再次发起设备操作。
MUSA 驱动产生的设备转储默认落在该测试的日志目录，可以通过 `--env MUSA_COREDUMP_FILE=...` 指定位置。
对比相同 node ID 的原始 outcome、触发路径和环境，再判断是否回归；总通过数相近不构成等价证据。
端口冲突重试成功与首次运行失败均保留，不覆盖原记录。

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
   （例如一部分在 `barrier`、一部分在 `new_group`），就是上述互锁；`--locals` 可看到参数化取值。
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
EXC_CAPTURE_DIR=/path/to/capture PYTHONPATH=<runner 的 PYTHONPATH>:/path/to/plugin_dir \
  timeout 600 python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m tma_pytest tests/unit_tests/training/test_param_norm.py -o addopts= -q -p capture_exc
```

runner 的 `PYTHONPATH` 可从运行中 worker 的 `/proc/<pid>/environ` 读取，
或按 `manifest.json` 的 `env_overrides` 重建。


Bridge 0.7.1 的 Slurm conversion wrapper 使用 `git rev-parse --show-toplevel` 解析挂载目录。运行 `conversion/launcher/test_slurm_examples.py` 时应使用有 Git 元数据的源码工作树。在发行版 tarball 验证中，可以将同一归档解压到单独目录，校验文件后用 `git init` 初始化这个目录，再以 `--bridge` 选中它。
