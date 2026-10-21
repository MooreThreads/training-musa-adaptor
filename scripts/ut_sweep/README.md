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
历史镜像准备方法及验证结果见[环境记录](../../docs/archive/UPSTREAM_SWEEP_2026-09-30.md)；
RC5（torch_musa 2.9.0、TE 2.13）的依赖补齐见 [RC5 UT 接口修复](../../docs/archive/RC5_UT_INTERFACE_REPAIRS_2026-10-20.md)，
最近一轮全量结果与判读见 [10-21 记录](../../docs/archive/RC5_QWEN_PRETRAIN_AND_UT_2026-10-21.md)。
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
| Megatron `--env` | 添加该轮运行的 KEY=VALUE 环境项 |

完整参数以各脚本 `--help` 为准。已完成文件默认跳过；续跑时保持软件和配置一致，
更换版本或配置应使用新的输出目录。例：

```bash
python3 scripts/ut_sweep/sweep_megatron.py \
  --ml /path/to/Megatron-LM --engine new \
  --only unit_tests/test_basic.py --out /path/to/results/basic
```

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

## 已知的不稳定文件

以下现象在 RC5 上已定位，判读时不要直接计为回归（详见 [10-21 记录](../../docs/archive/RC5_QWEN_PRETRAIN_AND_UT_2026-10-21.md)）：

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
