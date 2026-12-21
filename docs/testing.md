# 测试与验证

[文档导航](README.md) · [贡献指南](../CONTRIBUTING.md)

| 要做的事 | 从哪里开始 |
|---|---|
| 验证 TMA 本身 | [本地检查](#环境与入口) · [按改动选择验证范围](#与改动相称的验证) · [CI 范围](#ci-与结果解释) |
| 给新框架做适配 | [从上游测试定位问题](#适配一个上游框架) · [编写回归](#单元测试实现原则精简且覆盖关键契约) |
| 验收真实训练场景 | [导入时序、两卡恢复与 Transformers 测试](#特殊验收入口) · [已知缺口](#专项策略与已知缺口) · [补丁台账](PATCH_LEDGER.md) |

## 适配一个上游框架

以**上游项目自己的测试集**为起点。TMA 仓库的 `tests/` 主要验证本包行为，无法代替上游测试。

1. **固定基线。** 记录上游 tag 和提交、实际导入路径、TMA 与厂商软件版本、设备及数据。
   对照上游 CI 确认测试目录、marker、并行规模和依赖，先用一个文件验证环境和结果采集。
2. **在 MUSA 上跑完整测试集。** 保存每个用例的标识、结果、首个异常和多卡日志。分开统计
   失败、收集错误、超时、跳过和未运行项，列出默认筛选排除的范围，必要时分批补跑。
3. **按根因归类。** 先排查缺包、数据和版本错配，再区分设备接口、算子、通信或恢复问题。
   对每类选一个最小复现，在新进程对照启用和禁用相关补丁的结果，确认首个出错的调用点。
4. **修复并复验。** 先为根因写回归，再[实现最小补丁](../CONTRIBUTING.md#2-实现一个-attrpatch)。
   用原始断言复跑同类失败和完整测试集，按用例对比前后结果。涉及计算时补做梯度与训练对照，
   涉及通信或恢复时按[验证范围](#与改动相称的验证)补验。将实测条件和剩余缺口写入[台账](PATCH_LEDGER.md)。

Megatron-Core 和 Megatron-Bridge 可使用[批量验证脚本](../scripts/ut_sweep/README.md)。
脚本默认各有排除项，结束后请核对实际执行的文件和用例。其他框架可参考
[Transformers 的设备配置](#在-musa-上复跑上游-transformers-测试)或
[LLaMA-Factory 的训练验证](../examples/llamafactory/VALIDATION.md)。

## 环境与入口

以下命令用于测试本地源码。请在配好运行依赖和开发工具的环境中，从本仓库根目录执行。
只检查文档时可直接运行
`python3 scripts/ci/check_docs.py`。

```bash
python3 -m pip install --no-deps -e .
python3 -m training_musa_adaptor list --suites
bash scripts/ci/quick-check.sh
bash scripts/ci/fast-tests.sh
```

`--no-deps` 不会安装依赖。请预先准备 [运行依赖和 pytest](../pyproject.toml)，静态检查工具
版本参考 [GitHub 工作流](../.github/workflows/quality.yml)。本地 hooks 使用当前环境的工具。
需要真实框架的测试还要按用例准备相应的软件栈，参见 [ms-swift 环境检查](../examples/ms_swift/README.md#1-准备运行环境)。
例如 HF 的 `kernels` 是可选依赖，缺少时
[FLA 回退测试](../tests/test_transformers_fla_cpu_fallback.py)会跳过需要 Hub 模块的分支。

| 入口 | 实际行为 |
|---|---|
| `bash scripts/ci/quick-check.sh` | ruff + black 检查 + isort 检查 + 文档检查 |
| `bash scripts/ci/fast-tests.sh` | 显式文件列表的快速核心（引擎、生命周期、激活、门控、补丁独立性、台账、导入顺序、调用签名），不依赖设备 |
| `bash scripts/ci/lint.sh` | 与 `quick-check.sh` 相同的静态检查，加上 mypy，不运行 pytest |
| `python3 scripts/ci/check_docs.py` | 离线检查 Markdown 本地链接 / 锚点及现行 Python / TOML 示例语法 |
| `bash scripts/ci/unit-tests.sh` | `python3 -u -m pytest tests -v`，逐条显示进度，限制线程并降低 CPU 调度优先级 |
| `bash scripts/ci/pre-push.sh` | 本地完整检查，依次执行 lint 和 unit-tests |
| `bash scripts/setup-dev-hooks.sh` | 可选：安装当前仓库的 pre-commit/pre-push hooks |

**执行范围。** `fast-tests.sh` 只跑一部分用例。`unit-tests.sh` 默认收集整个 `tests/`，
自身不加 marker 过滤。有 MUSA 栈时可能启动设备测试和 `*_smoke.py` 子进程。
`TMA_RUN_INTEGRATION` 仅影响显式读取它的测试。运行前检查设备占用和 `PYTEST_ADDOPTS`。

**实时进度。** `unit-tests.sh` 显示当前用例、结果与进度，pytest 仍捕获用例输出。
[pre-push hook](../.pre-commit-config.yaml) 使用 `--live` 将进度同步到控制终端，
并保留完整日志和失败退出码。失败时 pre-commit 可能重复输出日志，无终端时使用标准输出。

## 资源限制

`quick-check.sh`、`lint.sh`、`fast-tests.sh` 和 `unit-tests.sh` 共用
[`_resource_limits.sh`](../scripts/ci/_resource_limits.sh)。限制适用于检查脚本及其子进程，
包括编译器和数学库。直接运行 `python3 -m pytest` 不使用这些设置。

| 变量 | 默认值 | 作用 |
|---|---|---|
| `TMA_CI_RESERVED_CORES` | `4` | 从继承的 CPU 集合中按插槽轮流预留物理核及其超线程，至少留一个核给检查。设为 `0` 不预留 |
| `TMA_CI_MAX_CPUS` | 不额外限制 | 在预留之后进一步限制可用逻辑 CPU 数，取正整数 |
| `TMA_CI_NUM_THREADS` | `1` | 覆盖继承的 OpenMP、MKL、OpenBLAS、NumExpr 和 Rayon 等线程池大小，取正整数，最多为可用 CPU 数 |
| `TMA_UT_THREADS` | 沿用共享设置 | 仅在 `unit-tests.sh` 中额外设置 `OMP_NUM_THREADS`，不放宽共享的 `OMP_THREAD_LIMIT` 或其他已设线程池上限。设为 `0` 关闭这一步 |
| `TMA_UT_NICE` | `10` | 仅在 `unit-tests.sh` 中给 pytest 追加 nice 增量，设为 `0` 关闭追加 |

共享脚本在系统支持时将 nice 值调到至少 10。无法获取物理拓扑时按逻辑 CPU 预留，
不支持 CPU 亲和性时只限制线程和 worker 数。编译与 Black 最多使用 2 个 worker，
tokenizers 关闭额外并行，pytest 默认串行，外部启用 xdist auto 时默认使用 1 个 worker。

```bash
# 限制整个测试进程树使用的 CPU 数
TMA_CI_MAX_CPUS=2 bash scripts/ci/unit-tests.sh

# 允许各线程池使用最多 4 个线程，保留共享脚本的 nice 设置
TMA_CI_NUM_THREADS=4 TMA_UT_NICE=0 bash scripts/ci/unit-tests.sh
```

## 专项策略与已知缺口

### FP8 硬件测试

部分 FP8 设备测试带有明确原因的无条件 `pytest.mark.skip`，包括
[TE Float8 参数迁移](../tests/test_torch_cuda.py)、[HF FP8 linear](../tests/test_fp8_block.py)、
[experts](../tests/test_fp8_experts.py)、checkpoint 加载、offload、字节路由以及
[UE8M0 存储与转换](../tests/test_ue8m0.py)。它们不随 TE 版本自动恢复，仍属未验收范围。
恢复时应先核对依赖和设备，移除相应标记后保留原断言完整运行。

FP8 的参数、门控、签名、所有权和拒绝路径测试继续执行。另有独立的设备验收，例如
[DeepSpeed 双卡恢复](../tests/test_ds_context_fp8.py)要求 `TMA_RUN_INTEGRATION=1`、
TE 2.20 和两张可见的 S5000，ZeRO-2 DelayedScaling FP8 的实测结果见
[DeepSpeed 0.20.3 续验](PATCH_LEDGER.md#deepspeed-0203-续验2026-12-16)。
[LLaMA-Factory 的 TE FP8 训练](../examples/llamafactory/VALIDATION.md#八卡-fp8)
要求逐 rank 检查前向。各自的实测结果仅适用于对应组合。

### 编译与图捕获

按实际调用链区分 `torch.compile` 与 eager 图捕获。torch_musa 2.7.1 的编译相关失败
单列为 `deferred_compile` 并保留原始结果。2.9.0 已有定向编译补丁和验收，不能沿用
2.7.1 的延期分类。仅在预热后捕获 eager 图的用例仍需验收，详见
[按软件栈区分的测试范围](../AGENTS.md#9-torchcompileinductor-按软件栈区分范围2026-10-21)。

### Qwen3-VL RMSNorm 镜像差异与覆盖缺口

2026-11-16 移除 `TestRMSNormMusa.test_forward_backward_and_delegation`：
镜像内 Transformers 5.16.1 将原始 RMSNorm 提前返回为 `torch.rms_norm`，BF16 输入
和 FP32 weight 的输出变为 BF16，与官方链式实现的 FP32 不同。该差异尚未修复，
潜在舍入、梯度和训练精度影响未完成对照验证。

`tests/integration/test_rms_norm_musa.py` 保留自动激活、关闭自动通道
（AUTOLOAD=0）和按 ID 禁用三项，不再提供所删方法的前反向有限性、前向误差及
dtype 委托覆盖。adaptor 的混合 dtype 委托及按 ID 禁用会回到镜像中的原始方法，
不能撤销镜像文件内这项改写。当时仅确认三项可以收集，不能将用例减少或移除后
无该失败项视为数值验收通过。逐 ID 状态见[台账](PATCH_LEDGER.md)。

### 历史临时 skip 均已恢复

RC5 曾登记 7 个失败节点：Gemma PLE 标量与梯度、SiLU bf16 / fp16、FA2 graph
replay 与不等长解码、Flash256、MATE reduction 梯度。原因多为 capture 中新显存
分配使默认模式失效，加上 MATE 0.2.4 backward 与 TileLang / TVM 接口不匹配；
修复分别通过 `torch.musa-graph.relaxed-capture-allocation` 配置或 graph capture
补丁，MATE 0.2.8 起原生 backward 可用后 `mate.tilelang.*` 已随 RC5 旧版退役。
上述节点均已恢复执行。该轮另行登记的 23 个 FP8 硬件 skip 见[专项说明](#fp8-硬件测试)。
graph capture 并非 RC5 引入：torch_musa 2.7.1 与 2.9.0 在相同 MUSA 4.3.8 上表现
一致。逐节点决策证据见[台账](PATCH_LEDGER.md)。

## 单元测试实现原则：精简且覆盖关键契约

测试以可观察的行为和已知风险为单位，不以函数数量、用例数量或行覆盖率作为完成标准。
新增用例应能回答“哪一种错误会被它捕获”；优先扩展已有相关测试，避免另起一套
重复桩。以下是维护要求，不表示现有测试已全部满足；修改相关测试时按这些原则收敛。

### 按真实依赖划分测试

| 类型 | 验证内容 | 是否按本机上游版本跳过 |
|---|---|
| 公共机制单元测试 | 引擎、配置、导入、所有权与生命周期 | 否；使用最小合成目标 |
| 补丁逻辑单元测试 | 工厂、包装函数、参数透传、拒绝与异常；本包算法的参考计算 | 否；固定桩契约，可使用真实 CPU torch |
| 门控与变体单元测试 | 版本比较、边界、应用/拒绝及变体选择 | 否；模拟版本，每次执行正反路径 |
| 真实上游契约/集成测试 | 真实模块绑定、签名、调用方和导入顺序 | 按该场景的版本、依赖与能力判断 |
| 设备与训练验收 | 真实 kernel 的数值/梯度、通信、RNG 和恢复 | 按实际依赖判断；直接测算子不附加无关框架 gate |

分类取决于实际导入、调用与子进程行为，不能仅凭文件名、目录或 marker 判断。
桩测试不证明真实上游兼容，CPU 数值不证明 MUSA kernel 正确；真实框架测试也不必
都用设备。

### 版本是单元测试输入，不是执行开关

- 直接测工厂/包装函数时，传入最小上游桩即可；需要测版本选择、绑定或依赖顺序时，才经过
  真实 Engine。不要为每个计算样例重复启动完整引擎。
- 合成目标经过真实 Engine 时，在用例或局部 fixture 中模拟
  `_compat.distribution_version`，按发行包名给出与桩契约一致的版本。多依赖场景分别指定，
  未指定的查询应暴露遗漏，不能意外读取本机安装值。不要通过全局“所有 gate 放行”、
  清空 `version_gates` 或一律返回缺失元数据来替代正确建模。
- 范围内明确断言应用和实际行为；范围外明确断言 `skipped`、门控原因、原对象未变，且
  工厂/Hook 未执行。对已移除目标，公共引擎测试还应证明拒绝发生在目标解析之前。
  `status != "applied"` 不足以区分正确拒绝与失败。
- 通用版本解析语义集中在 `test_version_gates.py`；各补丁只补其特有上下界、排除点和变体
  选择。使用真实比较实现与显式预期值，不用 `startswith`、字符串大小比较或从当前 gate
  自动生成预期结果。按风险选择 rc/dev/post/local 案例，不在每个补丁重复完整解析矩阵。
- 旧/新契约分别使用对应版本与桩；多变体需验证预期选择、重叠或空洞，不能依靠本机缺失
  元数据让本应互斥的变体同时进入执行路径。

真实上游正向测试可以复用 patch 的 `version_gates` 判断已知版本是否越界，避免复制
另一份范围字符串；测试自身的额外依赖单独声明。在导入版本专属目标之前检查前提。
门控声明仍须有独立、显式的边界预期，否则错误缩窄 gate 可能仅使集成用例跳过。

范围外可以跳过“应成功应用”的正向场景；验证范围外拒绝的场景仍应执行。
范围内目标缺失、签名不兼容、ABI/导入损坏或运行异常应失败，不能宽泛捕获后 skip。
确实缺少可选依赖或设备时可给出明确跳过原因；专用验收任务要求的依赖缺失则是环境未就绪。
当前生产策略是元数据缺失时交给补丁探针判断，因此 `check_version_gate` 未阻止不等于
集成前提已满足：源码 checkout 要核对实际 import 路径、revision/build 与能力；无法确认时
明确记录未验证，不能伪造版本或把未知当作成功。子进程的检查与报告应针对它实际使用的环境。

### 用最少的用例覆盖不同失效方式

1. **先列契约，再选案例。** 一个普通补丁通常需要覆盖成功路径、适用性拒绝、原路径委托、
   参数/返回值保留、异常传播及独有边界；只选择该补丁实际存在的行为，不机械套固定用例数。
   对修复保留能暴露原错误的回归，不能只断言“不抛异常”。
2. **公共机制集中测，补丁只测差异。** 版本解析、通用幂等/回滚、配置优先级等由公共套件
   覆盖。每个补丁保留必要的注册/目标绑定与特有行为验证；自定义 Hook 副作用、依赖链、
   别名或撤销逻辑仍要专门测，不能因公共引擎已测就省略。
3. **按等价类、边界和风险参数化。** 相同 setup 与断言可用参数表并提供可读 case ID；
   每行应对应不同边界、行为或已知回归。避免无差别组合 version × dtype × shape × backend，
   只对有交互风险的维度测试组合。不要把数个无关契约塞进一个长测试来减少数量。
4. **使用独立预期。** 数值用简单参考公式或可信原实现比较，按改动验证前向、梯度及必要的
   dtype/shape/RNG 语义；只检查 shape、有限值或复制被测算法不足以证明正确。
   mock 的次数/顺序只在“不得执行”“不得重试”“必须透传”等本身就是契约时断言。
5. **桩保持最小且隔离。** 只模拟补丁真正依赖的属性与调用，不复制整个上游类层次或实现。
   复用 `conftest.py` 的环境、模块和引擎清理；固定随机源，不依赖执行顺序、本机版本或
   隐式全局状态。真实自动入口和必要的进程边界使用子进程，其余优先普通函数/局部 fixture。
6. **合并重复时保留独有断言。** 搬迁、合并或删除前，对照触发条件、行为和失败方式确认
   已由保留用例覆盖；正常与异常、前向与反向、CPU 与设备验收不能视为重复。
   不测试私有函数的每一行，也不靠生产说明文案的关键词代替行为回归；公共 ID/schema 等
   明确维护契约可以集中断言。

评审时用一个简短的“契约/风险 → 测试位置 → 验证层级”清单查漏即可，不要求维护第二份
逐补丁台账，也不设任意覆盖率门槛。新增测试应提供独有的失败信号，删除测试应说明覆盖去向。

### CI 与结果解释

常规单元轮次应在具备基础测试依赖的环境中稳定执行，不要求安装所有上游框架；真实兼容性
轮次选择有契约差异的代表版本及变体边界，设备轮次覆盖必要的软件栈与训练风险。
不要对所有版本和数值输入作全组合，也不能用单版本通过宣称整个 gate 区间兼容。

GitHub Actions 在公共 Ubuntu runner 上使用 Python 3.12 执行 `lint.sh`，不安装
Torch/MUSA，也不运行 pytest。PyPI 发布由独立的
[`release-pypi.yml`](../.github/workflows/release-pypi.yml) 响应已发布的 GitHub Release，
先核对 `vX.Y.Z` tag 与包版本，再构建并检查 wheel。发布条件见
[发布到 PyPI](../CONTRIBUTING.md#发布到-pypi)。

[GitLab CI](../.gitlab-ci.yml) 使用内部镜像执行 lint 和单机无卡测试，收集整个 `tests`，
通过 `-m "not musa and not multinode"` 筛选。专用版本/设备验收应明确关键用例、要求实际执行，
并检查补丁确实生效；关键场景全 skip、未收集或未执行都不算完成。报告分别列出通过、失败、
跳过及未验证范围，不能把减少执行数当作测试精简成果。

## 特殊验收入口

### 导入时序

导入时序的核心回归见 `tests/test_inflight_imports.py`：惰性 bootstrap、
from-import、失败重试、取消、多引擎、外部 profiler、第三方 spec / module
所有权以及其他线程等待提交。设备入口 `tests/patchtst_activation_smoke.py`
的 `framework` 与 `torch` 两个变体分别验证 framework-first / torch-first 自动
导入顺序；都必须在新进程设置 `TRAINING_MUSA_ADAPTOR_AUTOLOAD=1`，不能用直接
调用 replacement 工厂代替激活验收。

RC5 的 Core / Bridge 直接导入曾暴露一类环境问题：训练 bash 的临时 `PYTHONPATH`
不能修复独立 pytest 子进程的环境，正确做法是用已核验的 Core / Bridge 源码做
editable 安装，再在无 `PYTHONPATH` 的新进程验证 import。graph / MATE
的后续验证见[台账](PATCH_LEDGER.md)。门控拒绝、FP8 跳过和历史训练记录应单独列出。

### Trainer fused AdamW 两 rank 验收

入口为 [`trainer_adamw_distributed_smoke.py`](../tests/trainer_adamw_distributed_smoke.py)。
在已确认空闲的两张卡上，分别运行 save / resume 两个新 torchrun 进程；例如：

```bash
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 TORCH_DEVICE_BACKEND_AUTOLOAD=1
export MUSA_VISIBLE_DEVICES=6,7 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
TMA_ADAMW_RUN=$(mktemp -d /tmp/tma-adamw-two-rank.XXXXXX)
torchrun --standalone --nproc_per_node=2 tests/trainer_adamw_distributed_smoke.py \
  save --stage 2 --dtype bf16 --path "$TMA_ADAMW_RUN" && \
torchrun --standalone --nproc_per_node=2 tests/trainer_adamw_distributed_smoke.py \
  resume --stage 2 --dtype bf16 --path "$TMA_ADAMW_RUN"
```

完整验收分别使用独立目录覆盖 stage 2/3 与 fp16/bf16。脚本经真实 Trainer 选择器和
DeepSpeed engine 创建 vendor optimizer，以 2 次梯度累积执行 4 步训练，从 step 2
checkpoint 在新进程恢复到 step 4；逐 rank 零容差比较完整权重、底层优化器状态、
FP32 主权重、loss scaler、scheduler 状态和 engine step。此入口不自动纳入普通
单卡 pytest；实际通过组合见台账。

### 在 MUSA 上复跑上游 Transformers 测试

上游测试的设备标识需显式设为 `musa`。当前 CUDA 兼容别名可能使默认选择得到
`("cuda", None, None)`，在 FP8 文件的 NVIDIA SM 条件中触发收集错误；这不代表
FP8 kernel 已执行。多卡计数、seed 与清理应使用上游外部设备接口，已有
[规范文件](../tests/transformers_musa_device_spec.py)提供真实 torch.musa 回调。

安装 TMA 后，从设备规范文件所在目录运行以下命令。请替换两个 checkout 的绝对路径。
这里单独测试 Transformers，因此用环境变量启用 TMA，无需更改上游测试代码。

```bash
cd /path/to/training-musa-adaptor/tests
PYTHONPATH=/path/to/transformers/src \
TRANSFORMERS_TEST_DEVICE=musa \
TRANSFORMERS_TEST_DEVICE_SPEC=transformers_musa_device_spec.py \
TORCH_DEVICE_BACKEND_AUTOLOAD=1 TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 \
MUSA_VISIBLE_DEVICES=0,1 \
python3 -m pytest /path/to/transformers/tests/quantization/finegrained_fp8/test_fp8.py \
  -q -k 'FineGrainedFP8ConfigTest or FP8LinearTest'
```

上游接口要求规范文件可由当前目录的 basename 导入。该接口不改测试断言或伪造
CUDA 能力；CUDA-only 用例仍可能跳过，部分旧装饰器会因 CUDA 别名设备计数而
错误选择用例。记录实际结果，不要将这些情况计成 MUSA 执行通过。单进程双卡
验证也不代表 TP / EP 或分布式训练验收。

## 与改动相称的验证

| 改动类型 | 至少验证 |
|---|---|
| 纯文档 | 本地链接、命令/API/ID、Python/TOML 示例、陈述与代码/台账一致；无需启动训练 |
| 新局部补丁 | 目标工厂、适用/拒绝、非 MUSA、原参数/返回值、异常；对应真实调用点 |
| 配置或策略 | 来源优先级、冻结、未知环境变量名、only/disable、prefer/force/upstream、失败不重试 |
| 引擎/导入/撤销 | 幂等、目标链、有限依赖、descriptor/继承、别名、reload、回滚失败、第三方改写、不可逆项、真实导入顺序 |
| 数值或性能 | 前向和反向参考、dtype/shape 边界、RNG/重算；相同输入基准与转换/预热成本 |
| 通信/checkpoint | 多 rank 正常和异常退出、超时；新进程加载后的参数、optimizer 与 RNG 继续训练等价性 |
| 打包/入口 | wheel 内容、安装后新进程自动激活、其他适配器的 entry point 冲突、关闭自动通道（AUTOLOAD=0） |

先运行相关测试；涉及公共机制时补全影响范围。示例：

```bash
python3 -m pytest tests/test_engine.py tests/test_engine_lifecycle.py \
  tests/test_activation.py tests/test_version_gates.py -q
python3 -m pytest tests/test_patch_independence.py tests/test_ledger.py -q

# 在真实 MUSA 环境，MEGATRON_LM_PATH 指向所验收的上游源码 checkout。
TMA_RUN_INTEGRATION=1 MEGATRON_LM_PATH=/path/to/Megatron-LM \
  python3 -m pytest tests -q
```

复用 [conftest fixtures](../tests/conftest.py) 隔离环境、合成模块和全局引擎状态。
真实自动入口用新子进程测试；桩测试证明局部契约，不能证明硬件、ABI 或数值正确。
原始上游测试保持原断言；版本/依赖/设备限制、未执行、跳过和实际失败分别报告。
