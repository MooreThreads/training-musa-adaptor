# 测试与验证

[文档导航](README.md) · [贡献指南](../CONTRIBUTING.md)

在已有厂商开发环境内安装 editable 包。`--no-deps` 不安装 dev extra 的依赖；
pytest、质量工具及运行时轻量依赖需预先准备。

```bash
python3 -m pip install --no-deps -e .
python3 -m training_musa_adaptor list
bash scripts/ci/quick-check.sh
```

工具与配置以 [`pyproject.toml`](../pyproject.toml)、[CI workflow](../.github/workflows/quality.yml)
和 [`scripts/ci/`](../scripts/ci) 为准；本地 hooks 使用环境已有工具，版本不会自动与 CI 对齐。
在隔离开发环境准备缺少的 ruff、black、isort、mypy、pytest、pre-commit，不升级厂商栈。

全量 UT 还需要训练环境本身的依赖：使用已配齐依赖的训练镜像，按
[ms-swift 快速开始](../examples/ms_swift/README.md#1-准备运行环境) 核对预装的 Megatron-Core、Bridge、
ms-swift、Transformers、fla。HF 的 `kernels` 包可选：未安装时 Qwen3.5 head8 补丁包装 Transformers
的普通函数回退；只有 `test_transformers_fla_cpu_fallback.py` 中测 Hub 模块的 `[True]` 用例跳过。

| 入口 | 实际行为 |
|---|---|
| `bash scripts/ci/quick-check.sh` | ruff + black 检查 + isort 检查 + 文档检查 |
| `bash scripts/ci/fast-tests.sh` | 显式文件列表的快速核心（引擎、生命周期、激活、门控、补丁独立性、台账、导入顺序、调用签名），不依赖设备 |
| `bash scripts/ci/lint.sh` | 上述检查 + mypy |
| `python3 scripts/ci/check_docs.py` | 离线检查 Markdown 本地链接 / 锚点及现行 Python / TOML 示例语法 |
| `bash scripts/ci/unit-tests.sh` | `python3 -u -m pytest tests -v`，逐条显示用例与进度，每进程线程预算受限且降低 nice |
| `bash scripts/ci/pre-push.sh` | lint + unit-tests，CI 复用 |
| `bash scripts/setup-dev-hooks.sh` | 可选：安装当前仓库的 pre-commit/pre-push hooks |

`fast-tests.sh` 用显式文件列表收集不依赖设备的快速核心，用于日常快速检查；
**该子集通过不代表全量 UT 通过**，完整验证仍用 `unit-tests.sh`。
**unit-tests 脚本没有 `-m` 或目录过滤。** 有 MUSA 栈时部分硬件与子进程测试会执行；
`TMA_RUN_INTEGRATION` 仅控制显式检查它的用例，不能把这个脚本理解成始终只跑 CPU。
`*_smoke.py` 是 worker，通常由测试启动，不直接按 pytest 默认文件名收集。
不要用修改 skip、断言或脚本过滤来隐藏本次失败。

### Qwen3-VL RMSNorm 镜像差异与覆盖缺口

2026-11-16 按用户要求删除
`TestRMSNormMusa.test_forward_backward_and_delegation`。
原因背景是镜像内 Transformers 5.16.1 将原始 RMSNorm 提前返回为 `torch.rms_norm`，
BF16 输入和 FP32 weight 的输出变为 BF16，与官方链式实现的 FP32 不同。
该差异尚未修复；潜在舍入、梯度和训练精度影响未完成对照验证。

`tests/integration/test_rms_norm_musa.py` 保留自动激活、关闭自动通道（AUTOLOAD=0）和按 ID 禁用三项；
不再提供所删方法的前反向有限性、前向误差及 dtype 委托覆盖。
adaptor 的混合 dtype 委托及按 ID 禁用会回到镜像中的原始方法，不能撤销镜像文件内这项改写。
本轮仅确认三项可以收集，不能将用例减少或移除后无该失败项视为数值验收通过。
逐 ID 状态见[台账](PATCH_LEDGER.md)。

### 实时测试进度

直接运行 `bash scripts/ci/unit-tests.sh` 会显示正在执行的用例，以及完成后的
PASSED/FAILED/SKIPPED 状态和百分比；长用例未结束时可看到它的名称。
测试内部 stdout/stderr 仍由 pytest 捕获，失败时按原方式展示。

pre-commit 默认缓存 hook 输出，因此 pre-push 的 unit-tests 入口使用 `--live`：
有控制终端时实时镜像 pytest 输出，同时保留 hook 的完整日志与失败退出码。
失败时 pre-commit 可能再打印一次收集的日志。没有控制终端时回退到标准输出；
CI 要实时显示进度可直接调用测试脚本，pre-commit 自身仍会缓存它捕获的输出。

已安装的 hooks 下次运行会读取新配置，无需重新安装。正在运行的测试不会切换显示模式。

### CI 资源限制

`quick-check.sh`、`lint.sh`、`fast-tests.sh` 和 `unit-tests.sh` 共用
[`_resource_limits.sh`](../scripts/ci/_resource_limits.sh)。限制只作用于执行检查的
shell 和其子进程，不修改启动它的交互 shell 或训练任务环境。已安装的 Git hooks
会在下一次 commit / push 时自动使用这些设置，无需重新安装。

| 资源 | 默认限制 |
|---|---|
| Linux CPU 亲和性 | 从当前允许集合中预留 4 个物理核及其全部超线程，其余 CPU 供所有后代进程共享；多插槽轮流预留 |
| OpenMP / MKL / OpenBLAS / NumExpr 等线程池 | 每个池 1 个线程，覆盖继承的过大线程数 |
| 编译 / Black 进程 | 最多 2 个，CPU 预算不足时进一步缩小 |
| Ruff / tokenizers | Rayon 线程受限，关闭 tokenizers 的额外并行 |
| pytest | 保留串行命令；如果外部启用 xdist auto，auto worker 数设为 1 |
| CPU 调度优先级 | 支持的平台使用 nice 至少为 10，让常规交互进程优先 |

pytest 本身串行不代表底层数学库、编译器或子进程也是串行。
Linux 的 CPU 亲和性限制为这些后代进程提供共同的 CPU 上限，线程设置进一步控制并发和空转。
不支持 CPU 亲和性的平台会输出提示，只应用线程 / worker 限制。

`TMA_CI_RESERVED_CORES` 默认 `4`，要求为非负整数；`0` 表示不预留。
预留只从继承的 CPU 亲和性集合中选择，至少保留一个物理核给 CI；不会扩大容器或父进程的允许范围。
例如双路 64 物理核 / 128 逻辑 CPU 的机器，每个插槽预留 2 核后，CI 可用 120 个逻辑 CPU。
这只是让 CI 避开这些 CPU，不会修改 sshd、其他任务或中断的亲和性，也不构成系统级独占分区。
物理拓扑不可读取时提示并按逻辑 CPU 预留；不支持亲和性的平台无法预留实际 CPU。

`TMA_CI_MAX_CPUS` 默认不额外设上限；显式设置时要求为正整数，在预留之后进一步收紧。
`TMA_CI_NUM_THREADS` 默认 `1`，要求为正整数，不超过实际 CPU 预算。
数学库线程与编译并发限制保留，开放 CPU 集合不增加 pytest worker 数。资源较紧时可进一步收紧：

```bash
TMA_CI_MAX_CPUS=2 TMA_CI_NUM_THREADS=1 bash scripts/ci/unit-tests.sh
TMA_CI_MAX_CPUS=2 git push
```

测试收集范围仍为整个 `tests`，没有新增 marker 过滤、skip 或成功返回的旁路。
这些设置会影响运行速度，不代表全量 UT 已通过或所有 SSH 断连原因都已定位。

### FP8 硬件测试

当前维护范围暂不验收 FP8 硬件执行，相关硬件测试使用带原因的无条件 `pytest.mark.skip`，
不按 TE 版本决定。范围包括 TE Float8 参数 / norm-linear、HF FP8 linear / experts、
FP8 checkpoint / offload / byte routing，以及 MUSA UE8M0 的硬件存储与转换测试。
这些 skip 表示未支持、未验收，不算作通过，也不据此证明这些路径原先的失败已修复。

FP8 的纯逻辑、参数、版本门控、签名、所有权和拒绝路径测试继续执行。
普通 BF16 / FP32 测试不受此策略影响。恢复 FP8 硬件验收时，应移除对应 skip，
先验证依赖与运行环境，再保留原断言完整运行；不能用捕获任意异常后 skip 代替能力判断。

### RC5 待商榷的硬件测试

RC5 曾登记以下 **7 个失败节点**，现已全部恢复执行，不再有临时 skip；23 个 FP8 硬件 skip 策略独立保留。

| 测试节点（相对 `tests/`） | 原因 | 处理 |
|---|---|---|
| `test_gemma4_ple.py::test_real_ple_scalars_and_gradients` | capture 中新显存分配使默认模式 capture 失效 | `torch.musa-graph.relaxed-capture-allocation`；在配置文件 `only` 限定下 `install()` |
| `test_silu.py::test_real_silu_contracts[bf16-0]` | 同上 | 同上；配置文件 `only` 加入该 ID |
| `test_silu.py::test_real_silu_contracts[fp16-1]` | 同上 | 同上 |
| `test_transformers_local_flash_attention.py::test_real_paged_fa2_graph_replay` | 同上（MATE forward 在 capture 中分配） | 同上 |
| `test_sdpa_flash256.py::test_real_flash256` | MATE0.2.4 backward 接口不匹配，随后为 graph capture | graph capture 补丁，配置文件 `only` 加入该 ID；2026-10-26 起 MATE 0.2.8 原生 backward 可用，`mate.tilelang.*` 随 RC5 旧版退役 |
| `test_transformers_local_flash_attention.py::test_real_mate_reduction_gradients` | MATE0.2.4 backward 与 TileLang/TVM 的 TIR、copy/barrier 接口不匹配 | 原用 `mate.tilelang.*`（2026-10-26 随 RC5 旧版退役）；MATE 0.2.8 原生 backward 不再需要 |
| `test_transformers_local_flash_attention.py::test_real_paged_fa2_generation_matches_ordinary` | 旧 FA2 dense 解码拒绝 Q 长度1、KV长度25，随后为 graph capture | 需安装支持不等长 q/k 的 flash-attention，加上 graph capture 补丁 |

graph capture 并非 RC5 引入：torch_musa 2.7.1 与 2.9.0 在相同 MUSA 4.3.8 上表现一致。

### unit-tests.sh 的旧参数

**并行度。** pytest 本身串行执行（没有引入 xdist）；把机器占满的是每个测试进程及其
子进程里 torch / OpenMP / BLAS 默认按物理核数开线程（128 核机器上 torch 默认 64 线程）。
共享资源限制先设置默认线程数为 1；`unit-tests.sh` 的后续旧参数层在未设置 OMP 时给每个进程 `min(8, max(2, CPU/4))` 个线程（128 核为 8；调用者已设置的
`OMP_NUM_THREADS` 会被沿用），并以 `nice +10` 降低调度优先级，避免 pre-push 期间挤占
登录会话导致 SSH 断开。需要调整时：

```bash
TMA_UT_THREADS=4 bash scripts/ci/unit-tests.sh   # 每进程线程预算
TMA_UT_THREADS=0 bash scripts/ci/unit-tests.sh   # 不注入线程限制（旧行为）
TMA_UT_NICE=0    bash scripts/ci/unit-tests.sh   # 不降低调度优先级
```

`TMA_UT_THREADS=0` 仅关闭后续预算层，不撤销共享资源限制。旧 `TMA_UT_NICE` 在共享 nice 基础上叠加。

直接运行 `python3 -m pytest tests -q` 不经过这层保护。

### 单元测试实现原则：精简且覆盖关键契约

测试以可观察的行为和已知风险为单位，不以函数数量、用例数量或行覆盖率作为完成标准。
新增用例应能回答“哪一种错误会被它捕获”；优先扩展已有相关测试，避免另起一套重复桩。
以下是维护要求，不表示现有测试已全部满足；修改相关测试时按这些原则收敛。

#### 按真实依赖划分测试

| 类型 | 验证内容 | 是否按本机上游版本跳过 |
|---|---|---|
| 公共机制单元测试 | 引擎、配置、导入、所有权与生命周期 | 否；使用最小合成目标 |
| 补丁逻辑单元测试 | 工厂、包装函数、参数透传、拒绝与异常；本包算法的参考计算 | 否；固定桩契约，可使用真实 CPU torch |
| 门控与变体单元测试 | 版本比较、边界、应用/拒绝及变体选择 | 否；模拟版本，每次执行正反路径 |
| 真实上游契约/集成测试 | 真实模块绑定、签名、调用方和导入顺序 | 按该场景的版本、依赖与能力判断 |
| 设备与训练验收 | 真实 kernel 的数值/梯度、通信、RNG 和恢复 | 按实际依赖判断；直接测算子不附加无关框架 gate |

分类取决于实际导入、调用与子进程行为，不能仅凭文件名、目录或 marker 判断。
桩测试不证明真实上游兼容，CPU 数值不证明 MUSA kernel 正确；真实框架测试也不必都用设备。

#### 版本是单元测试输入，不是执行开关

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

#### 用最少的用例覆盖不同失效方式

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

#### CI 与结果解释

常规单元轮次应在具备基础测试依赖的环境中稳定执行，不要求安装所有上游框架；真实兼容性
轮次选择有契约差异的代表版本及变体边界，设备轮次覆盖必要的软件栈与训练风险。
不要对所有版本和数值输入作全组合，也不能用单版本通过宣称整个 gate 区间兼容。

当前 `quality.yml` 使用 CPU 环境，`unit-tests.sh` 收集整个 `tests`，尚不能据此宣称已有
完整上游版本矩阵或专用验收的必跑检查。专用版本/设备验收应明确关键用例、要求实际执行，
并检查补丁确实生效；关键场景全 skip、未收集或未执行都不算完成。报告分别列出通过、失败、
跳过及未验证范围，不能把减少执行数当作测试精简成果。

### 选择与改动相称的验证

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


### RC5 的 Core / Bridge 直接导入

训练 bash 的临时 `PYTHONPATH` 不能修复独立 pytest 子进程的环境。RC5 使用已核验的
Core / Bridge 源码做 editable 安装，再在无 `PYTHONPATH` 的新进程验证 import。
仍开放的 graph / MATE 依赖问题见[台账](PATCH_LEDGER.md)。
不可将补丁按版本拒绝、用户要求的 FP8 skip 或已有训练记录计作全量 UT 通过。

导入时序的核心回归见 `tests/test_inflight_imports.py`：惰性 bootstrap、from-import、失败重试、
取消、多引擎、外部 profiler、第三方 spec/module 所有权以及其他线程等待提交。设备入口
`tests/patchtst_activation_smoke.py framework` 与 `torch` 分别验证两种自动导入顺序；
都必须在新进程设置 `TRAINING_MUSA_ADAPTOR_AUTOLOAD=1`，不能用直接调用 replacement
工厂代替激活验收。

Trainer fused AdamW 的两 rank ZeRO 验收入口为
[`trainer_adamw_distributed_smoke.py`](../tests/trainer_adamw_distributed_smoke.py)。
在已确认空闲的两张卡上，分别运行 save/resume 两个新 torchrun 进程；例如：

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
checkpoint 在新进程恢复到 step 4；逐 rank 零容差比较完整权重、底层优化器状态、FP32 主权重、loss scaler、
scheduler 状态和 engine step。此入口不自动纳入普通单卡 pytest；实际通过组合见台账。

### 在 MUSA 上复跑上游 Transformers 测试

上游测试的设备标识需显式设为 `musa`。当前 CUDA 兼容别名可能使默认选择得到
`("cuda", None, None)`，在 FP8 文件的 NVIDIA SM 条件中触发收集错误；这不代表 FP8 kernel 已执行。
多卡计数、seed 与清理应使用上游外部设备接口，已有
[规范文件](../tests/transformers_musa_device_spec.py)提供真实 torch.musa 回调。

安装本项目后，以下命令从规范文件所在目录运行（替换两个 checkout 的绝对路径）：

```bash
cd /path/to/training-musa-adaptor/tests
PYTHONPATH=/path/to/transformers/src \
TRANSFORMERS_TEST_DEVICE=musa \
TRANSFORMERS_TEST_DEVICE_SPEC=transformers_musa_device_spec.py \
TORCH_DEVICE_BACKEND_AUTOLOAD=1 TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 \
MUSA_VISIBLE_DEVICES=0,1 \
python -m pytest /path/to/transformers/tests/quantization/finegrained_fp8/test_fp8.py \
  -q -k 'FineGrainedFP8ConfigTest or FP8LinearTest'
```

上游接口要求规范文件可由当前目录的 basename 导入。该接口不改测试断言或伪造 CUDA 能力；
CUDA-only 用例仍可能跳过，部分旧装饰器会因 CUDA 别名设备计数而错误选择用例。记录实际结果，
不要将这些情况计成 MUSA 执行通过。单进程双卡验证也不代表 TP/EP 或分布式训练验收。
