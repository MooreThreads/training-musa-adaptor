# 贡献指南

[用户指南](README.md) · [Agent 规范](AGENTS.md) · [架构与生命周期](docs/design.md) · [补丁台账](docs/PATCH_LEDGER.md)

第一次贡献可以从一个可复现的上游失败开始。修复一个调用点，保留其他输入的原有行为，
并说明如何验证和何时可以移除补丁。

| 任务 | 参考 |
|---|---|
| 为新框架找出兼容性问题 | [在 MUSA 上运行上游测试、归因和复验](docs/testing.md#适配一个上游框架) |
| 新增或修改补丁 | [开发环境](#开发环境) · [完整示例](#一个完整的例子) · [前置依赖和 Hook](#3-前置依赖可选后端与-hook) |
| 适配上游新版本 | [核对版本边界](#version_gates-的必做核查) · [补齐回归](#5-验证改动) · [更新台账](docs/PATCH_LEDGER.md) |
| 提交改动或维护发行包 | [交付记录](#交付记录) · [构建和验收](#构建-wheel-与发布验收) · [发布到 PyPI](#发布到-pypi) |

## 1. 上手

### 读代码

先读[架构与生命周期](docs/design.md)，理解自动入口、真实导入边界和每目标事务，
再按四个协作层找代码：激活入口决定何时启动；`_engine/` 集中管理导入、配置、目标
绑定等公共机制；`patches/` 按适配领域组织普通补丁工厂；`ops/` 与 `backends/` 只
存放确有真实共享调用方的计算或设备逻辑。

补丁注册集中在
[`patches/__init__.py`](src/training_musa_adaptor/patches/__init__.py) 的
`_REGISTRATION` 序表，按应用顺序排列。新增普通适配通常只需四步：补丁模块、
注册、测试和台账，不改引擎。

### 开发环境

日常训练用 `pip install training-musa-adaptor` 安装发行版即可，详见[快速上手](README.md#快速上手)。
开发和测试本仓库时，在配好依赖的独立环境中，从仓库根目录执行以下命令。

```bash
python3 -m pip install --no-deps -e .
python3 -m training_musa_adaptor list --suites
bash scripts/ci/quick-check.sh
```

`--no-deps` 保留现有软件栈，运行依赖、pytest 和质量工具需预先准备。
具体要求见[测试环境与入口](docs/testing.md#环境与入口)。

## 2. 实现一个 AttrPatch

### 先有证据

先复现一个具体调用点，记录上游文件与符号、发行包与源码 revision、实际输入和
失败现象。区分接口兼容、数值错误与性能问题，先写能暴露问题的回归，再实现修复。
优先替换一个函数或方法，避免复制上游模块、修改 site-packages 或替换整个框架。

### 一个完整的例子

下面的代码只用于在 TMA 仓库内开发补丁，训练脚本无需添加这些代码。
示例节选自已注册的 [RMSNorm 补丁](src/training_musa_adaptor/patches/transformers/rms_norm.py)，
相对导入以该文件所在的包为准。请勿重复注册同一 ID。

```python
# 位于 patches/transformers/ 内的补丁模块。
from __future__ import annotations

from functools import wraps

from ..._engine import AttrPatch


def replace_rms_norm(original):
    import torch  # 目标加载完成后才导入运行时依赖。

    @wraps(original)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            type(hidden_states) is not torch.Tensor
            or hidden_states.device.type != "musa"
            or self.weight.device != hidden_states.device
            or hidden_states.dtype != self.weight.dtype
            or hidden_states.dtype not in (torch.float16, torch.bfloat16)
        ):
            return original(self, hidden_states)
        return torch.rms_norm(
            hidden_states, (hidden_states.shape[-1],),
            self.weight, self.variance_epsilon,
        )

    return forward


PATCHES = (
    AttrPatch(
        id="transformers.qwen3-vl.text-rms-norm.fused-torch",
        target="transformers.models.qwen3_vl.modeling_qwen3_vl:Qwen3VLTextRMSNorm.forward",
        replace=replace_rms_norm,
        version_gates=("transformers >=4.57",),
        rationale="约定输入上的 RMSNorm 小算子链有多次 kernel launch 开销",
        strategy="同设备、同 dtype 的普通 fp16/bf16 MUSA tensor 使用融合算子，其他输入保留原路径",
        upstream="transformers/models/qwen3_vl/modeling_qwen3_vl.py:Qwen3VLTextRMSNorm.forward",
        remove_when="上游提供等价实现后，禁用补丁重跑正确性和性能回归，再移除",
    ),
)
```

示例沿用现有补丁的 gate；其开放上界不是已完成全部未来版本核查的证明。
本例 dtype 和设备条件是正确性边界：去掉 dtype 匹配会改变参数与激活类型不同时的
输出提升规则。`wraps` 保留可读元信息，但不自动保证签名、返回结构、autograd 或
RNG 等价。替换已有方法或函数时默认保持目标签名（参数名、顺序、种类、默认值、
注解、返回结构与非法调用的拒绝行为）；确需覆盖多个已核实的上游签名时说明理由、
限定范围并逐一验证调用契约。用 `inspect.signature(wrapper, follow_wrapped=False)`
检查包装函数自身声明，并验证合法和非法调用的实际行为。

### 工厂和字段约定

| 项目 | 开发要求 |
|---|---|
| `id` | 稳定、明确描述行为；保持既有 ID 的语义稳定，变体另起 ID 并记录关系 |
| `target` | 精确 `module:attribute` 或 `module:Class.method`，不是文件路径 |
| `replace(current)` | 只构造 replacement；`None` 表示主动放弃，异常表示失败；返回 `False` 可合法替换布尔属性 |
| `rationale` | 写触发条件、上游问题/开销和证据，不能只有“兼容 MUSA” |
| `strategy` | 写适用条件、保留的语义、回退行为、资源或性能代价 |
| `upstream` | 可定位的上游路径/符号，必要时附 revision、issue 或测试依据 |
| `remove_when` | 可执行的退役条件和回归方法，不能只有“以后上游修复时删除” |
| `version_gates` | 必须对照上游不同版本源码确定范围，记录上下界依据；同时保留设备/输入能力检查 |

### 注册与模块纪律

在 [`patches/__init__.py`](src/training_musa_adaptor/patches/__init__.py) 显式导入新
模块，按应用顺序在 `_REGISTRATION` 加入一条 `(suite, module)` 记录；已有模块内新增
补丁只需更新该模块的 `PATCHES`。注册顺序属于行为，不为排序整齐随意改动；普通补丁
应无需修改引擎。

补丁模块顶层只用标准库和本包轻量定义，不导入 torch、框架或加速库，也不读取动态
环境；依赖导入放在工厂或已审查的安全初始化边界。wrapper 必须捕获传入的原始句柄，
不能重新读取已被自己替换的公开属性而递归调用。

## 3. 前置依赖、可选后端与 Hook

### requires

`requires=("companion.id",)` 仅支持**同一模块中不同属性**的 AttrPatch 前置。
前置缺失、禁用、被门控排除或主动拒绝时，消费者记 `skipped`；引擎不会替用户开启
前置。循环、跨模块和同目标依赖会被拒绝。普通补丁也不得导入兄弟补丁或读取其私有
applied 状态。

### skip_when

可选后端未加载时，上游可能保留占位类，实际目标方法却不存在。此类补丁用
`skip_when(module)` 读取已加载模块声明的后端状态，在查找目标前返回跳过理由；
返回 `None` 时按原流程校验目标，目标缺失仍报错。检查只读模块状态，不导入后端
或运行算子。

### rebind_prefixes

默认空。仅有证据证明 `from module import function` 的同名旧引用需要修复时，才
填写最小前缀范围。它不是全进程引用修复机制：不同别名名、闭包、已有实例和类基类
不会自动更新。另一个框架有独立调用点时，通常应单独声明目标并共享普通函数，如
[`mcore_bridge/ssm.py`](src/training_musa_adaptor/patches/mcore_bridge/ssm.py)。

### 什么时候需要 HookPatch

只有必须在模块体执行前完成的准备才使用 Hook，例如模块初始化时会读取设备接口。
参考 [`patches/platform.py`](src/training_musa_adaptor/patches/platform.py)。

- 指定真实、可执行、先于被准备行为的 `trigger` 模块。
- `run()` 返回 **False** 表示拒绝；返回 None/True 均算完成，不要与 AttrPatch 的
  None 混淆。
- `undo()` 只撤销自己仍拥有的修改；重复调用与清理失败需有回归。
- run 中途失败由 Hook 清理部分结果并传播原错；引擎不替它推断外部副作用。
- 没有可靠 undo 时明确记录不可逆原因，并验证 uninstall/reinstall 不重复执行。
- Hook 内不执行训练、collective 或无边界的设备/JIT 预热；不要把导入边界当全局
  初始化框架。

## 4. 版本、配置和多实现的边界

### version_gates 的必做核查

版本门控经 `_engine/compat.py` 在安全边界延迟使用 packaging，按标准版本解析并
显式考虑预发布版本。发行名与 import 名可能不同，例如 `megatron-core` 与
`megatron.core`；ABI、厂商 fork、实际符号和能力仍需核实。缺失元数据不构成兼容
证明，已知越界也不能用探针绕过；没有生产用全局 ignore gate 开关。当前 Megatron
门控依据见 [`patches/megatron/__init__.py`](src/training_musa_adaptor/patches/megatron/__init__.py)。

新建补丁、改变目标 / 调用契约或调整 gate 前，按[多版本核查清单](AGENTS.md#version_gates-的必做核查)
比较上游实际源码。定位发行 tag 对应 commit，阅读边界两侧的
目标与调用方源码，按契约确定上下界，记录边界依据与固定 revision。源码核对到某
版本只证明对应接口仍存在，不代表整个版本硬件验证通过；源码核查、硬件验证和完整
训练分别记录，不把开放版本上界当作兼容承诺。接口发生变化时，优先用独立、范围
不重叠的变体补丁保持函数清晰；变体必须验证边界、厂商版本后缀和旧版本行为。

### gate 声明形式

只保留与补丁直接相关的最少子句：torch 与 torch_musa 配套发布、涉及 vendor 栈时
只约束其一；边界默认用发行线区间表达（如 `>=2.9,<2.10`），不用 `==`、git hash
或 `.postN` 等厂商后缀点锁。工厂核对调用契约和后端能力；源码摘要只用于离线核查，已证实的坏版本用
`!=` 明确排除。这样轻微的环境差异不会让补丁偶然失效；区间本身仍按上一节的核查
方法与版本契约确定。

### 本包自身的版本

`training-musa-adaptor` 使用独立的语义化版本，不随 TrainingSuite 发版自动同号，
两个数字相等不构成兼容声明。`MAJOR` 对应公开 API、配置语义或默认行为的不兼容
变化；`MINOR` 新增补丁、配置项或向后兼容扩展；`PATCH` 为兼容修复、门控修正及
文档/元数据修正。未发布的中间构建使用 PEP 440 预发布标记（`rcN` / `devN`）。
对外说明未核对过的版本组合时写“未登记”，不按版本号猜测。

### 运行时版本来源

门控首先读取 `importlib.metadata` 的发行版本；源码 checkout 未安装发行元数据时，
回退读取已加载对应模块字典中实际存在的 `__version__`（如 `megatron-core` 对应
`megatron.core`），诊断信息标明来源。不为版本探测主动导入框架、调用惰性
`__getattr__` 或缓存未发布版本；两者都未知时保持“由补丁探针决定”，不能据此
声称兼容。

### 配置与实现选择

配置来源和所有公开变量以[配置参考](docs/configuration.md)与
`_engine/config.py` 为准。新增字段必须带 schema 校验、优先级/冻结测试、诊断和
文档；普通单实现补丁使用 only/disable 即可，不新增 per-patch 环境旋钮或建立第二
套配置读取路径。

多实现调用点将框架签名、布局与返回值转换留在 patch，共享选择放在 ops。必须满足：

1. 支持检查在执行之前进行。未知能力不放行；仅缺少明确可选包等已知情形可拒绝
   候选，已安装后端的内部依赖或 ABI 错误保留异常。kernel 执行失败不换实现重试。
2. `force` 不降级，`upstream` 传递原参数；CPU/CUDA 输入仍保留原行为。
3. 检查训练所需反向、dropout/RNG、checkpoint 重算、mask/window、dtype/autocast、
   packed offsets、stride、GQA/head dim、CP/TP 等契约；no_grad 不代表永远不需要
   反向。
4. 优先只检查元数据。不得新加热路径配置读取、反复包探测、试跑 kernel、collective
   或无说明的 CPU 同步；既有 packed 长度同步等代价不能被伪装成无开销能力检查。
5. 外层已选择实现后，调用确定的底层入口，避免再次进入公开 dispatcher 递归或二次
   选择。参考实现也要确认真实路径；记录有界诊断，不缓存 tensor 或逐调用刷日志。

## 5. 验证改动

按[改动类型](docs/testing.md#与改动相称的验证)选择验证范围。文档可单独运行
`python3 scripts/ci/check_docs.py`，并人工核对命令、补丁 ID 和示例含义。
`bash scripts/ci/fast-tests.sh` 适合开发中快速检查。提交前的完整检查
`bash scripts/ci/pre-push.sh` 依次运行 lint 和整个 `tests/`，有设备时可能启动硬件测试。
运行前核对[资源限制](docs/testing.md#资源限制)。

### 单元测试实现原则：精简且覆盖关键契约

按真实契约与失效方式组织测试，最小桩不依赖本机上游版本，不用 skip 掩盖契约
错误。参数化等价边界，避免复述实现和无意义组合；保留异常、非 MUSA、前反向和
恢复的独有覆盖。具体要求见[测试分层与案例选择](docs/testing.md#单元测试实现原则精简且覆盖关键契约)。

### 构建 wheel 与发布验收

发布构建不复用开发目录的 build、egg-info 或 dist（目录搬迁或模块删除后旧
`build/lib` 残留会被增量打包）。对已提交版本，从仓库根目录的干净快照构建：

```bash
release_root="$(mktemp -d)"
git archive HEAD | tar -x -C "$release_root"
python3 -m pip wheel --no-deps --no-build-isolation --no-cache-dir \
  --wheel-dir "$release_root/dist" "$release_root"
```

在临时环境分别验收 wheel 和 editable 安装，每次都从仓库外启动新进程。

| 检查项 | 通过条件 |
|---|---|
| wheel 内容 | 源码与发行元数据齐全，包括 `_engine/`、`patches/torch/`、`config.toml`、`py.typed`、`_site_bootstrap.py` 和 `_native/tls_owned.cpp`。不含旧模块、临时 `.so`、对象文件或 Ninja 缓存 |
| 启动引导 | `training_musa_adaptor.pth` 安装在 `site-packages` 根目录。editable 安装还应有指向 checkout 的 `__editable__` 路径行，卸载后两者均移除 |
| 模块与入口 | 核实 `training_musa_adaptor.__file__` 指向待测副本，检查 `torch.backends` 和 CLI 入口。单独导入包不安装补丁，显式 `install()` / `uninstall()` 可用 |
| 运行时 | 两种安装方式启动时的环境引导一致。在有 torch 的环境验证真实 `import torch`、框架白名单和 `TRAINING_MUSA_ADAPTOR_AUTOLOAD` 的 `0` / `1` 覆盖 |

只设 `PYTHONPATH` 无法验证发行元数据、入口或 `.pth`。两种构建都使用
[同一份引导文件](src/training_musa_adaptor.pth)，但安装路径的处理方式不同。

- **普通 wheel** 由 [`setup.py`](setup.py) 的 `build_py` 将文件复制到构建产物根目录。
  使用 setuptools 的 `data-files` 会把文件放进 `.data/data/`，Python 启动时不会执行它。
- **editable** 由 [`build_backend.py`](build_backend.py) 的 `build_editable` 将文件补入
  PEP 660 wheel 根目录，并更新 `RECORD` 的哈希与大小。其他 hook 委托给
  `setuptools.build_meta`。[MANIFEST.in](MANIFEST.in) 必须保留构建后端和引导文件。
  editable 安装会重建 `src/` 下的 egg-info，源码编辑到一半时可能在解释器启动时报告导入错误。

相关回归见[启动引导测试](tests/test_site_bootstrap.py)和[构建后端测试](tests/test_build_backend.py)。

### 合并 PR 与验证临时 wheel

`main` 和 `release` 只允许通过 PR 以 Rebase and merge 合入。合入前须同步目标分支并通过
`lint`。[`quality.yml`](.github/workflows/quality.yml) 在 PR 和 `main` 推送上只运行
`bash scripts/ci/lint.sh`。它不安装 Torch/MUSA，也不运行全量测试。

每次 PR 合入后，[`preview-wheel.yml`](.github/workflows/preview-wheel.yml) 从合入提交构建
临时 wheel，保留 14 天，不发布到 PyPI。登录 GitHub 后，在
[Preview wheel](https://github.com/MooreThreads/training-musa-adaptor/actions/workflows/preview-wheel.yml)
打开对应运行，在 Artifacts 中核对 PR 编号和提交 SHA，下载并解压到空目录。
在该目录中运行 `python -m pip install --no-deps ./*.whl`，保留现有依赖版本。

### 发布到 PyPI

[`release-pypi.yml`](.github/workflows/release-pypi.yml) 只响应已发布的 GitHub Release。
构建任务 checkout 该 Release 的 tag，核对 tag 与 `pyproject.toml` 的版本完全一致，
构建并检查 wheel，再把同一个构建产物交给发布任务。工作流不上传 sdist。

以下是官方仓库的发布配置，日常贡献无需操作。维护者调整发布流程时，请核对
[LICENSE](LICENSE)、[NOTICE](NOTICE) 以及以下设置。

1. 在 GitHub 仓库的 Settings → Environments 创建 `pypi`，将部署 tag 限制为 `v*`，
   并按需要添加人工审批。
2. 在 PyPI 配置 [Trusted Publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/)。
   新项目在[账号的 Publishing 页面](https://pypi.org/manage/account/publishing/)添加
   [pending publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)，
   已有项目从项目的 Publishing 页面添加。选择 GitHub，填写下表中的值。

| PyPI 字段 | 值 |
|---|---|
| PyPI Project Name（新项目） | `training-musa-adaptor` |
| Owner | `MooreThreads` |
| Repository name | `training-musa-adaptor` |
| Workflow name（文件名） | `release-pypi.yml` |
| Environment name | `pypi` |

发版时先按[本包自身的版本](#本包自身的版本)提升 `pyproject.toml` 的
`[project].version`，合入 `main` 后创建对应的 GitHub Release，tag 必须精确写成
`v<version>`，例如 `v3.0.0`。只有已发布的 Release 会触发构建和发布。创建分支、
普通 push、PR、没有匹配版本的 tag、draft Release 和 fork 都不会发布。发布任务用
OIDC 获取临时凭据，无需保存 PyPI API token。

发布失败时先核查 PyPI 上该版本的文件。若文件尚未上传，修复配置后可在原运行中重试失败的
发布任务。若文件已存在，核对其 SHA256 与构建产物，需替换内容时发布新版本。

## 6. 提交、升级与退役

### 可审查的改动

一个补丁改动通常包含复现与证据、实现和维护说明、对应回归、逐 ID 台账更新，
以及受影响的配置和专题文档。根 README 保持简短，按[维护约定](AGENTS.md#7-文档与证据维护)决定是否需要同步中英文首页。
实验结论注明日期与环境，逐 ID 验证状态只在
[台账](docs/PATCH_LEDGER.md)维护。先说明具体触发场景与结果，再列验证，不把工作日志当
PR 描述。尽量在一份补丁内完成普通功能；需要改公共机制时解释现有机制为何不足。

### 上游升级

先比较上下游接口与 vendor build，再改 gate 或实现并跑边界回归；不能因为“安装
版本更高”就放宽全部上界。性能改进需记录同栈、同输入、同步/预热方法、前后向、
显存及代表性训练成本，单算子加速不外推为训练加速。

### 退役

在新进程禁用该补丁，重跑原始问题、数值和相关训练用例，检查调用方与前置依赖，
再删除记录、实现和专用死代码，更新台账及旧 ID 的配置影响说明。保留依然有价值的
行为回归；旧 ID 不存在时当前配置会报错，必须在变更说明中解释这一影响。上游
issue 关闭或版本号上涨本身不是退役证据。

### 交付记录

交付至少记录以下信息；不能执行的验收明确列为剩余项：

```text
问题与复现：
改动与适用范围（含原行为和代价）：
版本、源码来源、硬件、输入与并行配置：
version_gates 多版本源码对照、上下界理由与证据位置：
验证命令、退出码、通过/失败/跳过及原因：
性能证据或未测说明：
台账与文档位置：
剩余限制和补丁退役条件：
```
