# 贡献指南

[用户指南](README.md) · [Agent 规范](AGENTS.md) · [架构与生命周期](docs/design.md) · [补丁台账](docs/PATCH_LEDGER.md)

本指南按一个补丁的完整生命周期组织：第 1 节上手与读代码，第 2–3 节实现补丁及其
依赖与 Hook，第 4 节版本与配置边界，第 5 节验证，第 6 节提交、升级与退役。每个补丁
的目标、条件、行为和退出依据应在一个文件内可以读懂，适用范围由验证证据限定。
逐 ID 验证状态只在[台账](docs/PATCH_LEDGER.md)维护；coding agent 的流程约束另见
[AGENTS.md](AGENTS.md)。

## 1. 上手

### 读代码

先读[架构与生命周期](docs/design.md)，理解自动入口、真实导入边界和每目标事务，
再按四个协作层找代码：激活入口决定何时启动；`_engine/` 集中管理导入、配置、目标
绑定等公共机制；`patches/` 按适配领域组织普通补丁工厂；`ops/` 与 `backends/` 只
存放确有真实共享调用方的计算或设备逻辑。

作者接口从 `training_musa_adaptor` 包根导入；补丁注册集中在
[`patches/__init__.py`](src/training_musa_adaptor/patches/__init__.py) 的
`_REGISTRATION` 序表，按应用顺序排列。新增普通适配通常只需四步：补丁模块、
注册、测试和台账，不改引擎。

### 开发环境

在已有且匹配的厂商环境内，从仓库根目录执行：

```bash
python3 -m pip install --no-deps -e .
python3 -m training_musa_adaptor list --suites
bash scripts/ci/quick-check.sh
```

轻量依赖、pytest 和质量工具需预先可用；`--no-deps` 不安装它们。各测试入口的
实际执行范围、资源限制和验收层级见[测试与验证](docs/testing.md)。

## 2. 实现一个 AttrPatch

### 先有证据

先复现一个具体调用点，记录上游文件与符号、发行包与源码 revision、实际输入和
失败现象。区分接口兼容、数值错误与性能优化：没有证据表明上游不支持的路径，
不应先安装兜底。优先替换一个函数或方法，避免复制上游模块、修改 site-packages
或替换整个框架。

### 一个完整的例子

下面是仓库中 [RMSNorm 补丁](src/training_musa_adaptor/patches/transformers/rms_norm.py)
的缩短版，展示完整写法；它已注册，请勿再次添加同一个 ID：

```python
# 位于 patches/transformers/ 内的补丁模块。
from __future__ import annotations

from functools import wraps

from training_musa_adaptor import AttrPatch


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
限定范围并逐一验证调用契约。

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

新建补丁、改变目标 / 调用契约或调整 gate 前，按 [AGENTS.md 第 6 节](AGENTS.md)的
version_gates 必做核查比较上游实际源码：定位发行 tag 对应 commit，阅读边界两侧的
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

优先运行与改动相关的现有测试；引擎、导入和配置变更覆盖公共机制与真实入口。
完整检查入口是 `bash scripts/ci/pre-push.sh`（lint + pytest）：收集整个 `tests`，
没有 marker 过滤，有硬件时会启动设备子进程。`unit-tests.sh` 默认限制每个测试
进程的线程预算并降低调度优先级（`TMA_UT_THREADS=0` 恢复旧行为），避免全量测试
挤占登录会话；各入口的实际执行范围与资源限制见[测试与验证](docs/testing.md)。

### 单元测试实现原则：精简且覆盖关键契约

按真实契约与失效方式组织测试，最小桩不依赖本机上游版本，不用 skip 掩盖契约
错误。参数化等价边界，避免复述实现和无意义组合；保留异常、非 MUSA、前反向和
恢复的独有覆盖。详细规则、命令和验收层级见[测试与验证](docs/testing.md)。

文档变更检查本地链接、命令、ID、示例语法和源码一致性；一次性 review/实验的结论
以行内文字或台账条目写入对应文档并注明日期与环境，用户使用方式进入对应指南，
逐 ID 状态只维护在[台账](docs/PATCH_LEDGER.md)。

### 构建 wheel 与发布验收

发布构建不复用开发目录的 build、egg-info 或 dist（目录搬迁或模块删除后旧
`build/lib` 残留会被增量打包）。对已提交版本，从仓库根目录的干净快照构建：

```bash
release_root="$(mktemp -d)"
git archive HEAD | tar -x -C "$release_root"
python3 -m pip wheel --no-deps --no-build-isolation --no-cache-dir \
  --wheel-dir "$release_root/dist" "$release_root"
```

验收要点：wheel 内容与源码一致（含 `_engine/`、`patches/torch/`、`py.typed`、
`_site_bootstrap.py` 和发行元数据，不含已删除的旧模块），wheel 根还必须包含
`training_musa_adaptor.pth`：pyproject 的 data-files 只能落到 `.data/data/`
子目录、进不了 wheel 根，仓库根 [`setup.py`](setup.py) 的 build_py 子类把它从
`src/` 复制到构建产物根，源文件缺失时构建直接报错。`.pth` 引导行为本身由
[`tests/test_site_bootstrap.py`](tests/test_site_bootstrap.py) 的 `-S` 子进程矩阵
覆盖（临时 site 根执行真实 `.pth` 行），发布验收只需确认该行随 wheel 进入安装根。

editable（PEP 660）安装与 wheel 的对齐由仓库根的 [`build_backend.py`](build_backend.py)
承担：pyproject 以 `build-backend = "build_backend"` + `backend-path = ["."]` 启用
in-tree 后端，模块级 `__getattr__` 把未覆盖的 hook 原样透传给
`setuptools.build_meta`（`build_wheel` 仍走上面 build_py 的老路）；唯一覆盖的
`build_editable` 在 setuptools 产出 editable wheel 后，把 `src/` 下的同名 `.pth`
追加到 wheel 根并补一行 RECORD（sha256/size），pip 卸载时一并移除。根因是
setuptools 的 editable_wheel 对 src 布局用 `_StaticPth` 策略、不收集任何 build_py
产物；wrapper 只依赖 PEP 517 hook 签名、wheel zip 布局与 RECORD 行格式这些公开
契约，不触碰 setuptools 私有内部（setuptools >= 64 即可）。`MANIFEST.in` 必须继续
包含 `build_backend.py`，否则 sdist 安装导入不到自己的后端；后端契约由
[`tests/test_build_backend.py`](tests/test_build_backend.py) 覆盖。维护注意：
editable 安装后每次解释器启动都会 import 实时源码树（`__editable__` 指向
checkout），源码处于编辑中间态时 site 会打印导入错误但不中断解释器（site 捕获
`.pth` 行的异常）；`pip install -e .` 也会在 `src/` 下重建 egg-info。
`torch.backends` 与诊断 CLI entry point 存在；
在临时环境安装 wheel 后，于仓库外新进程确认 `training_musa_adaptor.__file__` 不是
editable checkout，仅 import 本包无副作用、显式 install / uninstall 可用；editable
安装同样在临时环境验收：site-packages 根同时出现 `__editable__` 路径行与
`training_musa_adaptor.pth`，新进程的启动环境引导与 wheel 安装一致，`pip uninstall`
后两者一并移除；并在具备 torch 的环境验证真实 `import torch` 自动入口、白名单
自动侦测与 AUTOLOAD 的 0/1 覆盖。graph TLS 修复还要求 wheel 包含 `_native/tls_owned.cpp` 且不含临时编译
的 `.so`、对象文件或 Ninja 缓存。系统环境已有安装的通过结果不算 wheel 验证；
entry point 是否存在由发行元数据决定，仅在源码上设置 `PYTHONPATH` 不能覆盖这一项。

### 发布到 PyPI

[`quality.yml`](.github/workflows/quality.yml) 在 PR 和 `main` 推送上只运行
`bash scripts/ci/lint.sh`。它不安装 Torch/MUSA，也不运行全量测试。
[`release-pypi.yml`](.github/workflows/release-pypi.yml) 只响应已发布的 GitHub Release。
构建任务 checkout 该 Release 的 tag，核对 tag 与 `pyproject.toml` 的版本完全一致，
构建并检查 wheel，再把同一个构建产物交给发布任务。工作流不上传 sdist。

首次发布前，核对 [LICENSE](LICENSE) 与 [NOTICE](NOTICE) 已包含获批的许可和归属信息，
再完成一次性配置。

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

一个补丁改动通常包含：复现与证据、实现和维护说明、对应回归、逐 ID 台账更新，
以及受影响的配置/用户文档。先说明具体触发场景与结果，再列验证，不把工作日志当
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
