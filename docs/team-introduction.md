# Training-MUSA-Adaptor：把训练框架适配沉淀为可复用的工程能力

团队分享讲稿。面向训练框架开发、算子开发、客户交付与性能优化同事。

整理日期：2026-10-11；源码基线：`e289615`。本文按当前代码解释机制，引用的历史实验保留其日期和适用范围。当前能力与逐项验收以[兼容性说明](compatibility.md)和[补丁台账](PATCH_LEDGER.md)为准。

建议主讲约 45 分钟，另留 10 分钟讨论。各节开头的引文可作为口头讲述；代码、图和表可直接拆入幻灯片。时间有限时，重点讲第 1–4、7、9、10 节，版本细节和适配案例供讨论时展开。

| 内容 | 建议时间 | 听众应带走的信息 |
|---|---:|---|
| 1–2：背景、目标与架构 | 7 分钟 | 为什么需要一层独立的适配库 |
| 3–4：使用体验与自动生效 | 7 分钟 | 原始训练入口如何用上补丁 |
| 5–6：补丁对象与版本门控 | 7 分钟 | 一个补丁如何保持独立、可读、可维护 |
| 7：attention 与 GDN 分发 | 7 分钟 | 如何在保持调用语义的前提下使用多个算子实现 |
| 8–9：新框架适配与复用案例 | 7 分钟 | 如何把测试失败变成可执行的开发任务 |
| 10–12：演示、质量约束与团队推广 | 10 分钟 | 如何试用、诊断、验证和贡献 |

## 1. 为什么要做这个项目

> 我们希望把每次适配积累下来的接口知识、修复和性能优化，整理成下一个项目可以直接复用的资产。客户继续使用熟悉的训练框架，团队则把平台差异集中维护在一个有明确边界的地方。

### 1.1 多次适配暴露了什么问题

过去适配 Megatron、Megatron-Bridge、ms-swift 等项目时，经常遇到相似问题：框架默认使用 CUDA 风格的设备接口；某个上游版本新增了参数；某个融合算子只支持部分 dtype、shape 或反向路径；同一优化需要在不同训练入口重新接入。

如果这些工作主要沉淀为各项目里的临时修改，后续就需要反复回答：这段代码为什么要改？新版本还需要吗？其他框架能不能复用？关闭它会发生什么？原来的数值和性能结论在哪个环境成立？

维护成本会随“框架 × 框架版本 × 厂商软件栈 × 模型负载”增加。我们能做的是找出其中稳定、可共享的部分，同时把真正不同的调用契约保留在各自的局部适配中。

### 1.2 三个目标

| 面向谁 | 希望解决的问题 | 对应设计 |
|---|---|---|
| 客户与训练使用者 | 更换平台时尽量保留模型、训练命令、配置和已有经验 | 运行时适配；保留上游调用接口；按输入选择实现 |
| 适配与性能团队 | 避免重复接入设备能力和加速算子，让修复能够跨项目复用 | 独立补丁、共享设备层、共享计算逻辑、版本门控 |
| Coding Agent 与代码审查者 | 控制快速生成代码带来的理解和维护成本 | 简单作者接口、显式注册、维护字段、测试、台账和 AGENTS.md |

“对用户无感”描述的是目标体验：在**已验证的软件栈和负载内**，尽量保持原有使用方式。用户仍需准备匹配的 MUSA 环境、安装本库并开启适配；它不等于所有 CUDA 扩展、所有模型和所有训练模式都自动兼容。

跨平台 A/B 测试也因此更容易组织：尽量让模型、数据和训练配置保持一致，把平台相关修改集中在环境和适配层。但公平比较仍需控制精度、kernel 选择、并行策略、随机性及数据顺序。

### 1.3 当前项目已经有哪些组成

在本文源码基线中，注册表包含 **266 个补丁、11 个 suite**，其中 242 个 AttrPatch、24 个 HookPatch。这是声明数量，既不是每个进程都会应用的数量，也不是“266 项完整训练验收通过”。

目前覆盖的适配职责包括设备层、Torch、Transformers、Megatron-Core、Transformer Engine、DeepSpeed、PEFT、MATE、Megatron-Bridge 和 mcore-bridge 等。ms-swift 可以通过其实际使用的 Transformers / Megatron 等调用链受益，但当前没有名为 `ms_swift` 的独立 suite，也不能据此宣布完整 ms-swift 训练与恢复均已验收。

源码入口：[注册表与套件](../src/training_musa_adaptor/patches/__init__.py)、[项目首页](../README.md)。

## 2. 软件设计：在训练框架与 MUSA 能力之间建立适配边界

> 传统软件会把业务逻辑与数据库、鉴权等基础设施隔开。这里借鉴同样的分层思路：上层继续表达训练逻辑，适配层负责把经过核实的调用映射到 MUSA 上适用的实现。

### 2.1 与传统接口适配层的异同

传统项目中，我们往往可以自己定义接口，再让业务代码依赖这个接口。面对开源训练框架，我们通常不控制上游的架构和发布节奏，因此本项目以**上游已有接口作为契约**，在 Python 运行时替换特定函数、方法或属性。

保留契约不仅是“函数名不变”。参数名称、位置与关键字规则、默认值、返回结构、dtype 提升、设备、梯度、RNG、checkpoint 重算和并行语义，都可能影响训练结果。

```mermaid
flowchart TB
    U["用户：原有模型、训练入口与配置"] --> F["开源训练栈：Transformers / Megatron-Core / Bridge / DeepSpeed 等"]
    subgraph TMA["training-musa-adaptor"]
        A["activation：激活入口"] --> E["_engine：导入监听、配置、门控、绑定、诊断"]
        P["patches：各框架的目标与调用契约"]
        O["ops：共享 attention / GDN 逻辑"]
        B["backends：torchada 接入与设备契约补偿"]
        E -. "安装补丁" .-> P
        P --> O
        P --> B
    end
    F --> P
    O --> K["torch_musa / muDNN、MT-TE、MATE、torch-musa-op-extension 等实现"]
    B --> C["torchada 与 torch_musa 设备接口"]
    K --> H["MUSA 运行时与 GPU"]
    C --> H
```

这张图表达职责关系，具体调用可以直接进入对应后端，并不需要逐层遍历所有模块。图中的框架名称也不表示每条训练路径都已支持。

### 2.2 torchada 与 adaptor 各负责什么

torchada 提供通用的 CUDA 风格 PyTorch 接口到 MUSA 的适配能力。本项目复用这部分工作，并在 `backends/torch_cuda.py` 中补齐当前调用链需要的设备契约，例如部分可用性查询、tensor 类型、设备迁移、图接口以及 TF32 开关的一致性。

框架里的具体缺口则由 patch 处理。例如，设备名称能正常映射以后，attention 仍可能因为 head dimension、dropout 或反向能力不同而失败；这些问题需要理解该框架的调用语义。

两层复用使“通用设备接口问题”和“特定框架调用点问题”各自有明确的维护位置。CUDA 与 MUSA 在接口使用上的相似性有利于这种方法，但相似性本身不能证明数值、通信或二进制扩展兼容。

### 2.3 四个代码区域

| 区域 | 回答的问题 | 设计边界 |
|---|---|---|
| `activation.py` | 什么时候启动？ | 自动入口与显式入口共用同一进程级引擎 |
| `_engine/` | 什么时候替换、如何记录与撤销？ | 不包含模型、tensor 或 kernel 的业务路由 |
| `patches/` | 哪个框架的哪个调用点需要什么改动？ | 普通函数、dataclass 声明、显式 PATCHES |
| `ops/`、`backends/` | 哪些计算或设备逻辑确实可以共享？ | 有真实共同调用方才提取，不强行统一不同契约 |

这里的“插件化”是指补丁可以独立声明、注册、选择和维护。当前采用显式注册，没有动态插件扫描，也无需每增加一个普通补丁就修改引擎。

源码入口：[架构说明](design.md)、[设备层](../src/training_musa_adaptor/backends/torch_cuda.py)。

## 3. 用户实际怎样使用

> 用户准备好匹配的软件栈后，安装 adaptor、打开自动加载，再运行原来的训练入口。开发者也可以在自定义入口中显式安装，以便精确控制导入顺序。

### 3.1 安装并开启自动通道

需要 Python 3.10+，并预先准备匹配的驱动、torch、torch_musa、目标框架及所需可选库。
torchada 已安装时会优先使用；未安装时由 adaptor 的原生 Python fallback 覆盖已验证的
CUDA-style 设备接口。从 adaptor 仓库根目录安装：

```bash
python3 -m pip install --no-deps .
export TRAINING_MUSA_ADAPTOR_AUTOLOAD=1
python3 -m training_musa_adaptor list --suites
```

随后在同一环境启动原来的训练命令。下面的 `train.py` 代表团队已有的训练脚本，需要换成实际入口：

```bash
python3 train.py
# 分布式训练仍使用原有 torchrun 等启动方式；各 worker 使用一致的环境与配置。
```

`--no-deps` 不代为安装依赖，目的是沿用已经准备好的环境，避免安装适配库时顺带升级厂商栈。仅设置 `PYTHONPATH` 可以使源码可导入，但不会安装自动加载所需的 entry point。

**当前自动通道默认按白名单侦测**：导入 ms-swift 或 Megatron-Bridge 时自动激活；`AUTOLOAD=1` 强制激活，`AUTOLOAD=0` 关闭。总开关 `TRAINING_MUSA_ADAPTOR_ENABLED=0` 会阻止自动和显式激活。PyTorch 自己的 `TORCH_DEVICE_BACKEND_AUTOLOAD=0` 也会关闭自动通道。

### 3.2 显式通道

```python
import training_musa_adaptor as tma

tma.install()  # 放在目标框架导入之前；无需开启 AUTOLOAD。
# 随后导入目标框架并运行已有训练逻辑。
```

单独 `import training_musa_adaptor` 不会安装补丁。显式 `install()` 会立即解析并冻结配置；自动通道把完整配置解析延后到首次相关执行边界。

这给客户交付和研发调试提供了两个入口：标准训练命令可使用环境配置，自定义集成可以直接调用 API。

## 4. Patch 如何在不修改上游源码的情况下生效

> 可以把它理解成：先登记需要关注的模块，等 Python 真正执行这个模块时，在前后两个确定的位置做准备和替换。上游文件照常加载，变化发生在当前进程的对象绑定中。

### 4.1 自动入口复用了什么

安装包在 [pyproject.toml](../pyproject.toml) 中声明：

```toml
[project.entry-points."torch.backends"]
training_musa_adaptor = "training_musa_adaptor.activation:torch_backend_autoload"
```

PyTorch 在 `import torch` 末尾调用该组的后端入口。本项目检查启动开关，然后注册轻量补丁声明并安装 Python import watcher。

要区分两件事：**自动启动借助 PyTorch 的 entry point；补丁应用由本项目基于 Python importlib 的导入监听完成**。它不是把所有补丁注册到 PyTorch 算子 dispatcher，也不是修改 torch 的源码。

### 4.2 一次典型的导入过程

下面以“torch 先导入、目标模块随后导入”为例：

```mermaid
sequenceDiagram
    participant U as 原训练程序
    participant T as PyTorch
    participant A as activation / Engine
    participant W as ImportWatcher / Loader
    participant M as 上游模块
    U->>T: import torch
    T->>A: torch.backends entry point
    A->>A: 检查开关、注册轻量 PATCHES
    A->>W: 安装导入监听
    U->>W: 导入目标框架模块
    W->>W: find_spec 只定位并包装 loader
    W->>A: 真实 exec_module 前：冻结配置、运行适用 HookPatch
    W->>M: 执行原模块体
    M-->>W: 模块执行完成
    W->>A: 选择适用 AttrPatch，构造并提交 replacement
    A->>M: 更新目标属性绑定，记录状态
    W-->>U: 导入完成
    U->>M: 原来的函数或方法调用
    M->>M: wrapper 判断输入，调用适用实现或原函数
```

这里有两种“延迟”：

1. **按导入应用补丁**：不主动加载所有训练框架，等相关模块真正执行再处理。
2. **按需加载运行依赖**：补丁声明顶层保持轻量，torch、框架和 kernel 在工厂或经过审查的安全边界加载。

这有助于避免导入环、未安装可选包导致无关任务失败，以及为不用的框架支付初始化成本。本次对轻量注册表的检查也确认：读取所有 PATCHES 不会导入 torch、torch_musa、torchada、Transformers、Megatron-Core 或 MATE。

### 4.3 为什么替换一个属性就能改变行为

以类方法为例，可以用下面这段独立 Python 示意理解。它只演示绑定原理，实际引擎还会处理配置、门控、所有权和回滚：

```python
class Layer:
    def forward(self, x):
        return x + 1


original = Layer.forward


def replacement(self, x):
    return original(self, x) * 2


Layer.forward = replacement
assert Layer().forward(3) == 8
```

调用者仍写 `layer.forward(x)`。上游磁盘文件没有改动，当前进程中该属性指向的对象变了。真实 patch 会保留原始句柄，以便在不适用的输入上执行原路径；不能在 wrapper 内重新查找已被自己替换的公开入口，否则可能递归调用自己。

### 4.4 时机和撤销的边界

Hook 在目标模块体执行**之前**运行，AttrPatch 在执行**之后**应用。`find_spec()` 查询不能额外触发 Hook；没有可执行模块体的 namespace 根包也不能作为 Hook 边界。

导入顺序需要验证。如果目标模块先开始执行，期间才首次导入 torch，watcher 可能错过这个模块的起点。项目为部分设备准备场景设置了经过核查的较晚触发点，但这不能保证所有属性补丁都能追补。例如，直接以 Transformers modeling 模块触发首次 torch 导入时，仍存在已登记的属性补丁时机缺口。

重复安装不应不断叠加 wrapper。同一目标的多个补丁按登记顺序组合，例如 `B(A(original))`；引擎在提交前检查目标有没有被第三方改写。一个目标链的写入失败可以回滚，但不是整个框架 import 的全局事务。

`uninstall()` 只恢复仍由本包拥有的对象，保留第三方后写对象。外部库初始化、无 undo 的 Hook、已有引用或编译缓存等不能保证完全恢复。因此，配置比较和 A/B 测试使用**不同的新进程**。

源码入口：[activation.py](../src/training_musa_adaptor/activation.py)、[imports.py](../src/training_musa_adaptor/_engine/imports.py)、[registry.py](../src/training_musa_adaptor/_engine/registry.py)。

## 5. 一个 Patch 是什么：声明、普通函数和维护依据

> Patch 的本体是一个不可变 dataclass 对象。它说明要改哪里、由哪个工厂生成替换对象、适用什么条件，以及为什么要保留这段适配。真正的绑定和生命周期交给公共引擎。

### 5.1 AttrPatch 与 HookPatch

| 对比 | AttrPatch | HookPatch |
|---|---|---|
| 主要用途 | 替换已定义的函数、方法、类或其他属性 | 在模块初始化前准备必要环境或接口 |
| 定位字段 | `target="module:attribute"`，支持 `Class.method` | `trigger="module"`，必须有真实执行边界 |
| 执行时机 | 目标模块成功执行后 | trigger 模块执行前 |
| 作者实现 | `replace(current)` 返回 replacement | `run()` 执行准备，必要时提供 `undo()` |
| 主动拒绝 | 返回 `None` | 返回 `False`；`None` 不表示拒绝 |
| 谁管理写入 | 引擎定位目标、提交绑定、记录和恢复 | Hook 自行管理副作用与部分失败的清理 |
| 典型实例 | Qwen3-VL RMSNorm、Megatron attention、GDN 绑定 | 框架初始化前接入 torchada 设备兼容层 |

普通适配优先选择 AttrPatch。只有初始化发生得太早，必须在上游模块体运行前准备能力时，才使用 HookPatch。

AttrPatch 的 `None` 与异常也不能混淆：前者表示当前工厂明确不接管；后者需要记录并传播。属性可以是布尔值，所以返回 `False` 对 AttrPatch 来说甚至可能是一个合法替换值。

### 5.2 AttrPatch 全部字段

| 字段 | 含义与使用要求 |
|---|---|
| `id` | 稳定的唯一名称，用于开关、报告、测试和台账 |
| `target` | 精确模块与属性路径，不是文件路径 |
| `replace` | 接收当前对象并返回 replacement 的工厂；工厂自己不写目标 |
| `version_gates` | 按发行包声明的适用区间；多个 gate 均需未被阻止 |
| `rationale` | 为什么需要补丁：触发条件、缺陷或性能开销、证据 |
| `strategy` | 怎样实现：接管条件、保留语义、原路径委托和代价 |
| `upstream` | 上游路径、符号以及需要时的 revision / issue 等来源 |
| `remove_when` | 什么条件下可退役，以及禁用后应重跑哪些验证 |
| `rebind_prefixes` | 有证据时，修复指定模块前缀内仍指向旧对象的同名引用；默认空 |
| `requires` | 同一目标模块、不同属性上的其他 AttrPatch 前置 ID；默认空 |

`requires` 不会自动启用前置，也不允许跨模块、同目标或循环依赖。`rebind_prefixes` 不是全进程引用修复：另起名字的别名、闭包、类基类等不会因此全面更新。

四个维护字段把经验写进代码，后续同事和 Agent 不必只靠提交历史推断补丁的目的。dataclass 的 `frozen=True` 约束声明对象；应用状态另外保存在 `AppliedPatch` 中。

### 5.3 一个可以直接阅读的真实例子

以下是现有 [RMSNorm 补丁](../src/training_musa_adaptor/patches/transformers/rms_norm.py)的缩短说明版。ID 已注册，不应复制后重复注册。

```python
from __future__ import annotations

from functools import wraps

from training_musa_adaptor import AttrPatch


def replace_rms_norm(original):
    import torch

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
            hidden_states,
            (hidden_states.shape[-1],),
            self.weight,
            self.variance_epsilon,
        )

    return forward


PATCHES = (
    AttrPatch(
        id="transformers.qwen3-vl.text-rms-norm.fused-torch",
        target="transformers.models.qwen3_vl.modeling_qwen3_vl:Qwen3VLTextRMSNorm.forward",
        replace=replace_rms_norm,
        version_gates=("transformers >=4.57",),
        rationale="适用输入上的 RMSNorm 小算子链带来多次 launch 开销",
        strategy="同设备、同 dtype 的普通 fp16/bf16 MUSA tensor 使用 torch.rms_norm",
        upstream="transformers/models/qwen3_vl/modeling_qwen3_vl.py:Qwen3VLTextRMSNorm.forward",
        remove_when="禁用后重新验证数值、梯度和性能；上游等价路径满足要求时退役",
    ),
)
```

讲这段代码时，重点落在三个地方：

- **改动范围清楚**：只替换 `forward`，保留参数、state dict 和上层调用方式。
- **适用条件有语义**：例如权重 FP32、输入 BF16 时，上游最后一次乘法会发生 dtype 提升，不能直接改成保持输入 dtype 的融合路径。
- **“融合”需要验证**：融合路径的舍入顺序可能变化；此处前向使用融合算子，反向由 ATen autograd 分解，不能宣传成整个前反向都只有一个 kernel。

`wraps` 保留函数元信息，但不能保证签名、非法参数拒绝、返回值或梯度等价。作者仍应保持真实参数声明和调用行为。例子沿用当前 `>=4.57` gate；其没有上界不代表已验证所有未来版本，也不应成为新增补丁照抄开放上界的理由。

新增模块时，在 `patches/__init__.py` 显式加入 `MODULES` 与唯一的 `SUITES` 归属；在已有模块中增加补丁时，更新其 `PATCHES`。对应测试和逐 ID 台账一起维护。

源码入口：[dataclass 定义](../src/training_musa_adaptor/_engine/patch.py)、[贡献指南](../CONTRIBUTING.md)。

## 6. Version gates：让复用和升级都有依据

> 版本门控把“这段适配适用于什么契约”记录下来。升级框架时，契约仍成立的实现可以继续复用，发生变化的少数调用点则分别维护。

### 6.1 gate 控制什么

例如现有 Megatron attention 补丁声明：

```python
version_gates = ("megatron-core >=0.16,<0.20",)
```

引擎在应用边界读取发行包版本，并用标准版本规则判断；它不需要导入整个框架来查询版本。发行名与 import 名可以不同，例如 `megatron-core` 对应 `megatron.core`。

在已知版本超出区间时，该补丁跳过并给出原因。通过 gate 后，还需要判断目标、源码能力、设备和具体输入是否适用。

**当前有一个需要明确的例外：缺少发行元数据时，gate 本身不阻止应用，而是交给补丁自己的源码或能力探针判断。** 直接从源码树加载的 Bridge 就可能处于这种状态。部分携带上游重写函数体的 Bridge 补丁因此还检查源码 sha256。不能把“没有被 gate 拦住”解释成“版本已经核实”。

### 6.2 上下界来自调用契约

合理的门控依据应同时覆盖目标函数和调用方：

1. 从哪个版本开始，目标、签名和所需语义成立？这决定下界。
2. 哪个版本删除目标、改变调用方式，或已经修复原问题？这决定变体或排除边界。
3. 最新核查到哪条发布线？未知后续版本可以使用有说明的保守上界。

当前 Megatron 对契约延续的目标常用 `<0.20`，含义是该轮源码核查到 0.19；它不是已经证实 0.20 不兼容，也不是对范围内每个版本都做过完整训练。

### 6.3 接口变了，就拆清楚

| 实际变化 | 处理方式 | 维护收益 |
|---|---|---|
| Core 0.17 的 TENorm 增加 `has_residual` | 旧补丁封顶，新建 `.core17` 变体 | 每个实现对应明确签名与残差语义 |
| Core 0.17 的 CPU offload 包装从六个位置参数变成七个 | 新旧变体分别门控 | 避免旧 wrapper 在新调用方下参数错位 |
| Core 0.19 的 JIT fusion 初始化增加 `tp_size=None` | 新建 `.core19` 变体 | 保留真实参数契约 |
| Core 0.19 的 RoPE dispatcher 增加 `mla_rotary_interleaved` | 新建 `.core19` 变体 | 新参数不被忽略或错误拒绝 |

还有一个很适合分享的细节：上游 `core_v0.17.0` tag 的包内版本报告为 `0.17.0rc0`。若简单用 `<0.17` 和 `>=0.17` 分割变体，这个预发布版本可能落在两边都不匹配的空洞中。因此相关变体采用 `0.17.0rc0` 边界，并测试 rc/dev/post 等实际风险点。

版本门控的价值来自**源码核查、局部实现和边界测试的组合**。只加一个版本字符串，不会自动减少适配工作。

证据入口：[Megatron 门控依据](../src/training_musa_adaptor/patches/megatron/__init__.py)、[0.17–0.19 契约核查](archive/CORE019_PORT_2026-09-23.md)、[版本核查流程](versioning.md)。

## 7. 多个算子实现如何接入：先守住语义，再做选择

> 同一个算子名称背后，不同实现的支持范围可能不同。适配层需要回答：这一次调用，哪个实现满足完整训练契约？确定这一点后，才执行选中的实现。

### 7.1 把框架契约与算子能力分开

框架 patch 理解原签名、mask 表达、tensor 布局、packed offsets、返回结构和并行约束；共享 `ops` 逻辑理解候选实现的适用条件。

```mermaid
flowchart TD
    A["框架调用：参数、布局、mask、训练状态"] --> B["Patch 检查接管范围，构造所需元数据"]
    B --> C{"设备与调用契约适用？"}
    C -->|否| U["按调用点策略保留原路径，或明确报错"]
    C -->|是| D["根据冻结配置生成候选顺序"]
    D --> E{"候选 supports 检查通过？"}
    E -->|否| F["记录拒绝原因，检查下一候选"]
    F --> E
    E -->|是| G["加载所需后端，执行选中实现"]
    F -->|候选耗尽| R["按约定选择参考路径、原路径或报错"]
    G --> H["返回符合上游契约的结果；执行异常向外传播"]
```

支持检查应尽量只读取元数据，不通过试跑 kernel 来决定能力。kernel 一旦开始执行，其异常不通过改选另一个实现掩盖，否则可能重复消耗 RNG、改变状态，或隐藏真正的错误。

### 7.2 attention：当前真实的候选集合

`ops/attention.py` 由 Megatron 的 `TEDotProductAttention.forward` 补丁和原生 TE DPA 的受限 dense 路径复用。原生 TE 路径还会识别 Megatron 子类，避免同一个调用被重复选择。

| 实现名 | 接入方式 | 当前状态与边界 |
|---|---|---|
| `mudnn` | 经捕获的 MT-TE 原 forward 进入 MUSA flash SDPA | 默认优先候选；按已测 dtype、head dim、dropout 和前反向窗口判断 |
| `mate` | MATE 的 TileLang flash attention 入口 | 覆盖特定 muDNN 反向不支持的形状；需要反向时还检查 MATE 版本 |
| `te_unfused` | TE 自己的 UnfusedDotProductAttention | 当前参考候选；仍有自己的支持条件 |
| `flash_attn` | 已声明的候选槽位 | 当前关闭：所测栈存在 GQA 反向不稳定等问题 |
| `torch_sdpa_math` | 已声明的参考槽位 | 当前关闭：尚未验证能在该栈强制进入所需 math 路径 |

默认加速候选顺序是 `mudnn → mate`，默认参考回退为 `te_unfused`。这是针对已测栈的明确规则，并没有运行时 autotune，也不是所有硬件和负载上的性能排行榜。

为什么要同时检查前向和反向？当前代码记录的 muDNN flash 反向安全等宽 head dim 集合为 `{64, 80, 96, 112, 128, 160}`。某些维度的前向可以运行，反向却不支持。对于符合其他条件的 `head_dim=192` 训练调用，muDNN 会被拒绝，MATE 才可能接管；需要反向时，当前 MATE 检查范围为 `>=0.2.5,<0.2.8`。这些条件有特定软件栈背景，升级后需重新核查。

检查项还包括 dtype、普通 tensor 与 subclass、Q/K/V head 关系、dropout、mask、bias、layout、CP 等。packed THD 的切片与 padding/空序列语义留在框架 patch 中处理。CP、FP8 DPA、特殊 softmax 等超出接管范围的场景不能被悄悄改成本地普通 attention。

特别是 checkpoint 重算可能让训练前向运行在 `no_grad` 下，因此不能只凭 `no_grad` 就假定永远不需要反向能力。

**配置范围也要准确**：公开 attention 策略选项以 `megatron.te.attention.capability-dispatch` 为配置入口，原生 TE 的已接入路径复用该选择。它不是所有 Transformers attention 或 `torch.nn.functional.scaled_dot_product_attention` 的全局开关；其他 Torch/Transformers 补丁仍有各自的调用点与规则。

### 7.3 GDN：共享一个小型分发函数

GDN 是 gated delta rule / GatedDeltaNet 相关的线性注意力计算，状态和变长语义不同于普通 SDPA。当前没有强行让它使用 attention 的候选注册和配置协议。

```mermaid
flowchart LR
    M["Megatron 的 chunk_gated_delta_rule 绑定"] --> D["ops/gated_delta_rule.py"]
    B["mcore-bridge 自己导入的同名绑定"] --> D
    D -->|"调用与后端条件满足"| T["torch-musa-op-extension，明确 backend=tilelang"]
    D -->|"条件不满足，保留原参数"| F["捕获的 FLA 原实现"]
```

这里最能说明“复用实现，但显式适配调用点”：mcore-bridge 在自己的模块里重新导入 FLA 符号，只替换 Megatron 中的绑定无法覆盖它。因此两处各有独立 AttrPatch，都调用 `make_tilelang_dispatcher()`，互不读取对方的补丁状态。

当前分发检查 MUSA 设备、输入 dtype、shape、head 关系、initial state、scale 和变长长度等条件，并使用 torch-musa-op-extension 提供的 dense/varlen 能力函数。FLA 专属关键字或不能保持相同语义的调用保留原路径。

相关成本需要计入实际测量：变长长度检查存在一次主机读取与同步；TileLang 首次使用会 JIT，需考虑预热和多 rank 共享缓存行为。代码中已经有这些约束，不能把“按能力分发”讲成完全无成本。

Megatron-Bridge 与 **mcore-bridge 是两个不同项目**；本节 GDN 第二个调用点是后者。也不能把 attention 的 `ATTN_POLICY` 设置用于 GDN；GDN 通过其补丁 ID 开关进行选择。

源码入口：[attention 分发](../src/training_musa_adaptor/ops/attention.py)、[框架 attention 契约](../src/training_musa_adaptor/patches/megatron/attention.py)、[GDN 分发](../src/training_musa_adaptor/ops/gated_delta_rule.py)、[mcore-bridge 绑定](../src/training_musa_adaptor/patches/mcore_bridge/ssm.py)。

## 8. 怎样适配一个新的开源训练项目

> 先用上游测试建立问题地图，再把共同根因整理成可执行任务。Agent 根据证据开发局部补丁，通过多轮验证把实现、适用范围和测试结果一起沉淀下来。

### 8.1 工作流

```mermaid
flowchart TD
    A["固定上游版本、源码、vendor 栈与测试范围"] --> B["运行上游测试，保留原始结果"]
    B --> C["按共同根因分类，建立最小复现"]
    C --> D["形成 Agent 任务书：目标、契约、门控、验收"]
    D --> E["局部 Patch 实现与相关回归"]
    E --> F["真实 MUSA 数值、梯度及必要的多 rank 验证"]
    F --> G["复跑上游节点与扩大范围的回归"]
    G --> H{"验收证据满足任务？"}
    H -->|否| C
    H -->|是| I["全面 review，更新逐 ID 台账和文档"]
    I --> J["后续升级复核、性能优化与补丁退役"]
```

### 8.2 第一步：基线要可重复

拉取指定 tag / commit，在隔离环境中安装或明确使用源码 checkout。记录发行版本、实际 import 路径、源码 revision/build、驱动与运行库、设备、数据和并行配置，避免“测的是 A，门控读到 B”。

“全量执行测试”应先写清所选范围和排除条件。需要多卡、联网数据或特定依赖的测试，不能和普通 CPU 测试使用完全相同的调度方式。某些上游测试自己会启动子进程，也不能再盲目套一层 torchrun。

本仓库已有 Core / Bridge 的逐文件 sweep 工具。下面是命令模板，路径需替换为实际 checkout 和仓库外结果目录，并提前准备测试依赖及设备：

```bash
# 先建立脚本定义的无 adaptor 对照，再运行适配器环境。
python3 scripts/ut_sweep/sweep_megatron.py \
  --ml /path/to/Megatron-LM --engine none \
  --out /path/to/results/core-baseline

python3 scripts/ut_sweep/sweep_megatron.py \
  --ml /path/to/Megatron-LM --engine new \
  --out /path/to/results/core-adapted

python3 scripts/ut_sweep/sweep_bridge.py \
  --bridge /path/to/Megatron-Bridge --ml /path/to/Megatron-LM \
  --engine new --out /path/to/results/bridge-adapted
```

默认 Core runner 使用 8 卡，Bridge 使用四组双卡；Bridge 默认排除 diffusion 文件和 `pleasefixme` marker。这些排除项不能计入已经验证的范围。各轮应核对其他自动入口和实际配置，不能只凭 `--engine none/new` 推断所有环境条件相同。

### 8.3 第二步：把报错集合变成根因集合

全量测试中，几百个失败可能只来自同一个导入错误；相同的 NaN 表现也可能有不同原因。先按原始 node ID、traceback、输入与依赖分析，再合并任务。

| 分类 | 典型问题 | 下一步 |
|---|---|---|
| 环境与依赖 | 缺包、ABI 损坏、数据缺失、源码路径遮蔽 | 修复或补齐环境，保留失败原因 |
| 设备接口 | CUDA 风格查询、设备迁移、通信 backend | 检查共享设备层能否一次解决多个调用方 |
| 调用契约 | 新增参数、被移除属性、不同返回结构 | 核查目标及调用方，确定版本变体 |
| 算子与数值 | dtype/shape 不支持、mask 错误、反向异常 | 建立独立数值参考和最小设备复现 |
| 训练系统 | RNG、重算、offload、分片、恢复、退出卡住 | 使用真实训练/多 rank 场景验证 |
| 当前范围外 | 例如维护栈中尚不支持的 compile 路径 | 单列延期与原 outcome，不把它算作通过 |

passed、failed、error、skipped、timeout 和未运行范围都要保留。pytest 已打印 passed 汇总但进程退出挂起，也不算一次完整成功。

### 8.4 第三步：给 Agent 可验收的任务书

任务书应能直接指导实现和 review，而不只是“让这些测试通过”。可使用如下模板：

```text
问题：原始 node ID、traceback、最小输入和根因判断。
环境：上游 tag/commit、实际导入路径、发行版本、vendor build、硬件。
目标：拟适配的 module:attribute；为什么选这里；是否已有可复用逻辑。
契约：参数/返回值、dtype/device、前反向、RNG、并行与非 MUSA 行为。
门控：核对哪些版本和调用方；上下界依据；未知部分如何记录。
方案：AttrPatch 或必要的 HookPatch；接管与拒绝条件；已知代价。
验证：最小回归、真实上游节点、设备数值/梯度、必要训练或恢复场景。
完成：预期行为、明确的通过标准、未验证项；禁止修改上游断言掩盖问题。
交付：实现、测试、逐 ID 台账、维护说明和可执行退役条件。
```

仓库中已有[Transformers 适配指导文档](archive/TRANSFORMERS_MUSA_ADAPTATION_GUIDE_2026-09-28.md)可参考其证据、任务与验收组织方式。它是历史任务规划，不能直接当作当前待办或支持清单；其中仓库外证据链接还依赖原工作区。

### 8.5 第四步：多轮开发、验证、全面 review

每轮先复现和补必要回归，再实现最小补丁；先跑相关检查，再按风险扩大到设备、上游测试或训练场景。任务完成后，单独检查签名、拒绝路径、别名、门控、非 MUSA 行为和测试是否使用独立参考，避免实现与测试共享同一个错误假设。

全面 review 还要看有没有重复补丁、没有调用方的抽象、宽泛异常吞噬、隐式依赖、过期维护说明，以及可以上移到底层库或退役的临时适配。

这是一套可以让 Coding Agent 执行的工程流程。当前仓库提供规范、测试、脚本和历史任务文档，并没有据此实现一个自动完成所有阶段的 Agent 编排服务。

### 8.6 性能优化如何进入同一流程

当前不少优化来自已有项目的经验迁移，但应重新确认调用契约、触发条件和当前栈的收益。例如：

- Qwen3-VL RMSNorm：把适用输入的小算子链接到 torch.rms_norm。
- Bridge RoPE：在满足频率布局等条件时使用 torch_musa 的融合入口。
- Bridge vision patch embedding：在单窗口、stride 等于 kernel 等条件下，将等价投影计算走 GEMM，并保留参数与模块调用语义。
- Megatron / mcore-bridge GDN：将支持范围内的 FLA 调用接到 torch-musa-op-extension TileLang。

先测算子前后向与转换成本，再测代表性训练步时、吞吐和峰值显存。JIT、数据加载、通信与同步都可能改变最终收益，不能把某个 kernel 的加速比直接写成训练吞吐提升。

参考：[sweep 工具说明](../scripts/ut_sweep/README.md)、[测试层级](testing.md)、[Bridge patch embedding](../src/training_musa_adaptor/patches/megatron_bridge/qwen3_vl_patch_embed.py)。

## 9. 从 Core 0.16 到 0.19，再到 Bridge：复用发生在哪里

> 这条演进路径说明了适配资产的积累方式：设备层与稳定接口继续复用，接口变化按版本维护，新框架的工作就可以更多聚焦在自身的数据流、模型调用点与性能优化上。

### 9.1 Core 升级复用了什么

对于契约延续的调用点，现有实现继续使用；对于前面讲到的 norm、offload、JIT fusion、RoPE 等变化，新增清楚的版本变体。0.19 出现新的通信调用方时，也能复用已有 backend 适配逻辑。

因此，“0.19 工作量减少”更准确的表述是：已有适配和测试提供了可复用基线，增量工作能集中到变化处。仓库没有工时统计，本文不把它换算为节省百分比；成果也不只来自 version gates，而是代码组织、设备层、共享实现和验证资产共同作用的结果。

### 9.2 历史测试结果说明了什么

2026-09-25 的专项记录使用 8 × MTT S5000、torch / torch_musa 2.7.1.post1、MT-TE 2.0.0+1dfcd675、MATE 0.2.3 等固定环境，逐文件执行 Core 上游单测。

| 对照 | 历史记录中的发现 | 能得出的结论 |
|---|---|---|
| Core 0.16.1：受测版本与本包旧基线 | 可比较节点 0 回归、71 条从失败转通过 | 新增适配在该轮比较范围内保留了旧版本行为并补齐部分缺口 |
| Core 0.19：与既有 MUSA 适配参照 | 11 条转通过；另外 2 条“参照通过、本包失败”经核对属于参照路径假通过 | 比较需要查看训练语义，不能只追求通过数相同 |
| Bridge 0.4.2：专项接入前后 | 4767 passed / 77 failed / 19 error → 4773 / 71 / 19 | 基础适配已经覆盖大量共用调用链，新增设备层修复解决 6 条差异 |

这些轮次仍有失败、错误、超时或排除范围。例如 Core 0.19 受测轮次的汇总为 7217 passed / 618 failed / 16 error / 1621 skipped，另有未正常结束的文件；它不是“全量测试全部通过”。Bridge 测试也排除了前述 diffusion 与 marker 范围。

Core 的一个差异尤其值得讲：参照实现曾把需要 context parallel 的 attention 改成本地 unfused 计算，上游用例只检查 shape，仍然通过。本项目拒绝这样接管。这说明**测试通过需要结合测试到底验证了什么来解读**。

### 9.3 Bridge 的增量为何更聚焦

Bridge 的 6 条基线差异集中在共享设备层：5 条 OOM observer 相关测试，以及 1 条 TF32 开关造成的 RoPE 精度问题。修复沉淀在共享层，其他调用方也有机会复用。

Bridge 专项补丁则包含融合 RoPE、patch embedding、视觉形状缓存等性能相关工作，也包含数据、训练和可选依赖接口适配。因此可以说新增工作更集中于 Bridge 自身调用点和优化，但不能笼统说“所有 Bridge patch 都是性能优化”。

### 9.4 一个具体训练案例

同一份历史记录包含 Bridge 0.4.2 + Core 0.19 的 Qwen3-VL-32B / LLaVA-Pretrain 路径：8 卡、TP1 PP8、BF16、序列长度 2048，执行 200 步并额外重复 50 步。对照既有适配，记录中的 loss 和步时差异处于该实验的重复运行噪声范围。

其中 200 步轮次从第 11 步起的平均步时为本包约 22.18 s、参照约 22.37 s；这里用于说明迁移后行为与性能对齐，**不据此宣称有显著提速**。该实验使用预加载 VLM 数据，关闭 checkpoint 保存，未覆盖完整恢复、其他数据路径或其他模型。

上述结果是对应历史提交与环境的证据，本次整理讲稿没有重新运行训练，也没有将历史结论扩展为当前 HEAD 的完整训练验收。

证据：[Core 全量对照](archive/CORE019_SWEEP_2026-09-25.md)、[Bridge 对照与训练记录](archive/BRIDGE_0.4.2_2026-09-25.md)。

## 10. 易用性演示：能看见、能控制、能比较

> 自动生效需要配套可观察性。使用者应该能知道注册了什么、当前配置是什么、为什么某项补丁没有应用，以及算子实际选择了哪条路径。

### 10.1 先看目录，再看进程

```bash
python3 -m training_musa_adaptor list
python3 -m training_musa_adaptor list --suites
python3 -m training_musa_adaptor list --suite megatron
python3 -m training_musa_adaptor list --suite torch_ops
python3 -m training_musa_adaptor config
python3 -m training_musa_adaptor report --json
```

`list` 查看注册定义，`config` 查看当前环境解析出的配置。CLI 的 `report` 只描述这个 CLI 进程，无法读取另一个训练进程的状态。在真实 worker 中，应在相关框架导入或代表性调用后查看：

```python
import json
import training_musa_adaptor as tma

snapshot = tma.report()
print(json.dumps(snapshot, indent=2, default=str))
print(snapshot.get("last_attention_dispatch", {}))
```

attention 分发记录只保留每个调用点的有界最近快照，包括选中实现与拒绝原因；它不是所有调用的统计，也不能用来计算完整训练的回退比例。

| 状态 | 怎样理解 |
|---|---|
| `pending` | 尚未到达相关导入边界等；没有使用的框架保持 pending 很正常 |
| `applied` | 绑定或 Hook 已应用；具体输入仍可能委托给原函数 |
| `skipped` | 配置排除、版本不符、工厂拒绝、前置不足或时机错过等，查看 detail |
| `failed` | 导入、应用或清理等过程出现真实错误，需保留并排查异常 |
| `reverted` | 可恢复的本包绑定已撤销；不表示所有外部副作用均清除 |

### 10.2 场景一：只关闭一个优化做 A/B

以下命令中的 `train.py` 是待替换的实际训练入口。应在受控实验环境先核对 `config` 输出，确保没有其他 TOML / 环境配置改变选择；示例显式清空 ONLY，让 DISABLE 生效。

```bash
# A：保留现有适配，排除 RMSNorm 优化。
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 \
TRAINING_MUSA_ADAPTOR_ONLY= \
TRAINING_MUSA_ADAPTOR_DISABLE=transformers.qwen3-vl.text-rms-norm.fused-torch \
python3 train.py

# B：启用该优化；其余实验条件保持一致。
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 \
TRAINING_MUSA_ADAPTOR_ONLY= \
TRAINING_MUSA_ADAPTOR_DISABLE= \
python3 train.py
```

在两轮中确认同一个模型调用点实际被执行、补丁状态符合预期，并同时比较 loss、梯度或参数更新与性能。初始化/JIT/预热从稳态测量中单独统计，重复运行估计噪声。

关闭功能性补丁可能使基线无法运行，这也是可记录的结果。性能 A/B 通常保留必要兼容补丁，只改变待测优化。跨平台比较则还需匹配两边真实的数值与训练配置。

### 10.3 场景二：按 suite 划分适配职责

例如另一套集成负责 Megatron 调用点，可以在新进程排除本库的 Megatron suite：

```bash
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 \
TRAINING_MUSA_ADAPTOR_ONLY= \
TRAINING_MUSA_ADAPTOR_DISABLE=megatron \
python3 train.py
```

suite 表示注册表定义的**适配职责**，不是简单匹配 ID 前缀。例如 `torch.distributed.clean-teardown` 属于 `megatron`；关闭 `megatron` 不会自动关闭独立的 `transformer_engine` 或其他 suite，也不能保证不同适配引擎之间没有目标冲突。

ONLY 适合最小化复现，但要自己列出设备层和必需前置。下面只展示选择与配置检查，不代表它足以运行任意训练任务：

```bash
TRAINING_MUSA_ADAPTOR_ONLY=platform,transformers.qwen3-vl.text-rms-norm.fused-torch \
python3 -m training_musa_adaptor config
```

### 10.4 场景三：固定 attention 策略

| 策略 | 用途 | 规则 |
|---|---|---|
| `auto` | 使用默认规则 | implementations 必须为空 |
| `prefer` | 优先尝试指定候选 | 指定非空有序列表，再接其余默认候选与 fallback |
| `force` | 验证某一实现是否真正承担计算 | 只能指定一个；Megatron 接管路径的 MUSA 输入不适用就报错，不降级 |
| `upstream` | 对照捕获的原路径 | implementations 必须为空，保留原参数 |

例如在前面说明的 Megatron attention 调用点上，使用已安装且输入满足条件的实现：

```bash
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 \
TRAINING_MUSA_ADAPTOR_ATTN_POLICY=force \
TRAINING_MUSA_ADAPTOR_ATTN_IMPLS=mate \
python3 train.py
```

`force=mate` 不表示 MATE 已支持任意输入，也不表示它适合与 muDNN 在所有 shape 上直接 A/B。当前候选覆盖区间不同，应先选双方都适用的实验条件；需要验证 MATE 路径时，也可以与可用的 `te_unfused` 参考路径对照。对于已绑定但没有进入共享分发的调用，仍需检查具体补丁的接管条件。

配置复杂时，保存为 TOML 更便于复现。以下可作为一个独立配置文件：

```toml
[patches]
only = []
disable = []

[attention]
policy = "prefer"
implementations = ["mate", "mudnn"]
fallback = "reference"

[patch_options."megatron.te.attention.capability-dispatch"]
policy = "force"
implementations = ["te_unfused"]
```

使用前设置 `TRAINING_MUSA_ADAPTOR_CONFIG` 指向该文件，并开启自动通道或显式 install。这里同一文件内的单补丁配置覆盖通用 attention 配置；force / upstream 的 fallback 会归一化为 error，并在配置 notes 中说明。

### 10.5 必须记住的配置规则

- 优先级为 **默认值 < 显式 TOML < 环境变量**；同一来源内单补丁字段更具体，列表整体替换。
- ONLY 非空时忽略 DISABLE，但两份列表仍校验；不会隐式启用设备 Hook 或其他前置。
- 首次相关执行边界冻结配置，显式 install 立即冻结。改变配置后使用新进程，所有 rank 保持一致。
- 未知字段、ID、suite 或实现名报错。TOML 没有 `[runtime]`，ENABLED / AUTOLOAD / DEBUG 使用环境变量。

源码与手册：[CLI](../src/training_musa_adaptor/__main__.py)、[配置参考](configuration.md)、[完整配置样例](../examples/configs/training-musa-adaptor.toml)、[排障指南](troubleshooting.md)。

## 11. 面向 Coding Agent 开发，如何控制代码质量

> 面向 Agent 的设计，核心是让任务局部、约束明确、证据可检查。这样 Agent 可以快速开发，人也能判断改动是否符合契约、是否应该继续维护。

### 11.1 让普通改动保持局部

普通补丁在一个文件中尽量能读到目标、工厂、适用条件、原因和退役依据。业务逻辑使用普通函数；新增补丁通常无需改引擎。真正共享的计算再提取到 `ops/`，避免每个框架各复制一份能力判断。

“尽量在单文件中理解”是审查目标，不是要求复杂算法都挤进一个连续大函数。共享实现和必要的版本变体可以分开，但从声明应能明确追到实现和证据。

引擎复用 PyTorch 激活入口和 Python 成熟导入机制，集中处理幂等、所有权、诊断与撤销。它仍需处理生命周期的复杂边界，简洁来自职责受限和机制复用，不能靠删除错误处理或把复杂性散进 patch 来获得。

### 11.2 AGENTS.md 把哪些要求变成明确规则

| 规则 | 避免的常见问题 |
|---|---|
| 新补丁先定位独立调用点、证明缺口，再显式注册 | 没有复现就添加全局兜底 |
| 保持目标签名与完整调用契约 | 为快速消除 TypeError 统一加 `*args/**kwargs`，却忽略真实行为 |
| 新增或修改 gate 必须查不同版本实际源码和调用方 | 只看本机版本、盲目放宽上界 |
| 工厂只返回对象，捕获 original，依赖延迟加载 | 导入环、递归调用、工厂偷偷改全局状态 |
| 明确前置和有限别名范围，不读取兄弟补丁私有状态 | 单独开关时失效、无法确定补丁所有权 |
| 区分缺可选包与坏 ABI / 执行错误 | 用宽泛 try/except 隐藏真正的问题 |
| 数值、反向、RNG、通信、恢复分别验收 | 只通过 shape 或前向测试就宣称训练正确 |
| 已实现、已测、skip、未运行和延期分别记录 | 用测试文件存在或 CI 绿色扩大支持声明 |
| 维护 `remove_when` 并在升级后复核 | 临时补丁永久堆积，失去移除依据 |

这份规范是开发与验收要求，不是在宣称所有现存实现已经达到全部目标。Review 仍需针对实际改动查证。

### 11.3 自动检查的真实分工

| 工具或阶段 | 当前执行内容 | 能覆盖什么 |
|---|---|---|
| ruff | 语法类问题、未使用项和选定代码规则 | 快速发现常见错误 |
| black / isort | 格式和导入顺序检查 | 减少无意义 diff，统一阅读习惯 |
| mypy | 对 src 进行配置范围内的类型检查 | 捕获部分类型不一致；动态适配有局部豁免 |
| pre-commit | `quick-check.sh`：ruff、black、isort、文档检查 | 提交前快速检查，不运行全量 pytest |
| pre-push | lint（含 mypy、文档）+ `unit-tests.sh` | 运行 `python3 -m pytest tests -q`（限制每进程线程数并降低 nice） |
| GitHub quality workflow | CPU 环境复用 `pre-push.sh` | 服务器端执行相同检查入口 |

本地 hooks 需要主动安装：

```bash
bash scripts/setup-dev-hooks.sh
bash scripts/ci/quick-check.sh
bash scripts/ci/pre-push.sh
```

工具需在环境中预先准备。本地 hook 不会自动把工具版本对齐到 CI，也可以被绕过；当前 CPU CI 不构成完整的上游版本矩阵和 MUSA 训练验收。

`unit-tests.sh` 实际收集整个 `tests`，没有 marker 过滤，有 MUSA 环境时部分设备和子进程测试也会执行；脚本默认把每个测试进程的线程预算限制在约 1/4 核且不超过 8，并降低调度优先级（`TMA_UT_THREADS` / `TMA_UT_NICE` 可覆盖），避免本地全量测试占满机器。不能只看“unit-tests”的名字就假定其成本和范围。

### 11.4 用分层证据证明不同事情

| 层级 | 核心问题 | 典型验证 |
|---|---|---|
| 公共机制 | 是否在正确时机、按正确配置绑定？ | 导入、门控、幂等、所有权、回滚、requires |
| 局部补丁 | 成功、拒绝、透传与异常是否符合契约？ | 固定版本桩、真实签名、非 MUSA、dtype 边界 |
| 真实设备 | 算法和梯度是否正确？ | 独立参考、前反向、RNG、packed / mask 等边界 |
| 上游测试 | 是否接对真实框架调用链？ | 保留原始上游测试及断言，比较相同 node ID |
| 完整训练系统 | 训练、通信和恢复是否保持语义？ | 多 rank、参数更新、checkpoint + optimizer + RNG 恢复 |
| 性能 | 优化是否有实际价值？ | 同栈同输入、预热重复、端到端时间和显存 |

复用上游测试可以降低维护测试场景的成本，也能持续暴露调用方变化；本包回归则补充门控、导入时机、输入边界和上游未断言的语义。两者需要配合。

测试也需要控制维护成本：公共机制集中验证，补丁验证自身差异，边界用有意义的参数化；不为每个函数机械建立镜像测试，也不把用例总数当成质量目标。

规则与实现：[AGENTS.md](../AGENTS.md)、[本地 hooks](../.pre-commit-config.yaml)、[质量 workflow](../.github/workflows/quality.yml)、[测试指南](testing.md)。

## 12. 怎样在团队中推广

> 推广时，可以从一条真实训练路径开始：让使用者看见入口保持熟悉、行为能够诊断、优化能够单独比较，再把接入经验沉淀为下一条路径可以复用的材料。

### 12.1 建议采用步骤

以下是推广建议，不表示仓库已经部署了相应的自动化管理系统。

1. **选一个代表性场景。** 固定模型、数据、框架版本、vendor 栈和并行配置，明确谁维护调用点、谁提供算子能力依据。
2. **完成最小试用。** 从[README 的无模型下载 RMSNorm 示例](../README.md)验证安装和 torch-first 自动入口，再进入选定训练路径。准备报告输出和已知限制，方便现场解释。
3. **建立可复现对照。** 比较必要适配下的正确性，再逐项开启优化，保存有效配置、patch report、输入和测量方法。
4. **沉淀交付资产。** 新补丁带测试、版本依据、台账和退役条件；用户入口进入指南，一次性实验进入带日期归档。
5. **持续复核和回收。** 上游或底层库升级后重跑相关范围；通用修复有条件时上移到合适项目，禁用补丁验证后再退役。

### 12.2 按职责协作

| 角色 | 最有价值的输入与产出 |
|---|---|
| 框架适配同事 | 上游调用契约、版本变化、真实模型与训练场景 |
| 算子同事 | 精确能力范围、前反向与数值依据、基准、可诊断入口 |
| 客户交付同事 | 可复现环境与启动方式、问题最小复现、进程内报告 |
| 项目维护者与审查者 | 注册与生命周期边界、公共质量门禁、证据与退役管理 |
| Coding Agent | 按任务书实施、补回归、查源码和整理证据，由同样的验收约束检查 |

可以观察的推广指标包括：新框架接入的增量调用点与实际工时、跨框架共享修复的复用情况、可复现报告比例、回归定位时间、代表负载的吞吐与显存，以及底层问题修复后成功退役的补丁。统计时先定义口径，不以补丁数量越多作为成功标准。

### 12.3 讨论时常见的问题

**这是不是 monkey patch？** 是，核心手段包含 Python 运行时对象替换。工程价值在于目标和契约明确、版本受控、可诊断、有验证和有边界的撤销，使这种手段可以被持续维护。

**为什么不直接修改上游或底层库？** 上游原生支持和底层修复仍然有价值。适配层能够在其发布与接入周期之外先提供局部方案，并集中处理多个既有版本；条件成熟后按 `remove_when` 验证退役。

**装上后所有 CUDA 训练都能跑吗？** 需要按具体调用点、软件栈和负载判断。当前 compile/inductor、部分导入顺序、完整 ms-swift / mcore-bridge 训练与恢复等仍有明确边界，见[兼容性说明](compatibility.md)。

**applied 就说明加速了吗？** applied 说明绑定已完成。还要验证输入是否命中优化、真实实现是什么，以及端到端测量是否有收益。

**门控通过能省掉测试吗？** gate 检查适用版本，测试检查行为。源码核对、设备验证和完整训练是不同证据，不能互相替代。

**可以训练过程中改开关吗？** 当前配置会冻结，也没有训练中并发热切换保证。使用新进程做不同配置的实验。

结束时可以这样说：

> 我们希望每次适配都留下清楚的接口知识、可复用实现和可信验证。下一次面对新框架、新版本或新算子时，团队可以从已有积累继续前进；客户则尽量沿用熟悉的训练方式。

## 附录：准备分享与继续阅读

### 分享前的演示准备

准备一个已核实的环境，先运行 `list --suites` 和 `config`；使用 README 的 torch-first RMSNorm 示例演示真实入口与前反向，再在新进程禁用该 ID 查看差异。训练 A/B 使用团队真实入口，提前确认模型与数据可用。

演示中不要为了让 report 全部 applied 而导入所有框架；未使用目标保持 pending 是设计的一部分。本文代码片段中的占位路径与 `train.py` 均需替换；历史 sweep 和训练结果用于解释方法，不作为本次现场运行结果。

### 主题与源码索引

| 想继续看什么 | 入口 |
|---|---|
| 用户安装与首次验证 | [README](../README.md) |
| 生命周期与导入边界 | [design.md](design.md)、[activation.py](../src/training_musa_adaptor/activation.py)、[imports.py](../src/training_musa_adaptor/_engine/imports.py) |
| Patch 数据定义与注册 | [patch.py](../src/training_musa_adaptor/_engine/patch.py)、[patches/__init__.py](../src/training_musa_adaptor/patches/__init__.py) |
| 版本行为与核查流程 | [compat.py](../src/training_musa_adaptor/_engine/compat.py)、[versioning.md](versioning.md) |
| 共享计算与框架边界 | [attention.py](../src/training_musa_adaptor/ops/attention.py)、[gated_delta_rule.py](../src/training_musa_adaptor/ops/gated_delta_rule.py) |
| 配置与诊断 | [configuration.md](configuration.md)、[troubleshooting.md](troubleshooting.md) |
| 开发和 Agent 工作约束 | [CONTRIBUTING](../CONTRIBUTING.md)、[AGENTS](../AGENTS.md)、[testing.md](testing.md) |
| 当前逐项验收与历史证据 | [PATCH_LEDGER](PATCH_LEDGER.md)、[归档导航](archive/README.md) |

本文核对了当前源码、命令/API、注册 ID、suite 和配置示例；没有为文档整理重新运行设备训练或性能基准。新增或调整支持声明，应回到逐 ID 台账及对应验收证据维护。
