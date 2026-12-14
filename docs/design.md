# 架构与生命周期

[文档导航](README.md) · [补丁开发](../CONTRIBUTING.md) · [配置参考](configuration.md)

一次激活如何变成一次安全的属性替换：四个协作层各自的职责、两种补丁的执行时机、
真实导入边界的处理，以及失败与撤销的语义。使用本库运行训练只需 [README](../README.md)；
配置字段见[配置参考](configuration.md)。

本库由四个协作层组成：激活入口决定何时启动；引擎管理导入、配置和目标绑定；
patches 描述具体框架的适配；ops / backends 承载有真实共享调用方的计算或设备逻辑。

## 代码地图

```text
src/training_musa_adaptor/
├── __init__.py          公开 API 与补丁作者类型
├── activation.py        自动 / 显式入口和进程级引擎
├── _site_bootstrap.py   .pth 阶段的 CUDA→MUSA 环境变量引导
├── __main__.py          只读诊断 CLI
├── _engine/
│   ├── patch.py         AttrPatch、HookPatch、AppliedPatch 数据定义
│   ├── registry.py      注册、调度、目标事务、所有权与撤销
│   ├── imports.py       MetaPathFinder 与 loader 包装
│   ├── inflight.py      已开始的标准导入之属性完成边界
│   ├── config.py        配置优先级、校验和冻结
│   ├── compat.py        目标解析、版本与源码契约探针
│   └── errors.py        可诊断的错误类型
├── patches/
│   ├── __init__.py      单一 _REGISTRATION 注册序表，派生 MODULES / PATCHES / SUITES
│   ├── platform.py      导入前的设备兼容准备
│   ├── torch/           Torch 算子及运行时适配
│   ├── transformers/    模型、加载与集成调用点
│   ├── megatron/        Megatron-Core 调用点
│   ├── megatron_bridge/ Megatron-Bridge 调用点
│   └── mcore_bridge/    mcore-bridge 调用点
├── backends/            设备契约与 torchada 硬绑定（无原生回退）
└── ops/                 共享 attention / GDN 计算与选择
```

其他独立领域（TE、DeepSpeed、PEFT、MATE、Python typing）保留在各自补丁模块中。
目录只组织实现：suite 决定配置选择，`_REGISTRATION` 决定注册顺序，三者不能互相
替代。Torch 文件集中在 `patches/torch/`，沿用 `torch_ops` 配置名和现有成员关系，
早期排序 Hook 仍归 `platform`——按职责划分，避免把目标为 torch 的 Megatron 补丁
误归到全局算子集合。

## 两种补丁

`AttrPatch` 声明一个 `module:attribute` 目标和一个 replacement 工厂。目标模块执行
完成后，引擎把当前对象交给工厂；工厂只负责构造新对象，`None` 表示主动拒绝，异常
表示失败。绑定、幂等、状态和撤销由引擎负责。

工厂可能在任意导入阶段被调用——自动通道的已导入补偿可能落在另一个包的半初始化
窗口（2026-12-07 实证：src egg-info 翻转 backend entry 顺序时，already-imported
sweep 落在 torch_musa 半初始化窗口，apply 时裸探 `torch.musa.is_available()`
穿透部分模块 `__getattr__` 抛 AttributeError 并连带 `import torch` 崩溃）。因此
工厂只探测任意导入阶段稳定的状态（属性是否绑定、栈形态）；设备可用性等可能穿过
半初始化 `__getattr__` 的探针属于 wrapper 调用时的判定（getattr 带默认），不在
apply 时裸探。

`HookPatch` 处理必须在目标模块执行前完成的准备。Hook 自己管理副作用和 undo，只有
返回 `False` 才表示拒绝。普通适配用函数和显式 `PATCHES` 表达，不需要插件发现或
通用计划器。

补丁模块顶层只依赖标准库和本包轻量定义。引擎不导入 torch、框架或 kernel，也不
处理模型和 tensor 的业务语义；运行依赖在工厂或已审查的安全边界加载。

## 激活到执行

```mermaid
flowchart TD
    A[安装后的 torch.backends 自动入口] --> B[检查开关并注册轻量 PATCHES]
    B --> C[安装 import watcher，延后完整配置解析]
    D[显式 tma.install] --> E[注册并立即冻结配置，处理已加载目标]
    E --> F[等待后续相关模块导入]
    C --> F
    C --> M[当前导入栈中已开始的属性目标]
    M --> N[模块体完成，仍保持初始化锁]
    N --> J
    F --> G[find_spec 只定位和包装 loader]
    G --> H[真实 exec_module 边界：冻结配置、运行 HookPatch]
    H --> I[执行上游模块原来的模块体]
    I --> J[定位目标并组合 AttrPatch 工厂]
    J --> K[确认目标未被改写，提交绑定并记录状态]
    K --> L[框架调用 replacement]
```

### 自动入口

在 entry point 之前还有一个更早的启动阶段：wheel 安装在 site-packages 放置
`training_musa_adaptor.pth`，解释器启动的 site 阶段（早于任何 import）执行
[`_site_bootstrap.bootstrap()`](../src/training_musa_adaptor/_site_bootstrap.py)，
以 setdefault 语义引导环境变量——`CUDA_VISIBLE_DEVICES` 翻译为
`MUSA_VISIBLE_DEVICES`（显式空串是有效值），`CUDA_LAUNCH_BLOCKING` 与
`PYTORCH_CUDA_ALLOC_CONF` 翻译为 `MUSA_LAUNCH_BLOCKING` 与
`PYTORCH_MUSA_ALLOC_CONF`（torch_musa 的孪生实现），`NCCL_ALGO` /
`NCCL_PROTO` / `NCCL_BUFFSIZE` / `NCCL_CHECK_POINTERS` 翻译为同名 `MCCL_*`
旋钮（值原样透传、由消费者自行解析；MCCL 2.30.4 是 NCCL 2.30.4 的 fork，
读取单数名，没有 `MCCL_ALGOS` / `MCCL_PROTOS` 消费者），`MUSA_HOME` 未设置且
默认前缀存在时补齐，`TORCHADA_FORCE_CUDA_AVAILABLE` 默认设为 `1`，已有显式值
一律优先。翻译对仅收录两侧消费者均已核实的名字（torch_musa / libmccl /
NCCL 源码与字符串表审计，2026-12-07）；`MUSA_EXECUTION_TIMEOUT` 与
`MUSA_BLOCK_*` 调优旋钮无 CUDA 对应、本栈亦未找到消费者，不翻译。这一步
必须早于 `import torch`：torch_musa 的 C 扩展在加载时快照 `MUSA_VISIBLE_DEVICES`，
torchada 在导入时一次性读取可用性开关，import 边界的 setdefault 已经来不及。门控
与自动通道共用（AUTOLOAD 非 off；bootstrap 不探测 torch_musa——写下的 MUSA 专用名
在无相应消费者的栈上只是无效名）；门控关闭或配置错误时什么都不写、进程环境保持
stock，配置错误由自动通道在 import 边界统一报告。editable
安装不装这一行（手动启用见 README），引擎与补丁不读写这些变量。

安装后的 `torch.backends` entry point 在 `import torch` 的末尾调用
`torch_backend_autoload()`。该回调只读取启动开关：`[activation] autoload` 三值
`force / off / on-framework`（内置默认 force，包内置配置为 on-framework），
`TRAINING_MUSA_ADAPTOR_AUTOLOAD` 以同名值加 0/1 别名覆盖文件值。on-framework 等待
`frameworks` 白名单中任一框架（ms-swift / Megatron-Bridge / LLaMA-Factory）的真实导入边界，空白名单
等效 off；force 跳过侦测并立即注册、惰性安装 watcher，再对宿主的
`import torch` 挂守卫式完成（见导入中的补偿）；off 直接返回，后续导入空转通过、
不产生副作用。

回调在处理模式之前布防外部 Megatron provider：`megatron_patches =
"megatron-musa-titan"` 把本库 megatron 套件让渡给外部实现（让渡优先于 only/disable
门控），并以 `setdefault` 布防 provider 自身的启动开关，已设置的同名开关不被覆盖。
布防与通道模式正交，通道 off 时同样生效。provider 须自进程启动起位于 PYTHONPATH，
缺失记为配置错误：自动通道记录后跳过模式处理，显式 install 在该错误上抛出。

自动入口只用轻量定义并安装 watcher，完整 TOML 与版本解析延后到安全边界；仅导入
本包不安装任何补丁。

### LLaMA-Factory 训练入口

[LF 补丁](../src/training_musa_adaptor/patches/llamafactory/)负责导入时机、版本和设备选择。[偏好训练适配](../src/training_musa_adaptor/integrations/llamafactory/)是受限的过渡层：沿用 LF 的参数、数据和模型构造，交由对应版本的 TRL 执行损失及训练循环，不在通用引擎中引入框架分支。LF 原生支持相应 TRL 接口后，先禁用对应入口复验，再按版本退役；最后一个调用方移除时一并移除过渡层。

### 显式入口

`tma.install(config_path=...)` 立即解析并冻结配置，处理已经完整导入的属性目标。它
不能补跑已经错过导入前边界的 Hook；此类 Hook 记录 `skipped` 和 `phase_missed`。
`apply(patch_ids=(... ,))` 按指定 ID 主动导入目标，不能省略 ID 请求全量导入；它
不是独立的补丁白名单，相关模块导入时仍按正常配置调度其他补丁。

### 导入中的补偿（inflight）

框架在自己的模块体内首次导入 torch 时，watcher 的安装可能晚于该 loader 的启动。
引擎只检查当前线程的标准 importlib 导入栈，为已经声明的 AttrPatch 目标记录完成
边界；不扫描或主动导入全局模块，也不接管 profiler/tracer。普通 ModuleSpec 在这段
窗口使用临时子类，只有所属 `_load_unlocked` 设置 `_initializing=False` 时才完成
属性绑定；绑定提交前保持初始化标志为 True，随后恢复原 spec 类并释放观察状态。
`from ... import` 的调用方和等待导入的其他线程因此拿到已完成绑定的对象。

innermost 导入的完成有三条固定路径：显式 install 直接完成其自身所在的目标导入；
自动通道的惰性安装跳过最内层 bootstrap 模块，保持普通 import torch 的配置延迟
语义；`observe_enclosing_import()` 对该最内层导入挂守卫式完成——导入体自然结束，
回调补齐属性目标，回调失败存为 saved error 并推迟到下一个相关边界抛出，导入本身
不受影响。已错过的 before-exec Hook 仍记
phase_missed，不会晚跑。导入体失败保留原异常并支持后续重试；属性工厂失败沿用
引擎错误链并清理仍持有的 sys.modules 条目。撤销会取消未完成的观察，多引擎按
安装顺序协作。

此补偿仅适用于当前调用栈上的标准 ModuleSpec / `_load_unlocked` 生命周期：自定义
spec、执行中替换 spec 类、已离开该生命周期的特殊 loader 不被强行改写，应在导入
目标之前显式安装。并发运行时切换不作为默认能力。新增框架仍须验证真实导入顺序及
具体目标，不能从一个模型或提前 install 的测试外推所有入口。

### 导入边界

- Hook 在真实 `exec_module` 之前执行，AttrPatch 在模块体成功执行之后应用。
- 本库不能在 finder 查询时执行 Hook。Python 查询子模块 spec 本身可能导入父包，
  需要区分 Python 的行为与本库额外添加的副作用。
- namespace 根包没有可执行模块体，不能拿来当导入前 Hook 边界。
- 被监听的 LazyLoader 目标会转为实际执行后再交付；无关模块不受影响。
- 未使用框架保持 pending/skipped。不要为了让报告“全绿”主动导入所有目标。

### 所有权、失败与撤销

同一目标上先登记 A、后登记 B，组合得到 `B(A(original))`；工厂均成功后才提交这个
目标链。事务范围是**一个目标及其相关别名写入**，不是整个框架导入——此前已经成功
的独立目标不会因为另一个目标失败而被描述成全部回滚。

引擎保存原对象、replacement、属性是否自有及有限别名。提交前检查目标身份，避免
覆盖工厂执行期间的第三方改写。晚注册重建后若所有工厂都拒绝，先恢复仍由本包拥有
的原绑定和别名，再移除清理记录；继承属性通过删除覆盖恢复。工厂不能自己给目标
setattr；Hook 自己管理的变更则必须有所有权保护，失败时自行清理部分结果。

`uninstall()` 逆序恢复当前仍等于本包 replacement 的对象，保留第三方后写对象。
继承属性恢复时删除本包新增的覆盖，保留 descriptor 绑定语义。清理失败保留重试
信息，禁止直接重装；无 undo 的 Hook 保留不可逆效果，不会在卸载后假装恢复或重复
执行。

安装、注册和撤销应发生在训练前或隔离测试边界：没有训练运行中并发热切换保证，
已有实例、闭包、类基类、编译缓存和扩展注册也不能靠 setattr 完整恢复。不同配置
实验使用新进程。

自动入口自身失败会记录错误以保护普通 `import torch`；watcher 可用时，后续相关
边界会抛出保存的错误。工厂或目标应用失败不能套用这一例外吞掉。报告的具体字段以
[`AppliedPatch.as_dict()`](../src/training_musa_adaptor/_engine/patch.py) 和
[`Engine.report()`](../src/training_musa_adaptor/_engine/registry.py) 为准。

## 共享计算与策略

框架签名、布局和返回结构的转换留在各自 patch；只有语义相同且有多个真实调用方的
逻辑才进入 `ops/` 或 `backends/`。多实现选择先检查能力，再执行唯一实现；执行错误
不重试其他 kernel。普通单实现补丁通过 only / disable 控制，不另建配置协议。

## 稳定接口与内部布局

用户使用包根的 `install / apply / report / is_applied / uninstall` 和错误类型；
补丁作者使用包根的 `AttrPatch / HookPatch / AppliedPatch`。补丁 ID、suite 名、配置
含义和应用顺序属于需要保持的契约。`_engine/` 与具体 patch 模块路径属于内部实现。
引擎安装签名冻结为 `install(*, config_path=None, eager=True)`，
`observe_enclosing_import()` 是观察宿主导入完成的独立原语；框架检测在包根
`framework_detection.py`，与 activation 同属策略编排层，只通过引擎公开面交互。
