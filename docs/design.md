# 架构与生命周期

[文档导航](README.md) · [补丁开发](../CONTRIBUTING.md) · [配置参考](configuration.md)

本库由四个协作层组成：激活入口决定何时启动；引擎管理导入、配置和目标绑定；
patches 描述具体框架的适配；ops / backends 承载有真实共享调用方的计算或设备逻辑。

## 代码地图

```text
src/training_musa_adaptor/
├── __init__.py          公开 API 与补丁作者类型
├── activation.py        自动 / 显式入口和进程级引擎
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
├── backends/            设备契约与 torchada 接入
└── ops/                 共享 attention / GDN 计算与选择
```

其他独立领域（TE、DeepSpeed、PEFT、MATE、Python typing）保留在各自补丁模块中。
目录只组织实现，suite 决定配置选择，`_REGISTRATION` 决定注册顺序；三者不能互相替代。
Torch 文件集中在 `patches/torch/`，原有 `torch_ops` 配置名和成员保持稳定，早期排序 Hook
仍归 `platform`。按职责划分避免把所有目标为 torch 的 Megatron 补丁误归到全局算子集合。

## 两种补丁

`AttrPatch` 指定一个 `module:attribute` 和 replacement 工厂。模块执行完成后，
引擎把当前对象交给工厂，工厂只返回新对象；绑定、幂等、状态和撤销由引擎负责。
`None` 表示主动拒绝，异常表示失败。

`HookPatch` 用于必须在目标模块执行前完成的准备。Hook 自己管理副作用和 undo；
只有返回 `False` 才表示拒绝。普通适配使用函数和显式 PATCHES，不需要插件发现或通用计划器。

补丁模块顶层只依赖标准库和本包轻量定义。引擎不导入 torch、框架或 kernel，
也不处理模型和 tensor 的业务语义；运行依赖在工厂或已审查的安全边界加载。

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

### 自动与显式入口

安装后的 `torch.backends` entry point 在 `import torch` 的末尾调用
`torch_backend_autoload()`。该回调只读取启动开关：`[activation] autoload` 三值
`force / off / on-framework`（内置默认 force，包内置配置为 on-framework），
`TRAINING_MUSA_ADAPTOR_AUTOLOAD` 以同名值加 0/1 别名覆盖文件值。on-framework
等待 `frameworks` 白名单中任一框架（ms-swift / Megatron-Bridge）的真实导入边界，
空白名单等效 off；force 跳过侦测并立即注册、安装 watcher；off 直接返回。
回调在处理模式之前布防外部 Megatron provider：`megatron_patches =
"megatron-musa-titan"` 把本库 megatron 套件让渡给外部实现（让渡优先于
only/disable 门控），并以 `setdefault` 布防 provider 自身的启动开关。布防与
通道模式正交，通道 off 时同样生效；provider 须自进程启动起位于 PYTHONPATH，
缺失记为配置错误，自动通道记录后跳过模式处理，显式 install 在该错误上抛出；
已设置的同名开关不被覆盖。
轻量定义、安装 watcher，完整 TOML 与版本解析在安全边界进行。仅导入本包不安装任何补丁。
测试强制自动入口的子进程须设置 `TRAINING_MUSA_ADAPTOR_AUTOLOAD=1`；默认模式测试
应验证白名单侦测、普通 torch 进程不激活，以及空白名单与 off 的等效性。
入口提前返回后空转通过。

显式 `tma.install(config_path=...)` 立即解析并冻结配置，处理已经完整导入的属性目标。
它不能补跑已经错过导入前边界的 Hook；此类 Hook 记录 `skipped` 和 `phase_missed`。
`apply(patch_ids=(... ,))` 用于按指定 ID 主动导入目标，不能省略 ID 请求全量导入；
它不是独立的补丁白名单，相关模块导入时仍按正常配置调度其他补丁。

框架在自己的模块体内首次导入 torch 时，watcher 的安装可能晚于该 loader 的启动。
引擎只检查当前线程的标准 importlib 导入栈，为已经声明的 AttrPatch 目标记录完成边界；
不扫描或主动导入全局模块，也不接管 profiler/tracer。普通 ModuleSpec 在这段窗口使用
临时子类，只有所属 `_load_unlocked` 设置 `_initializing=False` 时才完成属性绑定；
绑定提交前保持初始化标志为 True，随后恢复原 spec 类并释放观察状态。`from ... import`
的调用方和等待导入的其他线程因此拿到已完成绑定的对象。

自动通道的惰性安装排除最内层 bootstrap 模块，保持普通 import torch 的配置延迟语义；
显式 install 则可观察其自身所在的目标导入。已错过的 before-exec Hook 仍记 phase_missed，
不会晚跑。导入体失败保留原异常并支持后续重试；属性工厂失败沿用引擎错误链并清理仍
持有的 sys.modules 条目。撤销会取消未完成的观察，多引擎按安装顺序协作。

此补偿仅适用于当前调用栈上的标准 ModuleSpec / `_load_unlocked` 生命周期。自定义 spec、
执行中替换 spec 类、已离开该生命周期的特殊 loader 不被强行改写；应在导入目标之前
显式安装。并发运行时切换不作为默认能力。新增框架仍须验证真实导入顺序及具体目标，
不能从一个模型或提前 install 的测试外推所有入口。

### 导入边界

- Hook 在真实 `exec_module` 之前执行，AttrPatch 在模块体成功执行之后应用。
- 本库不能在 finder 查询时执行 Hook。Python 查询子模块 spec 本身可能导入父包，
  需要区分 Python 的行为与本库额外添加的副作用。
- namespace 根包没有可执行模块体，不能拿来当导入前 Hook 边界。
- 被监听的 LazyLoader 目标会转为实际执行后再交付；无关模块不受影响。
- 未使用框架保持 pending/skipped。不要为了让报告“全绿”主动导入所有目标。

### 所有权、失败与撤销

同一目标上先登记 A、后登记 B，组合得到 `B(A(original))`。工厂均成功后才提交这个目标链。
事务范围是**一个目标及其相关别名写入**，不是整个框架导入；此前已经成功的独立目标不会
因为另一个目标失败而被描述成全部回滚。

引擎保存原对象、replacement、属性是否自有及有限别名。提交前检查目标身份，避免覆盖
工厂执行期间的第三方改写。晚注册重建后若所有工厂都拒绝，先恢复仍由本包拥有的
原绑定和别名，再移除清理记录；继承属性通过删除覆盖恢复。工厂不能自己给目标 setattr；
Hook 自己管理的变更则必须有所有权保护，失败时自行清理部分结果。

`uninstall()` 逆序恢复当前仍等于本包 replacement 的对象，保留第三方后写对象。
继承属性恢复时删除本包新增的覆盖，保留 descriptor 绑定语义。清理失败保留重试信息，
禁止直接重装；无 undo 的 Hook 保留不可逆效果，不会在卸载后假装恢复或重复执行。

安装、注册和撤销应发生在训练前或隔离测试边界。没有训练运行中并发热切换保证；已有实例、
闭包、类基类、编译缓存和扩展注册也不能靠 setattr 完整恢复。不同配置实验使用新进程。

自动入口自身失败会记录错误以保护普通 `import torch`；watcher 可用时，后续相关边界
会抛出保存的错误。工厂或目标应用失败不能套用这一例外吞掉。报告的具体字段以
[`AppliedPatch.as_dict()`](../src/training_musa_adaptor/_engine/patch.py) 和
[`Engine.report()`](../src/training_musa_adaptor/_engine/registry.py) 为准。

## 共享计算与策略

框架签名、布局和返回结构的转换留在各自 patch；只有语义相同且有多个真实调用方的逻辑
才进入 `ops/` 或 `backends/`。多实现选择先检查能力，再执行唯一实现；执行错误不重试其他
kernel。普通单实现补丁通过 only / disable 控制，不另建配置协议。

## 稳定接口与内部布局

用户使用包根的 `install / apply / report / is_applied / uninstall` 和错误类型；
补丁作者使用包根的 `AttrPatch / HookPatch / AppliedPatch`。补丁 ID、suite 名、配置含义
和应用顺序属于需要保持的契约。`_engine/` 与具体 patch 模块路径属于内部实现。

本次目录收敛将原顶层 `_config / _compat / _imports / _errors` 放入 `_engine/`，
`_engine.py` 的声明和生命周期实现分别放入 `patch.py / registry.py`。
仓库内引用已同步；外部维护脚本若直接引用这些私有路径，应改用新路径或包根公开接口。
没有保留第二套引擎或运行时配置状态。
