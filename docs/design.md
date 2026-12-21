# 架构与生命周期

[文档导航](README.md) · [补丁开发](../CONTRIBUTING.md) · [配置参考](configuration.md)

TMA 在每个 Python 进程中独立工作。激活入口决定何时启动，引擎负责监听导入和绑定目标，
框架补丁定义要修改的调用点，`ops/` 与 `backends/` 提供共享计算和设备接口。
想确认某个补丁是否生效，可直接[查询训练进程](troubleshooting.md#查看配置与补丁状态)。

## 代码地图

```text
src/training_musa_adaptor/
├── __init__.py          公开 API 与补丁作者类型
├── activation.py        自动 / 显式入口和进程级引擎
├── framework_detection.py   按已导入的框架或即将执行的模块触发激活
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
│   └── …                其他框架及算子库的补丁模块
├── integrations/        LLaMA-Factory 训练接口与多模态异构调度等框架逻辑
├── backends/            设备接口与 torchada 适配
└── ops/                 共享 attention / GDN 计算与选择
```

目录组织源码，[套件](configuration.md#按-suite-或-id-选择)负责分组选择，
[`_REGISTRATION`](../src/training_musa_adaptor/patches/__init__.py) 决定应用顺序。
例如 `patches/torch/` 下的早期排序 Hook 属于 `platform`，有些以 torch 为目标的补丁
则归 `megatron`。查询套件时使用 `list --suite`，不要从文件名或 ID 前缀推断。

## 两种补丁

`AttrPatch` 声明一个 `module:attribute` 目标和一个 replacement 工厂。目标模块执行
完成后，引擎把当前对象交给工厂；工厂只负责构造新对象，`None` 表示主动拒绝，异常
表示失败。绑定、幂等、状态和撤销由引擎负责。

工厂运行时，其他包可能只初始化了一部分。2026-12-07 的导入顺序排查发现，
本地 egg-info 改变了 PyTorch 后端入口的顺序，补偿已导入目标时恰遇 `torch_musa`
尚在初始化。此时直接调用 `torch.musa.is_available()` 会触发模块的 `__getattr__`，
抛出 `AttributeError` 并影响 `import torch`。工厂应只检查已经稳定的属性或接口，
将依赖设备初始化的判断放到实际调用时。

`HookPatch` 处理必须在目标模块执行前完成的准备。Hook 自己管理副作用和 undo，只有
返回 `False` 才表示拒绝。普通适配用函数和显式 `PATCHES` 表达，不需要插件发现或
通用计划器。

补丁模块顶层只依赖标准库和本包轻量定义。引擎不导入 torch、框架或 kernel，也不
处理模型和 tensor 的业务语义；运行依赖在工厂或已审查的安全边界加载。

## 激活到执行

```mermaid
flowchart TD
    A["Python 启动，.pth 按配置补齐环境变量"] --> B["PyTorch 在 import torch 末尾调用自动入口"]
    B --> C{"自动加载模式"}
    C -->|off| D["不自动安装"]
    C -->|on-framework| E["检测已导入或即将执行的目标框架"]
    E -->|命中| F["注册补丁并监听导入"]
    C -->|force| F
    G["显式 tma.install()"] --> H["注册补丁，立即冻结配置并处理已加载目标"]
    H --> I["监听后续模块导入"]
    F --> I
    F --> J["观察当前导入栈上的属性目标"]
    I --> K["find_spec 只查找并包装 loader"]
    K --> L["相关模块执行前冻结配置并运行 HookPatch"]
    L --> M["执行上游模块"]
    M --> N["模块执行成功后，按条件应用 AttrPatch"]
    J --> N
    N --> O["检查目标所有权并记录绑定结果"]
```

### 自动入口

1. **解释器启动。** wheel 和 editable 安装都将 [`training_musa_adaptor.pth`](../src/training_musa_adaptor.pth)
   放入 `site-packages`。Python 的 `site` 模块调用 [`bootstrap()`](../src/training_musa_adaptor/_site_bootstrap.py)，
   按启动配置[映射环境变量](configuration.md#cuda-与-nccl-环境变量映射)。这一步早于用户脚本，
   因为 `torch_musa` 和 `torchada` 会在导入时读取设备掩码和可用性开关。这里只决定是否补齐变量，
   不会安装补丁或初始化设备。关闭自动通道或读取启动配置出错时跳过映射。
2. **导入 PyTorch。** PyTorch 在 `import torch` 末尾通过 `torch.backends` 入口调用
   [`torch_backend_autoload()`](../src/training_musa_adaptor/activation.py)。如果已经显式安装，
   回调直接返回。否则先处理[外部 Megatron 提供方](configuration.md#megatron-补丁提供方)，
   再根据自动加载模式决定是否等待框架。外部提供方有独立开关，`off` 模式下也会处理。
3. **识别框架。** 包内默认配置为 `on-framework`。[检测器](../src/training_musa_adaptor/framework_detection.py)
   先检查 `sys.modules`，其中可能已有正在执行的框架。尚未命中时，等待白名单中任一框架的
   模块实际执行，在模块体开始前触发激活。仅查询 `find_spec` 不会激活。`force` 跳过检测直接激活，
   `off` 或空白名单下的 `on-framework` 关闭自动激活。
4. **按需应用。** 激活时注册轻量声明、监听后续导入，并观察尚未完成的宿主导入。
   到首次处理相关目标时再冻结完整配置，按目标检查版本。单独导入 `training_musa_adaptor` 不会安装补丁。

### LLaMA-Factory 训练入口

[LF 补丁](../src/training_musa_adaptor/patches/llamafactory/)负责导入时机、版本和设备选择。[偏好训练适配](../src/training_musa_adaptor/integrations/llamafactory/)是受限的过渡层：沿用 LF 的参数、数据和模型构造，交由对应版本的 TRL 执行损失及训练循环，不在通用引擎中引入框架分支。LF 原生支持相应 TRL 接口后，先禁用对应入口复验，再按版本退役；最后一个调用方移除时一并移除过渡层。

### 显式入口

`tma.install(config_path=...)` 立即解析并冻结配置，处理已经完整导入的属性目标。它
不能补跑已经错过导入前边界的 Hook；此类 Hook 记录 `skipped` 和 `phase_missed`。
`tma.apply(patch_ids=(patch_id,))` 按指定 ID 主动导入目标，不能省略 ID 请求全量导入；它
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
不重试其他 kernel。普通单实现补丁通过 `only` / `disable` 控制。
具体候选顺序、拒绝条件和分派范围见 [Attention 实现选择](configuration.md#attention-实现选择)。

## 稳定接口与内部布局

用户使用包根的 `install / apply / report / is_applied / uninstall` 和错误类型；
补丁作者使用包根的 `AttrPatch / HookPatch / AppliedPatch`。补丁 ID、suite 名、配置
含义和应用顺序属于需要保持的契约。`_engine/` 与具体 patch 模块路径属于内部实现。
引擎安装签名冻结为 `install(*, config_path=None, eager=True)`，
`observe_enclosing_import()` 是观察宿主导入完成的独立原语；框架检测在包根
`framework_detection.py`，与 activation 同属策略编排层，只通过引擎公开面交互。
