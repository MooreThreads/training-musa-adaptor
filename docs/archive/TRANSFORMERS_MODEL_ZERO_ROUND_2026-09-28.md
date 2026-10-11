# Transformers MUSA：模型初始化与 ZeRO 适配开发记录

本轮按[本地 kernel 与剩余工作项评估](TRANSFORMERS_LOCAL_KERNEL_ASSESSMENT_2026-09-28.md)继续实施。开始时保留上一轮全部未提交修改，并逐文件核对其已归档源码摘要，无差异；仓库 HEAD 仍为 `23efac7`。没有修改上游测试、安装包、引擎或导入基础设施，没有提交代码。

## 1. 实现与作用范围

本轮新增 **13 个独立补丁 ID**，具体条目见 [PATCH_LEDGER](../PATCH_LEDGER.md)。

### 外层 ZeRO 上下文复用

`PreTrainedModel._from_config` 原来只知道 HF 自己的 `_is_ds_init_called`，不知道调用者已经进入 `deepspeed.zero.Init()`。嵌套 AutoModel 因而再次用 stage-only 检测配置构造 DeepSpeedConfig，触发训练 batch 校验。

新补丁只在以下条件同时成立时进入 HF 已有的 `set_zero3_state()`，然后完整委托原 classmethod：

- DeepSpeed `zero_init_context > 0`，并存在真实外层 `top_level_context`；
- 外层 `local_device.type == "musa"`；
- HF 判断为 ZeRO-3，且原来的 HF init 标志与量化标志均为 False。

不添加 batch=1、不修改配置字典、不把没有外层上下文的 stage-only 配置冒充有效训练配置。原标志为 True 时不再套 context，避免 HF context 退出时错误地把外层标志重置为 False。保留 subclass/classmethod 绑定和异常恢复。

framework-first 已有漏过 modeling_utils 属性安装的证据，因此另设独立 partitioner pre-exec hook；只检查已完成导入的 HF 模块，安装有所有权记录的 classmethod，不扫描或主动导入框架。常规属性补丁与后备 hook 各有 ID，重复安装不叠加，撤销保留第三方后写 descriptor。

### Funnel / T5Gemma 子参数初始化

原有通用补丁只 gather 当前模块的直接参数。Funnel 父模块却索引 `word_embeddings.weight[padding_idx]`；T5Gemma 父 head 则用 `out_proj.weight.shape[0]` 计算初始化比例。子参数已经分片时仍会读到空形状。

两个局部补丁只 gather 已审计的子参数：Funnel 的 embedding weight；T5Gemma LM/分类 head 的 out_proj weight/bias。每个参与 rank 选择同一组参数，完整执行原初始化，rank 0 修改广播后重新分片。不递归 gather 整模型，不按本地 numel 或初始化标志跳过 collective。CPU/非 ZeRO/其他模块委托原方法。

### SSM 初始化与 GLPN 的整数提升

Bamba、FalconH1、Jamba、NemotronH、Zamba2 的 `_init_weights` 使用整数 arange 后调用 log；Jamba 构造器也有一处早于初始化器的相同调用。当前 torchada 的 MUSA log 不自动接纳整数。

这六个补丁使用局部 `TorchFunctionMode`：只在捕获的初始化器/构造器执行期间，识别实际 builtin arange、两个位置参数、起点1、未显式指定dtype、返回 plain MUSA int32/int64 的调用；先正常生成整数范围，再按 `torch.get_default_dtype()` 提升。没有改 `torch.log` 或 `torch.arange` 的公开绑定，没有移动整段初始化到 CPU；原始随机 dt 采样、参数加载 guard、dtype/device、expand/contiguous 和其他操作保持原路径。CPU/meta/显式dtype的 arange 不变，异常后 mode 退出。

GLPN 的 `SiLogLoss.forward` 单独处理：仅将 plain MUSA 整数/bool depth target 提升至当前默认浮点 dtype，再委托原有效深度 mask 和损失。预测值及其梯度保留原路径，浮点/CPU/子类标签不接管。

### 确定性 MoE 计数与调用绑定

HF grouped experts 已经排序 expert IDs。新实现用整数 `searchsorted` 边界差得到累计 offsets，替代当前 MUSA 不允许在 deterministic 模式调用的 histc。保留原 grouped-linear、gating、bias、转置布局、路由权重、反排序和按 token 求和。

同时采用已审计的 HF 5.17 sentinel-tail 修正：在 activation 和路由权重梯度之前把 inactive tail 清零，保留原最后的遮罩。有效路由和 `>=num_experts` 的 EP sentinel 经过独立参考检查；不扩大为任意负 expert ID、多 rank EP 或一般 grouped-mm 支持。

补丁分为两个 ID：公共 `grouped_mm_experts_forward` 的计算修复，以及 `ExpertsInterface.get_interface` 对原函数按值注册的绑定修复。后者显式 requires 前者，只替换仍指向捕获原函数的查询结果，不修改共享注册字典，自定义/local/mock 注册保留。真实回归发现三个上游测试用 mock 包装公共函数，故只替换 get_interface 不够；最终实现覆盖公共入口，同时保留 mock 的计数行为。

计算接管限定：plain Tensor/Parameter、同一 MUSA device、int32/int64 二维索引、匹配路由权重形状、num_experts>=2 且确定性开关开启。其他设备或模式委托原函数；不关闭生产 determinism。

## 2. 源码审计与版本门控

[机器可读审计](TRANSFORMERS_MODEL_ZERO_SOURCE_AUDIT_2026-09-28.json)记录目标、调用者、签名、内容摘要及源码身份；完整片段在相邻报告归档。

- Transformers：v5.15.1、v5.16.0、v5.16.1、v5.17.0。`_from_config`/`set_zero3_state`/AutoModel caller、Funnel/T5Gemma初始化、五种SSM初始化/构造器、GLPN损失及caller内容一致。
- MoE：四个版本的接口、注册查询与 decorator caller一致；5.17在grouped专家算法中增加两处sentinel遮罩。此次明确采用这一修正，不把5.16旧注释中“只遮罩两端足够”的假设当成证明。
- DeepSpeed：对照0.19.0、0.19.6、0.19.7的zero context计数、进入/退出、Init构造和GatheredParameters协议。源码身份沿用前轮已取得的官方固定版本证据，实际执行为安装的社区0.19.7。
- 部署仍限定实际复现的组合：Transformers5.16.1、torch_musa2.7.1；四个ZeRO补丁另限定DeepSpeed0.19.7。相邻版本源码核查与本机设备验收分别记录，不将这些pin写成相邻版本已证明不兼容。

硬件/运行栈与前轮一致：8×MTT S5000，torch2.7.1（runtime git `e2d141dbde55c2a4370fac5165b0561b6af4798b`）、torch_musa `2.7.1+1569808`、torchada0.1.86、Transformers5.16.1 / `93c8b7b485963a10800c91f55304db6be211c2bd`、DeepSpeed0.19.7。开工时8卡空闲，回归和两rank验收分配独立设备及端口。

## 3. 原始节点验证结果

本轮复测前轮 **562 个尚未关闭的节点**，最终 **477 passed / 84 failed / 1 skipped**；另复测一个先前通过的Afmoe节点，仍通过，不计为新增修复。

| 原分类 | 本轮通过 | 失败 | 跳过 |
| --- | ---: | ---: | ---: |
| zero_batch_config，122 | 79 | 43 | 0 |
| zero_partition_init，59 | 54 | 5 | 0 |
| rendezvous_port，291 | 255 | 36 | 0 |
| integer_log_promotion，13 | 13 | 0 | 0 |
| moe_deterministic_histc，77 | 76 | 0 | 1 |
| 合计 | **477** | **84** | **1** |

MoE的一个skip为上游“模型不支持output_attentions”，没有增加skip/xfail。原端口家族使用已有端口租约复测，部分通过来自此前已经实现、但未复测到的修复；**477是本轮新增确认关闭数，不宣称13个新补丁独自造成每项通过。**

累计范围内已关闭节点由1,753增至 **2,230**，剩余由1,396降至 **919**：542未复测、359为各节点最后失败、17 skip、1 timeout。KDA的既有反向编译timeout仍保留。477个torch.compile/inductor节点继续暂缓；此数恰好与本轮新增通过数相同，二者不是同一个集合。原始3个无JUnit文件仍另列覆盖缺口。

多个阶段各有源码快照和manifest，按node取最新结果。它不是单一最终快照的全量sweep，也不能把各中间批次简单相加。

## 4. 数值、梯度、通信与恢复验收

- 初始化/GLPN：float32、float16、bf16三种默认浮点dtype；range/log结果、原随机抽样及CPU/MUSA RNG、loaded guard和公开算子身份均检查。GLPN包括正、零、负整数标签与预测梯度，遮罩位置梯度为零。
- TorchScript边界：真实DeBERTa/DeBERTaV2脚本化函数导入成功；没有全局log替换。
- MoE：四组gate/bias/transposed契约 × 三种dtype，共12项。独立逐token/逐expert CPU参考比较输出及所有梯度；验证空expert、重复路由、inactive sentinel tail和输入索引不变。float32用CPU fp64参考，半精度CPU参考保留每步dtype舍入。
- MoE额外对照：在诊断参考阶段临时关闭determinism以运行捕获的原函数，随后恢复True执行补丁；**输出与全部梯度按零容差逐值一致**，重复执行梯度也逐值一致。生产补丁不改变此开关。
- 两rank：显式外层zero.Init中构造AutoModel Llama；HF stage-only检测配置保持原值，DS计数和HF标志恢复正确。Funnel padding row、T5Gemma LM/分类head的完整shape/有限值、rank间参数一致及分类bias零值通过。
- 两rank异常：原dtype错误后HF guard正确恢复；在子参数gather中每rank主动抛异常后，各rank参数均重新分片，未留下active状态。
- 训练恢复：显式torch Adam、词表17→19、真实训练和保存，新torchrun进程恢复后继续训练。比较loss、模型参数、CPU/MUSA RNG，以及Stage3正式导出的Adam moments/step、param groups、fp32 master shards、partition count、loss scale/overflow状态。此验收不代表fused_adam构建已修复。

完整仓库门禁：ruff/black/isort/mypy通过；pytest **1,005 passed / 13 skipped**。13个skip来自既有集成前提和graph版本条件。新增版本拒绝、ONLY/依赖、classmethod、异常清理、注册覆盖与第三方所有权均有单元检查。

保留的中间诊断不计为成功：初次独立RNG smoke的两个播种调用顺序不正确，修正后通过；bf16曾与“全程fp64且不做中间舍入”的参考出现一点差异，已证实原实现输出/梯度与补丁完全相同，最终使用保留运算dtype的独立参考并增加原实现零容差对照。显式optimizer状态检查通过Stage3公开导出接口进行；直接调用被Stage3临时清空param groups的底层Adam.state_dict会报KeyError，该中间错误日志也保留。

从适配器根目录执行硬件验收：

```bash
MUSA_VISIBLE_DEVICES=7 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  PYTHONPATH=.:src:../transformers/src python3 tests/transformers_model_ops_smoke.py

# 选择空闲卡和端口，save/resume必须是两个新进程。
MUSA_VISIBLE_DEVICES=6,7 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  PYTHONPATH=src:../transformers/src \
  python3 -m torch.distributed.run --nproc_per_node=2 --master_port=31480 \
  tests/transformers_nested_zero_smoke.py --mode save --output /tmp/tma-new-checkpoint
MUSA_VISIBLE_DEVICES=6,7 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  PYTHONPATH=src:../transformers/src \
  python3 -m torch.distributed.run --nproc_per_node=2 --master_port=31481 \
  tests/transformers_nested_zero_smoke.py --mode resume --output /tmp/tma-new-checkpoint
```

`--mode check`执行两rank初始化和异常清理。实际归档命令使用已有端口租约分配，不复用固定端口。

## 5. 仍未关闭的问题与代价

84个本轮失败已保存为具体node与最新调用栈，主要包括：

- 29条fan-in/fan-out读取空shape，以及多种0维/空子参数赋值。仍需按各模型实际读取的子参数建立最小gather边界，不能把通用初始化器改为全模型递归gather。
- 17条batch配置断言。至少CohereASR的重写resize测试没有进入外层zero.Init；当前补丁如实拒绝这种“仅检测配置、无有效外层初始化”的情形。其他入口需要逐项检查counter/device/模型构造，不能添加默认batch=1。
- 7条已扩词表weight与旧bias分片大小不一致的resize问题；DiffusionGemma另有vocab shape断言。需要协调bias、ds_shape/ds_tensor和所有tied别名的生命周期，不能裁短复制长度。
- 4条嵌套GatheredParameters重叠：SEW、PatchTST、HuBERT等模型的原初始化器已有自己的gather，与既有通用gather相遇。需要按参数明确唯一协议所有者；不关闭DeepSpeed重叠检查，也不能按本地AVAILABLE/numel猜测可跳过collective。
- FastVLM的2条仍受timm缺fastvit_mci3架构阻塞；其余具体根因见逐节点清单。

代码代价：SSM初始化增加局部Python dispatch上下文和必要的整数→浮点cast，只在初始化/构造阶段；GLPN整数标签增加一次设备内cast；MoE增加expert边界tensor/searchsorted及sentinel遮罩，原grouped-linear后备实现自身的offset同步仍存在。子参数gather增加启动通信和临时完整参数显存。没有本轮吞吐基准，不宣称性能提升。

FA2混合head/paged/dropout、单token Math SDPA、KDA反向编译、codec/FusedAdam构建、量化和其他未选工作项继续沿用评估文档的边界；没有以环境升级、替代优化器或降低精度将它们计为通过。

证据：[本轮归档](../../../transformers-musa-report/development/20260928-model-zero/ARTIFACTS.md)、[最终统计](../../../transformers-musa-report/development/20260928-model-zero/summary.json)、[剩余919个节点](../../../transformers-musa-report/development/20260928-model-zero/remaining-work-items.jsonl)。
