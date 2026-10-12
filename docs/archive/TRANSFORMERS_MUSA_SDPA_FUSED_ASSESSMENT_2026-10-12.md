# SDPA GQA fused 后端候选核查

原失败清单含四个 `test_gqa_in_sdpa_uses_a_fused_kernel_*` 节点：QK/V 维度依次为
256/256（Flash-only）、512/512（Efficient-only）、192/128（Efficient-only）、256/256 加 mask
（Efficient-only）。原测试的目标包括使用指定 fused 后端，不能只用 math 计算得到正确形状来关闭。

## 当前本地候选的实际能力

软件栈为 torch/torch_musa 2.7.1、flash_attn_3 0.2.6+musa、mate 0.2.6，设备 MTT S5000。
本地 FA3 公共接口实际转发 MATE；源码根据输入预先选择 MUBIN 或 MUTLASS 路径，反向使用
TileLang 实现。本轮没有改生产调度器，也没有捕获 kernel 错误后换实现重跑。

独立脚本直接调用 FA3，固定 FP16、B=1、Q=K=16、Q heads=8、KV heads=2、causal=True、
无 mask/dropout。参考为 CPU FP64 QK matmul、显式 causal mask、softmax、V matmul，并用独立
计算图比较随机输出梯度。前向阈值预设 rtol=atol=2e-3；梯度 rtol=atol=1e-2，未根据结果调整。

| QK/V head dim | 前向最大绝对误差 | dQ/dK/dV 最大绝对误差 | 结论 |
|---|---:|---|---|
| 128/128 | 0.00140293 | 0.00117507 / 0.00186448 / 0.00272783 | 前反向通过，作为已知宽度对照 |
| 256/256 | 0.000900034 | 0.00187128 / 0.00186992 / 0.00252223 | 前反向通过，可继续评估 Flash-only 接入 |
| 192/128 | 0.000961603 | 0.00145787 / 0.00202019 / 0.00267836 | 直接 FA3 前反向通过，不等于 Efficient 请求已满足 |
| 512/512 | 0.000983019 | 未完成 | forward 通过，backward 明确抛 NotImplementedError，支持上限为 256 |

脚本逐项记录异常，因此脚本退出码 0 **不代表四种能力全通过**；512 反向失败在 result.json 保留。
日志中的 TileLang JIT 属于普通算子编译，不属于当前排除的 torch.compile/Inductor。
这些结果只覆盖本表的固定形状、FP16 与条件，不宣称 BF16、非连续布局、AMP、graph、dropout、
任意 mask、deterministic 模式或全部梯度边界已验证。

## 下一步接入要求

1. 优先针对原始 Flash-only、head_dim=256 节点建立 SDPA 包装候选，保留指定后端语义。
   核对 PyTorch 相邻版本 SDPA schema、参数重载、scale、enable_gqa 与 autocast 行为后再确定门控。
2. 保留 B,H,L,D ↔ B,L,H,D 的布局转换；补充真实非连续输入、非 causal/非方阵、梯度、AMP、
   RNG/异常与 prewarm 后 graph 验证。因 FA3 与 SDPA 的非方阵 causal 对齐可能不同，不得直接共用。
3. 在执行前检查 plain tensor、同设备/类型、可用 provider、支持的 head width、GQA、mask 与 dropout。
   provider 导入、ABI/JIT 或执行失败应直接暴露；不能先试 kernel 再降级。
4. 不把 FA3 冒充显式 Efficient 后端；其余三个节点需要独立的后端映射与能力证据。
   512 backward 已明确不支持，不能因为原测试未要求梯度而宣称完整训练能力。
5. 通过真实原始节点、独立参考和所有权/导入生命周期检查后，再更新台账支持状态。
   当前只有候选证据，尚未新增 SDPA 生产 patch，原始失败不能计作关闭。

证据在相邻报告 `development/20261012-sdpa-fused/`：`probe.py/log`、`result.json`、`evidence.json`
记录程序、包版本及厂商源码哈希；`original-flash/` 保存接入前原始 Flash-only 节点的冻结复跑。
该原节点要求 CUDA 标签，复跑显式使用兼容入口 `TRANSFORMERS_TEST_DEVICE=cuda`，实际 tensor
设备仍为 musa；不把它描述为真实 CUDA 硬件验证。

## 后续：Flash-only head256 生产接入

新增 `torch.ops.sdpa.flash-head256-local-fa3`，精确门控 torch/torch_musa2.7.1、
flash-attn-3==0.2.6+musa、mate==0.2.6。三个 PyTorch 版本 SDPA schema 均为
`query,key,value,attn_mask=None,dropout_p=0.0,is_causal=False,*,scale=None,enable_gqa=False`，
源码来自前轮固定提交 `development/20261012-ue8m0-layout/*native_functions.yaml`。
补丁保持同一参数声明，在执行前检查 exclusively Flash（math/efficient/cuDNN 均关闭）、
plain 同设备 4D、最后一维连续、非空 head256、matching batch、合法 MHA/GQA、无 mask/dropout、
非 causal 或方阵 causal、默认或正且有限 scale。确定性模式及其它请求委托捕获的原入口。

工厂仅静态核对本地 FA3→MATE 源码标识，不在 Torch 初始化期导入厂商模块。首次实际支持调用
才加载 provider；导入、JIT、kernel 错误直接传播，没有执行后回退。BHLD 转为 BLHD，按有效
MUSA autocast dtype 转换，在局部关闭 autocast 后调用 provider，输出恢复 BHLD。
FP32 仅在 autocast 到 FP16/BF16 时命中，不声明 FP32 fused 计算支持。

补充探针发现 scale=0 或负值会使当前 FA3 head256 前向产生 NaN（FP16/BF16 均复现），因此
生产预检明确排除非正 scale，而不是照单调用或放宽数值断言。默认/正 scale 与转置布局、
非方阵非 causal 两种 dtype 的前反向通过。完整失败记录保留 `layout-dtype-result.json`，
该探针退出码 1，不能写成八组全部通过。

### 实际验收

- 原始 `test_gqa_in_sdpa_uses_a_fused_kernel_0` 冻结修复前仍为 Invalid backend configuration；
  修复后 **1 passed、0 skipped**，无上游修改，记录在 `with-local-fa3/`。
- `tests/sdpa_flash256_smoke.py` 经真实 SDPA 入口验证 FP16、BF16、FP32→BF16 autocast，
  方阵 causal / 非方阵 noncausal，共六组前反向，CPU FP64 独立参考。前向阈值 FP16=2e-3、
  BF16=2e-2，梯度 rtol=atol=3e-2；另有上一轮更严格的 FP16 基准。没有根据失败放宽阈值。
- ONLY 为新 ID 的独立运行完成 RNG 保持和预热后 graph 捕获，修改 Q 后重放与 eager 逐位一致。
  记录 `graph.log`，退出码 0。graph 仍要求 provider 和对应形状的 kernel 预热；未预热不保证可捕获。
- 分派拒绝、未知源码、八项门控边界、实际签名和台账联合 **537 passed、1 deselected**；
  deselected 是已单独执行的真实设备程序，不是跳过未测能力。`final-unit.log` 保存结果。

其余 Efficient-only、mask、512 backward 失败仍未关闭。未验证的具体尺寸、二阶梯度、任意布局、
整模型吞吐、分布式训练或 compile 不由这个原始节点通过而自动成立。本轮未作性能提升声明；
本地 kernel 首次 JIT/缓存开销见实际日志。本轮代码未提交。

最终代码 lint/black/isort、mypy 81 个源文件和 git diff --check 通过；完整 quick-check 因并行新增的 docs/README.md 链接指向不存在的 torchada-and-framework-compatibility.md 失败。本轮未修改该链接，不能宣称全仓文档门禁通过。结果和源码指纹见 integration-result.json。

## Provider 所有权续审

后续审查发现首次调用缓存的 provider 句柄会忽略调用方之后替换的公开 FA3 函数。已增加首次
函数元数据/unwrap 检查，以及每次调用前的公开句柄身份检查；预先自定义或后续替换时委托
捕获的原 SDPA，不执行自定义 provider，也不继续使用旧缓存。该检查是保守兼容性判断，不是
源码安全校验。新增测试覆盖替换前后、厂商 JIT 异常仅执行一次且不回退、首次 graph capture
在 provider 初始化前拒绝。

上一轮遗留的单文件 mypy 进程最终报告 musa 可为 None，已显式处理缺失属性分支；不能用更早
源码的全量检查通过掩盖该结果。本轮重新核对当前源码的类型与设备回归，详见 ownership-final.log。

本轮最终联合回归 541 passed（含真实六组前反向/AMP/RNG/graph），原始 Flash-only 节点再次 1 passed；mypy 81 个文件通过。代码 lint/格式通过，完整 quick-check 仍因并行文档链接缺失失败。ownership-result.json 与 ownership-source.json 保存结果和源码指纹，未提交。

## 剩余 Efficient-only 三节点的原生后端核查

当前补丁组合冻结复跑 `_1`、`_2`、`_3` 三个原节点：**3 failed，0 skipped**，均为
`RuntimeError: Invalid backend configuration for musa!`。新 Flash256 patch 没有接管它们。

安装源码 `torch_musa/csrc/aten/ops/attention/mudnn/SDPUtils.h` 的 select_backend 仅在 Flash
可用时返回 flash_attention，否则在允许 Math 时返回 math；其余情况抛上述错误。虽然入口检查了
MemEfficient 开关，后续没有 mem_efficient 返回分支。源码 SHA256 为
705ef617629ce0ecdc28734a9e98245bf4f72efd2d1804e1a084f6f14484df58。

运行时通过 `_dispatch_has_kernel_for_dispatch_key` 查询以下四个操作，在 PrivateUse1、CUDA、
CompositeImplicitAutograd 三个 key 上均为 False：`_efficient_attention_forward`、
`_efficient_attention_backward`、`_scaled_dot_product_efficient_attention`、
`_scaled_dot_product_efficient_attention_backward`。该证据结合选择器源码说明当前构建没有可由
Python 调度直接启用的对应实现；不把生成头文件里的声明或 Inductor fallback 名单当成实现存在。
未检查所有可能的 dispatch key，因此不将查询结果单独推广为所有后端都不存在。

另查本机厂商 `transformer_engine/musa/pytorch/attention.py`，实际路径中有
`use_flash_attention = True` 后调用 flash_attention.forward_before_fa。TE 的 Unfused 实现与本库
已有组合计算可以服务其它显式策略，但不是这三个测试要求的 PyTorch Efficient 后端；不能通过
更换标签或把 Flash/Math 冒充 Efficient 来获得表面通过。

独立 `probe.py` 使用与原测试相同的三个 head-dim/mask 条件、B=1、8 Q头/2 KV头、长度16、FP16，
显式选择 Math，按 HF 路径 repeat KV 后与 CPU FP64 显式 matmul/softmax 参考比较。三组前反向均通过：
前向 rtol=atol=0.003，梯度 rtol=atol=0.02；前向最大绝对误差依次为
0.00171752、0.00146265、0.00177002。**这是独立 Math 可用性证据，不是 Efficient 原节点通过**。

后续若要关闭这些节点，需要厂商提供或独立开发并验证真正的 Efficient 后端，包括显式后端选择、
mask、512头宽前反向、AMP、RNG/graph 和内存行为。当前已有小算子组合无法满足其指定 fused
后端要求，本轮不新增生产旁路。整体目标仍开放，其它可修复项继续推进。

证据在相邻报告 `development/20261012-sdpa-efficient/`：`current/` 为冻结原节点复测；
`probe.py/log`、`result.json` 保存独立数值对照、实际注册表与源码指纹。程序退出码0，三个原节点
的 pytest 退出码1，两者明确分开。没有修改测试、强制后端上下文或安装源码。
