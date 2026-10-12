# MUSA FP8 grouped/batched 专家路由：候选补丁已撤回

后续已形成独立 [BF16 SiLU 精度补丁](TORCH_MUSA_SILU_2026-10-11.md)，并通过原始 eager 专家 8 场景。下文候选阶段的失败记录保留作证据；grouped/batched 专家补丁仍撤回，不能由 SiLU 验收推导为已支持。

上一轮宣布的专家推理支持结论不成立。复审后移除两个候选补丁的实现和注册：

- `transformers.fp8.expert-forward-musa`
- `transformers.fp8.expert-grouped-musa`

这两个 ID 不再可用于 ONLY/DISABLE；显式配置它们会触发未知 ID 错误，应删除对应配置。专家入口继续使用上游实现，缺少 MUSA provider 的失败仍然存在，不计为通过。三个已验证的线性层 ID（dynamic-block、static-block、tensor-scale）保留。

## 复现的缺陷

工厂级反例保存在相邻报告仓库 `development/20261011-fp8-expert-review/counterexamples.json`：

1. provider loader 抛出内部依赖 `ImportError` 时，候选 wrapper 吞掉该异常并调用 fallback。它无法区分 provider 确实不存在与安装损坏。
2. CPU 调用的原函数能够正常返回，wrapper 却先调用 loader，再抛出新增的“requires plain inference tensors”异常，破坏原参数透传与非 MUSA 行为。
3. 源码只检查 hidden_states.requires_grad，没有检查专家权重、尺度和路由权重；因此“所有梯度路径委托原函数”的文档声明错误。
4. 没有检查 loader 是否被第三方替换；只有已加载 provider 缓存保护。矩阵乘法未关闭 autocast，动态 nonzero 带来同步与图捕获问题，尚无验收。

撤回前的完整模块和 smoke 已保存在同一目录的 `rejected-fp8-block.py`、`rejected-expert-smoke.py`。原始测试日志仍保留在 `development/20261010-fp8-expert/`。旧 smoke 使用相同设备上的相似公式，只有一个小型门控路由场景；不能称为充分独立的数值、梯度或完整专家路径验证。485 项签名/台账通过也不能证明计算正确。

## 下一轮开发的具体入口与验收条件

1. 分别核对 HF `fp8_batched_mm_experts_forward`、`fp8_grouped_mm_experts_forward`、调用方专家模块，以及实际 loader 请求的 kernel revision；不要把线性层的 v4 源码核对直接当作专家契约证据。保存相邻 HF 版本的函数/调用方差异，再确定精确门控。
2. 先建立未适配行为基线：dynamic/static、gated/non-gated、路由权重 dtype、合法 sentinel、非法负索引、空输入、重复路由、输出顺序和梯度归属。负索引不能未经核对就当作零输出 sentinel。
3. 在执行前依据版本、设备、格式等元数据决定适配资格；拒绝时用原参数调用捕获的原函数。检查 loader 身份和已加载 provider 所有权；loader/ABI/JIT/执行异常不得触发换实现重试。不加载 provider 试错来决定是否适配。
4. 使用独立参考覆盖激活量化、block/tail、gate、down projection 和 top-k 合并，分别比较 FP32/FP16/BF16 及 autocast。构造输入、专家权重、尺度、路由权重分别请求梯度的情况，以实际上游契约决定支持或拒绝，不能默默提供不同梯度。
5. 若保留 Python expert 循环，测量同步次数、延迟和峰值内存；验证普通 eager graph 捕获或明确不进入该组合实现。torch.compile/Inductor 仍按 torch_musa 2.7.1 排除，但普通图捕获不能自动排除。
6. 分别验证两个 ID 单独启用、非 MUSA 透传、第三方 loader/provider 改写、原异常身份及签名；补原始 Transformers 回归。未完成这些条件前，不重新注册候选或将专家工作项标为关闭。

本次仅撤回错误候选并更正支持范围，没有宣称上游已修复或专家 MUSA 路径已可运行。实际回归结果记录于相邻报告 `development/20261011-fp8-expert-review/`。

## 撤回后的实际回归

- `tests/test_fp8_block.py tests/test_patch_signatures.py tests/test_ledger.py`：491 passed，0 skipped，退出码 0；其中三个线性层 smoke 在独立 MUSA 子进程执行。
- `ONLY=transformers.fp8.tensor-scale-musa` 单独运行 `tests/fp8_tensor_smoke.py`：退出码 0，13 个数值场景、7 个委托条件、bias 梯度、核心反向拒绝、图回放通过。这里 ONLY 指环境变量 `TRAINING_MUSA_ADAPTOR_ONLY`。
- quick-check、mypy（73 个源码文件）、git diff --check 通过。
- 首次回归命令误写不存在的 `tests/test_patch_ledger.py`，退出码 4、未执行测试；已使用真实 `tests/test_ledger.py` 重新验证，没有计入通过数。
- 注册表只保留三个线性层 FP8 ID；完整结果和源码摘要见相邻报告 `development/20261011-fp8-expert-review/review-result.json`。

## 继续排查：默认 eager 专家与 SiLU 精度

本轮没有重新注册专家补丁。增加了真实原始 `FP8Experts.forward` 的分层实验，当前已确认：

- 默认 eager 用 FP32 `index_add_` 累加，grouped/batched 在投影 dtype 中执行 reshape+sum；不能直接把指定 grouped/batched 的调用切到默认 eager 并宣称等价。
- MUSA int32 `histc([0,0,1,2,3,99], bins=3, min=0, max=2)` 实测返回 `[2,1,1]`、int32，当前没有此算子的缺失证据。
- 从本地完整固定提交重新提取专家源码；HF 5.15.1 到 5.16.1 的 grouped/batched 移除了四处 `to_local`，5.16.1 与 5.17.0 的两个函数 AST 一致，三者 `FP8Experts` AST 一致。具体 SHA 和摘录见 `expert-source-audit.json`、`hf-*-experts.py`。原有 `hf/*.py` 只是线性函数摘录，不能拿来判断专家目标缺失或专家多版本兼容。
- 原始 plain 专家 FP32 场景的最大输出误差为 `3.725290298461914e-09`，路由权重梯度比较通过；BF16 场景失败。采用 4 token、3 expert、top-k=2、hidden/intermediate=64、block=32，包含重复路由、有效路由和 `num_experts` sentinel。失败后未执行的 gated 场景不能记作通过。
- BF16 分层检查先发现 SiLU 差异：up projection 完全一致，同一输入原生 MUSA/CPU SiLU 最大差 `0.00048828125`。对全部 65,280 个有限 BF16 值，原生 MUSA 与 CPU 有 917 个值不一致；先转 FP32 调用 SiLU 再转 BF16，降为 1 个。该实验不包含 NaN/Inf、signed-zero 位一致性或所有反向输入。
- FP32 SiLU 候选仍在 8,193 点梯度网格中有 1 个差异，最大 `0.001953125`；未据此前向改善就注册全局补丁。
- 候选剩余专家误差进一步定位到 token=2/expert=1 的 down projection：CPU 直接除以 448 的量化参考与 MUSA 相差一个 E4M3 编码；CPU FP32 倒数乘法参考在该块编码一致。保留原参考失败日志，并以 `eager-reciprocal.py` 独立验证修正参考后的结果，容差保持不变。该局部证据不意味着任意输入位一致。

所有脚本和日志在相邻报告 `development/20261011-fp8-expert-review/`，运行命令见脚本对应实验；需从 adaptor 目录设置 `PYTHONPATH=.`、`TORCH_DEVICE_BACKEND_AUTOLOAD=1`、`TRAINING_MUSA_ADAPTOR_AUTOLOAD=1`，选择空闲 MUSA 卡。

下一步应优先验证 SiLU 小算子候选的前后向及调用契约，再判断专家独立参考中间量是否全部符合真实 kernel 的量化舍入。源码参考：本地 PyTorch `d38164a545b4a4e4e0cf73ce67173f70574890b6` 的 `ActivationSiluKernel.cu` 使用 opmath 精度，CPU reduced-float 分支转 float；torch_musa `08a23f6e42bd3de0fe2f1a5fc1060f03dc205af9` 的 `Activation.cpp` 转交 muDNN SILU。这些本地 checkout 不自动等于当前二进制构建来源，新补丁门控前仍需核对目标版本、实际构建和相邻版本。待验收还包括 inplace、非连续布局、autocast、二阶梯度、异常/第三方所有权、图回放和额外显存/性能成本。

### SiLU 候选实验终态（不是生产补丁验收）

`eager-reciprocal.py` 退出码 0：plain/gated/clamped/SwiGLU-OAI × FP32/BF16 共 8 个场景，输出与路由权重梯度均在预先设定且未放宽的容差内通过。CPU 参考以 double 点积及 FP32 倒数尺度计算；实验进程临时替换 SiLU，仓库生产模块没有注册这次替换。FP32 最大输出误差 `1.862645149230957e-09`；BF16 最大输出误差 `1.52587890625e-05`、路由梯度最大误差 `6.103515625e-05`，不能描述为全部位一致。

穷举还保留两个精确反例（`silu-details.log`）：

| 范围 | 输入 | CPU | MUSA FP32 SiLU 后转 BF16 |
|---|---:|---:|---:|
| 前向 | 5.9375 | 5.90625 | 5.9375 |
| 单位上游梯度的反向 | -0.005859375 | 0.49609375 | 0.498046875 |

前向 double 数学参考在这个输入也舍入为 5.90625。下一步应比较显式 opmath SiLU 公式及其反向和 vendor FP32 实现，确定误差来源与可接受界限；不能对两个输入写特例。对全部格式、布局、inplace/别名、非有限值和二阶梯度的检查通过后，才考虑注册普通 AttrPatch。专家 grouped/batched provider 仍然未修复；本轮局部 eager 实验不能关闭原报告中的整文件或完整模型失败。

后续对当前 TE 与 torch-kernels 的真实编码、尺度和 GEMM 比较见 [FP8 provider 验证](TRANSFORMERS_MUSA_FP8_PROVIDER_2026-10-11.md)。其中四个加强后的 GEMM 对照均未通过，未据此重新注册专家补丁。

后续新 ID `transformers.fp8.experts-block-musa` 经原生注册表接入；不同于本页已撤回候选，其边界、独立验证和性能成本见 [专家 block 实现](TRANSFORMERS_MUSA_FP8_EXPERT_BLOCK_2026-10-11.md)。
