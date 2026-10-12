# UE8M0 布局操作与 MiniMax checkpoint 恢复

[计算补丁](TRANSFORMERS_MUSA_FP8_UE8M0_COMPUTE_2026-10-12.md)使 MiniMax 的 UE8M0 FP8 前向可执行后，
save_pretrained 在拆分 scale 的 contiguous 上失败；修复后重载又在 MergeModulelist 的 stack 上失败。
无 adaptor 的独立复现确认 contiguous、stack、cat 均被当前 MUSA dtype map 拒绝。

## 三个局部补丁

- `torch.ops.ue8m0.contiguous-bytes`：plain dense、无梯度、MUSA UE8M0 的适用内存格式，通过捕获的
  原生 contiguous 复制 uint8 视图再恢复 dtype；无需复制时返回原 tensor 对象。非目标输入与
  preserve/非法维度格式等直接委托原操作，保留当前 MUSA 行为，不强行套用 CPU 的异常结果。
- `torch.ops.ue8m0.stack-bytes`、`torch.ops.ue8m0.cat-bytes`：同一 MUSA 设备、纯 UE8M0、无梯度、
  非空 list/tuple、整数 dim、out=None 时，对字节视图调用捕获的原操作。维度、形状检查交给原生
  byte 操作；mixed dtype/device、out、子类、生成器和命名维度等委托原函数。

没有 CPU 传输、数值转换或失败后换实现；不扩大为 UE8M0 copy_、任意算术、concat/concatenate
别名或训练反向支持。版本门控为精确 torch/torch_musa 2.7.1。

## 安装边界与源码依据

首次将 stack/cat 注册到 torch 根模块时，实际 backend autoload 发生在根模块初始化期间，两个
ID 保持 pending。现通过已完成的 `torch._torch_docs` 模块内真实 torch 别名修改相同的公开属性，
保留普通 AttrPatch 的安装、所有权与撤销流程；没有增加引擎扫描或框架特判。

对照 PyTorch v2.6.0 / v2.7.1 / v2.8.0 的固定提交：
`1eba9b3aa3c43f86f4a2c807ac8e12c4a7767340`、
`e2d141dbde55c2a4370fac5165b0561b6af4798b`、
`ba56102387ef21a3b04b357e5b183d48f0afefc7`。
TensorProperties.cpp 中 contiguous 的无复制/clone 分支、native_functions.yaml 的 stack/cat
签名以及 _torch_docs.py 的 torch 别名均已核查；TensorShape.cpp 的 stack 保留原生维度和形状检查。
例如 [v2.7.1 contiguous 实现](https://github.com/pytorch/pytorch/blob/e2d141dbde55c2a4370fac5165b0561b6af4798b/aten/src/ATen/native/TensorProperties.cpp)。
完整固定 URL、源码哈希与 schema 摘录见相邻报告 `development/20261012-ue8m0-layout/source-audit.json`。
审计不意味着扩大设备支持版本。

## 验证与保留的失败记录

环境：MTT S5000，torch/torch_musa 2.7.1，HF5.16.1 commit 93c8b7b485963a10800c91f55304db6be211c2bd。

- UE8M0、签名、门控、非目标委托、两种 autoload 顺序及生命周期联合回归 **164 passed**。
  stack/cat 撤销后恢复原句柄；重装和第三方后写保留通过。
- 独立设备测试包含 256 个编码、转置、切片、storage offset、expanded stride=0、标量、空 tensor、
  channels-last 布局、原地版本/RNG 不变，以及图捕获后修改字节再重放。
- 初版测试错误地要求 MUSA 的非法格式与 CPU 行为一致，之后还假定原生成功必然返回原对象。
  两项假设均由实测推翻；生产补丁对这些格式委托原操作，测试比较原 MUSA 结果/异常和别名关系。
  初次 stack/cat 设备测试也揭示上述 pending 问题，已修复真实导入边界；失败日志保留。
- 初次无补丁探针用 MUSA uint8 arange 构造输入就失败，未进入目标操作；`before-r2.log` 改为 CPU
  构造字节再传设备后，才有效复现三个目标操作的 Unsupported tensor dtype 错误。

复用 `tests/fp8_checkpoint_smoke.py` 增加 MiniMax/UE8M0 参数。保存真实量化 checkpoint 后启动新进程，
以 batched_mm、grouped_mm 分别恢复并验证 state_dict 键、dtype、shape、原始字节、logits 和生成 token。
参考文件仅保存普通字节及 dtype/shape 元数据，避免把 torch.save 对新 dtype 的支持当成前提。

MiniMax UE8M0 新进程验收通过，同时回归 Qwen3 float scale 的 musa/auto/cuda 三种映射：
**4 passed，42 deselected**。这是本地 1 层、hidden/intermediate=64、4 专家/top-2、BF16、block32 的
checkpoint；不宣称远程 MiniMax 权重、所有模型、CPU/disk UE8M0 offload、训练恢复或 compile 已验证。

另一个同进程完整复测覆盖 float/UE8M0 × eager/batched_mm/grouped_mm 六种配置，均完成
保存重载、state_dict 字节和 logits 精确比较；UE8M0 的 CPU 原生 scale 解码参考仍一致。
证据为 `model-all/result.json` 和 `model-all/probe.log`，退出码 0，不与新进程用例混计。

## 成本和证据

复制和拼接保留原始字节大小；补丁自身只构造视图，输出和原生内部临时分配由原操作负责。无复制 contiguous 保持 alias。
微基准及显存测量在 `bench.json`：10 次预热、100 次循环、前后同步，包含 Python/launch 开销；
它不是整模型吞吐提升证据。输入 256/65536 元素时，contiguous 分别约 17.74/27.19µs，
stack 43.69/66.05µs，cat 42.37/66.92µs。峰值统计包含循环中上次结果及原生临时分配，
不能把这些数字解释成输出 tensor 的固定内存大小。

原始日志、冻结参考与程序在相邻报告 `development/20261012-ue8m0-layout/`：
`before-r2.log`、`contracts-final.log`、`checkpoint.log`、`source-audit.json`、`bench.json`。
上一阶段保存成功但重载失败的日志仍在 `development/20261012-minimax-fp8/contiguous/`。
测试和补丁位于本仓库；整体 Transformers 适配目标仍未完成。

最终质量检查通过：quick-check（含文档）、mypy 79 个源文件、台账回归 403 passed、git diff --check。源码指纹与结果汇总保存在同目录 `final-result.json`，本轮未提交。

## 单进程双卡续验与原始 FP8 节点

后续冻结当前源码，选取原始 FP8 文件的两项配置、两项线性层及两项 DeepGEMM 设备标志测试。
首次未显式指定测试设备，因 CUDA 别名与真实非 CUDA build 组合，get_device_properties 返回
("cuda", None, None)，在模块级 SM 比较时收集失败。改用原有外部设备规范文件、显式 musa 和
真实两卡回调后，结果为 **4 passed、1 failed、1 skipped，0 collection errors**。

通过的是两项配置与两项线性层用例。失败的 `test_multi_device_disables_deepgemm` 仅检查 CUDA
DeepGEMM 标志：其 require_torch_multi_gpu 通过 CUDA 别名读到两张卡，实际参数却在 musa，
而被测 helper 明确只收集 param.device.type=="cuda"。single_device 用例的 CUDA-only 装饰器则
正常跳过。未修改这两个测试或伪造 `_deepgemm_disabled=True`；原失败结果保留。

独立 `two_device.py` 使用 2 层 MiniMax（hidden/intermediate=64、4 专家/top-2、BF16、block32）。
先以单卡量化模型建立参考，保存 checkpoint，再按 embed/layer0→musa:0、layer1/norm/lm_head→musa:1
真实分发。float/UE8M0 × batched_mm/grouped_mm 四种配置，逐位核对权重，并分别将当前设备设为
0、1 执行：**8 组 logits 比较最大误差均为 0，生成 token 完全一致，当前设备未被模型调用改变**。
DeepGEMM 标志仍为 False；这验证的是现有 MUSA 组合计算，不是 CUDA DeepGEMM 的多上下文能力。

仓库回归同时增加 `--device-map split`，在 `tests/fp8_checkpoint_smoke.py` 中用同一两层结构
保存并启动新进程，以 batched_mm/grouped_mm 恢复。确认参数实际分布于两张卡、8 个 FP8Linear、
2 个 FP8Experts、12 个 FP8 权重，以及 state_dict dtype/shape/bytes、logits、生成 token 一致。
新增双卡节点 **1 passed、46 deselected**；不是两 rank 训练或 TP/EP 验收，也不替代原始远程模型测试。

证据位于相邻报告 `development/20261012-fp8-original-local/`：首次收集失败 `current/`、
真实设备接口的 `actual-musa/`、`two-device-result.json`、`two-device.log`、`two-device-source.json`、
`split-checkpoint.log`。原报告的文件级 collection failure 不能仅凭这六个节点改写为全文件 passed。

扩展双卡测试 helper 后，原有 Qwen3 单卡新进程节点另行回归 1 passed；quick-check 与 git diff --check 通过。该轮汇总在 `development/20261012-fp8-original-local/final-result.json`，未新增生产补丁或提交。
