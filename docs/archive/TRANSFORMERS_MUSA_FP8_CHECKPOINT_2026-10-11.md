# 显式 MUSA FP8 量化与 checkpoint 新进程恢复

[逐 ID 台账](../PATCH_LEDGER.md) · [专家组合计算](TRANSFORMERS_MUSA_FP8_EXPERT_BLOCK_2026-10-11.md)

## 本地复现与修复

此前专家验证使用合成 FP8 参数，未经过 from_pretrained 的量化流程。本轮从随机初始化的小型 Qwen3 MoE 保存本地 BF16 checkpoint，再经真实 HF 量化器在 MUSA 在线量化，复现两个阻塞：

1. CUDA 别名返回真实 MUSA 架构3.1，HF按 NVIDIA SM8.9 门槛将 `dequantize` 自动改为 True，违背显式 MUSA FP8 请求。
2. 常规专家实现没有 `_impl_tp_layer_overrides` 条目，`update_tp_plan` 调用 None.get 而失败。该方法的 Qwen3 子串判断还会把 Qwen3 MoE 的专家计划替换为 dense projection 计划。

新增两个普通 AttrPatch：

- `transformers.fp8.explicit-musa-environment`：显式 MUSA 字符串/torch.device/dict 映射且 native MUSA 可用时，保留 accelerate 检查及在线量化的混合 CPU/disk offload 拒绝，不应用 NVIDIA SM 门槛、不修改 dequantize。不改变 CUDA 能力编号、不试跑或加载 provider。CPU、None、未确认为MUSA的其它目标，以及用户显式dequantize=True仍委托原函数；自动映射和CUDA别名的后续扩展见下文。
- `transformers.fp8.parallel-plan-defaults`：缺失 override 使用恒等映射；dense Qwen3 规则限制为 model_type=qwen3，保留 MoE 原计划。只在有变化时创建配置实例上的新计划，不修改原字典；grouped_gemm scale项用setdefault补齐，已经是scale的键不再重复加后缀。已注册override按原语义使用，未知非法值保留类型错误。

首次实现曾在工厂阶段提前导入 FP8Experts，引入量化器/集成模块循环导入。已将导入移到调用阶段，最终完整加载用例通过；失败日志 fixed.log 保留，不将它混入成功证据。

## 版本与接口审计

核对 HF5.15.1 (`550d7b3834670483a4df436541272c055dc364bf`)、5.16.1 (`93c8b7b485963a10800c91f55304db6be211c2bd`)、5.17.0 (`856157a2f3e9594954310df18fdccc31ffddebe9`) 的两个方法。5.17.0 为 override 增加了空字典默认值，但仍有 Qwen3 子串规则；本补丁保持精确 HF5.16.1 / torch_musa2.7.1 门控，环境修复另限制 torch2.7.1。

validate_environment 原接口就是 `(self, *args, **kwargs)`；update_tp_plan 保留 `(self, config)`。源代码摘录在相邻报告 `development/20261011-fp8-checkpoint/source-audit.json`。

## 实际 checkpoint 验证

`tests/fp8_checkpoint_smoke.py` 使用1层 Qwen3 MoE：hidden/intermediate=64，4 experts、top-k=2、vocab=64、SiLU、BF16、block32。普通 lm_head 不量化，无法按block切分的上游参数遵循原跳过逻辑，因此不宣称所有权重都是FP8。

流程：保存BF16 → 显式MUSA from_pretrained在线量化 → forward和3-token greedy生成 → save_pretrained → 新Python进程分别按batched_mm/grouped_mm加载。

结果：4个FP8Linear模块、1个FP8Experts模块、6个FP8权重，dequantize仍为False；两个恢复模式的state_dict键、dtype及逐字节内容一致，logits与生成token完全一致。这里是真实加载和恢复，不是只替换专家后手工填FP8权重。

工作区磁盘已满，测试使用自己创建的 /dev/shm 临时目录并自动清理，不下载远程模型、不清理已有文件。日志为 probe.log（原失败）、fixed-r2.log（同进程验证）、fresh-process.log（新进程验证）。

## 边界

计划元数据验证不等于多rank TP/EP训练通过。本轮未覆盖真实大模型checkpoint、UE8M0/FP4、多卡自动规划、通用offload格式及大模型offload、优化器恢复或分布式训练。MUSA环境检查通过也不代表每种可选计算kernel都存在；计算仍依赖已验证的线性和专家路径或用户provider。torch.compile/Inductor继续排除。

## 最终验收

加载补丁、真实 checkpoint、新进程恢复、签名和台账联合回归522 passed、0 skipped；quick-check（含文档检查）、mypy（78个源文件）及git diff --check通过。源代码/测试快照和SHA256见相邻报告 `development/20261011-fp8-checkpoint/accepted-source/`、`final-result.json`。本轮未提交commit。

幂等性检查针对修复分支；已有有效override且不属于Qwen3前缀的路径仍委托原方法，未宣称修复其所有行为。完整适配目标仍有上述未验证范围，不以本地小模型恢复通过替代全量验收。

## 已注册 override 的重复 scale 修复

后续用真实 FineGrainedFP8HfQuantizer、已存在的 deepgemm_megamoe override 和 grouped_gemm 参数计划复现：第一次更新得到 experts.up_scale_inv，第二次又生成 experts.up_scale_inv_scale_inv。此前补丁把非Qwen3的已有override委托原方法，因而没有覆盖这个分支。

现已让普通字典override与缺失override使用同一套scale键处理。保留原字典、应用每次请求的样式映射，仅为非scale权重键补齐scale项；自定义映射对象仍委托原方法。空字典和有效样式改写两类单元回归均检查TP/EP计划、原字典不变及第二次调用的对象身份。这里保证不重复添加scale后缀，不宣称任意循环式自定义样式映射都是数学上的幂等映射。

真实量化器修复前后日志及脚本在相邻报告 development/20261011-fp8-plan-idempotence/。这次只验证计划元数据，未运行DeepGEMM计算，也不扩展已有多rank训练声明。

该分支修复验证：522 passed、2 deselected（按 not real 选择计划/签名/台账检查，未重跑设备计算），真实量化器独立脚本通过；quick-check、mypy（78个源文件）、git diff --check通过。结果摘要见上述目录 final-result.json。

## 自动映射与 CUDA 别名入口

后续复现 device_map="auto" 时仍会按MUSA架构3.1自动设置dequantize=True，加载出0个FP8权重。环境判断现已扩展到已核实的原生MUSA选择：

- auto/balanced/balanced_low_0/sequential及非负整数索引：要求公共 torch.accelerator.current_accelerator().type 为musa，且 torch.version.cuda 为None。
- cuda字符串或torch.device拼写：在上述条件外，还要求 torch.cuda.is_available 与 torch.musa.is_available 是同一函数，证明是实际MUSA兼容别名。
- 显式MUSA仍可使用原先路径。真实CUDA编译、其它/未知加速器、未建立的CUDA别名、CPU和None目标均委托原方法。device_map不被重写，CUDA SM编号不被伪造。

在实际Transformers激活边界后观察到accelerator=musa、CUDA build=None、别名身份相同、架构仍为3.1。未完成该激活边界的早期诊断调用CUDA capability曾报Invalid device id；没有将它作为可用性证据。

实际分别运行auto和cuda两种入口的完整本地checkpoint测试：均加载4个FP8Linear、1个FP8Experts、6个FP8权重，量化意图保留；新进程的batched_mm/grouped_mm两种模式均保持state_dict字节、logits及生成token一致。整数和其它自动策略目前有选择器单元覆盖，不能直接推导为各自完整加载验收。测试入口现已参数化musa/auto/cuda以防回归。

本轮证据在相邻报告 development/20261011-fp8-auto-map/：before.log、after.log、auto-checkpoint.log、cuda-checkpoint.log。单卡小模型通过不意味着自动offload、多卡规划、训练或大模型性能已完成。

自动映射扩展的最终检查：536 passed、2 deselected（不含设备测试；两个映射的硬件恢复已单独执行并通过），quick-check、mypy（78个源文件）、git diff --check通过。公共current_accelerator接口另核对PyTorch2.6.0/2.7.1/2.8.0固定提交，证据见accelerator-source-audit.json；结果摘要与最终源码哈希见上述目录final-result.json。本轮未提交commit。

## 预量化 checkpoint 的 CPU / disk offload

后续将同一小模型的整个 decoder layer 卸载到CPU或disk，其余模块留在MUSA；只在预量化checkpoint恢复时使用混合映射。在线量化的混合offload仍按原规则拒绝。

最终两种卸载模式、两种专家实现共4个组合均通过新进程恢复与生成对照。每个实现执行后均有17个参数回到meta；不仅核对hf_device_map，还沿Accelerate hooks找到真实weights_map，将每个卸载权重的dtype和字节与保存前比较。logits与生成token完全一致。

disk模式额外核对OffloadedWeightsLoader索引：键不在CPU state_dict缓存中，实际safetensors/dat文件存在。其返回的临时tensor允许直接位于MUSA，这是loader的合法device契约；初版测试误要求所有返回值位于CPU，已依据源码更正，失败日志保留。没有跳过meta权重的内容检查。

测试入口tests/fp8_checkpoint_smoke.py新增--offload cpu/disk；自动回归矩阵使用musa/auto/cuda常驻模式，以及musa下的cpu/disk模式，未做无意义的全量组合。最终CPU自动回归1 passed、44 deselected，disk完整脚本退出0；quality检查与git diff --check通过。证据、最终测试快照及摘要在相邻报告development/20261011-fp8-offload/，包括cpu-final.log、disk-final.log、final-result.json。

本轮没有新增生产patch。这里验证safe checkpoint的文件卸载语义，临时文件位于/dev/shm并自动清理，未测真实磁盘吞吐、legacy bin/NumPy卸载格式、卸载模型再次保存、训练恢复或多卡执行。此前仅检查驻留权重的初版probe不作为完整字节验收，最终检查已覆盖全部state_dict权重。
