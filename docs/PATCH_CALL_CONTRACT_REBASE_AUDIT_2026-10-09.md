# Rebase 后 Patch 调用契约复核（2026-10-09）

## 范围

起点为 `ddcf573e905a3fb86023cbe7239193b81d240d56`。开始时已有 README、台账、`zero_init_shapes.py`、Mamba 测试及未跟踪验收文件的并发开发修改，本轮保留这些内容。本轮不创建提交，不调整生产版本门控，不修改上游/已安装框架源码来通过测试。

重新扫描所有注册 patch、所有可变参数定义及固定签名；既有 66 项契约测试最初全部通过，但已有白名单不能证明新包装保持了真实上游接口。初始注册表为 240 个 ID，复核期间另一个 agent 持续新增 ZeRO 补丁，这些入口的固定初始化签名也纳入扫描；其功能与设备结果仍以对应开发记录为准。

直接 AST 对照覆盖能解析的函数替换；类/属性替换、别名、原生 C++ 重载、Hook 及跨 Core 版本变体按各自入口复核。跨版本变体对照对应源码，不能把本机 Core 0.16 的签名误当作 core17/core19 的目标。原有 53 个签名快照扩展为 76 个，保留项继续通过穷举清单防止新增未说明的可变入口；扫描也覆盖 async 定义。

## 修复与保留项

| 相关 ID / 入口 | 发现与修复 |
|---|---|
| `megatron.bridge.qwen3-vl.vision.patch-embed.linear` | 上游构造器为 `(self, config)`，移除补丁的多余 `*args/**kwargs` |
| `megatron.bridge.qwen3-vl.attention.padding-mask` | 显式保留全部参数和 keyword-only 边界；合法位置传参不再跳过 padding mask 修复，非法参数在临时修改 mask 类型前拒绝 |
| `megatron.bridge.qwen3-vl.model.forward.index-injection` | 新增 `vision_token_positions` 原来插入原有位置参数中间，导致后三个参数错位；改为 keyword-only，完整保留原有位置顺序 |
| `megatron.bridge.qwen3-vl.vision.*.shape-cache` | 有真实共享用途的 `grid_thw_shape` 保留为 keyword-only 扩展；内部调用同步使用关键字，原来的位置参数个数不扩张 |
| `megatron.bridge.qwen3-vl.step.pack-or-pad.no-host-sync` | `build_packed_seq_params` 是实际功能选项，改为 keyword-only；原九个位置参数保持顺序和默认值 |
| `megatron.bridge.energon.chatml.vision-root` | 显式保留 `path`、keyword-only `auto_decode/image_decode_spec` 和上游 `**kwargs`；`vision_root` 保留为有文档依据的 keyword-only 扩展 |
| `megatron.bridge.energon.chatml.path-payloads` | `videohandler` 的附加 `vision_root` 同样为 keyword-only |
| `transformer_engine.dot-product-attention.capability-dispatch` | MT-TE 2.0 有明确签名，移除外层通用 `*args/**kwargs`；保留 inference、padded offsets 等全部原参数与回退条件 |
| `torch.ops.double.torchscript-builtins` | 恢复 `_find_builtin(fn)` 的参数名，支持原有 `fn=` 关键字调用 |
| `megatron.legacy.fused-kernels.load.noop` | 原 `args` 必需，移除补丁额外添加的默认值，缺参调用继续抛 TypeError |
| `torch.ops.scatter.int32-index` / `torch.ops.scatter.int32-index-inplace` | 保留 Tensor 原生 receiver 的 positional-only 属性，不再接受 `self=` 无绑定调用 |
| `torch.sort.bool-keys` / `torch.sort.bool-keys.megatron-late-boundary` | 分开函数/方法 receiver，保留原生重载解析；修复 bool `sort(out=...)` 的合法调用，维持 bool values/int64 indices 的输出身份和 `sort_out` 返回类型；Tensor 子类委托原生派发 |

排序需要保留重载解析：例如提供 `stable=` 时，原生部分重载不接受普通的维度位置参数组合，不能用一个宽松 Python 参数表替代其拒绝行为。`Tensor.sort` 不接受函数的 `out=`，方法包装不拓宽这个接口。`sort` 仅对已匹配的 plain bool MUSA tensor 和 plain 同设备输出使用 uint8 临时 values；非法 dtype/设备/输出结构交回原生拒绝。

原有真正通用的包装（多个不同构造器、跨版本 checkpoint、GDN 装饰器、原生运算重载）保留；不把所有出现 args/kwargs 的内部辅助函数都当作接口错误。正常参数可以规范化后转发，但绑定值、默认值和合法性保持一致。

## 源码依据

| 来源 | 固定版本 / 身份 |
|---|---|
| [Megatron-Bridge v0.4.1](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/f9b6319e58494b9a655b4789724df715aebabaef) | `f9b6319e58494b9a655b4789724df715aebabaef` |
| [Megatron-Bridge v0.4.2](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/c810129341a84e58f4cbed3093f70668a088c028) | `c810129341a84e58f4cbed3093f70668a088c028`；constructor、attention、model、vision、step、Energon 等实际定义逐项比较 |
| PyPI Bridge 0.4.2 wheel | 下载到 `/tmp/tma-contract-rebase/wheels/`；Qwen 模型与视觉 forward 源码哈希与本仓库现有守卫匹配，没有放宽守卫 |
| Megatron-Core 本地 release 源码 | legacy load 在 core_v0.6.0、0.13.0、0.16.0 都要求 `args`；0.19 不再有该目标，沿用原门控 |
| Core 0.19 隔离构建 | tag core_v0.19.0，commit `5be9626709af2722333bf54797c954c09edeada3`；源码自身发行版本为 0.19.1，构建为 CPython 3.10 wheel |
| TransformerEngine | 本地 v2.0 tag 和实际 2.0.0+651a47b7 vendor forward 签名一致 |
| Torch | 本机 2.7.1 的 `_find_builtin(fn)` 与排序/Scatter C++ 实际调用验证 |
| 新增 HF 初始化/resize | 已对照当前 5.16.1 源码并增加显式签名快照；保留同期功能开发内容 |

源码下载、函数签名比较和 SHA256 记录在 `/tmp/tma-contract-rebase/`，没有因缺少本机发行元数据而把未知版本记为验证成功。

## Bridge 隔离环境

基础环境为 Python 3.10、Torch 2.7.1、torch_musa 2.7.1+1569808 / MTT S5000。Bridge 0.4.2 发行元数据要求 Python 3.12，当前 MUSA wheel 是 CPython 3.10；因此下载纯 Python wheel 的源码到隔离路径，并从匹配的 Core tag 构建 CPython 3.10 辅助扩展，验证本仓库已有的兼容路径。该测试不表示上游声明支持 Python 3.10。

用户明确授权下载/安装 Bridge 后，仅在 `/tmp/tma-contract-rebase/bridge-site`、`core-site`、`bridge-deps`、`bridge-diffusers` 补齐 Bridge、Core、ModelOpt、Energon、NeMo Run、Diffusers 及所需依赖。没有升级系统 Torch/MUSA、Transformers、TE。`NVTE_TORCH_COMPILE=0` 对应本项目已声明的 eager 支持边界，不将 compile 延期用例记为通过。Diffusers 0.36 在系统的不完整可选 FlashAttention shim 上导入失败；隔离测试改用满足 Bridge 要求的 0.37.0，上游自身会记录失败并使用原生 PyTorch attention，没有改写其可用性探针或伪造 FlashAttention API。ModelOpt 对当前 Transformers 的版本警告保留，不能把本轮非量化测试推导成量化兼容性。

真实测试入口：

```bash
/tmp/tma-contract-rebase/run-bridge-tests.sh tests/test_megatron_bridge.py -q --tb=short
```

## 验证记录

首次新增回归得到 8 个明确失败，覆盖错误的位置绑定、构造器通用参数、TorchScript 关键字、排序 out 类型及 Tensor 方法 receiver；修复后这些回归通过。旧 patch-embed 测试桩改为真实的 config 构造契约，保留 Conv3d/GEMM 数值、梯度、hooks、state dict 和 pickle 断言。

全量 CPU 首轮的两个失败分别为：同期新增 RT-DETR-V2 尚未更新台账，以及 core17 测试桩错误沿用本机 core16 的发行元数据。前者在并发开发同步台账后复验；随后新增的两个 OneFormer ID 仅补登记为“开发中、调用签名已核对、功能/设备未验收”，未提升其功能状态；后者局部模拟 core17 的真实版本，保留所有生产 gate 和函数断言。

| 检查 | 结果及边界 |
|---|---|
| 基础环境全量 CPU：`MEGATRON_LM_PATH=../Megatron-LM python3 -m pytest tests -m 'not musa and not integration' -q`（实际使用绝对路径） | 最后一轮 **2174 passed / 1 failed / 12 skipped / 80 deselected**；唯一失败为并发新增 OneFormer 内部 `is_kind(module, *suffixes)` 尚未进入审计清单。已读取实现，确认是内部多候选类名判断，公开 initializer 仍为 `(self, module)`；补录保留理由后定点复测通过。保留原始 `full-cpu-final.log/xml`，不把中间失败改写为单次全绿 |
| 最终受影响 CPU 选择 | **221 passed / 9 skipped / 1 deselected**，`affected-final.log/xml`；涉及排序、attention、Bridge CPU 桩、签名、TE/core17 与训练入口。8 个 Bridge skip 在下述隔离真实环境另行覆盖；另一个是基础环境未导入 MUSA 的旧排序用例 |
| 真实 Bridge 0.4.2 + 隔离 Core 0.19.1 构建 | **44 passed，0 skip，退出码 0**；`bridge-real-r2.log/xml`。覆盖补丁激活、视觉缓存逐位参考、MUSA RoPE、patch-embed 前后向、数据处理、pickle 与 profiler/ChatML |
| 真实 Bridge 的实际函数声明复测 | **1 passed，退出码 0**；`bridge-signatures-real.log`。直接将 patch-embed/attention 的 `inspect.signature(..., follow_wrapped=False)` 与捕获的上游函数比较，避免只比较 wraps 元数据 |
| MUSA 排序输出/方法契约 | **1 passed（32 组场景），退出码 0**；`musa-sort.log`。升降序、stable 开关、两种布局、函数/方法入口、tuple/list out、返回类型、对象身份与值/索引验证 |
| 全仓库质量门禁 | `bash scripts/ci/lint.sh` 通过 ruff / black / isort / mypy；mypy 为 66 个源码文件。`lint-complete.log` |
| 最终签名与台账定点复测 | **93 passed，退出码 0**；`contracts-confirmed.log/xml` |
| 差异检查 | `git diff --check` 通过 |

基础全量的 12 个 skip 中，8 个是 Bridge 未放入系统 site-packages（已由独立真实环境覆盖）；其余为 3 个需要 torch_musa >=2.9 的 cuda-graph 用例和 1 个未启用的 SSM 集成用例。80 个 deselected 不能计为通过。

并发新增内部 helper 的清单补录没有放宽测试为“任意 kwargs 都允许”，测试仍对全部实际定义与逐项理由做精确集合比较；OneFormer 初始化和 clone 的原始参数名另外加入签名快照。并发开发补入初始化器的正式台账后，本轮只移除被替代的临时重复记录，保留其新的功能验收状态；未修改或弱化台账唯一性断言。

本轮没有进行完整分布式训练、端到端恢复或吞吐基准；签名与局部数值验证不扩张这些支持范围。
