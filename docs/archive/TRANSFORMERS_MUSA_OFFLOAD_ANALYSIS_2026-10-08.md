# 单设备映射元数据与 Qwen4 offload 续轮（2026-10-08）

本轮修复单设备加载时遗漏的 `hf_device_map`，并用实际分配日志拆分 Qwen4 三个 offload 失败的原因。**这三个原始节点仍未通过**：元数据补齐后，CPU 用例不再抛 AttributeError，而是按原断言报告映射没有 GPU；两个 disk 用例仍按原规则拒绝全 disk。没有改变测试预算或伪造混合映射。

> 2026-10-09 后续：三个原始offload节点已由[预算内BFS后备分配](TRANSFORMERS_MUSA_OFFLOAD_FALLBACK_2026-10-09.md)修复并通过。以下保留前轮诊断，不再代表当前未关闭状态。

## 已实现的局部 patch

实现：[model_loading.py](../../src/training_musa_adaptor/patches/transformers/model_loading.py)。

| ID | 行为 |
| --- | --- |
| `transformers.loading.single-device-map-metadata` | 在捕获的 `PreTrainedModel._finalize_model_loading` 成功返回后，若实际解析的 device_map 为非空、单个非 disk 设备，且模型尚无 hf_device_map，则发布其独立字典副本。 |
| `transformers.loading.single-device-map-qwen4-boundary` | framework-first 导入时 modeling_utils 可能已经在执行，主目标保持 pending。通过完成加载的 Qwen4 模块中真实 PreTrainedModel 别名应用同一修复；显式 marker 防止叠加包装，由 AttrPatch 正常管理 descriptor 及撤销。 |

两个入口都保持 staticmethod、原返回对象、原异常、已有第三方 metadata。没有给多设备/disk 路径提前赋值，也没有增设 hooks、改变权重设备或内存预算。CPU 单设备映射只是实际加载结果的描述，不被称为 CPU offload；upstream save_pretrained 看到 CPU map 后可能打印其原有 offload 提示。

门控为 Transformers 5.16.1、torch_musa 2.7.1。本补丁在 MUSA 环境内启用，同时正确描述该环境中的显式 CPU 加载。其他模型的 framework-first 导入边界尚未普遍验收，不能把 Qwen4 别名入口推广成所有导入顺序都支持。

## 原始 offload 失败的实际原因

原测试的 Qwen4ExpModel：

- 总参数/缓冲大小：**399,520 bytes**。
- 0.7 split 给设备 0 的上限：**279,664 bytes**。
- 按模型模块顺序首先要放置的 `visual.patch_embed.proj`：**196,736 bytes**。
- 规划器同时为剩余最大的不可拆分文本层预留：**95,488 bytes**。
- 当前模块所需与预留合计 **292,224 bytes**，超过该上限；因此该模块不能在此时放到 GPU。

Transformers 的顺序 device-map 规划继续切到 CPU 后，不会再返回 GPU 重排后续模块。CPU 预算充足的测试因此得到全 CPU 映射；CPU 同样只给 279,664 bytes 的 disk 测试则得到全 disk 映射。日志保存了实际 no-split 集合、模块大小、每步预留、拆分与最终 map。

这说明“整数设备键被 MUSA 丢掉”的初始猜测不成立。这里也**不是证明所有可能分配都不可行**：更复杂的重排策略可能找到满足预算的其他分配，但需要另行实现并验收预加载最大层空间、tied weights、offload hooks 和执行顺序；不能仅把现有映射的某项改成 0 来伪造通过。

原测试要求 `{0, "cpu"}`；单设备 metadata 补丁只能修正描述缺失，不能满足这个尚未实现的规划结果。没有增大 max_memory、改 model_split_percents、删掉 no-split、跳过断言或关闭 offload。

## 验收和来源

证据目录：[20261008-offload](../../../transformers-musa-report/development/20261008-offload)（需要相邻 report checkout）。

- `original-probe.log`、`verbose.log`：从原测试记录实际 map 输入、模块大小、逐层规划、结果和 dispatch 参数。原三项失败由真实测试复现，不依赖手写简化 config。
- `metadata-smoke-r1.log`：MTT S5000、torch/torch_musa 2.7.1、Transformers 5.16.1、accelerate 1.12.0。真实 Bert checkpoint 的 CPU/MUSA/整数设备/auto CPU 四种单设备加载，参数实际位置、前向对照、保存重载和 loading_info 全部通过；显式混合 CPU/MUSA 映射仍使用真实 hooks，offload 参数前向后回到 meta，输出通过原 CPU 参考。
- `original-r1`：首次 regular target 在真实 pytest 下 pending，三个原始节点仍失败。保留该失败证据。
- `original-r2`：Qwen4 alias ID 为 applied；CPU 节点从 AttributeError 变成 `Items in the second set but not the first: 0`；两个 disk 错误保持不变。三项仍失败、退出码 1。
- `source-audit.json`：v5.15.1/v5.16.0/v5.16.1/v5.17.0 的 finalizer 完全一致；各版 from_pretrained 均在单个非 disk target 时跳过 dispatch，没有赋 hf_device_map。Qwen4 alias 在 v5.16.0/v5.16.1/v5.17.0 核对，v5.15.1 没有该模型。保存 tag commit、目标/调用者 SHA256 和源码快照，不以多版本源码一致宣称多版本设备兼容。

局部最终测试覆盖返回/静态 descriptor、字典复制、已有 metadata 所有权、失败无赋值、非目标拒绝、版本边界、两个 alias 不叠包装及撤销恢复、真实 checkpoint 和配置套件。最终 **20 passed，退出码 0**，见 `unit-final.log/xml`；ruff/black/isort 通过，见 `quick-check-final.log`；mypy **52 个源码文件通过**，见 `mypy-final.log`。

新增开销只是一份映射字典，未增加 tensor 传输或 device synchronization；没有测量或宣称模型吞吐改善。模型测试参考容差与上游断言未修改。

## 纠正此前 GDN 精度实验的解释

前轮脚本修改了 `triton.backends.mtgpu.compiler.MUSABackend`，但实际 registry 中的编译器 class 来自动态加载的 `mtgpu` 模块，两者不是同一对象。因此前轮实验不能证明 IEEE 设置已生效，也不能仅解释成“旧缓存导致没变化”。

本轮使用 `triton.backends.backends["mtgpu"].compiler`，分别记录 120 次 parser 调用返回的 IEEE option，以及 IEEE + en_wmma=False。两次同输入重放的 chunk 最大误差仍为 **4.0163e-7**，recurrent 与 CPU 参考约 **2.91e-11**。证据为 `replay_actual_backend.py`、`replay_no_wmma.py`、两份输出 JSON/日志。

结论仍只到“当前 FLA chunk 路径与独立 recurrent 参考存在偏差”。**默认 TF32 或 WMMA 尚未被证明为根因**。没有据此提交全局 compiler precision patch。下一步逐个核对 chunk 的 L2 norm、衰减累计、KKT solve、W/U 和输出中间值及实际编译 IR，找出第一次偏离；继续保留原模型容差。

## 后续工作

1. Qwen4 三个原始 offload 节点的混合映射要求仍待解决，应以保守的预算内重排方案做单独开发，不能在 metadata 补丁中伪造设备位置。
2. 完整比较其他 hf_device_map 缺失节点：区分确实单设备缺 metadata、预算导致的全 CPU、以及真正混合 offload hook 问题。
3. GDN chunk 中间值/IR 精度定位、SynthID、MLA/cache/eager JIT、DeepSpeed 已记录的数值和生命周期问题继续开放。

全量 09-29 非 compile 适配目标未完成；本轮未重跑全部 1,058 个文件。compile/inductor 仍按 AGENTS.md 的 torch_musa 2.7.1 范围排除。


后续更新：GDN 分阶段诊断与前端实际精度选择已进一步定位。只改变 backend default 不足以控制 tl.dot；IEEE-only allowed precision 的局部 launch 变体已通过 cached 和梯度验收，详见[精度续轮](TRANSFORMERS_MUSA_GDN_PRECISION_2026-10-08.md)。上文保留发现时证据。
