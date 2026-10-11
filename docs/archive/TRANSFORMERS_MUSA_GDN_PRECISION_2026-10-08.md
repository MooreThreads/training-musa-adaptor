# FLA GDN fp32 精度修复与分阶段证据（2026-10-08）

本轮继续处理 Qwen4 cached/full 前向差异。保留原始 chunk 算法、dtype 和 Transformers 断言，将原因定位到特定 FLA kernel 的默认 `tl.dot` 精度，并新增 `triton.fla.fp32-chunk-ieee`。

## 证据链

所有诊断使用先前保存的同一 layer0 GDN 输入，证据位于[本轮目录](../../../transformers-musa-report/development/20261008-gdn-stages)（需相邻 report checkout）。

1. CPU 计算 Q/K normalization 再送入 chunk，误差仍为约 4.0163e-7；L2 normalization 不是该偏差的主要来源。
2. 直接调用内部阶段时必须先提供连续 tensor，公共入口的 input_guard 原本会处理此事。初版探针绕过该前提的错误结果保留在 intra.log，不作为 kernel 缺陷依据。
3. 正确连续输入的 CPU 独立三角解参考：A 误差约 4.47e-8，U 误差约 1.16e-10；W 误差约 1.9744e-4，输出约 4.0163e-7。使用 reference U 后输出误差不变，进一步排除 U。
4. 在隔离进程使用前端真正读取的 IEEE 设置及独立编译缓存：W 误差降为 2.98e-8，输出误差降为 2.18e-11。分别归档 intra-baseline.json、intra-ieee.json 与原始日志。

前轮只修改 compiler 的 `default_dot_input_precision` 即使命中真实 backend，仍不足以控制该版本前端：`triton.language.core.dot` 根据 allowed precision 集合（及 TRITON_F32_DEFAULT）先选择字符串，随后传给 semantic.dot。semantic 只有收到 None 才会使用 backend default。因此“backend option 是 IEEE、结果没变”不能排除实际使用 TF32。此处补齐了此前尚未证明的因果链。

## 补丁实现与边界

实现位于 [triton_compat.py](../../src/training_musa_adaptor/patches/torch/triton.py)，包装 `triton.runtime.jit:JITFunction.run`，但只处理显式列出的八个 FLA kernel：

- W/U 前向及对应反向：`recompute_w_u_fwd_kernel`、`prepare_wy_repr_bwd_kernel`。
- 输出及反向：`chunk_fwd_kernel_o`、`chunk_bwd_kernel_dqkwg`、`chunk_bwd_kernel_dv`、`chunk_bwd_kernel_dv_local`。
- 状态前向及反向：`chunk_gated_delta_rule_fwd_kernel_h_blockdim64`、`chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64`。

仅当 BT=64、q/k 是 plain MUSA float32、`torch.backends.mudnn.allow_tf32` 为 False 时，传入 `allowed_dot_input_precisions=("ieee",)` 和 `default_dot_input_precision="ieee"`。两者同时设置，确保前端选 IEEE，并使编译参数与缓存区分明确。

其他 kernel、CPU/CUDA、fp16/bf16、subclass、BT!=64 和允许 TF32 的请求原样委托。用户显式的上述 launch options 保留；若安装补丁时已设置 TRITON_F32_DEFAULT，整个补丁拒绝应用，让该显式策略继续拥有精度选择。环境选择在工厂时冻结，不新增每次 launch 轮询配置。运行时变更环境变量不作为支持的策略切换；正常 TF32 backend flag 切换已验证。

没有复制 FLA 算法、替换 chunk 为 recurrent、改 tensor 值、改变 gate/scale/dropout、关闭反向，或执行失败后切换实现。编译选项进入 JIT 的 excess kwargs/cache key，因此切回 IEEE 不复用 TF32 specialization。Triton autotune 配置仍由原实现选择，不宣称重建了独立 autotune 策略。

## 版本核对

生产门控：**triton 3.2.0、fla-core 0.5.2、torch_musa 2.7.1**；缺少三者发行元数据、MUSA 不可用、vendor compiler 不能确认支持两个 precision 字段时拒绝。

注意 kernel 属于 **fla-core**，不是只看 flash-linear-attention 的模型发行包。后者 0.5.2 依赖 fla-core==0.5.2，自己的发行包中不包含这些 kernel；最初下载错误包的失败记录没有作为成功审计。

- 官方 fla-core 0.5.1/0.5.2 sdist 提取并校验 archive SHA256。0.5.2 的 chunk.py、wy_fast.py、chunk_delta_h.py、chunk_o.py 与本机文件完全一致。0.5.1 存在 dispatch、索引实现和 autotune 候选差异，未启用。逐函数及调用者哈希见 kernel-audit.json，发行来源见 audit/fla-core-*/source.json。
- Triton 上游 v3.1.0/v3.2.0 的 core.dot 与 JITFunction.run 实際源码已取得，均包含上述前端默认选择和 excess kwargs 缓存行为；来源及 SHA256 在 audit/triton-source.json。MUSA-specific compile options 来自本机 3.2.0 vendor build，指纹见 vendor-triton-hashes.json。没有据此启用普通 CUDA Triton 或其他版本。
- 门控测试覆盖 3.1.0/3.3.0、fla-core 0.5.1/0.5.3、torch_musa 2.7.2 的拒绝，拒绝时工厂不执行、目标不改写。

## 当前验收

环境：MTT S5000、torch/torch_musa 2.7.1、Triton MUSA 3.2.0、fla-core/flash-linear-attention 0.5.2、Transformers 5.16.1。

| 项目 | 结果 |
| --- | --- |
| 模型同输入 full/chunk/token 对照 | scoped-model-results.json：最终最大差异约 1.19e-7；原 baseline 为 3.8326e-5，原断言 rtol/atol=1e-5 未修改 |
| 原始 cached-forward 节点 | cached-r1：1 passed，0 failed/error/skipped |
| 最终 BT=64 范围与前轮 mask 共存 | qwen-regression-r1：cached 加 7 个 left-padding 节点，共 8 passed，退出码 0 |
| 独立梯度与状态 | gradients-r1.log：T=7/65，B=1、H=2、K=V=16、fp32、非零初态。输出与终态 rtol=1e-5/atol=1e-6；q/k/v/g/beta/初态梯度 rtol=1e-4/atol=1e-5。最大输出误差约 2.24e-8，最大梯度误差约 7.16e-7 |
| 精度缓存切换 | 同一进程 IEEE→原生 TF32→IEEE，恢复输出及最终状态与第一次 IEEE 逐位相同 |
| 局部测试 | unit-final.log/xml：27 passed，含真实设备梯度与缓存验收 |
| 静态检查 | quick-check-r2.log：ruff/black/isort 通过；mypy-r1.log：52 个源码文件通过 |

首次 IEEE 反向变体需要数分钟编译，这是 eager Triton JIT 的验证成本，不是 torch.compile/inductor 排除项。完整 Qwen4 166 节点回归已完成：**163 passed、3 failed、0 error/skip，退出码 1**，见 qwen-full-r1/summary.json。三项均为 composite CPU/disk offload，详见 qwen-remaining.jsonl/nodes；本轮 kernel patch 在实际 events 中为 applied。

复用旧诊断脚本一度写入其默认旧输出路径，本轮已分开保存 candidate 的 scoped-model-outputs.pt；原始 summary 从不可变日志恢复，原始输出由同轮原始 fine-grained capture 的对应子集恢复。具体来源见 artifact-provenance.json，不能把候选输出当成旧基线。

## 性能代价和未验收范围

同一 `[1,65,2,16]` fp32 小输入、非零 gating、BT=64；10 次预热、100 次重复，同步计时前向：

| 配置 | 平均时间 |
| --- | ---: |
| 允许 TF32，原始快速路径 | 约 878 µs |
| 禁止 TF32，IEEE 修复 | 约 2,889 µs |

这是精度成本，不是加速。未宣称大模型训练吞吐改善，也没有测量长序列/大 head 的代价。无 tensor 主机传输，新增 Python 元数据判断和显式编译选项；不同精度会有各自编译产物。

本轮未设备验收 packed/CP、多 rank、所有 head dim、graph capture 或其他 chunk size；不得从两个独立数值用例推广为整个 FLA 兼容。Qwen4 offload 三项、DeepSpeed 已记录的 NaN/生命周期、SynthID 和其余报告队列仍开放。compile/inductor 继续排除；全量目标未完成。
