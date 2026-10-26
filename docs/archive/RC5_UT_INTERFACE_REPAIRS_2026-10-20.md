# RC5 UT：接口、版本门控与独立导入修复（2026-10-20）

[补丁台账](../PATCH_LEDGER.md) · [测试入口](../testing.md) · [RC5 训练 SOP](MEGATRON_BRIDGE_RC5_QWEN_EXAMPLE_2026-10-19.md)

下文保留临时 skip 前的接口修复验收结果；后续策略见文末“临时跳过：等待商榷解决方法”。

本轮在 tmux2 的 RC5 容器测试；tmux0 是旧环境对照。基础 HEAD 为 `059e52e`，
保留之前用户要求的 23 个 FP8 硬件参数化 skip，不给现有失败添加 skip/xfail，不修改数值阈值。
本记录不把历史训练结果、版本比较通过或 skipped 当作本轮设备通过。

## 环境和独立导入

Python **3.10.12**（`/usr/bin/python3`），MUSA SDK/Toolkit **4.3.8**，mcc 编译器 **5.1.0**。
SDK 根目录 `/usr/local/musa` 指向 `/usr/local/musa-4.3.8`；2026-10-20 用
`python3 --version`、`/usr/local/musa/version.json` 与 `mcc --version` 补核对，
SDK 总版本和编译器版本分开记录。

当前 Torch / torch_musa `2.9.0.post1`、TE `2.13.0+213a232e`、torchada `0.1.97`、
DeepSpeed `0.19.3+d9080f7f`、MATE `0.2.4`、FA3 `0.2.4+musa`、
tilelang-musa `0.1.12+musa.2`、apache-tvm-ffi `0.1.11.post1+musa.1`、HF `5.16.1`。
设备为 worker35020 的 MTT S5000；局部设备回归使用独立空闲卡，CPU 限制沿用 CI 设置。

训练入口里的临时 `PYTHONPATH` 不能让独立 pytest 子进程导入 Core。采用原训练已核验的固定源码，
以 editable 注册真实包；不复制假 `megatron` 包或修改 upstream 源码。

```bash
export ADAPTOR=/ipfs/jingyuan/megatron_bridge_training_suite/training-musa-adaptor
export CODE=/ipfs/jingyuan/megatron_bridge_training_suit/runs/new_base_rc5_20261019_63cd24a2/code
# 仅此已验证 Python3.10/vendor profile 使用声明版本例外。
# 两个源码声明 Python>=3.12；这不是通用的 Python3.10 支持承诺。
NO_VCS_VERSION=1 python3 -m pip install --no-deps --no-build-isolation     --ignore-requires-python     -e "$CODE/Megatron-LM-core_v0.19.0" -e "$CODE/Megatron-Bridge-0.4.2"
env -u PYTHONPATH python3 -c 'import megatron.core; import megatron.bridge; print(megatron.core.__file__); print(megatron.bridge.__file__)'
```

Core tag `core_v0.19.0` 的真实发行元数据是 `0.19.1`；Bridge 是 `0.4.2`。
原固定来源为 Core `5be962` / Bridge `c810129`（完整来源及下载校验保留在训练 SOP 的证据目录）。
新进程不设 `PYTHONPATH` 的导入已通过，退出码 0。

另补装 `kernels0.16.2` 及其导入链所需缺项；只装顶层包会在 `kernels_data` 处失败。
实际安装始终 `--no-deps`，解析前用现有包约束做 dry-run，不自动升级镜像栈。
本轮前后采用相同 `importlib.metadata.distributions()` 快照方法：新增 14 包，升级 0，删除 0。
镜像同时残留 pip22/26 两套 dist-info，因此混用 `pip list` 与遍历 metadata 会产生假的 pip 版本变化。
准确新增项：

```text
megatron-core==0.19.1 megatron-bridge==0.4.2 kernels==0.16.2 kernels-data==0.16.2
sigstore==4.5.0 id==1.6.1 importlib-resources==5.13.0 pyOpenSSL==26.4.0
rfc3161-client==1.0.9 rfc8785==0.1.4 securesystemslib==1.5.1
sigstore-models==0.0.6 sigstore-rekor-types==0.0.18 tuf==7.0.1
```

当前不是依赖解析完全一致的环境：`pip_check_after_repairs.exit_code` 为1。
新注册的 Bridge 包会报告其完整依赖声明中的 causal-conv1d、mamba-ssm、comet-ml、
nvidia-resiliency-ext、open-clip-torch 未安装，以及 HF/Hydra/PyYAML pin 偏差；
另有原环境 aiobotocore、vLLM 等声明冲突。Python>=3.12 的声明例外也仍保留。
本记录仅交付指定 MUSA profile 的实测路径，不宣称全部 Bridge 功能或完整依赖闭包可用。

## 源码核查与范围

- Torch/MUSA `>=2.7.1,<2.10` 仅用于下表选定补丁。2.7.1 与 2.9.0 厂商 Python 源码核对了
  dtype、Tensor 方法、TF32、工厂及采样入口；Torch2.8 的 functional.py 核对 SiLU / SDPA 签名。
  2.8 没有设备测试，也未取得独立 MUSA2.8 构建；上界 2.10 是保守核查边界，不宣称已证实不兼容。
  下界 2.7.1 与上界 2.10 的拒绝、区间内 2.7 patch/2.8/2.9 的允许分别有单元矩阵。
- HF5.16.1 / Accelerate1.12.0 保留精确门控。新旧容器 13 个相关目标/调用方源码 SHA256 相同（另补核对 Timm wrapper、Hub decorator 和 Accelerate integration 也相同）；
  覆盖 ASR、image normalization、加载、buffer、Moshi/Gemma4、Diffusion RoPE 等。
- DeepSpeed 的 PyPI 原始 sdist0.19.0/.3/.4/.5 无 `get_norm_dtype`，.6/.7 有相同无参选择器。
  修正此前“0.19.0 引入”的错误记录为 `>=0.19.6,<0.20`，RC5 .19.3 在解析目标前按 gate 拒绝。
  scheduler / FusedAdam 的 .19.3/.6/.7 目标及调用方另核对，允许 `>=0.19.3,<0.20`。
  vendor MUSA builder 自己覆盖 `load`，因此补齐这个真实入口，复用已验收 Apex 绑定。
- torchada0.1.86 与0.1.97 的 C++ loader/ops.h 均有按 op 禁用入口；仅保护原生 multinomial RNG，
  允许 `>=0.1.86,<0.1.98`，不卸载整个扩展。2.9 仍需要此修复，硬件 sampling 两项已通过。
- MATE0.2.4 与0.2.6、FA3 对应两版公开接口签名核对；旧 MATE dense backward 需要显式 varlen offsets。
  两个真实调用点共用 BLHD→THD 布局转换，分别建立 Q/K offsets，保留输出布局和梯度；
  没有 kernel 失败后的重试。源码对照不等于当前 TileLang 栈设备通过，见下节开放项。
- TE2.0 /2.13 的 JIT shim 所在模块从 `.musa` 变为根包，识别实际 closure 中的原 ATen factory，
  不靠版本数字伪造其 API。RC5 FA2 shim 指纹严格限定，auto 下仅拦截实测 FP32、等宽 D192/D256 dense
  和带两组 padded offsets 的 THD；其它 native 形状、upstream 策略和不满足原契约的调用仍透传。

变更 ID 与实际门控（未列出的 gate 保持原范围）：

| ID | 本轮门控 |
|---|---|
| `deepspeed.lr-scheduler.zero-warmup-initial-lr` | `deepspeed >=0.19.3,<0.20 ; torch_musa >=2.7.1,<2.10` |
| `deepspeed.lr-scheduler.zero-warmup` | `deepspeed >=0.19.3,<0.20 ; torch_musa >=2.7.1,<2.10` |
| `deepspeed.zero.grad-norm.fp32` | `deepspeed >=0.19.6,<0.20` |
| `deepspeed.fused-adam.local-musa-apex` | `torch >=2.7.1,<2.10 ; deepspeed >=0.19.3,<0.20 ; torch_musa >=2.7.1,<2.10 ; apex ==0.1` |
| `deepspeed.fused-adam.local-musa-apex.vendor-builder` | `torch >=2.7.1,<2.10 ; deepspeed >=0.19.3,<0.20 ; torch_musa >=2.7.1,<2.10 ; apex ==0.1` |
| `torch.ops.softmax.double-cpu` | `torch >=2.7.1,<2.10 ; torch_musa >=2.7.1,<2.10` |
| `torch.ops.softmax.double-tensor-cpu` | `torch >=2.7.1,<2.10 ; torch_musa >=2.7.1,<2.10` |
| `torch.ops.mean.double-cpu` | `torch >=2.7.1,<2.10 ; torch_musa >=2.7.1,<2.10` |
| `torch.ops.mean.double-tensor-cpu` | `torch >=2.7.1,<2.10 ; torch_musa >=2.7.1,<2.10` |
| `torch.ops.where.double-cpu` | `torch >=2.7.1,<2.10 ; torch_musa >=2.7.1,<2.10` |
| `torch.ops.where.double-tensor-cpu` | `torch >=2.7.1,<2.10 ; torch_musa >=2.7.1,<2.10` |
| `torch.ops.double.torchscript-builtins` | `torch >=2.7.1,<2.10 ; torch_musa >=2.7.1,<2.10` |
| `torchada.multinomial.preserve-native-rng` | `torch >=2.7.1,<2.10 ; torch_musa >=2.7.1,<2.10 ; torchada >=0.1.86,<0.1.98` |
| `torch.ops.multinomial.double-selection` | `torch >=2.7.1,<2.10 ; torch_musa >=2.7.1,<2.10` |
| `torch.ops.multinomial.double-tensor-selection` | `torch >=2.7.1,<2.10 ; torch_musa >=2.7.1,<2.10` |
| `torch.ops.silu.bf16-fp32-intermediates` | `torch >=2.7.1,<2.10 ; torch_musa >=2.7.1,<2.10` |
| `torch.ops.silu.fp16-fp32-intermediates` | `torch >=2.7.1,<2.10 ; torch_musa >=2.7.1,<2.10` |
| `torch.ops.sdpa.flash-head256-local-fa3` | `torch >=2.7.1,<2.10 ; torch_musa >=2.7.1,<2.10 ; flash-attn-3 >=0.2.4,<0.2.7 ; mate >=0.2.4,<0.2.7` |
| `triton.sglang.next-power-of-two.constexpr` | `sglang ==0.5.6.post2 ; triton ==3.2.0 ; torch_musa >=2.7.1,<2.10` |
| `triton.fla.fp32-chunk-ieee` | `triton ==3.2.0 ; fla-core ==0.5.2 ; torch_musa >=2.7.1,<2.10` |
| `transformers.asr.preserve-input-dict` | `transformers ==5.16.1 ; torch_musa >=2.7.1,<2.10` |
| `transformers.loading.nested-buffer-work-queue` | `transformers ==5.16.1 ; accelerate ==1.12.0 ; torch >=2.7.1,<2.10 ; torch_musa >=2.7.1,<2.10` |
| `transformers.loading.accelerate-buffer-work-queue` | `accelerate ==1.12.0 ; torch >=2.7.1,<2.10 ; torch_musa >=2.7.1,<2.10` |
| `transformers.loading.accelerate-bool-storage-size` | `accelerate ==1.12.0 ; torch >=2.7.1,<2.10 ; torch_musa >=2.7.1,<2.10` |
| `transformers.hub-kernels.fla-cpu-fallback` | `transformers ==5.16.1 ; kernels ==0.16.2 ; torch_musa >=2.7.1,<2.10` |
| `transformers.images.integer-normalization-values` | `transformers ==5.16.1 ; torch_musa >=2.7.1,<2.10` |
| `transformers.flash-attention.fa2-local-mate` | `transformers ==5.16.1 ; torch_musa >=2.7.1,<2.10 ; mate >=0.2.4,<0.2.7` |
| `transformers.loading.empty-no-split-balance` | `transformers ==5.16.1 ; torch_musa >=2.7.1,<2.10` |
| `transformers.loading.single-device-map-metadata` | `transformers ==5.16.1 ; torch_musa >=2.7.1,<2.10` |
| `transformers.loading.single-device-map-qwen4-boundary` | `transformers ==5.16.1 ; torch_musa >=2.7.1,<2.10` |
| `transformers.loading.single-device-map-layers-boundary` | `transformers ==5.16.1 ; torch_musa >=2.7.1,<2.10` |
| `transformers.loading.offload-bfs-fallback` | `transformers ==5.16.1 ; accelerate ==1.12.0 ; torch_musa >=2.7.1,<2.10` |
| `transformers.timm-wrapper.offload-execution-device` | `transformers ==5.16.1 ; accelerate ==1.12.0 ; torch_musa >=2.7.1,<2.10` |
| `transformers.loading.tied-disk-index` | `transformers ==5.16.1 ; accelerate ==1.12.0 ; torch_musa >=2.7.1,<2.10` |
| `transformers.moshi.eager.missing-causal-mask` | `transformers ==5.16.1 ; torch_musa >=2.7.1,<2.10` |
| `transformers.gemma4.ple.scalar-opmath` | `transformers ==5.16.1 ; torch_musa >=2.7.1,<2.10` |
| `transformers.deimv2.position-embedding.cpu-fp64` | `transformers >=5.9,<5.18 ; torch_musa >=2.7.1,<2.10` |
| `transformers.d_fine.position-embedding.cpu-fp64` | `transformers >=5.9,<5.18 ; torch_musa >=2.7.1,<2.10` |
| `transformers.pp_doclayout_v2.position-embedding.cpu-fp64` | `transformers >=5.9,<5.18 ; torch_musa >=2.7.1,<2.10` |
| `transformers.pp_doclayout_v3.position-embedding.cpu-fp64` | `transformers >=5.9,<5.18 ; torch_musa >=2.7.1,<2.10` |
| `transformers.rt_detr.position-embedding.cpu-fp64` | `transformers >=5.9,<5.18 ; torch_musa >=2.7.1,<2.10` |
| `transformers.rt_detr_v2.position-embedding.cpu-fp64` | `transformers >=5.9,<5.18 ; torch_musa >=2.7.1,<2.10` |
| `transformers.vit_mae.position-embedding.cpu-fp64` | `transformers >=5.9,<5.18 ; torch_musa >=2.7.1,<2.10` |
| `transformers.pp_doclayout_v2.relation-buffer.device` | `transformers ==5.16.1 ; torch_musa >=2.7.1,<2.10` |
| `transformers.diffusion-gemma.rope.linear-constants` | `transformers ==5.16.1 ; torch_musa >=2.7.1,<2.10` |
| `transformers.diffusion-gemma.rope.fp32-outer-product` | `transformers ==5.16.1 ; torch_musa >=2.7.1,<2.10` |

源码证据目录：`/ipfs/jingyuan/megatron_bridge_training_suit/runs/ut_rc5_interface_repairs_20261019`。
`vendor_old_sources.json` / `vendor_new_sources.json` 保存实际包 build、文件路径及 SHA256；
`upstream_sources/manifest.json` 保存各 DeepSpeed 原始 URL、sdist SHA256 和目标源码 SHA256；
`attention_vendor`、`mate_reference_sources`、`torchada_reference` 保存 kernel/API 对照。
参考0.2.6 wheel 仅下载、未安装，不能据此宣称当前镜像上0.2.6运行通过。

## 导入顺序与集成前提的后续核查

Core 源码安装修复了缺包，但显式 `tma.install()` 在首次 Torch 导入之前仍暴露另一个问题：
Torch2.7/2.9 都先执行 `_tensor`，再从 `_VariableFunctions` 导出 `softmax/mean/where/multinomial`。
原函数补丁目标 `torch._tensor:torch.softmax` 等会在 API 尚未出现时失败。
四个函数入口改用 `torch._meta_registrations:torch.<op>`；这个模块在 API 导出之后、backend
自动加载之前完成，既覆盖显式早安装，也覆盖已有自动加载；Tensor 方法入口保持原契约。
没有改引擎或静默吞掉缺失符号。两个真实进程分别验证显式早安装后首次导入 Torch / Core。
`import_boundary_old.json` / `import_boundary_new.json` 保存实际目标和调用方摘要。
另核对了官方 [Torch v2.8.0 初始化源码](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/__init__.py)
（发布 tag 指向 `ba56102387ef21a3b04b357e5b183d48f0afefc7`）：
Tensor 导入→VariableFunctions 导出→meta registrations→backend autoload 的顺序相同；
[meta 模块](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/_meta_registrations.py) 也保留真实 `torch` 别名。
这是源码核查，仍不代表 MUSA2.8 的设备测试。

RoPE 桩测试描述旧 Core0.16 的签名，需在测试中局部声明该版本；Core0.19 变体继续由它自己的
fixture 覆盖版本。不能让本机新增的 Core0.19 元数据改变一个旧接口桩的契约。
台账维护测试同时要求每个 ID 只有一行，RC5 补充结果合并进原 ID 条目而非重复建行。

完整硬件集成需要至少两张空闲卡，并带上已经核验的 GDN 源码路径。例如本机固定副本：

```bash
export TORCH_KERNELS_PATH=/ipfs/jingyuan/megatron_bridge_training_suit/runs/new_base_rc5_20261019_63cd24a2/code/torch_kernels
export PYTHONPATH="$TORCH_KERNELS_PATH${PYTHONPATH:+:$PYTHONPATH}"
MUSA_VISIBLE_DEVICES=0,1 TMA_RUN_INTEGRATION=1 bash scripts/ci/pre-push.sh
```

这不替代 Core/Bridge editable 安装：GDN 是已有、未构建 AOT 的源码依赖。
其60个 Python 文件与原训练指纹全部相同（`torch_kernels_snapshot_match.json`），来源记录为
`c624c0f41d717249f0a22d5748846e1690526264`；本容器内该 detached worktree 的 `.git` 指针所指
原仓库不可见，因此本次以文件指纹核验内容，不假称当前能 `git rev-parse` 出该 revision。
普通完整 FA2 委托原始全部接口；只对缺失接口或已审计的 paged shim 使用本地适配。

## 尚未解决的厂商栈问题

默认 global graph capture：关闭 adaptor 自动加载的原生 `torch_musa` 最小复现也在 `x.float()` 的
allocator 分配处失败。C++ 栈到 `MUSACachingAllocator::alloc_block`；当前源码
`musaMallocMaybeCapturing` 在 capture 中直接调用 `musaMalloc`，注释中的 capture-mode guard 被禁用。
`expandable_segments:True` 仍失败；显式 relaxed capture 的诊断通过。
本轮没有全局放松用户 capture 语义，不把 relaxed 诊断当作默认 graph 修复或验收。
最终完整轮次中，这直接阻断 PLE、两种 SiLU、paged FA2 graph 四个测试。

MATE0.2.4 的 D128/D256 varlen backward 导入 `from tvm import tir`，但当前 TileLang 内的 TVM
仅提供 `tirx`。临时别名诊断继续失败于 `T.copy(..., barrier=...)`，证明不只是名字变化。
临时别名未写入产品补丁，厂商文件未修改；D256 SDPA 与 reduction 两个用例仍需匹配的 kernel/compiler 栈。
后续应核验厂商配套 wheel 或在厂商组件自身修复，而非弱化本项目梯度/graph 断言。
额外的 batch2、等长/不等长 Q/K、head64 诊断中，布局转换的输出和 Q/K/V 梯度与显式原生
MATE 调用逐位相同、RNG 不变，但两种 dtype 均出现 FP64 参考误差（默认原断言未放宽）。
因此这只验证布局保持原生计算，不宣称该 MATE 构建所有形状的数值正确性。
详细误差保留 `dense_varlen_contract_02.log`；普通完整 FA2 不因本轮适配改用此 MATE 路径。

## 最终日志复核更正：FA2 cached decode

`tests/test_transformers_local_flash_attention.py::test_real_paged_fa2_generation_matches_ordinary`
最终停在普通 `model.generate` 的基线计算（`paged_fa2_generation_smoke.py:36`），
原生 FA2 `flash_attn.backends.musa.dense_fwd` 报：
`dense unequal q/k seqlen (q seqlen=1, k seqlen=25)` 不支持。
完整普通 FA2 保留原生路径后，此处的 cached-decode 适配仍未补齐；本轮尚未进入后面的
continuous batching/graph及prefix sharing对照。
早先中间回归曾在graph阶段失败，不能沿用它来归类最终日志。
因此最终7项的准确分类为 **4项graph capture +2项MATE/TileLang +1项FA2 cached decode**，
此前“5项graph+2项MATE”的汇总更正，测试总数不变。

## 本轮验证

- 原失败节点回归（新增 TE 两种布局参数后收集55）：44 passed /11 failed，退出1；FLA 首次编译约7分钟后通过，严格阈值不变。
- TE attention 扩展回归：60 passed，退出0；包含此前四项失败与 policy/force/upstream 边界。
- 修复后的 RoPE / FA2 / ledger 隔离单元副本：489 passed /1 skipped /4 deselected，退出0。
- 旧 tmux0：相关单元404 passed /1 failed /36 deselected；仅失败于未安装可选 `kernels` 的真实包装契约。
  另选 TF32、FP64 算子和两种 sampling 的真实设备回归4 passed，退出0，未改旧栈依赖。
- 新绑定边界及 RoPE / model gate / FA2 / ledger 针对性回归：757 passed /1 skipped /5 deselected，退出0。
- 第一轮全量（单卡、未带 GDN 源码路径）：2803 passed /25 failed /28 skipped，退出1。
  失败包含13个旧 RoPE 桩的版本污染、2个未更新的范围预期、台账重复、双卡前提和 GDN 路径缺失。
  这些与开放的7个 graph/MATE节点分开处理，不能把这轮数字当作最终已修复状态。
- 新绑定边界在旧2.7栈：4 passed /1 skipped，退出0；Core专用新增用例因旧环境未安装Core而skip。
- 第二轮完整 pre-push（两卡+GDN路径）：**2874 passed /7 failed /28 skipped**，退出1，1349.64秒。
  Ruff / Black / isort / mypy（85个源码文件）及文档检查通过。
  GDN完整设备验收（含最后的禁用新进程探针）、双卡控制通信、全部attention/RMSNorm集成均通过。
  28个skip中23个是既有FP8硬件策略，其余为4个未传 `MEGATRON_LM_PATH` 的源码退出策略用例
  和1个缺少torch-kernels fused router的前提；没有为7项开放失败增加skip。
  后续设置该变量指向同一Core固定源码，独立补跑退出策略4 passed，退出0（`exit_policy_source_check.log`）。
  本轮运行中426个已跟踪文件指纹全部保持一致。完整检查仍未通过，不能把已解决项与厂商问题合并记作全绿。
- FP8 硬件23项按用户要求无条件 skip，其余纯逻辑测试保持执行；没有为上述开放项添加 skip。

最终命令：上文两卡命令，`pre_push_02.log` / `.exit_code`；结构化结果为 `final_results.json`。
完整命令、退出码、日志及各次 SHA 校验部署清单保留在证据目录。上述验收时源文件尚未提交；接口修复与记录随后已提交至 `35112a7`（包含前置 `7164889`、`993f034`），未 push。

## 临时跳过：等待商榷解决方法

按用户后续要求，将上述 7 个真实失败节点临时直接标为 `pytest.mark.skip`，不按 TE 版本判断。
分类保持 **4 项 graph capture + 2 项 MATE/TileLang backward + 1 项 FA2 cached decode**，
全部登记为 **等待商榷解决方法**，具体节点见[测试策略](../testing.md#rc5-待商榷的硬件测试)。
这新增7个参数化 skip，与原23个FP8硬件skip独立；没有删除测试正文、修改算子实现、放宽阈值
或调整上游 sweep。前述 `2874 passed / 7 failed / 28 skipped` 仍是临时 skip 之前的真实历史结果，
不能改写为问题已修复，也不能在未重跑完整套件时预报新的全量通过数。

恢复标准：商榷确定方案，移除对应 skip，在相同目标设备和软件栈下执行原始前后向、graph
或生成对照；通过后再更新状态。当前正在运行的 Core/Bridge sweep 使用独立旧快照，不受此改动影响。

本次策略验证：指定7个节点实际为 `7 skipped`；上述4个文件的非设备逻辑回归为
`76 passed / 7 deselected`，静态与文档检查通过。AST对照确认只增加skip装饰器，测试正文与原装饰器不变；
上游sweep的独立adapter快照指纹未变。本次未重跑完整套件。

### FA2 cached decode 恢复执行

按用户后续要求，移除
`tests/test_transformers_local_flash_attention.py::test_real_paged_fa2_generation_matches_ordinary`
的临时 skip，保留原测试正文、断言及 `musa` marker，状态为**已恢复执行，待复测**。
当前 RC5 待商榷 skip 剩余 **6项：4项 graph capture +2项 MATE/TileLang backward**；
原23项FP8硬件skip保持不变。历史7项skip的验证记录保留其原时间范围。
本次只验证恢复收集与静态检查；Core sweep仍占用设备，尚未启动该硬件测试，不能据此判定问题已解决。

## MATE0.2.4 / TileLang 反向接口补丁（2026-10-20）

新增 `patches/mate_tilelang.py`（2026-10-26 已随 RC5 旧版删除，见 [MATE 0.2.8 / FA post2 核查](MATE028_FA_POST2_RECHECK_2026-10-26.md)），归入 `mate` 套件，共 7 个补丁 ID：

- `mate.tilelang.backward-tir-import`：MATE 反向公共模块执行前，只把真实的 `tirx.Cast`、`tirx.call_extern`
  挂到缺失的 `tvm.tir` 上；不别名整个 `tirx`，不写 `sys.modules`。
- `mate.tilelang.backward-copy-barrier.{split,split_dq,split_dkdv,unsplit,unsplit_dq,unsplit_dkdv}`：
  只代理这 6 个反向模块的 `T`，带 `barrier=` 的 `T.copy` 转发到原生 `T.tma_copy`，其余调用原样转发。

门控：MATE `==0.2.4`、tilelang-musa `==0.1.12+musa.2`、torch/torch_musa `>=2.9.0,<2.9.1`，另需源码指纹
（公共模块含 `from tvm import tir`，TileLang `copy_op` 含 `tma_copy`）。MATE 0.2.6 已原生修复，不启用。

验证（RC5，单卡）：

| 项目 | 结果 |
|---|---|
| 进程内状态 | 7 项均 `applied`；`tvm.tir` 为两项构造器的命名空间，6 个反向模块的 `T` 为代理，公共模块 `T` 未改 |
| `test_real_mate_reduction_gradients` | 通过：FP16/BF16 × head64/128 共 4 组，`_run_mate` 与原生 MATE 前后向逐位一致，并与 CPU FP64 参考一致 |
| `test_real_flash256` | 6 组 dtype/causal 前后向与 CPU 参考通过；随后 graph capture 报 `operation not permitted when stream is capturing`，改按 graph capture 继续 skip |
| `test_ledger.py`、`test_version_gates.py`、`test_patch_signatures.py` | 578 passed（`_MateLanguage.copy` 的 `**kwargs` 已登记到 `AUDITED_VARIADIC`） |
| FA/MATE 相关 11 个测试文件 | 812 passed；仅 `test_real_paged_fa2_generation_matches_ordinary` 因 graph capture 失败（与本补丁无关） |

两个设备测试的子进程原先不会启用这些补丁：`test_real_flash256` 的 `ONLY` 只含 head256 补丁，
reduction smoke 不安装 adapter。现分别加入 `mate` 套件、在 smoke 中以 `ONLY=mate` 显式 `install()`，
其余补丁保持关闭，原生对照的含义不变。

旧栈（torch/torch_musa 2.7.1，同样是 MATE 0.2.4 + tilelang-musa 0.1.12+musa.2）原生也报 `cannot import name 'tir'`，当前门控因 torch 版本跳过。在临时副本中把 torch/torch_musa 门控放宽到 `>=2.7.1,<2.10` 后，reduction smoke 4 组在旧栈全部通过；仓库中的门控暂未修改。

## graph capture 用例（2026-10-20 后续）

剩余 5 项 graph capture 用例已由 `torch.musa-graph.relaxed-capture-allocation` 修复并恢复执行。根因是 torch_musa caching allocator 在 capture 中 malloc 时未切换 relaxed 模式，旧栈 2.7.1 同样存在，并非 RC5 回归；详见 [graph capture 记录](MUSA_GRAPH_CAPTURE_2026-10-20.md)。
