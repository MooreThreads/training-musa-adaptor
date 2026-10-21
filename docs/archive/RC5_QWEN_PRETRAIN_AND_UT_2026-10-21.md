# RC5：Qwen 从头预训练、RMSNorm / D=256 修复与 UT v2 复测（2026-10-21）

[文档导航](../README.md) · [逐 ID 台账](../PATCH_LEDGER.md) · [RC5 环境 SOP](MEGATRON_BRIDGE_RC5_QWEN_EXAMPLE_2026-10-19.md) · [UT sweep 入口](../../scripts/ut_sweep/README.md)

worker35020，RC5 容器（tmux session 2）：Python 3.10.12、MUSA SDK 4.3.8、torch / torch_musa
`2.9.0.post1`、Transformer Engine `2.13.0+213a232e`、mate `0.2.4`、flash-attn `2.8.3.post1`、
Megatron-Core `core_v0.19.0`、Megatron-Bridge `0.4.2`、8 × MTT S5000（80 GB）。
源码与依赖同 [10-19 RC5 SOP](MEGATRON_BRIDGE_RC5_QWEN_EXAMPLE_2026-10-19.md)；本轮未安装或升级任何包。

本轮适配器提交（均在 `master`）：

| 提交 | 内容 |
|---|---|
| `f99ed38` | `torch.musa-graph.relaxed-capture-allocation` |
| `9619efe` | `torch.sort.bool-keys` 门控扩到 `torch-musa >=2.7,<2.10` |
| `a3225b8` / `e84f093` / `cf2fc98` | FA2/MUSA shim 拒绝项、TE 2.13 原生 DPA（FP32 进 FA）、MLA 混合 head dim 反向交给 dispatcher |
| `027a30e` | `transformer_engine.rmsnorm.zero-centered-gamma` |
| `b1eb83e` | mate 0.2.4 承接等宽 D=256 |
| `52b9588` | Qwen 示例 `--load-hf-weights` |

## 1. 上游 UT v2 全量复测

适配器快照 `cf2fc98`，结果目录 `runs/upstream_rc5_20261021_v2`；上游 3893 个源码文件运行后哈希不变。

| | 旧栈（09-30） | RC5 v1（10-20） | RC5 v2 |
|---|---:|---:|---:|
| Core 文件 PASS / FAIL / TIMEOUT | 273 / 87 / 4 | 251 / 106 / 7 | 269 / 91 / 4 |
| Core passed / failed / skipped | 7168 / 520 / 1635 | 6705 / 798 / 1009 | 7096 / 578 / 1024 |
| Core 失败用例记录 | 579 | 951 | 737 |
| Bridge 失败用例记录 | 95 | 77 | 77 |

- v1→v2 修好 279 个 Core 用例，没有 v1 通过、v2 失败的用例；Bridge 与 v1 逐用例一致。
- FP32 进 FA 由 58 例降为 5 例（剩 nemo audio packed THD），dropout 拒绝 0 例，MLA 8→2。
- 剩余主要类别：缺依赖 311（mamba_ssm、causal_conv1d 等）、FP8 58（范围外）、CP 路径
  调用厂商 FA 私有接口缺 `softcap` 34、CP 路径 head dim 窗口 28、TileLang DSA 编译 19、MTP
  `vocab_size=None` 16、graph capture 其它 API 14、TE 2.13 删除 `fa_prepare_fwd` 9。

v2 中 4 个文件比 v1 差，单文件超时 1800 s 复跑：

| 文件 | 复跑 | 结论 |
|---|---|---|
| `training/test_param_norm.py` | TIMEOUT | 上游测试 + PyTorch Gloo 竞态，见下 |
| `distributed/test_reduce_scatter_with_fp32_accumulation.py` | TIMEOUT | 旧栈与 v2 都超时，各 rank 失败用例不同致集合通信错位；v1 的 PASS 是偶然 |
| `dist_checkpointing/test_layer_wise_optimizer.py` | PASS 850.8 s，283 passed | v2 的 TIMEOUT 只是 900 s 上限边缘 |
| `a2a_overlap/test_schedule_chunk_1f1b.py` | TIMEOUT | FP8 用例致 rank 分叉 |

`test_param_norm` 的死锁：第 7 个用例开头重建 Gloo 组（`parallel_state.py:1465`）时，部分 rank 抛
`Gloo connectFullMesh failed ... pair.cc:547 Connection closed by peer`，进入 `finally` 的
`Utils.destroy_model_parallel()` barrier；其余 rank 在 `new_group` 等它们，互锁。异常要到用例结束
才打印，因此日志里没有 traceback。独立复现 13 次中 7 次卡死；v1 / v2 适配器都会；环境变量二分 8 次
无规律；`GLOO_SOCKET_IFNAME=lo` 后对端变为 127.0.0.1，6 次仍卡 3 次（对照 3/3）。旧栈（torch 2.7.1）
只跑过 1 次 PASS，是否同样存在**未验证**。训练只在启动时建一次组，不触发该路径；本轮 13 次训练启动
均正常。定位方法见 [UT sweep 入口](../../scripts/ut_sweep/README.md)。

## 2. 厂商 TE 2.13 RMSNorm 丢弃 zero-centered gamma

现象：Qwen3.5-4B / Qwen3.8-27B 随机初始化首步 loss **恰为 ln(248320) = 12.422**，grad norm 约 0.1，
100 步只降 0.05。单卡 4 层探针显示所有 `TELayerNormColumnParallelLinear` 和 RMSNorm（final、q/k、
GDN out_norm）输出恰为 0。

根因：`tex.rmsnorm_fwd/_bwd/_bwd_add` 走 muDNN `FusedRMSNormForwardOut`，忽略
`zero_centered_gamma=True`，按 γ 而非 1+γ 缩放（te.RMSNorm γ=0.5 输出 rms 0.5，应为 1.5；
LayerNormLinear γ=0 输出 0）；`layernorm_fwd/_bwd` 正常。原有自行加 1 的 unfused norm 补丁门控在
TE `<2.1`。

影响：**10-19 RC5 SOP 中 Qwen3.5 三个模型的 5 步验收是在该缺陷下运行的**（首步 LM loss
11.2–11.8，接近 ln V），只能证明能执行，数值不可用。Qwen3-VL 不使用 zero-centered norm，不受影响。

修复与验证（`027a30e`）：zero-centered 调用改写为 fp32 计算的 1+γ（存回 γ 的 dtype，kernel 不接受
fp32 γ）且 flag 关闭；HookPatch 挂在 `transformer_engine.pytorch.module`（hook 在 trigger 执行前运行，
此时扩展已加载、尚无模块复制这三个名字）。te.RMSNorm / LayerNormLinear 前反向对 FP32 参考
≤ 6.3e-3；4B 加载 HF 权重首步 11.81 → **4.28**；pre-push 2954 passed / 32 skipped。

同日 rebase 到上游 `cdde535` 后更正：存回 γ dtype 的 1+γ 每通道最多有 2⁻⁸ 的缩放误差，fused 前向逐元素检查不通过；zero-centered 调用改为整段 fp32 计算，同时移除上游只覆盖 `cpp_extensions` / `ops.basic.rmsnorm` 的 `te_normalization`（LayerNormLinear/MLP 反向 dx 误差 0.88/0.89），见[逐 ID 台账](../PATCH_LEDGER.md)。

## 3. 等宽 D=256 attention：mate 0.2.4 代替 TE unfused

单卡实测（mate 0.2.4，GQA 16/4，bf16，causal / 非 causal，S 128–4096 含 240、272）：

| 实现 | 前向 | dq / dk / dv（相对 L2） |
|---|---|---|
| mate 0.2.4 `flash_attn_varlen_func` | ≤ 2.1e-3 | ≤ 2.6e-3，无 NaN |
| FA2/MUSA shim `flash_attn_func`（dense） | 2e-3 | **1.2–5.3，静默算错** |
| TE unfused | ~3.7e-3 | ~4.5e-3 |

mate 0.2.4 的 `FlashAttnVarlenFunc.backward` 对 `headdim in (128, 256)` 已走 TileLang；原适配器窗口
只收 144–192 且反向一律要求 ≥0.2.5，Qwen3.5 的 D=256 因而一直落到 TE unfused。`b1eb83e` 仅对
mate `>=0.2.4,<0.2.5` 放开 D=256，并在需要反向时走 dense→varlen。

Qwen3.5-4B 端到端 A/B（加载 HF 权重，30 步，A1/B1/A2/B2 交错，进程内 dispatch 记录确认 8 rank
分别为 `te_unfused` / `mate`）：第 21–30 步平均 LM loss 2.7770 / 2.7763（unfused）与 2.7758 / 2.7785
（mate）；逐步 |Δloss| 交叉组 0.0029–0.0043，落在 A/A 0.0038、B/B 0.0046 噪声内；步时均约 6.7 s。
第 1 步（无更新）两实现差 0.0014 loss、0.8% grad norm，同实现重复完全一致。

## 4. 四个模型从头预训练

示例入口加 `--load-hf-weights false --lr 1e-4 --min-lr 1e-5 --lr-warmup-iters 10`，100 步，GBS 64，
并行配置同 SFT。Qwen3.5 系列使用含 RMSNorm 修复、尚未含 D=256 mate 修复的快照（D=256 走 TE unfused）。

| 模型 | 并行 | 首步 loss | ln V + σ²/2 | 第 100 步 | skip / NaN | 稳态步时 |
|---|---|---:|---:|---:|---|---:|
| Qwen3-VL-32B | TP1 / PP8 | 13.06 | ≈ 12.95 | 7.91 | 0 / 0 | ≈ 26 s |
| Qwen3.5-4B | TP2 / PP1 | 13.05 | ≈ 12.93 | 7.24 | 0 / 0 | ≈ 6.6 s |
| Qwen3.8-27B | TP1 / PP8，offload 0.6 | 13.49 | ≈ 13.4 | 7.47 | 0 / 0 | ≈ 29 s |
| Qwen3.5-35B-A3B | TP1 / EP8，offload 0.6 | 12.77 | ≈ 12.83 | 7.35 | 0 / 0 | ≈ 15.5 s |

σ ≈ √hidden × 0.02。warmup 结束前后 loss 会短暂上冲（32B 第 8 步 23.5、27B 第 20 步 15.7），随后下降。
冷 TileLang 缓存下首步耗时 5–8 分钟（4B 320 s、27B 473 s、35B 350 s），看门停滞阈值应长于此。

## 5. 运行路径更正

README 原写的 `TORCH_KERNELS_PATH=/ipfs/jingyuan/torch_kernels` 已不存在，Qwen3.5 启动脚本检查
`torch_kernels/attention/gated_delta_net.py` 失败即退出；RC5 验证所用 checkout 为
`/ipfs/jingyuan/megatron_bridge_training_suit/runs/new_base_rc5_20261019_63cd24a2/code/torch_kernels`。

## 6. 证据与边界

运行目录（`/ipfs/jingyuan/megatron_bridge_training_suit/runs/`）：`upstream_rc5_20261021_v2`（UT v2 与
`rerun_filelevel/run1`）、`paramnorm_capture_20261021`（异常抓取插件与 `env_ab/`、`bisect/`、`gloo_lo/`）、
`pretrain_scratch_20261021`（32B 及失败的首轮）、`pretrain_scratch_20261021_v2`（Qwen3.5 三模型与 SFT 复核）、
`rmsnorm_zc_fix_20261021`、`mate256_fix_20261021`、`mate_d256_probe_20261021`、`d256_ab_20261021`。

100 步只证明执行与 loss 下降，不是收敛、HF 数值对齐或 checkpoint 恢复验收。D=256 的 mate 窗口只覆盖
实测的 0.2.4；其他 mate 版本、(192, 128) 等形状的 0.2.4 反向未纳入。FP8 仍在范围外。
