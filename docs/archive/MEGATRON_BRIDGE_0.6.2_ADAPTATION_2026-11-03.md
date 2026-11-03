# 2026-11-03 Megatron-Bridge 0.6.2 + Megatron-Core 0.19 适配验证记录

本记录对应 `/home/training-musa-adaptor` 工作区中从 Bridge 0.4.2 适配到 0.6.2 的未提交改动。目标版本已经按任务要求确定为 Bridge 0.6.2 + Core 0.19.0；Bridge 0.7.0 因其上游子模块固定 Core 0.20，未继续适配。

## 范围与环境

| 项目 | 值 |
|---|---|
| 主机 / 容器 | worker35020 / tmux session 2，8 × MTT S5000 |
| Python / torch 栈 | Python 3.12；镜像自带 torch/torch_musa 2.9.0.post1 |
| Transformer Engine / MATE / flash-attn | TE 2.13.0+4d33acc2 / MATE 0.2.8 / flash-attn 2.8.3.post2 |
| transformers | 5.16.1（按用户决定，Bridge 0.6.2 声明上限低于此版本；相关失败单独归类） |
| Megatron-Core | `/ipfs/jingyuan/b062/src/Megatron-LM`，package 0.19.1，源码基于 core_v0.19.0 |
| Megatron-Bridge | `/ipfs/jingyuan/b062/src/Megatron-Bridge-0.6.2`，源码来自 `/ipfs/jingyuan/clean_mcore/Megatron-Bridge-0.6.2` |
| 适配器 | `/home/training-musa-adaptor`，基线 `f64c6f5`，改动未提交 |
| 隔离 venv | `/ipfs/jingyuan/b062/venv`（`--system-site-packages`） |

只核查 Bridge 0.4.2 与 0.6.2。兼容两版的 gate 统一使用 `megatron-bridge >=0.4.2,<0.6.3`；只适用一版的补丁保留对应上下界和源码 sha256 守卫。

## 适配内容

- 增加 `megatron.bridge.pretrain.nvrx-callwrapper-placeholder`，在未安装 `nvidia_resiliency_ext` 时只提供训练入口顶层导入需要的 `CallWrapper` 占位；不会伪装其余 nvrx 功能。
- 将 Qwen3-VL 的 model forward、vision forward、3 个 step 目标和 2 个 task encoder 按 0.6.2 新源码分别做变体；保留 0.4.2 变体及其 gate。
- 0.6.2 新增数据 batch 的 `vision_token_positions`、跨 worker pickle 支持和真实 `encode_batch` 覆盖；forward 变体完成设备上的上游对拍，loss 逐位一致，梯度最大差约 `4.4e-8`（词嵌入原子累加）。
- 修复 TE 2.13 的 `py_patch()` 把全局 `math.lcm` 错换为两参数函数的问题；修复 torchada 导入时连带导入 sglang 并全局改写 transformers 的问题；让 FP32 THD 注意力进入 dispatcher，避免原生 FA 对视觉测试输入报错。
- 两个 Qwen 示例入口同时支持 Bridge 0.4.2 和 0.6.2；0.6.2 使用新的 `DirectHFSFTDatasetConfig` 数据路径。

## Bridge 0.6.2 上游单测

测试使用 `scripts/ut_sweep/sweep_bridge.py --engine new`，382 个非 diffusion 文件，四组双卡并行，失败文件按原 runner 规则串行重跑。`bridge-new` 是旧 adaptor 快照，`bridge-none` 不加载 adaptor；三轮使用同一 venv 和测试集合。

| 轮次 | 文件通过 / 失败 | 失败用例 | 错误用例 | 说明 |
|---|---:|---:|---:|---|
| final（当前适配） | 352 / 30 | 58 | 46 | 104 个失败用例 |
| bridge-new（旧 adaptor） | 348 / 34 | 122 | 46 | 168 个失败用例 |
| bridge-none（无 adaptor） | 332 / 50 | 140 | 49 | 189 个失败用例 |

最终版相对旧 adaptor 逐用例比较 **0 回归**；逐文件通过数和跳过数也没有退化。新增通过 64 例：NemotronH nano 24、NemotronH super 30、recipe runner 4、Qwen3-VL `test_model` 3、`training/test_config` 3。两例首轮因并行端口冲突失败，串行重跑后通过：Qwen3-VL `test_model` 与 canonical LoRA。

30 个失败文件中的失败来自已知环境或版本边界：nemo_run / pygithub / deepep / nvrx 相关缺包，`scripts.performance` 同名目录遮蔽，测试数据和 MSC URL，缺少 `.git`，tokenizers 与 transformers 5.16.1 差异，FP8 或设备类型断言，以及仍待决定的 MiMo-V2-Flash、Gloo 设备张量和 RoPE 容差问题。没有证据表明这些是本轮适配引入的回归。

结果目录：`/ipfs/jingyuan/b062/runs/final_20261103/bridge-final`；旧 adaptor 对照：`/ipfs/jingyuan/b062/runs/base_20261102/bridge-new`；无 adaptor 对照：`/ipfs/jingyuan/b062/runs/base_20261102/bridge-none`。

## adaptor 全量 UT

最终快照的全量命令是 `bash scripts/ci/unit-tests.sh`，原始结果：**4612 passed、64 skipped、8 failed**，日志位于 `/ipfs/jingyuan/b062/runs/final_20261103/adaptor_ut_final.log`。

全量结束后修正了测试自身的进程污染问题：`test_te_math_lcm::test_untouched_lcm_is_left_alone` 现在从新建的 math 扩展模块实例取得真正的 builtin，再跑 `tests/test_te_math_lcm.py tests/test_transformer_engine.py` 得到 **46 passed、2 skipped**；`test_real_mate_reduction_gradients` 独立重跑 **1 passed**。因此全量原始日志中的 lcm 失败不代表当前代码失败。

剩余全量失败是 6 个 ms-swift 用例（worker35020 没有 adaptor 同级的 `/home/ms-swift` 源码，`import swift` 失败）和一次满载下的 mate 超时；mate 独立运行已通过。它们没有 Bridge 适配回归证据。

按用户最终决定，本轮没有重跑 Core 全量，也没有把未安装的 `nemo_run`、`pygithub` 或 nvrx 功能强行加入 SOP。

## 尚未决定的边界

1. MiMo-V2-Flash 的 learnable attention sink + sliding window + dropout；当前 MUSA dispatcher 没有可用实现。
2. minimax dist-ckpt 在 MUSA Gloo 组上 broadcast 设备张量；真实 MCCL 训练路径不受影响。
3. Qwen3-VL `test_rope` 的 fp32 `pow` 误差在 MUSA 上约 1.2e-4，超过测试的 1e-4 容差。
4. 是否把 `nemo_run`、`pygithub` 安装到测试环境，以及是否继续支持 nvrx 的 in-process restart / fault-tolerance 功能。

这些边界不影响本轮“Bridge 与 adaptor 最终版全量 UT 无适配回归”的结论；若要扩大支持范围，应单独补依赖或实现并重新验收。
