# 冻结线性层单例维梯度 OOM 修复（2026-10-22）

## 问题与实现

补丁 ID：`megatron.tensor-parallel.frozen-linear.singleton-grad-stride`，属于 `megatron` suite。
实现：[frozen_linear.py](../../src/training_musa_adaptor/patches/megatron/frozen_linear.py)。
目标为 `megatron.core.tensor_parallel.layers:LinearWithFrozenWeight.backward`，通过普通 `AttrPatch` 自动激活。

客户 Qwen3.5-35B-A3B 配置为 4 卡、TP=1/PP=1/EP=4、bf16、global batch=64、micro batch=1、max length=4096，冻结 LLM 和 aligner，只训练视觉编码器。首步反向在冻结输出层 `grad_output.matmul(weight)` 申请 2737.60–3481.20 GiB 而 OOM，完成更新数为 0。

rank 0 实际梯度 shape 为 `[2890,1,248320]`，stride 为 `[248320,717644800,1]`；权重 shape 为 `[248320,2048]`，不需要梯度。虽然梯度 `is_contiguous=True`，ATen `should_fold` 比较前两个 stride 时没有忽略单例维，选择广播 BMM。torch_musa `BmmCall` 的 `ContiguousRef` 将广播权重实体化：`2890*248320*2048*2` 字节，正好 2737.59765625 GiB。未加载模型、未启用 adaptor 自动入口时也能独立复现。

补丁仅对普通 MUSA FP16/BF16/FP32、非空、连续的 `[S,1,V]` 梯度，在前两个 stride 不同时执行 `view(S,V).unsqueeze(1)`。shape、dtype、数值、设备及存储保持不变，stride 变为 `[V,V,1]`，让原始 matmul 折叠为二维 MM。没有复制梯度数据，也没有重写原始 backward 的 AMP 装饰器、saved-tensor unpack、返回槽位或 all-reduce。

CPU、其他设备、Tensor subclass、其他布局、其他 dtype、空输入均继续传入原始对象。执行异常不捕获、不重试。缺失发行包元数据时工厂明确拒绝，不利用引擎的未知版本宽容行为。单个补丁可独立启用/禁用；无需关闭冻结参数、packing、融合选项或修改并行策略。

## 源码门控依据

门控为 `megatron-core >=0.4,<0.19`、`torch >=2.9,<2.10`、`torch_musa >=2.9,<2.10`。

- `d8858ee1788305c3c8084bab565e2bd60eb65e16` 引入 `LinearWithFrozenWeight`，父提交没有此目标；最早包含它的 Core release tag 为 `core_v0.4.0`。
- 核查各发布线及本地存在的稳定 patch release 的 `forward`、`backward`、`linear_with_frozen_weight` 调用方。0.4–0.6 返回 3 槽，0.7–0.12 返回 4 槽，0.13 起返回 5 槽并使用 `ctx.tp_group`。补丁只规范化输入元信息并调用原函数，保留全部差异，不复制这些分支。
- 修复提交 `0f891a122cf586d27e300ea046f405f533b821b9` 在 `core_v0.19.0` 将高维 dgrad 显式转二维计算；该版本及其 prerelease 被 `<0.19` 排除。
- 本地 Torch/MUSA 镜像源码：PyTorch `0fabc3ba44823f257e70ce397d989c8de5e362c1` 的 `aten/src/ATen/native/LinearAlgebra.cpp`；torch_musa `08d66e77dc367bbeeec38878624310e200d90b13` 的 `torch_musa/csrc/aten/ops/Matmul.cpp` 与 `TensorFactory.cpp`。
- torch_musa `v2.9.0`（`086920098161075a865784e5aeb273e8284aec8e`）和 `v2.9.1`（`a18d871c7fd549bcd6b7b927e888d7666bdc666b`）的 `BmmCall` 广播连续化逻辑相同。相邻旧线 `v2.7.1`（`68f59e8817cfb768272358b8792005da4664a4cc`）也有该逻辑，但本次 vendor 门控仅覆盖 2.9 线；不把源码问题存在等同于其他栈已完成适配验收。2.10 为未核查边界，并非已证实不兼容。
- 上述源码核查不替代跨版本设备验收；实际设备验证仅在 torch/torch_musa 2.9.0.post1、Megatron-Core 0.16.1 上执行。

| Megatron tag | 固定 commit | 结论 |
|---|---|---|
| core_v0.4.0 | `38879f8b3f0edc4ed4f50ac2f3271010b12c549f` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.5.0 | `0acc240ebd2877b4ca5f5b471ea7554bbc62c1b9` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.6.0 | `cac60ce4c8203e2ed18912be63d4dd577b46830d` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.7.0 | `a645f89671be698612170539f2089dc15db66a80` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.8.0 | `baf94af3c667248865f23df73b9fb8e2395e6fd0` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.9.0 | `1afee592e85ac7994887eb5f4ef3998f76384333` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.10.0 | `7ee599a25ca15f042c1087176b73ebddb0566d02` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.11.0 | `aa6207e2da6bca789375f591c9124aa408d2509a` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.12.0 | `d580efc68a9f0dbf1945f834f6f6200cd01d3343` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.12.1 | `a845aa7e12b3a117e24c2352b9e3e60bad2e3a17` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.12.2 | `64cb6bd7a155c4e742514ed1024407fb97d0a367` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.12.3 | `3ea68ad6042cc1204386ae9364358f7c4de1bc37` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.13.0 | `c550cf6c41c31cd3ec72e05c25ea0c979f2b6631` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.13.1 | `ea651a3b78b9b0c1dfd83975ff28853e38e5abaa` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.14.0 | `23e00ed0963c35382dfe8a5a94fb3cda4d21e133` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.15.0 | `0d7e02bd26d3eb347ad8d1bef625002babfa6df7` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.15.1 | `512da5deb1fdc6ad8135bd07c6277628c4009261` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.15.2 | `45b404c8aa2ff923d1e0a8b0ee8aec45d827cef4` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.15.3 | `309ffca6a40553362d44fd17efc56b772fa1aa44` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.16.0 | `3bec9aa97dda898d16ff5a89bac0ed2b6682b172` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.16.1 | `55ac7082517c3878ae653c07c09c534b8aed49f6` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.17.0 | `9539a12e1b04a68423f57b3eb41d6125161dca24` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.17.1 | `266f1c97dca477ca8b92c16087506da2000b0b84` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.18.0 | `ba7b5ebce12af60627a80985792a1449ce45f46c` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.18.2 | `571370c829ca768fe37244f4e2e7f28d8accc4ab` | 原始 matmul；包装后仍委派原 AMP/返回值/collective |
| core_v0.19.0 | `5be9626709af2722333bf54797c954c09edeada3` | 原生已显式转二维，排除 |

## 验证

设备为 MTT S5000，Driver 3.3.5-server；ms-swift 4.5.3，Transformers 5.16.1，mcore-bridge 1.6.5，TE 2.13.0+213a232e。

- `tests/test_frozen_linear.py`：22 passed；覆盖门控边界/缺元数据、static descriptor、重复安装和卸载、CPU 原对象透传、实际参数声明、异常不重试、三 dtype 的独立 CPU FP64 参考前向/输入梯度、冻结权重无梯度、显存界限、存储共享、其他布局/subclass 透传和原始 collective 参数。
- CUDA 拼写的 Megatron AMP 前向/反向通过。另做补丁前后对照：直接使用 `torch.autocast('musa')` 配合 FP32 权重的混合 dtype 错误在原始 backward 已存在；补丁保留错误，不宣称修复这一独立契约问题。原客户 bf16 路径不使用该组合。
- 双卡真实 MCCL `allreduce_dgrad=True`：两 rank 的输入梯度均为独立预期的 69，冻结权重无梯度，进程退出 0。
- 客户实际尺寸 `[2890,1,248320]` 的正式 `LinearWithFrozenWeight.backward` 入口通过：原 stride 保留在调用方，返回值正确，新增峰值分配 12582912 bytes（12 MiB）。
- 签名与版本门控通用回归：168 passed；静态检查通过。
- 客户配置 **4/4 步通过，退出码 0**；完成 Megatron checkpoint 和 HF safetensors 导出。保留 4 卡 TP=1/PP=1/EP=4、global batch=64、seq=4096、冻结策略、packing、unfused attention 和融合选项，仅将训练步数设为 4。

| Step | Loss | Grad norm | 日志显存 GiB |
|---|---:|---:|---:|
| 1 | 0.16726938 | 255.97467041 | 51.25 |
| 2 | 0.17639790 | 232.56608582 | 51.26 |
| 3 | 0.09780888 | 11.24637890 | 51.26 |
| 4 | 0.05173825 | 8.01115513 | 51.26 |

首步 11m52s 包含 FLA/Triton JIT 编译与 autotune，第二步约 86s，后两步约 62s/60s；这些日志不是独立吞吐基准。纯训练累计 15m20s，包含权重导出约 20m28s。checkpoint 路径为证据根目录下 `fix/customer-config/v0-20261022-154328/checkpoint-4`。

与原始 HF 模型对比抽样参数：以下前 7 项比较完整 tensor，embedding 仅比较前 16 行；全部有限值。4 项视觉参数均有更新，4 项冻结参数均未变化。

| 参数 | 策略 | 改变元素数 / 比较元素数 | 最大绝对差 |
|---|---|---:|---:|
| `model.visual.patch_embed.proj.weight` | 训练 | 1721054 / 1769472 | 0.0001220703125 |
| `model.visual.blocks.0.norm1.weight` | 训练 | 286 / 1152 | 0.0001220703125 |
| `model.visual.blocks.0.attn.qkv.weight` | 训练 | 3301759 / 3981312 | 0.0001220703125 |
| `model.visual.blocks.26.mlp.linear_fc2.weight` | 训练 | 3191774 / 4958208 | 0.0001220703125 |
| `model.visual.merger.linear_fc1.weight` | 冻结 | 0 / 21233664 | 0.0 |
| `model.visual.merger.norm.weight` | 冻结 | 0 / 1152 | 0.0 |
| `model.language_model.layers.0.linear_attn.in_proj_qkv.weight` | 冻结 | 0 / 16777216 | 0.0 |
| `model.language_model.embed_tokens.weight` | 冻结 | 0 / 32768 | 0.0 |

本轮是原客户配置的 4 步回归，不是原默认 100 步长跑。未验证 checkpoint 恢复/继续训练、全量参数逐一比较或其他并行拓扑的完整训练。模型保持 BF16；直接 MUSA AMP 的混合 dtype 基线问题未修复。

原始证据位于仓库外 `/home/mount/sam.chen/runs/customer-qwen35-validation/20261022/`，本轮修复结果位于其 `fix/` 子目录。它们不随发行包提供。

`megatron-source-audit.json` 保存目标和调用方源码；`frozen-linear-tests.xml` 保存用例结果；`probe_autocast.log` 保存 AMP 的原始/补丁对照；`check_collective.py/.log` 保存双卡检查；`check_actual_shape.py/.log` 保存真实尺寸反向；`training-metrics.json` 保存训练指标；`compare_checkpoint.py` 和 `checkpoint-comparison.json` 保存权重更新/冻结抽查。客户原始失败在 `customer-config/` 和 `diagnostic/`，修复后的运行在 `fix/customer-config/`。


复现命令（工作区父目录执行；输出目录使用新的路径）：

```bash
TRAIN_ITERS=4 OUTPUT_DIR=/path/to/new-run \
  bash v20260826/05_qwen3.5_35b.musa.sh
```

该客户脚本位于仓库外相邻 `v20260826` checkout。本包以 editable 安装且脚本开启自动入口，补丁无需修改客户模型实现即可生效。反事实检查可使用标准 `TRAINING_MUSA_ADAPTOR_DISABLE=megatron.tensor-parallel.frozen-linear.singleton-grad-stride`；它会恢复原始行为，可能重新触发 OOM。
