# Qwen VisionPatchEmbed GEMM 开发与定向验证（2026-10-29）

本记录对应[开发计划](MS_SWIFT_ADAPTED_OPTIMIZATION_MIGRATION_2026-10-29.md)第 1 项。
逐 ID 状态见[补丁台账](../PATCH_LEDGER.md)。这是单算子和 tiny ViT 的阶段性证据，
完整 ms-swift 长程训练、视频/大模型分布式性能及版本范围最终验收尚未完成；tiny
full SFT、LoRA 负路径和单卡 checkpoint round-trip 已有独立证据，见入口记录。

## 实现与回归

四个目标均为 Transformers 的 `Qwen*VisionPatchEmbed.forward`，模型分别为
Qwen3-VL、Qwen3-VL-MoE、Qwen3.5、Qwen3.5-MoE。

旧工作区实现直接调用 `F.linear`，绕过 `self.proj(...)`。真实 MUSA 回归复现：
Conv3d 的 pre/post/full-backward hook 预期各调用一次，旧实现实际调用列表为空。
修复后保留原 forward，由局部 `TorchFunctionMode` 拦截该 `proj` 的单窗口 Conv3d；
不替换实例、参数或模块全局变量。拦截点位于模块 pre-hook 之后，再次检查实际输入与参数。
GEMM 异常直接传播，退出局部 mode 后不留全局改写。

新增精度约束：FP32 下 Conv3d 和 GEMM 的 TF32 开关必须一致，否则保留原运算。
本环境 `mudnn.allow_tf32=True`、`musa.matmul.allow_tf32=False` 为初始值；最初 hook
回归的 FP32 数值比较因此失败（最大绝对差约 7.85e-4）。没有扩大 FP32 容差：
严格数值测试显式关闭两者 TF32，同时独立验证默认开关不一致时原路径不变。
BF16/FP16 路径不受该 FP32 限制。生产补丁不修改用户精度开关。

## 源码核对与范围缺口

参考 checkout 缓存为 `/tmp/vision-rope-20261029/upstream`。每个 tag 均核对
`src/transformers/models/{qwen3_vl,qwen3_vl_moe,qwen3_5,qwen3_5_moe}/modeling_*.py`
内的 PatchEmbed 构造、forward，以及 VisionModel 中的构造和调用点。

| tag | 固定 commit | 核对结果 |
|---|---|---|
| v5.15.1 | `550d7b3834670483a4df436541272c055dc364bf` | 四类均为相同的单窗口 Conv3d 与 `view → proj → view` |
| v5.16.0 | `93d1bcfbd2af5798e2f66bf7955e31a537902b64` | 同上；Qwen3.5 caller 行号变化，调用契约相同 |
| v5.16.1 | `93c8b7b485963a10800c91f55304db6be211c2bd` | 同上；本轮设备运行版本 |
| v5.17.0 | `856157a2f3e9594954310df18fdccc31ffddebe9` | PatchEmbed 与直接调用契约仍相同 |

例如 v5.16.1 的 Qwen3-VL 构造与调用在参考文件第 620、705 行，Qwen3.5 在
1024、1096 行。可从
[固定提交源码](https://github.com/huggingface/transformers/tree/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/models)
定位各模型文件。本轮没有生产用 SHA 匹配。

当前工作区 gate 仍为 Transformers `>=5.16.0,<5.17`、torch_musa `>=2.9.0,<2.9.1`。
5.16.0/5.16.1/5.17.0 的四类目标和调用契约已核对一致，但尚未形成稳定版变体和
预发布边界证据；这不是对更早发布线或后续 5.18 的支持声明。尚需核对更早发布线、相关中间 release，以及
Torch/MUSA 相邻版本的 Conv3d/linear、mode 和精度控制实现，再决定扩展范围或拆分变体。
门控单元测试只证明当前声明的选择行为，不关闭此项审计缺口。

## 环境

- Python 3.12；Torch 2.9.0.post1；torch_musa 2.9.0.post1；Transformers 5.16.1。
- 发行包位于 `/usr/local/lib/python3.12/site-packages`，适配器使用本 checkout 的 `src`。
- `/home/pytorch` revision：`0fabc3ba44823f257e70ce397d989c8de5e362c1`。
- `/home/torch_musa` revision：`f021653db4af6c6b4e3e4fcdecbc5f9f50e69f5b`。
- 单卡 MTT S5000 80 GiB，驱动 `3.3.5-server`；启动时 8 卡均空闲。
- ms-swift 4.5.3、mcore-bridge 1.6.5、Accelerate 1.12.0 已安装，但本轮没有据此宣称
  这些训练入口通过验收。

## 验证命令与覆盖

~~~bash
TMA_RUN_INTEGRATION=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  python3 -m pytest tests/test_qwen_vl_patch_embed.py tests/test_patch_signatures.py \
  -q --disable-warnings
~~~

硬件子进程只安装本组四个补丁，不启用其他补丁来掩盖结果。已通过：

- 四类真实 PatchEmbed 的模块 pre/post/full-backward hook 及输入、weight、bias 梯度；
- FP32/FP16/BF16、单/多 patch、temporal size 1/2、无 bias、BF16 autocast；
- 对独立 CPU FP64 Conv3d reference 的前向和所有梯度，确认每个可加速用例确实调用 GEMM；
- 非 contiguous 输入、pre-hook 改变窗口、FP32 精度策略不一致保留原运算；
- 人工注入 GEMM 异常保持同一异常对象、不重试；
- 四类 depth=2、hidden_size=32 tiny ViT，混合 grid `[(1,4,4),(2,2,2)]`，BF16，eager
  attention；比较所有输出、输入/参数梯度及一次 SGD 更新；state dict 严格往返；
- 实际签名（`follow_wrapped=False`）、重复 install/uninstall；门控、第三方后写所有权。

最初 142 项回归退出码 0。新增门控用例后的 152 项中，151 通过、1 个测试预期错误：
引擎按既有协议把元数据缺失交由 factory 决定，测试曾误以为引擎直接拒绝。
已改为验证本补丁真实 factory 返回 None、目标未改写；这与放宽版本或跳过测试无关。
修正后定向运行 `pytest tests/test_qwen_vl_patch_embed.py -q --disable-warnings -k gates`：
10 通过、5 未选择，退出码 0。本次没有重复运行已通过且未改动的硬件与签名用例。

## 固定输入基准

~~~bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRAINING_MUSA_ADAPTOR_AUTOLOAD=0 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  python3 tests/qwen_vl_patch_embed_smoke.py --benchmark
~~~

退出码 0。BF16、256 patches、输入维 1536（3×2×16×16）、输出维 1024；输入和所有参数
需要梯度。固定 seed `20261029`，每路径 warmup 5 次、重复 20 次，前向与反向分别同步，
统计 wall time 中位数，包含局部 mode 的 Python 开销。没有 torch.compile 或分布式通信。

| 路径 | 前向 ms | 反向 ms | 总计 ms | 峰值 allocated bytes |
|---|---:|---:|---:|---:|
| 原 Conv3d | 0.311 | 2.128 | 2.448 | 13,371,392 |
| 局部 GEMM | 0.301 | 0.244 | 0.558 | 8,916,992 |

此输入下前反向总计约 4.38×，反向约 8.73×；不能推广为完整训练吞吐提升，也不能复用旧
ms-swift-adapted 的约 50× 数字。本基准不含 graph capture、数据加载、完整 ViT 或训练步骤。

## 尚未关闭的验收

版本范围推导及跨版本真实安装测试；ms-swift 真实 SFT 视频负载及完整 iteration 对照；
DDP/ZeRO hook 与参数分片实测；checkpoint 重算及新进程 optimizer/RNG 恢复；设备子类与
全部非法参数等价性。以上均没有登记为完成。其余五组性能 patch 仍须独立开发和验证。

## 当前 Swift 入口的第三方 forward 保留（2026-10-30）

真实 ms-swift 4.5.3 训练发现，该安装版本在 Torch 2.9 已用 `swift.model.utils`
的 forward 全局替换 Conv3d 为 GEMM。禁用本包 PatchEmbed ID 后仍执行 linear，
不能将这一调用误归因于本包。preflight 现保留非 `torch.nn.modules.conv` 所有的
projection forward，不进入局部拦截；未撤销或修改上游实现。

`test_qwen_vl_patch_embed.py` 相关真实/单元回归 16 passed（退出码 0），包含四类
HF PatchEmbed/ViT 与第三方所有权。当前 Swift 单卡图像 SFT 的两步视觉梯度/更新和
启用禁用参数对照通过，但该入口使用的是 Swift 已有 GEMM；不作为本包 GEMM 的新增
性能收益。详细范围见[实际入口记录](MS_SWIFT_TINY_SFT_2026-10-30.md)。
