# 在 Transformers 中使用

[文档导航](../README.md) · [配置](../configuration.md) · [能力边界](../compatibility.md)

本库通过 Transformers 的模型、加载和集成调用点适配 MUSA。Trainer、PEFT、DeepSpeed
或 ms-swift 使用这些调用点时也可能受益，但仍需验证各自的完整训练路径。
基础安装和无需模型下载的检查见[快速上手](../../README.md#快速上手)。

## 激活与导入顺序

在启动训练进程前设置 `TRAINING_MUSA_ADAPTOR_AUTOLOAD=1`，继续使用原有入口。
自定义 Python 入口也可以显式提前激活：

```python
import training_musa_adaptor as tma

tma.install()
# 从这里开始导入 transformers / peft / deepspeed 并构造模型。
```

提前激活使引擎能够观察框架的导入前 Hook 和导入后属性边界。
仅导入适配器不会生效；已经导入的模块无法补跑导入前 Hook。
设备层的较晚边界只能覆盖经过核实的路径，不能保证所有 modeling-first 顺序。

## 能力按使用阶段理解

| 阶段 | 相关适配 | 应验证的行为 |
|---|---|---|
| 导入与探测 | 设备接口、本地 flash-attention 探针和 loader、可选分布式类型 | 实际加载的 provider 与异常原因，不能只看 available 标志 |
| 加载模型 | device_map、tied weight / disk index、预算内的 offload 回退、resize | 参数设备、预算、权重共享、保存与重新加载 |
| ZeRO 初始化 | 子参数分片后的父初始化、逻辑 shape、冻结参数与 buffer | 多 rank 参数值、RNG、梯度和参数更新 |
| 前反向与生成 | SDPA mask / 布局 / decode、模型 norm / 位置 / reduction / MoE / SSM 修复 | dtype、全遮蔽行、cache、dropout、重算与梯度 |
| 量化与输入 | FP8 block / tensor-scale、UE8M0、GGUF 元数据和可选 PyAV 音频路径 | 量化语义、饱和、scale、provider 错误和输入内容 |

这些能力由 `transformers`、`torch_ops`、`platform` 等 suite 共同提供。
不要用 `ONLY=transformers` 期待自动补齐设备层、Torch 或 DeepSpeed 依赖。
通常保持默认集合，只在对照测试中 DISABLE 某项补丁。

## Attention 与数值策略

继续通过 Transformers 的模型配置和公开接口选择 attention。本库只在已审查的模型、
provider 和输入条件内接入本地实现；明确请求的 Hub / FA4 路径保留其请求语义。
框架提示已选择某个实现，不代表该实现对所有 head dim、mask、dropout 或反向都适用。

`TRAINING_MUSA_ADAPTOR_ATTN_*` 是共享 Megatron attention dispatcher 的配置，
不会把所有 Transformers 模型统一切到某个 kernel。Torch SDPA 补丁则按各自 ID 和输入条件生效。
FP32 精度修复尊重明确的 Triton 精度设置；不要把提高某项精度的代价当作免费的吞吐优化。

### 镜像内 Qwen3-VL RMSNorm 与官方版本的差异

2026-11-16 核对的镜像虽然标记为 Transformers 5.16.1，但其
`Qwen3VLTextRMSNorm.forward` 增加了 `MUSA_FUSED_RMSNORM` 的提前返回，
直接调用 `torch.rms_norm`，后面的官方链式实现不可达。BF16 输入配 FP32 weight 时，
官方链式输出 FP32，该镜像路径输出 BF16，可能改变舍入、下游 dtype 与梯度/训练轨迹；
后两者的影响幅度尚未验证，不能只凭有限值检查声明等价。

adaptor 的混合 dtype 委托及按 ID 禁用会回到镜像中的原始方法，不能撤销文件内这项改写。
失败的前反向/dtype 集成用例已按用户要求移除，删除不构成精度问题已修复的证据。
具体代码、指纹、实测和覆盖缺口见
[镜像 RMSNorm 差异记录](../archive/QWEN3_VL_RMSNORM_IMAGE_DIFFERENCE_2026-11-16.md)。

## ZeRO、offload 与优化器

ZeRO 下子模块参数可能只保留分片，本库仅在指定初始化边界恢复必要的视图或收集参数，
保留原初始化和 RNG 契约。创建成功之后仍应检查 loss、梯度、optimizer 更新及新进程恢复。

普通未量化模型的自动分配已补齐嵌套 buffer 遍历与 bool 字节计数；非持久 buffer 无法在任何执行设备预算中物化时明确拒绝，见[验收与限制](../archive/TRANSFORMERS_MUSA_BUFFER_PLANNING_2026-10-12.md)。

CPU / disk offload 需要完整的 Accelerate / DeepSpeed 环境；预算内回退不应改变用户指定的
顺序放置。FusedAdam 的 Apex MUSA provider 还检查源码契约，仅通用版本号 `0.1` 不足以证明适用。
CPUAdam 需要可用的本机构建环境。完整状态与历史证据都从[台账](../PATCH_LEDGER.md)查阅。

## 验证自己的负载

先以目标 dtype 跑小模型前反向，再验证所需的 cache、重算、ZeRO / offload、并行及恢复。
在实际 worker 内查看 `tma.report()`，确认目标 ID、版本拒绝和前置条件。
保留补丁开启/禁用的独立进程对照，尤其是涉及主机计算、精度和 graph 的路径。
测试层级和记录要求见[测试与验证](../testing.md)。

## 在 MUSA 上复跑上游测试

上游测试的设备标识需显式设为 `musa`。当前 CUDA 兼容别名可能使默认选择得到
`("cuda", None, None)`，在 FP8 文件的 NVIDIA SM 条件中触发收集错误；这不代表 FP8 kernel 已执行。
多卡计数、seed 与清理应使用上游外部设备接口，已有
[规范文件](../../tests/transformers_musa_device_spec.py)提供真实 torch.musa 回调。

安装本项目后，以下命令从规范文件所在目录运行（替换两个 checkout 的绝对路径）：

```bash
cd /path/to/training-musa-adaptor/tests
PYTHONPATH=/path/to/transformers/src \
TRANSFORMERS_TEST_DEVICE=musa \
TRANSFORMERS_TEST_DEVICE_SPEC=transformers_musa_device_spec.py \
TORCH_DEVICE_BACKEND_AUTOLOAD=1 TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 \
MUSA_VISIBLE_DEVICES=0,1 \
python -m pytest /path/to/transformers/tests/quantization/finegrained_fp8/test_fp8.py \
  -q -k 'FineGrainedFP8ConfigTest or FP8LinearTest'
```

上游接口要求规范文件可由当前目录的 basename 导入。该接口不改测试断言或伪造 CUDA 能力；
CUDA-only 用例仍可能跳过，部分旧装饰器会因 CUDA 别名设备计数而错误选择用例。记录实际结果，
不要将这些情况计成 MUSA 执行通过。单进程双卡验证也不代表 TP/EP 或分布式训练验收。
