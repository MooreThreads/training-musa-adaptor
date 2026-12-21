# 诊断与排查

[文档导航](README.md) · [配置参考](configuration.md) · [兼容性说明](compatibility.md)

先确认运行训练的 Python 能找到正确的 TMA 和 MUSA 设备，再检查训练进程里的补丁状态。
如果只想验证一个真实算子，可直接跳到[新进程检查](#在新进程中检查一个真实调用点)。

## 检查安装与设备

在启动训练的环境中执行。多机任务需要核对每个节点。

```bash
python3 -m pip --version
python3 -m pip show training-musa-adaptor torch torch-musa torchada
python3 -c 'import torch; print(torch.musa.is_available(), torch.musa.device_count())'
```

在配套的 TrainingSuite 镜像中，只需 `import torch`，PyTorch 会自动加载 MUSA 后端。
检查 `pip show` 的版本和安装路径。正常情况下，最后一条命令输出 `True` 和可见设备数。如果导入报错，先检查驱动、PyTorch 和
`torch_musa` 的配套版本。设备兼容层要求 `torchada >= 0.1.112`，缺失或版本过低会触发
`MusaUnavailable`。请保留原始异常，尤其是扩展加载或动态库报错。

| 现象 | 检查方法 |
|---|---|
| Python 能导入 TMA，训练却不自动激活 | 确认框架的 CLI 和 worker 使用同一个 Python。只设置 `PYTHONPATH` 不会安装 `.pth` 和 PyTorch 自动入口。开发环境请按[贡献指南](../CONTRIBUTING.md#开发环境)安装 |
| 设备数或编号不符合预期 | 在新进程启动前检查 `CUDA_VISIBLE_DEVICES` 和 `MUSA_VISIBLE_DEVICES`。后者优先，空串也算显式设置。见[变量映射](configuration.md#cuda-与-nccl-环境变量映射) |
| 只运行 Transformers、Megatron-Core 或 DeepSpeed 时没有补丁 | 这些导入不会单独触发默认的框架检测。将 `TRAINING_MUSA_ADAPTOR_AUTOLOAD=1` 传给启动命令，并检查 PyTorch 自身的 `TORCH_DEVICE_BACKEND_AUTOLOAD` 未设为 `0` |
| 改了配置没有生效 | 检查下方 `config` 输出中的 `sources`、`notes` 和配置路径。配置冻结后需重启所有 worker |

## 查看配置与补丁状态

```bash
python3 -m training_musa_adaptor list --suites    # 套件和补丁数
python3 -m training_musa_adaptor list             # 补丁 ID、类型和目标
python3 -m training_musa_adaptor list --suite ms_swift
python3 -m training_musa_adaptor config           # 有效配置和来源
python3 -m training_musa_adaptor report --json    # 当前命令行进程的报告
```

**命令行无法读取另一个进程的状态。** 要确认训练中是否生效，请在实际 worker 里、相关模块导入后查询。
以下代码只读取当前进程已加载的模块，不会触发安装或改变导入顺序。仅在排查时使用，正常训练无需添加。
可以把 `patch_id` 改成 `list` 中的其他 ID。

```python
import sys

patch_id = "transformers.qwen3-vl.text-rms-norm.fused-torch"
tma = sys.modules.get("training_musa_adaptor")
if tma is None:
    print("TMA module not loaded")
else:
    print(sys.executable, tma.__version__, tma.__file__)
    report = tma.report()
    print("detected framework:", report["detected_framework"])
    print("startup errors:", report.get("bootstrap_errors", []))
    row = next((p for p in report["patches"] if p["id"] == patch_id), None)
    print(row if row else "patch not registered in this process")
```

`.pth` 也可能加载 TMA 模块，仅凭模块存在无法判断补丁是否启用。
`detected_framework` 只记录通过框架检测触发的激活。强制或显式安装时，该字段可能为空。
若找不到对应行，检查安装版本、补丁 ID 和激活方式。若有记录，先读 `status` 和 `detail`。

| 状态 | 含义与下一步 |
|---|---|
| `pending` | 仍在等待目标模块。未使用的框架可以一直处于此状态 |
| `skipped` | 按 `detail` 检查配置、版本门控、前置补丁、工厂拒绝或错过的导入时机（`phase_missed`） |
| `applied` | 已绑定目标或执行 Hook。算子仍按输入选择实现。共享 attention 分派器的最近一次选择可查 `report.get("last_attention_dispatch")` |
| `failed` | 应用或撤销出错。结合异常链、`bootstrap_errors` 和 `cleanup_pending` 排查 |
| `reverted` | 已撤销该补丁。查阅 `restart_required` 和[撤销限制](design.md#所有权失败与撤销)，对照实验使用新进程 |

## 在新进程中检查一个真实调用点

以下示例需要一张可用的 MUSA GPU 和包含 `Qwen3VLTextRMSNorm` 的 Transformers
（[该补丁](../src/training_musa_adaptor/patches/transformers/rms_norm.py)要求 `>=4.57`）。
无需 Megatron 或模型权重。这里单独使用 Transformers，因此只对本次命令强制激活 TMA。

```bash
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 python3 - <<'PY'
import torch
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRMSNorm

assert torch.musa.is_available(), "请检查 MUSA 运行时和可见设备"

norm = Qwen3VLTextRMSNorm(128).to(device="musa", dtype=torch.bfloat16)
x = torch.randn(2, 8, 128, device="musa", dtype=torch.bfloat16, requires_grad=True)
y = norm(x)
y.float().square().mean().backward()
assert torch.isfinite(y).all().item()
assert torch.isfinite(x.grad).all().item()
assert torch.isfinite(norm.weight.grad).all().item()
print("MUSA RMSNorm forward/backward OK")
PY
```

看到 `MUSA RMSNorm forward/backward OK` 表示 BF16 前向输出、输入梯度和权重梯度均为有限值。
原始实现也可能产生有限值。要确认实际绑定，可把上一节的诊断片段放在此进程的模型导入之后，
或在 TMA 源码根目录运行[自动激活、关闭和按 ID 禁用测试](../tests/integration/test_rms_norm_musa.py)。

```bash
python3 -m pytest -q tests/integration/test_rms_norm_musa.py
```

检查用例实际通过，跳过表示未验证。以上检查都没有比较数值误差。涉及混合精度时请查看[镜像差异与覆盖缺口](testing.md#qwen3-vl-rmsnorm-镜像差异与覆盖缺口)。

## 缩小问题范围

在新进程中复用相同输入和启动命令，只改变一项配置。优先用
`TRAINING_MUSA_ADAPTOR_DISABLE=<补丁 ID>` 排除可疑补丁，保留设备层等其他适配。
如果配置中 `only` 非空，请先检查[选择规则](configuration.md#按-suite-或-id-选择)。
`TRAINING_MUSA_ADAPTOR_AUTOLOAD=0` 会同时关闭启动映射和自动激活，代码中的显式安装仍可生效。

反馈问题时请附上最小复现、原始异常、包版本与导入路径、设备型号、输入形状与 dtype、并行配置和相关补丁记录。
多卡问题请保留各 rank 最早的异常，分享前移除凭据、私人路径和样本内容。
