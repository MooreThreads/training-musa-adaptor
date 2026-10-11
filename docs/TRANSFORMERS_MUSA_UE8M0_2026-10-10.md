# UE8M0 尺度转换适配（2026-10-10）

当前 torch 2.7.1 vendor build 已暴露 `torch.float8_e8m0fnu`，CPU 转换可用，MUSA 可持有这一 dtype 的存储；失败点是 MuDNN 类型映射没有 UE8M0，数值转换报 `SetMUTensorDType Unsupported tensor dtype`。本轮通过三个局部小算子修复尺度编码、解码和 FP32 原地复制，四项原始 DeepGEMM 数据准备测试通过。

这四项测试模拟 SM100 能力和 DeepGEMM 核调用，只能验收真实张量的转换/打包准备与分派契约；不代表 CUDA DeepGEMM 或 FP4 计算核已在 MUSA 上可用。

## 实现与边界

| ID | 修复 |
|---|---|
| torch.ops.ue8m0.to-cpu-conversion | 对 dtype-only `Tensor.to(UE8M0)`，捕获原方法在 CPU 执行编码，传回 uint8 payload 后恢复真实 UE8M0 view |
| torch.ops.ue8m0.float-cpu-conversion | 将 UE8M0 raw bytes 放到 CPU，使用原 `Tensor.float` 解码，再返回原 MUSA 设备 |
| torch.ops.ue8m0.copy-fp32-conversion | 对 UE8M0 source→FP32 destination，先数值解码，再调用捕获的 copy_ 保留原地语义 |

共同限定 plain dense Tensor/Parameter、requires_grad=False、MUSA 和 eager。版本门控为 torch ==2.7.1 / torch_musa ==2.7.1；如果本构建没有 UE8M0 dtype，工厂拒绝应用。三个 ID 均可独立 ONLY 启用，不读取兄弟补丁状态或隐式启用前置。

- to 只处理同步 dtype-only 重载；设备/other-Tensor 重载、异步、梯度、子类、其它 dtype 与非法参数继续原生解析。普通非 UE8M0 请求有提前委托分支。
- float 保留 keyword-only memory_format 声明与布局处理。
- copy_ 只处理不同存储、同步、无梯度、MUSA UE8M0→MUSA FP32；别名/重叠和其它路径委托原方法。最终数值复制仍由原 copy_ 处理，保留广播、错误、目标对象、存储与版本计数。
- 不手写近似 log2 编码，直接保留 CPU 原生舍入和特殊值语义；真实 UE8M0 dtype 没有被改成其它类型。
- 主机传输会同步并分配临时字节/FP32 缓冲区；本轮验证尺度准备，不支持该回退的 graph capture，也没有训练吞吐基准。梯度路径未实现，继续委托原生并保留其失败。

## 来源与版本审计

实际设备 MTT S5000，torch/torch_musa 2.7.1。目标 HF 测试为 5.16.1，commit `93c8b7b485963a10800c91f55304db6be211c2bd`。

PyTorch 2.6.0/2.7.1/2.8.0 的 native_functions.yaml 核对 to.dtype/to.device/to.other/copy_ 声明；python_variable_methods.cpp 核对 float 的 keyword-only MemoryFormat。固定 commits 分别为 `1eba9b3aa3c43f86f4a2c807ac8e12c4a7767340`、`e2d141dbde55c2a4370fac5165b0561b6af4798b`、`ba56102387ef21a3b04b357e5b183d48f0afefc7`。源码 API 核对不等于这些版本均支持该 vendor dtype，运行范围保持当前栈。

vendor Utils.cpp 的 SetMUTensorDType 在以下版本均无 UE8M0 映射：

| tag | commit |
|---|---|
| kuae-release-v2.1.4 | 84708cc8fc1274df8a3cdbf0bc21ea9bd517f81e |
| kuae-release-v2.1.5 | d212062722ce0296690d69339f2e7e11ae5d1a55 |
| kuae-release-v2.1.6-rc1 | 1569808b657caa95b9c109df88a6a9dac2cba461 |

来源、文件 SHA256 与提取片段见相邻报告 `development/20261010-ue8m0/source-audit/`。tag 已解析为 commit，未将 annotated-tag 对象当作 commit。

## 验证与复现

证据在相邻 `transformers-musa-report/development/20261010-ue8m0/`；独立检出本仓库需另取报告。

- `probe.log`：证明 CPU 真正支持转换及 MUSA 全部 256 种 raw byte 存储。
- `probe-original.log`：诊断编码后 3 passed / 1 failed；保留解码缺口。
- `current/`：编码与 float 修复后暴露 copy_ 缺口；原失败保留。
- `with-copy/`、最终 `final-checked/`：四项原始 DeepGEMM 准备节点 passed、0 skipped。最终冻结源码与结果以 final-checked 为准。
- `real-device-final.log` / `tests/ue8m0_smoke.py`：边界值（零、负数、非有限值和极值）编码逐字节等于 CPU 原生；转置与 channels-last 布局；256 种字节的解码及 FP32 copy_；解析参考 `2**(byte-127)` 与 NaN；RNG 不变；广播/非连续目标的 copy_ 身份、存储、版本计数及无效广播拒绝。
- `independent.json`：三个 ONLY 新进程均通过，实际 applied 仅包含所选 ID。
- `unit-final.log`：单元、签名与台账共 484 passed；特殊路径委托/捕获拒绝均覆盖。格式检查通过；mypy 检查 71 个源码文件通过，见 quality-final.log / mypy-final.log。final-evidence.json 保存逐字节源码一致性与本轮结果。

```bash
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  MUSA_VISIBLE_DEVICES=0 python tests/ue8m0_smoke.py
python -m pytest tests/test_ue8m0.py tests/test_patch_signatures.py tests/test_ledger.py -q
bash scripts/ci/quick-check.sh
python -m mypy src
```

当前没有覆盖/提供一般 UE8M0 算术、所有 dtype/device 重载、梯度、异步传输、同 dtype clone/copy 或量化训练能力。后续如需扩展，应逐项验证原生契约，不能将一种成功转换推广成完整 FP8/FP4 支持。

## 同轮其余清单复验

`development/20261010-network-retest/current/` 的八项此前网络限流 pipeline 节点全部通过：三项 Bloom 生成、三项语音识别（含 Whisper tiny FP16）、两项零样本图像分类。这是现有适配与当前环境下的原始复验，不归功于 UE8M0 补丁。

`AutoHfExporterTest::test_from_config_dispatches_dynamo` 仍失败：上游 DynamoExporter 要求 torch>=2.11.0，当前为 2.7.1。该测试只构造 exporter，并未实际执行 torch.compile，仍保留为 active 的版本依赖缺口，不因名称含 Dynamo 而计入 deferred_compile；没有移除上游版本检查。
