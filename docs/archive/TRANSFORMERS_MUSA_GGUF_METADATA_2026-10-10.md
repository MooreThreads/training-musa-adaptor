# GGUF 真实版本元数据修复（2026-10-10）

新增 `transformers.gguf.distribution-version`。当前 GGUF 0.19.0 已安装，发行记录包含真实导入文件，但 packages_distributions 映射没有 gguf，模块又没有 __version__。HF 因而返回 `(True, "N/A")`，在 is_gguf_available 的版本比较中抛 InvalidVersion，阻断加载与整个测试文件收集。

## 修复契约

目标为 `transformers.utils.import_utils:_is_package_available`，保留 pkg_name、return_version=False 的实际声明和原返回结构。

先调用原探针。仅当名称为 gguf、请求版本、原结果为 `(True, "N/A")` 时，查找已安装 gguf 发行记录；只有其文件列表中的某个路径与 import spec.origin 解析后完全一致，才返回真实 distribution.version。

其它包、已有有效版本、没有发行记录、namespace/同名遮蔽模块、无法确认来源的情况均保留原结果。只捕获 PackageNotFoundError；真实导入和元数据错误继续传播。不伪造版本、不注入全局包名映射、不新增 skip。

门控精确限定 Transformers 5.16.1、gguf 0.19.0、torch_musa 2.7.1。该补丁修复包发现，不提供任何新量化计算核，也不绕过 GGUF 最低版本判断。

## 源码核对

| HF 版本 | commit | 结果 |
|---|---|---|
| 5.15.1 | 550d7b3834670483a4df436541272c055dc364bf | 两个目标探针与 5.16.1 AST 相同 |
| 5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd | 本轮实际版本 |
| 5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 | 通用包探针已变化，GGUF 消费者相同；未扩大门控 |

固定 URL、SHA256、代码片段与目标对比保存在相邻报告 `development/20261010-gguf-metadata/source-audit.json`、`target-comparison.json`。本机发行文件列表共 46 项，其中 gguf/__init__.py 与实际导入路径匹配；版本来自 importlib.metadata，非推测或常量替代。

## 验证与边界

证据根目录：相邻 `transformers-musa-report/development/20261010-gguf-metadata/`，独立检出本仓库需另取报告。

- `collect-fixed.log`：原 GGUF 测试文件收集 65 项，0 收集错误。**没有因此将整个文件记为运行通过。**
- `final/`：冻结源码执行原始 GgufModelTests 的 test_deci_config_mapping、test_deci_architecture_mapping，2 passed / 0 skipped；源码与当前工作区逐字节一致，见 final-evidence.json。早期错误类名的验证失败日志也保留。
- `tests/gguf_metadata_smoke.py` / `local-load-final.log`：真实包版本为 0.19.0；最低版本 999.0.0 被正确拒绝；创建本地小型 GGUF，使用真实 HF loader 读取配置和一个 F32 embedding tensor，并与原数组逐值精确比较。该文件用于局部读取验收，不是完整模型生成验收。
- 13 项专属单元回归覆盖来源匹配、同名遮蔽、namespace、记录缺失、有效版本透传、元数据异常和版本门控。
- `contracts.log`：相关单元、实际参数声明和台账共 490 passed；quality.log 与 mypy.log 通过，后者检查 72 个源码文件。

```bash
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  python tests/gguf_metadata_smoke.py
python -m pytest tests/test_gguf_metadata.py tests/test_patch_signatures.py tests/test_ledger.py -q
```

上游 availability 函数自身使用缓存；修改安装/导入环境后的重新探测应在新进程进行。本轮没有运行 GGUF 文件内全部大型模型、下载所有权重或验证其生成质量，不能据元数据与小文件成功作广泛能力声明。

## 同轮 Mamba2 与 FP8 复核

Mamba2 原快慢对比测试仍调用 cuda_kernels_forward 和 torch_forward；当前上游类只提供统一 forward。关闭 adaptor 与 Torch backend 自动入口的独立进程也确认两个旧方法都不存在，见 `development/20261010-mamba2-interface-audit/no-adaptor.log`。这不是本轮补丁删除的方法；不能把两个旧名都映射为同一个 forward 来假装快慢路径对比通过。后续应使用当前 kernelized 接口重写上游对比，并证明两条实现实际不同。

FP8 原文件当前可收集 26 项；见 `development/20261010-quant-collection/collect.log`。后续六项轻量执行在 `development/20261010-fp8-after-collection/current/`，结果为 2 passed / 3 failed / 1 上游 skip：配置往返通过，两个 Linear 用例缺少匹配的 finegrained-fp8 Hub kernel；多设备禁用 DeepGEMM 辅助函数只统计 param.device.type=="cuda"，实际 MUSA 张量不在其范围，断言失败；单设备 CUDA 专用测试被上游条件跳过。不能将其记为 FP8 文件全部通过，也未修改 skip/预期来掩盖结果。

FP8 后续的[内核语义与开发指导](TRANSFORMERS_MUSA_FP8_KERNEL_ASSESSMENT_2026-10-10.md)给出正确激活量化参考、反向边界及已撤回候选的原因；原 FP8Linear 失败仍未关闭。
