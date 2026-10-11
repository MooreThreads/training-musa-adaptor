# GLM5 Next KDA CPU 回退与续算数值定位（2026-10-10）

本轮修复 MUSA 软件栈中 GLM5 Next 的 CPU 执行路径：已安装 FLA 时，CPU KDA 不再误入 Triton；模型局部 int32 top-k 索引在 CPU 上转换为 int64 后交给原 mask 构造器。原始缓存续算节点在 CPU 对照中通过。原始 MUSA 节点的数值失败仍保留，不能将 CPU 通过计入 MUSA 验收。

## 补丁及边界

1. `transformers.hub-kernels.fla-cpu-fallback`：在原 GDN 支持基础上增加 `chunk_kda`、`fused_recurrent_kda`。仅 plain CPU Tensor、最多五个核心位置参数、共享语义关键字调用捕获的上游 Torch 参考。保留原 Hub wrapper 类和实例、签名、显式 kernel 替换及错误传播。
2. `transformers.glm5-next.topk-mask.int64-indices`：索引提升从 MUSA 扩展到当前 vendor 栈的 CPU 路径，仅限 plain int32 Tensor。其余 dtype、CUDA、子类继续原路径；没有全局 scatter 修改。转换不改变 sentinel、重复索引、mask dtype/device 或 query。

KDA 的显式 scale、packed、gate、state layout、intermediate states、CP 和未知关键字继续委托原实现，不伪装为支持。GLM5 Next 额外转发的 `input_ids`、`output_router_logits` 已经源码与运行探针核对：它们是模型元数据，Hub 原路径会过滤，Torch fallback 的 kwargs 同样忽略；因此允许透传。这两项豁免不扩展为任意 kwargs 白名单。

保留已有精确版本门控，没有增加新 ID、环境变量或运行时依赖。CPU 回退使用 Torch 算法，未测吞吐；MUSA KDA 不切换为 CPU 或参考计算。

## 来源与版本核对

实际环境为 torch/torch_musa 2.7.1、Transformers 5.16.1、kernels 0.16.2，MTT S5000。Transformers commit 为 `93c8b7b485963a10800c91f55304db6be211c2bd`。

- 5.15.1 (`550d7b3834670483a4df436541272c055dc364bf`)：核对 Hub decorator，GLM5 Next 文件不存在。
- 5.16.1（上述 commit）：核对 Hub、两个 KDA Torch 函数和调用方；实际验收版本。
- 5.17.0 (`856157a2f3e9594954310df18fdccc31ffddebe9`)：核对同名函数；Hub 导入/警告逻辑有变化，未扩大运行门控。
- 既有 2026-09-28 mask 源码审计记录 GLM5 Next 在 5.16.0 仍不存在，5.16.1/5.17.0 mask 与调用方相同；本轮复核当前 mask 的 scatter_add_ 确实要求 int64。
- 本机 FLA 的 chunk/recurrent KDA 签名包含 gate、CP、变长和状态布局参数，Torch fallback 不实现这些功能，因此本轮采取共享契约白名单。

固定源码 URL、SHA256 与片段保存在相邻 `transformers-musa-report/development/20261010-recurrent-padding/source-audit/`。既有 mask 审计在本仓库 `docs/TRANSFORMERS_LOCAL_KERNEL_SOURCE_AUDIT_2026-09-28.json`。源码核对不等于多版本硬件验收。

## 验证

证据根目录为相邻报告 checkout 的 `development/20261010-recurrent-padding/`；独立检出本仓库时需另取报告目录。

| 验证 | 结果与限制 |
|---|---|
| 原始 GLM5 Next recurrent padding 节点，MUSA | failed，最大 logits 偏差约 5.47e-5；保留原失败 |
| 同节点 CPU，修复前 | FLA Triton 拒绝 CPU 指针 |
| KDA 回退后 CPU | 暴露 int32 scatter 缺口，原错误保留在中间日志 |
| 两处修复后 CPU (`cpu-complete/`) | 1 passed；CPU 对照，不计为 MUSA passed |
| 独立 CPU double 递归参考 | chunk/recurrent × 长度 1/7/65，共 6 组；输出、最终状态和 q/k/v/g/beta/initial-state 梯度通过 |
| 真实 MUSA 委托 | chunk/recurrent 输出和最终状态均与直接调用已安装 FLA 完全一致，2 组通过 |

上述六组梯度案例采用 FP32 输入。相关单元、签名和台账回归共 **495 passed**；quick-check 与 mypy（69 个源码文件）通过。

独立参考采用逐 token 状态更新，不复用上游 chunk 解法。最大输出误差约 2.58e-8，最大梯度误差约 9.76e-7。脚本为 `tests/kda_cpu_smoke.py`，完整结果见 `gradients-and-delegation.log`。运行示例：

```bash
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  MUSA_VISIBLE_DEVICES=0 python tests/kda_cpu_smoke.py
python -m pytest tests/test_transformers_fla_cpu_fallback.py \
  tests/test_transformers_model_shapes.py tests/test_patch_signatures.py tests/test_ledger.py -q
bash scripts/ci/quick-check.sh
python -m mypy src
```

## MUSA 未关闭项的定位

关闭 Torch TF32 后原节点仍失败。SDPA 与 CPU double 参考最大偏差约 3.67e-8，将其改为 MUSA 分解也没有消除模型失败。相同 KDA 输入与独立 CPU double 递归公式比较，原生 KDA 最大偏差约 1.32e-6；仅诊断时用 double 参考输出及状态替换 KDA，原节点通过。诊断位于 `kda_probe.py`、`kda-cpu-reference.json/log`；初版 MUSA double sqrt 不支持的实验失败亦保留。

这些证据将下一步聚焦到 FLA KDA 的 FP32 数值路径，但尚未证明具体子算子的根因。后续开发应固定本轮 Q/K/V/g/beta 与 initial state，分别对照 intra-chunk、状态更新和最终输出，核对 Triton dot 精度及 chunk 边界；任何替换须验证梯度、最终状态、缓存续算和实际成本。不能用全局 TF32 开关、放宽容差或把所有 KDA 改为慢速递归来直接关闭。

## Kosmos2.5 同轮排查

另在 `development/20261010-kosmos-continuation/` 复现原 FA2 续写失败。该通用测试手工前向传入从 0 开始的 position_ids，而模型 generate 路径主动删除该参数并按 padding_idx+1 生成位置编号（本例偏移为 2）。

独立小模型在 CPU eager、MUSA eager、MUSA FA2 三条路径上结果一致：偏移 0 时误差 0.19775390625；改用模型规定偏移 2 时 logits 完全一致。对照脚本和 JSON 为 `position_reference.py/json`。这是测试位置语义不一致的证据，本轮不改生产位置编号、不改上游测试，原失败继续保留。

后续进展：本轮保留的 MUSA 续算失败已由 [KDA 局部 IEEE 精度修复](TRANSFORMERS_MUSA_KDA_PRECISION_2026-10-10.md)通过原节点及独立输出/状态/梯度验收；上述历史失败日志仍保留。
