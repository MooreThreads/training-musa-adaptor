# MiMoV2Flash 不等宽 attention 与本地 FA3（2026-10-10）

## 根因与实现

MiMo 原始续写节点首先因模型只列 FA4、当前包不可用而失败。独立诊断将后端设置
为本地 FA3 后，又在输出投影处失败：测试配置 Q/K head width=8，V width=16。
HF 的公共 FlashAttention 接口始终将 V pad 到 Q/K 宽度；当 V 更宽时，这个负
padding 实际裁掉有效通道，返回宽度 8，不能输入要求宽度 16 的输出投影。

独立模块 `patches/transformers/mimo_flash_attention.py` 包含两个普通 AttrPatch：

| ID | 作用 |
| --- | --- |
| `transformers.flash-attention.wide-value-head` | 包装 HF flash_attention_forward；V 更宽时给 Q/K 补零到 V 宽度，保留补零前的默认或显式缩放，交给原函数继续处理 |
| `transformers.mimo-v2-flash.local-fa3-compatibility` | 在核实的 MUSA provider 上，将本地 FA3 放在新的 MiMo 兼容列表首位；显式 FA4 仍保留 |

通道修复不裁剪 V，不修改 KV cache、mask、sink、窗口、dropout、其余 kwargs、dtype
或后端选择。Q/K 补零不改变其点积，显式保留旧 scale 避免默认缩放随宽度改变。
非 MUSA、非普通 tensor、非四维、空或不匹配输入、等宽或较窄 V 均委托原函数。
函数声明保持上游参数顺序、默认值及 **kwargs；不在 kernel 异常后换实现重试。

策略补丁只接受原始精确列表 [flash_attention_4]，返回新列表而不修改原对象；
原生 HF 仍负责自动纠正、验证和错误。静态源码必须确认本地 FA3 使用 MATE 并转发
learnable sink；未知来源、CPU/CUDA 进程不应用。没有把显式 FA4 请求伪装为 FA3。

默认全套适配是验收配置。只选择路由 ID 不会自动启用宽 V 修复或此前独立的
`mate.attention.learnable-sink-gradient`；裁剪 ONLY 时必须保留需要的设备兼容及
计算补丁。MATE 梯度能力与限制见 [sink 记录](MATE_SINK_GRADIENT_2026-10-10.md)。

## 源码和版本

通道补丁门控 HF 5.16.1、torch/torch_musa 2.7.1；路由另要求 mate 0.2.6、
flash-attn-3 0.2.6+musa。仅当前组合完成设备验收，没有扩大相邻版本支持声明。

读取 HF v5.15.1/v5.16.0/v5.16.1/v5.17.0：MiMo attention 构造、forward 和
FA4-only 列表相同；公共 flash_attention_forward 四版亦相同，目标 SHA256：
`31f5a84899fb8c9cf8f42236d928ac0a7013b6bcd36c357bd3d022e9790a66fa`。
固定 tag/commit/路径及目标哈希在 source-audit.json、flash-forward-audit.json。
本地 FA3 0.2.5/0.2.6 源码依据沿用上一轮 provider 审计，见
[三模型接入记录](TRANSFORMERS_MUSA_LOCAL_FA3_MODELS_2026-10-10.md)。

## 验收

环境：MTT S5000、上述版本、BF16。相邻报告 checkout 的证据目录：
`transformers-musa-report/development/20261010-mimo-fa3/`。

- `isolated-module/`：正式模块注册下原始
  MiMoV2FlashModelTest.test_flash_attention_2_continue_generate_with_position_ids
  **1 passed**，上游断言不变，保留冻结源码、应用事件及 JUnit。
- `wide-gradients-fixed.log`：独立 CPU double 数学参考检查三组：QK8/V16 默认 scale；
  QK8/V32 显式 scale=0.37、窗口3、sink；QK192/V128 窗口3、sink。验证所有 V 通道、
  输出 shape、Q/K/V/sink 梯度及 RNG 不变。最后一组走较窄 V 原路径，兼作回归。
  使用 BF16 参考尺度上两个 epsilon 的误差预算，不修改上游断言。
- `training-isolated.log` / `training.json`：正式模块、无手工策略改写；小型未量化
  MiMo 在 QK8/V16+窗口64、QK8/V16+窗口3、QK192/V128+窗口3 三配置下，全部通过
  同权重 CPU double eager 的有效 token logits、loss、所有参数梯度和 AdamW 更新。
  padding 标签按 ignore_index=-100 处理；sink 参数真实更新。有效 logits 最大误差
  为 0.001840/0.001840/0.002705；loss 差异均小于 0.0001。
- `unit-isolated.log`：78 passed / 3 deselected，覆盖调用签名、CPU/异常透传、精确
  门控、provider 来源拒绝、原策略不变，以及既有 FA2/三模型策略回归。三个无关的
  既有 real_ FA2 重型用例未重复执行，不计为本轮通过。

大 QK/V 配置仍采用小型 hidden_size 与专家规模，不等于真实完整 MiMo 权重验收。
本轮设备数值检查为 BF16；补零包装保留 FP16/FP32 的原 dtype/转换策略，不宣称
所有 provider 的这些精度、非零 dropout、CP、paged graph、高阶梯度都已支持。
新增两次 Q/K padding 分配；未进行吞吐基准。原生 TileLang 的静态竞争分析警告保留，
未关闭检查；数值通过不能证明所有厂商 kernel 都无竞争。

## 工作区并发与证据区分

本轮共享 local_flash_attention.py 两次被其他操作替换，先移除了上一轮策略工厂，
随后恢复旧策略却移除了本轮实现。中间 NameError、收集错误以及缺实现的单元失败
保留在早期日志中，不能计为正确版本的验收结果。最终迁入独立模块，不覆盖已恢复
的三模型策略；保持已有暂存区内容，并修正本轮测试的模块引用与注册预期。

probe.py/training_diagnostic.py 使用手工指定策略，只是诊断；最终判断使用
isolated-module 和 training-isolated 的正式注册证据。baseline-after-wide-fix
捕获的是并发替换期间仍选择 FA4 的快照，不混同为最终状态。

```bash
# adaptor 根目录
MUSA_VISIBLE_DEVICES=3 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  PYTHONPATH=src python tests/flash_wide_value_smoke.py
PYTHONPATH=src python -m pytest tests/test_flash_wide_value.py -q
```

目标仍未全部完成。此轮关闭 MiMo 的一个原始续写失败，并修复共享接口的宽 V
通道丢失；不将该结果推广为所有 FA4 功能或整套 Transformers 已兼容。

收尾：370 项台账检查通过，quick-check、diff 检查通过，mypy 69 个源文件通过。
最终模块与 isolated-module 冻结副本字节一致，运行事件确认两个 ID 均 applied；
见 final-evidence.json。全量跨快照观察为 890 passed / 90 failed / 39 not-observed /
3 skipped，不是当前源码的一次全量验收。本轮未 commit/push，原有暂存区保持不变。


## 提交前测试一致性修复

2026-10-10 对齐独立模块后的测试引用与三模型/MiMo 策略边界；wide-value 包装的
`**kwargs` 与 HF 5.16.1 原函数一致，补入逐项签名审计，同时增加全部参数顺序、
默认值的 AST 快照，以及缺参/重复传参在调用后端前拒绝的回归。保留精确集合检查，
未放宽数值容差或生产版本门控。

```bash
python3 -m pytest -q tests/test_flash_wide_value.py tests/test_local_fa3_models.py \
  tests/test_patch_signatures.py tests/test_transformers_dtensor.py \
  tests/test_flash_attention_probes.py tests/test_ledger.py tests/test_activation.py
```

当前工作区结果：535 passed，退出码 0。按用户要求未重跑全量测试；本轮没有修改
计算实现或重复设备性能验收，上述设备记录仍按其原始时间与范围解释。
