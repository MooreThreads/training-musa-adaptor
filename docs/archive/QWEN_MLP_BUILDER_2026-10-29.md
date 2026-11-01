# Qwen HF fallback dense MLP builder 兼容修复（2026-10-29）

Patch ID：`mcore_bridge.qwen35.dense-mlp-builder`；suite：`mcore_bridge`。
这是[迁移计划](MS_SWIFT_ADAPTED_OPTIMIZATION_MIGRATION_2026-10-29.md)的真实调用链
验证中发现的前置兼容缺口，不是新增 attention 内核。

## 问题与实现

`USE_MCORE_GDN=False` 的 Qwen3.5 dense loader 在实际构造层规格时执行：

~~~python
layer_spec.submodules.mlp.submodules.linear_fc1 = TEColumnParallelLinear
~~~

Core 0.18 起该 dense MLP 已是 `partial(MLP.as_mlp_submodule, submodules=...)`，因此
在进入 attention 前报 `AttributeError: 'functools.partial' object has no attribute 'submodules'`。
这个替换仍有必要：上游已设置独立 pre-MLP RMSNorm，fc1 应为不再附带 norm 的投影。

补丁保留原方法的全部构造逻辑、deepcopy、参数默认值/注解及 pipeline 切分，只将这一处
赋值通过闭包 helper 定位到实际 builder 的 `MLPSubmodules`。不复制上游方法正文、不写
上游 globals、不替换 builder 或其其他 kwargs；未知 partial 保持原拒绝行为，旧式
ModuleSpec 保持原属性赋值。没有新增 kernel、设备 copy、运行时环境变量或调度层。
工厂在非 MUSA、发行元数据缺失、签名变化、anchor 缺失/不唯一时主动拒绝。

## 版本边界与证据

门控为 `mcore-bridge >=1.0,<1.7`、`megatron-core >=0.18,<0.20`。

- Bridge v1.0.0 是所查询上游 tag 列表中最早发行；到 v1.6.5 的所有 26 个 tag 都保留
  此赋值及 `get_transformer_layer_spec(self, vp_stage: Optional[int] = None)`。
  每个 tag 的 `src/mcore_bridge/model/register.py` 均按
  `self.get_transformer_layer_spec(vp_stage=vp_stage)` 调用，目标文件为
  `src/mcore_bridge/model/gpts/qwen3_next.py`。v1.0 以前没有记为已核实。
- Core `core_v0.17.0` / `9539a12e1b04a68423f57b3eb41d6125161dca24`（package_info
  为 0.17.0rc0）仍是旧式 ModuleSpec，排除；`core_v0.18.0` /
  `ba7b5ebce12af60627a80985792a1449ce45f46c` 首个已核对发布线具有 callable MLP
  builder，纳入；`core_v0.19.0` / `5be9626709af2722333bf54797c954c09edeada3`
  （package_info 为 0.19.1）仍满足此契约。本机 0.19.2 的生产者和消费者也已核对。
  对照文件是 `megatron/core/models/gpt/gpt_layer_specs.py` 和
  `megatron/core/transformer/transformer_layer.py`：builder 接受 `submodules`，
  TransformerLayer 按 callable 协议调用它。接口引入提交为
  `5e315141658ddcf3de790ff242d865bcce50cb88`。
- `<1.7` 和 `<0.20` 是尚未核对未来发布线的保守边界，不是已证实的破坏点。
  包内未知 vendor 改动仍由工厂结构检查拒绝，没有完整文件 SHA 生产匹配。
- 所有版本均为源码核查；真实硬件安装组合仅为下述本机栈，不宣称整个范围训练兼容。

| Bridge tag | 固定 commit |
|---|---|
| v1.0.0 | `e4152f4f78395ea043275f0705342c4acd2f9272` |
| v1.0.1 | `54ba962c3a1c060d210f96df134ed423f4a87243` |
| v1.0.2 | `ef7c3a6096c0fe995c38376602328f1b415f18a8` |
| v1.1.0 | `1a3bbd74aad25862fbe68829d01a8d15cfa3a2c3` |
| v1.1.1 | `6e57926203777c8db866c4ca166d0e2b733b52ac` |
| v1.1.2 | `243694c177855a4b0e9224536a8bafdc7b5f8866` |
| v1.2.0 | `d82ceb931e789289373af585ab5d5905e56ed630` |
| v1.2.1 | `9b6b69caffcd0a0e62193a3ee62f5eefc2967ee2` |
| v1.2.2 | `a1b6973b342bfa133665544238f63045be3e8cb0` |
| v1.2.3 | `f0c59b263014763c8b831f6598da808b0b858485` |
| v1.3.0 | `2cf44837385bbe752d1a750c4233f9fbdbd09a7d` |
| v1.3.1 | `a974770b63d38e164aaa5fb23731f43639a15f8c` |
| v1.3.2 | `18780008da82272db92905d601368f911b416bf1` |
| v1.4.0 | `6a39584007ae8a85803ba522a8225761b4081f84` |
| v1.4.1 | `14cc51b8d8d01c1cff1c96e816069d9b42e1f855` |
| v1.4.2 | `dfb4663f125d415c7825878d440288dbee4f6972` |
| v1.4.3 | `a3024079c4e6ae3461d276cb1c79f2210a883cc3` |
| v1.5.0 | `81ddcffbe9ffbe52ac0f16d5948dd5510a8c4076` |
| v1.5.1 | `110dc0663575f291cbbe128520580e1c4e3ed450` |
| v1.5.2 | `600a5cee6232e6f599e81bc523813c5eceb69764` |
| v1.6.0 | `844a74ed62ab60791c31237f6e4828d0297eae5d` |
| v1.6.1 | `bbffa78b2421609d5d84334c79052cf8ccafa76b` |
| v1.6.2 | `f2892964e59c6d33dcdef4f0d8195e60329ecc3a` |
| v1.6.3 | `1df8de0ca02c33c05ee5c43b29492e88cd15f925` |
| v1.6.4 | `73d6807a11acd8caf039a27459e3f4c377327a32` |
| v1.6.5 | `44fe216804664352d0bbc222a4445523c842ce2c` |

固定提交副本及逐版本 caller 提取位于 `/tmp/qwen35-mate-audit/upstream`，例如
[Bridge v1.6.5 目标](https://github.com/modelscope/mcore-bridge/blob/44fe216804664352d0bbc222a4445523c842ce2c/src/mcore_bridge/model/gpts/qwen3_next.py)。

## 验证

环境：Python 3.12，Torch/torch_musa 2.9.0.post1，Transformers 5.16.1，mcore-bridge
1.6.5，Megatron-Core 0.19.2，TE 2.13.0+4d33acc2，MATE 0.2.8；包来自
`/usr/local/lib/python3.12/site-packages`，适配器使用当前 src。硬件为 MTT S5000
80 GiB，驱动 3.3.5-server。

~~~bash
TMA_RUN_INTEGRATION=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  python3 -m pytest tests/test_qwen_mlp_spec.py tests/test_patch_signatures.py \
  -q --disable-warnings
~~~

152 passed，退出码 0，25.89 秒。覆盖 builder 调用/其余 kwargs、deepcopy 保留、
实际参数声明/错误调用、旧 ModuleSpec、非 MUSA/未知源码拒绝、门控上下界/预发布/vendor
后缀和撤销，以及实际 MLP 前反向。最后补入签名提前拒绝检查后，相关 14 项纯单元回归
再次通过（1 项硬件未选择）；没有将该次未选择记为硬件完成。

实际 MLP 通过该 builder 构造，验证 fc1 是 TEColumnParallelLinear 且没有额外 norm
参数。独立 CPU FP64 `linear → SiLU(gate)×value → linear` 对照的相对误差为：
输出 0.003663、输入梯度 0.003651、fc1 权重梯度 0.003723、fc2 权重梯度 0.003701。
保持原 0.02 上限，没有放宽容差。vendor 曾打印 `invalid device context` 信息日志；
未屏蔽日志，数值和梯度检查正常完成，退出码为 0，原日志仍在任务目录。

~~~bash
TMA_RUN_INTEGRATION=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  python3 -m pytest tests/test_qwen35_mcore_attention.py -q --disable-warnings
~~~

2 passed，退出码 0，66.85 秒；两种 loader 各执行 dense/MoE × MHA/GQA/重算，共
12 个真实场景。HF fallback 的 norm 构造时在 CPU，因此 worker 在完整模块构造后按
训练框架 `get_model` 的行为搬到 MUSA；未修改上游 norm 初始化或设备语义。

~~~bash
MUSA_VISIBLE_DEVICES=2,3 USE_MCORE_GDN=0 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  python3 -m torch.distributed.run --standalone --nproc-per-node=2 \
  tests/qwen35_mcore_attention_smoke.py
~~~

退出码 0，TP=2 的两个 rank 合计 12 条通过记录，均实际命中 MATE。与默认 GDN loader
的既有结果合并后，两种 loader 的 dense/MoE attention 都已有单卡和 TP=2 数值证据。
详细范围仍按[head256 记录](QWEN35_MCORE_HEAD256_2026-10-29.md)，不代表全模型训练。

## 限制与后续

本补丁解决 builder 兼容性，不声称性能提升。跨版本真实安装/训练、多 rank MLP 数值、
SFT/DPO 全模型、GDN compile、完整 checkpoint 恢复仍需后续验收。
