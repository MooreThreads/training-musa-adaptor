# Mamba ZeRO 状态与父投影初始化修复（2026-10-09）

## 原始问题与修复边界

两个原始Mamba tied/untied ZeRO resize节点在init_mamba_weights中把时间步bias复制到
空分片时失败。完整调用链还包含两个必须分开处理的入口：

1. MambaMixer直接构造默认会初始化状态，此时dt_proj已经分片，而out_proj尚未创建。
2. MambaBlock延迟状态初始化，随后父HF初始化器调用状态方法，再初始化conv1d与out_proj，
   并按配置对out_proj做残差缩放。

新增两个普通AttrPatch，均位于zero_init_shapes.py：

| ID | target | gather范围 |
| --- | --- | --- |
| transformers.mamba.zero3.initialize-state-parameters | MambaMixer.init_mamba_weights | A_log、D、dt_proj.weight/bias中已有ds_id且未被外层持有的参数 |
| transformers.mamba.zero3.initialize-parent-projections | MambaPreTrainedModel._init_weights | MambaMixer的conv1d.weight/bias、out_proj.weight |

父补丁显式requires状态补丁；仅ONLY父ID不会隐式启用状态补丁，按既有引擎规则拒绝应用。
两处均按身份去重、保留外层所有权，在modifier_rank=0的gather内调用完整原函数，
由rank0广播修改并重新分片。未gather in_proj/x_proj或未被原父分支写入的out_proj.bias。

保持原log(A)、D=1、常量/随机dt权重、dt采样/floor、inverse-softplus及残差缩放顺序。
不制造配置形状、不重写公式、不重分配Parameter或改变优化器策略。保留已有HF初始化
标志和任意参数metadata；设备测试额外设置_no_weight_decay仅用于验证属性不丢失，
生产补丁没有给Mamba新增该标志。

## 验收

环境为MTT S5000、torch/torch_musa2.7.1、DeepSpeed0.19.7、HF5.16.1。

- 两个原始ZeRO resize节点均通过，进程退出码0。
- 新补丁与既有ZeRO/独立性回归305 passed，包括门控、ONLY父ID的依赖拒绝、构造时尚无
  out_proj的边界、外层所有权和原异常清理。
- 普通输出等价、hidden states与训练：3 passed，无skip。
- 两rank MCCL覆盖constant/random初始化、残差缩放开/关、外层gather有/无，
  16条rank场景记录，退出码0。也实际执行默认initialize_mixer_weights=True的构造路径。
- 全部参数与未分片原初始化器逐位一致，CPU/MUSA RNG一致，两rank参数一致，
  Parameter身份、附加metadata和_is_hf_initialized标志保留，退出后恢复分片。
- 独立数学约束：A_log对应log(1..state_size)，D全1；CPU double softplus(dt.bias)
  落在配置floor/max范围，constant权重精确匹配，random权重在原界限内；
  输出投影符合Kaiming与残差缩放后的界限，conv bias为0。

两rank脚本显式清理process group，不宣称修复默认DeepSpeed退出顺序。
没有完成完整Mamba多rank优化器更新和新进程checkpoint恢复，不能用初始化验收代替。
新增collective仅在初始化边界，未测大模型构造耗时和峰值显存。

## 多版本源码

MambaMixer.__init__、init_mamba_weights、MambaBlock.__init__及
MambaPreTrainedModel._init_weights在下列四个版本分别一致，已读取并保存源码与SHA256。

| HF tag | commit |
| --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 |

gate限定HF==5.16.1 / DS==0.19.7 / torch_musa==2.7.1；其他HF版本仅源码审计。
DeepSpeed gather和外层深度契约沿用已有0.19.7适配，由本轮真实两rank复核。
移除前需禁用两补丁验证构造、两原始节点、公式/RNG、flags和外层所有权。

## 复现与证据

在adaptor目录：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_zero_mamba.py tests/test_zero_shape_children.py tests/test_zero_blt.py tests/test_zero_frozen_bn.py tests/test_transformers_zero_init.py tests/test_transformers_model_zero_gates.py tests/test_patch_independence.py -q
# PYTHONPATH包含本包src和相邻transformers/src
MUSA_VISIBLE_DEVICES=4,5 TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m torch.distributed.run --standalone --nproc_per_node=2 tests/zero_mamba_smoke.py
```

相邻checkout `transformers-musa-report/development/20261009-zero-mamba/` 保存
fixed/冻结源码与原始JUnit、source-audit.json及逐版本源码、regression.log、
two-rank.log、ordinary.xml。原始失败仍可在上一轮zero-remaining/current中追溯。

本批ZeRO剩余8项现关闭2项，仍有6项：GroundingDino、MMGroundingDino、MaskFormer、
OmDetTurbo、DiffusionGemma及CSM。前四个继续按实际初始化读写审计有限子参数；
后两个单独核对resize元数据和测试调用缺陷。完整非compile目标继续，不把本批子集
视为全量验收；compile延期规则保持AGENTS.md第9节定义。

完整baseline-active最近观测为542 passed / 76 failed / 404未观察。此为跨轮次冻结
源码观测索引，不代表当前源码全量验收；两个Mamba原始节点已同步为通过。

质量检查：维护台账278 passed；整仓quick-check、mypy 55个源码文件及diff检查通过。
