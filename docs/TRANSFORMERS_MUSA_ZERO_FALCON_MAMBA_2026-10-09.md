# FalconMamba ZeRO 初始化修复（2026-10-09）

新增两个独立ID：`transformers.falcon-mamba.zero3.initialize-state-parameters` 与
`transformers.falcon-mamba.zero3.initialize-parent-projections`。父ID显式requires状态ID，
ONLY父ID不会自动启用前置，缺前置时拒绝应用。

状态补丁只gather A_log、D、dt_proj weight/bias；父补丁只gather conv1d weight/bias和
out_proj.weight。按身份去重并排除外层持有参数，执行原函数后广播rank0、恢复分片。
复用Mamba的gather逻辑，但始终调用Falcon自己的原初始化器：它额外重置dt/b/c三个
weightless RMSNorm buffer，不能替换成普通Mamba方法。buffer不参与ZeRO参数gather。
不改变随机采样、inverse-softplus、残差缩放、HF初始化标志或optimizer metadata。

## 验收与限制

环境：MTT S5000，torch/torch_musa2.7.1、DS0.19.7、HF5.16.1。

- 两个原始ZeRO resize节点通过，文件退出码0。
- 新gate、显式依赖与既有ZeRO/独立性回归449 passed。
- 两rank覆盖constant/random、rescale开/关、外层gather有/无，16条rank场景记录。
  参数、CPU/MUSA RNG和跨rank值逐位一致，退出后恢复分片；独立验证A_log/D、时间步
  softplus范围、输出投影缩放范围，Parameter身份及附加metadata保留。
- 三个norm buffer从0重置到1，仍无梯度、无ds_id、不进入state_dict。
- 真实模型入口使用FalconMambaBlock，它以initialize_mixer_weights=False延迟初始化。

裸FalconMambaMixer默认构造另有上游问题：状态方法在dt_layernorm创建之前访问它，
原CPU路径也复现AttributeError。constructor-cpu.log保留证据。本轮未通过重排整个
构造器来掩盖它；上述原始模型节点与两rank验证使用实际block入口。不能宣称裸mixer
默认构造已经修复。

两rank实验显式清理process group，不声称修复默认退出顺序。未验证完整多rank训练、
optimizer更新或新进程checkpoint恢复；初始化collective的大模型成本尚未测量。

## 版本核查

mixer/block构造、状态方法、父初始化器、weightless norm与相关forward在四版分别一致。
实际源码与SHA256见source-audit.json及逐版本文件。

| HF tag | commit |
| --- | --- |
| v5.15.1 | 550d7b3834670483a4df436541272c055dc364bf |
| v5.16.0 | 93d1bcfbd2af5798e2f66bf7955e31a537902b64 |
| v5.16.1 | 93c8b7b485963a10800c91f55304db6be211c2bd |
| v5.17.0 | 856157a2f3e9594954310df18fdccc31ffddebe9 |

gate限定HF==5.16.1 / DS==0.19.7 / torch_musa==2.7.1，其他HF版本仅源码审计。

## 证据与后续

相邻checkout `transformers-musa-report/development/20261009-zero-falcon-mamba/` 保存
fixed/冻结源码与原始JUnit、two-rank.log、mamba-regression.log、regression.log、
ordinary.xml和constructor-cpu.log。原Mamba单独两rank复测用于验证共享工厂没有回归。

在adaptor目录，PYTHONPATH包含本包src和相邻transformers/src：

```bash
MUSA_VISIBLE_DEVICES=4,5 TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m torch.distributed.run --standalone --nproc_per_node=2 tests/zero_falcon_mamba_smoke.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_zero_mamba.py tests/test_zero_shape_children.py -q
```

297节点端口批次现为292 passed / 5 failed；剩余RTDetrV2、TableTransformer、
OneFormer、Mask2Former、LwDetr继续按实际初始化分支处理。完整目标还包含其他失败与
未观察节点，不能用本批通过率代替全量验收；compile延期规则不变。


## 普通回归的当前阻塞与质量状态

原Mamba两rank回归16条记录通过，退出码0；共享工厂保留旧路径。
普通FalconMamba三个节点两次均未执行：conftest导入时LazyModule报告无法导入
is_clearml_available。直接导入integration_utils揭示根因是vendor TransformerEngine
musa/pytorch/utils.py:24的 `for k in sys.modules` 在getattr触发新导入后报
`RuntimeError: dictionary changed size during iteration`。不是Falcon计算失败，也不能
计为模型通过。ordinary.log/ordinary-r2.log保留失败。下一轮需核查现有
megatron.te.utils-module.safe-seed在当前启动配置下为何未挡住该路径，不以修改模型
计算或测试断言绕过。其他同期新增补丁的全仓验收不属于本轮原始冻结快照结果。

维护台账当前347 passed；mypy当前66个源码文件通过。普通回归未完成的限制明确保留。
完整baseline-active最近观测为839 passed / 76 failed / 107未观察，这是跨轮次冻结
源码索引，不是当前源码全量验收；剩余端口批次五项见remaining-after-falcon.json。


## 导入阻塞已核实并解除（续轮）

重新读取当前README与_config.py后确认：适配器自动通道现在默认关闭。
早期普通回归只设置TORCH_DEVICE_BACKEND_AUTOLOAD=1，没有设置
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1，所以import torch后补丁注册表为0；不是TE保护
补丁已应用后仍然失效。显式install()可注册补丁，现有safe-seed即能使导入成功。

使用两个AUTOLOAD开关重新运行后，普通FalconMamba三节点全部通过；run_selected.py
已显式设置适配器开关，并在command.json中记录两个开关，避免后续验证静默未激活。
生产默认关闭策略未改。当前组合源码冻结的两个原始ZeRO节点再次通过，events明确显示
TE safe-seed和两个FalconMamba补丁applied，不只根据pytest退出码推断激活。

证据位于相邻transformers-musa-report/development/20261009-te-import-audit/：
current.log（自动入口未启用）、activation.log（显式安装对照）、falcon-ordinary.xml
（三个普通节点通过）、falcon-current/（当前冻结源码、两个原始节点及应用事件）、
resolution.json（归因与修正）。早期导入失败日志保留，但不再列为未解决阻塞。

普通命令应使用：

```bash
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  TRANSFORMERS_TEST_DEVICE=musa PYTHONPATH=/path/to/adaptor/src:/path/to/transformers/src \
  python -m pytest tests/models/falcon_mamba/test_modeling_falcon_mamba.py::FalconMambaModelTest::test_training -q
```

上文两ranksmoke脚本自行调用tma.install()，因此不依赖自动开关。
