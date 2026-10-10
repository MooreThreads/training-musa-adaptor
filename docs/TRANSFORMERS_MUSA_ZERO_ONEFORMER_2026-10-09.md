# OneFormer ZeRO 初始化与query克隆修复（2026-10-09）

## 两层根因

原始ZeRO resize最先在采样网格复制到空bias时失败。补齐父初始化后继续出现MHA
fan-in错误。真实query参数探针确认：_get_clones用deepcopy复制已分片的源层，所得
Parameter的数据为空，同时丢失ds_id/ds_shape；之后再gather无法恢复它。这不是单纯
初始化公式问题，也不能通过跳过MHA reset或伪造参数shape解决。

新增两个独立ID：

- `transformers.oneformer.zero3.initialize-child-parameters`：按原类型分支gather输入/
  query投影、采样attention、pixel level、decoder/query逻辑rank>1矩阵、文本transformer
  指定权重、text encoder embedding及MLP叶参数。保留原第二条reference_points分支链、
  Sequential排除，以及原BN/MHA/loss初始化行为。基类MHA reset所需直接参数及out_proj.bias
  也在本局部边界处理；外层已持有参数不重复gather。
- `transformers.oneformer.zero3.clone-query-parameters`：只对原query decoder layer且所有
  参数均带ds_id时，read-only gather源层，执行原_get_clones，然后通过源参数绑定的
  convert_to_zero_parameters把新Parameter交回同一个partitioner。保留原进程组、
  offload配置、dtype和clone容器，不把复制结果作为非分片权重常驻。

初始化用modifier_rank=0广播并恢复分片；克隆源层用modifier_rank=None只读访问。
不重写原公式、不改模型前向、不复制整份上游模块。仅初始化补丁不能修复已经丢失
元数据的克隆，两个问题以独立ID记录；关闭克隆补丁时仍可看到真实原错误。

## 验证

环境：MTT S5000、torch/torch_musa2.7.1、DeepSpeed0.19.7、HF5.16.1。

- 最终原始ZeRO节点1 passed；最初fixed/保留仅初始化补丁后的失败，最终为clones/。
- 局部和既有ZeRO回归358 passed，包含两个新gate。
- 普通模型、分割头、带标签前向及训练4 passed，无skip。
- 两rank十类真实模块×初始化外层gather有/无，40条rank记录，退出码0。全部参数与原
  初始化器逐位一致，CPU/MUSA RNG及跨rank值一致，上下文退出后重新分片。
- query实验创建两层克隆，验证各层Parameter、ds_id和分片存储独立、分片进程组一致；
  包括完整矩阵初始化、文本特有权重及保留的一维bias。输入投影处为普通Python列表，
  验收显式遍历该列表，避免named_parameters遗漏上游未注册投影。

上述外层gather检查针对初始化边界；没有单独验证所有混合分片/非分片源层的克隆情形，
此类输入委托原函数。没有完成完整多rank训练、optimizer更新和新进程checkpoint恢复。
克隆时源层及N个副本会临时完整驻留；这是保留原deepcopy语义的成本，尚无大模型峰值
内存/构造耗时基准。脚本显式销毁process group，不宣称修复默认退出顺序。

## 源码审计

父初始化器、九个相关构造器、_get_clones在HF5.15.1/5.16.0/5.16.1/5.17.0分别一致。
对应提交依次为550d7b3834670483a4df436541272c055dc364bf、
93d1bcfbd2af5798e2f66bf7955e31a537902b64、
93c8b7b485963a10800c91f55304db6be211c2bd、
856157a2f3e9594954310df18fdccc31ffddebe9。

DeepSpeed额外审计0.19.0/0.19.6/0.19.7的hash固定sdist，校验下载sha256后读取
convert_to_zero_parameters、_convert_to_zero_parameters和_zero_init_param。
0.19.0按get_dp_process_group广播，0.19.6/0.19.7改按get_partition_dp_group(param)；
转换入口仍复用原Init实例并跳过已有ZeRO参数。源码片段、包URL/hash保存在
clone-conversion-audit.json及*-conversion.py。最初本地git缺少这些tag的记录已被实际
发行源码审计替代，不把缺标签当兼容性结论。

gate限定HF==5.16.1 / DS==0.19.7 / torch_musa==2.7.1，其他版本仅源码审计。

## 证据与后续

相邻checkout transformers-musa-report/development/20261009-zero-oneformer/保存
source-audit.json、clone-conversion-audit.json、fixed/与clones/、two-rank-clones.log、
regression-final.log、ordinary.xml。two-rank.log/r2.log保留克隆丢元数据的失败与诊断。

在adaptor目录，PYTHONPATH包含本包src和相邻transformers/src：

```bash
MUSA_VISIBLE_DEVICES=4,5 TORCH_DEVICE_BACKEND_AUTOLOAD=1 python -m torch.distributed.run --standalone --nproc_per_node=2 tests/zero_oneformer_smoke.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/test_zero_shape_children.py tests/test_zero_frozen_bn.py tests/test_transformers_zero_init.py -q
```

设备脚本显式install，普通pytest必须设置TRAINING_MUSA_ADAPTOR_AUTOLOAD=1。
本次关闭端口批次最后一项，297个历史端口节点最近观测均已通过，但它们来自不同轮次
源码快照，不等于当前源码全量验收。完整目标仍含其他失败、依赖/测试缺陷与未观察项；
下一轮应继续这些范围，而不是将本批成功视为目标完成。

完整baseline-active最近观测844 passed / 71 failed / 107未观察，是跨轮次冻结源码索引，
不代表当前源码全量通过率。mypy66个源码文件通过。

2026-10-10 收尾核验：台账首次检查遇到同期文件状态中的重复ID，随后重读已无重复，
独立唯一性检查和完整维护回归均通过（355 passed，ledger-final.log）。保留早期失败日志，
不改断言掩盖重复项。整仓quick-check与diff检查通过；完整目标仍未完成。
