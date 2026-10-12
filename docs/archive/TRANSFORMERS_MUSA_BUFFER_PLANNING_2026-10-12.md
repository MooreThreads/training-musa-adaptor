# 嵌套 buffer 分配队列与真实存储计数

此前 GPTBigCode MHA 任务头模型在197460字节GPU预算下实际驻留394920字节，原因包括递归拆分
漏掉直接buffer。进一步最小反例在512字节GPU预算下，只需256字节Linear权重加4096字节嵌套
非持久buffer，就能使HF/Accelerate返回漏覆盖映射并实际驻留4352字节。

## 实现

两个独立AttrPatch包装原生 `_init_infer_auto_device_map`，先调用原初始化器，保留其设备列表、
规范化预算、尺寸表、ties和no-split对象。仅在普通、未量化、无已装dispatch hook、无自定义枚举/
共享module或buffer的树中，把可拆分队列展开成原顺序的参数、子模块与直接buffer。no-split
模块保持原子；没有需要补齐的嵌套buffer时返回原结果对象。实际模型与tensor均不复制、不修改。

非持久buffer必须在至少一个执行设备预算中能够物化；若原尺寸表中它大于所有规范化整数预算，
抛ValueError，不把disk标签当作规避其实际驻留的方式。保留原分配器及其保留空间策略，不另写
完整规划器、不增大预算、不删除buffer，也不修改测试断言。

额外修复Accelerate dtype_byte_size把torch.bool估为1/8字节的问题：当前Torch bool实际每元素
占1字节。只改精确torch.bool，其它dtype和packed INT2/INT4保持原函数行为；修复已绑定utils别名，
保留第三方后写和撤销。既有BFS fallback新增必要的叶尺寸覆盖/预算检查，拒绝漏项或明显超预算
候选；它不是关于激活峰值或所有hook临时分配的充分证明。

## 验证

- 最初“复制模型结构的只读视图”仅用于隔离诊断，未进入生产。最终方案直接改原初始化器返回
  的工作队列，不构造模型副本。诊断中的半预算CPU越界问题由非持久buffer预算拒绝约束覆盖。
- 两个原生planner、float/bool buffer、是否no-split共8组，实际dispatch后检查GPU逻辑驻留不超
  预算、前向参考一致、RNG及原buffer身份不变；不能容纳buffer的预算正确拒绝。
- 队列/共享对象/自定义枚举拒绝、版本门控、既有BFS及签名联合154 passed；另行晚安装别名
  生命周期1 passed，确认packed尺寸、卸载恢复及第三方后写保留。
- 原GPTBigCode MHA bin/safetensors在正式队列补丁下均通过；MQA两项仍拒绝全disk，保留失败。
  最终组合的原始复跑记录在final-original/，不将早期诊断hook的通过混入正式结果。
- MHA合法70%预算276444字节的真实加载：GPU参数12672字节、CPU非持久buffer262144字节，
  其余参数为meta/offloaded。两端已观察的注册tensor驻留均在预算内。该数字不包含进程RSS、
  allocator缓存、激活或所有临时加载内存；没有据此承诺整个推理过程的物理峰值。

原生返回的非持久buffer disk标签仍可能对应生成在CPU的buffer，实际位置检查没有按标签假定。
此次修复不等于所有device_map元数据语义、共享buffer、量化模型或offload峰值问题均已解决。

## 源码范围与证据

HF5.15.1/5.16.1/5.17.0及Accelerate1.10/1.11/1.12的初始化、递归拆分和dtype_byte_size源码已
核对；完整函数、SHA和原有发行源引用在source-audit.json。门控为HF5.16.1（HF目标）、
Accelerate1.12、torch/torch_musa2.7.1，未因签名相同扩大支持版本。

证据需相邻报告 `development/20261012-buffer-planner/`：最小原生反例probe.py/result.json，
候选view*.py和candidate*.py仅为诊断；source-audit.json、contracts-final.log、aliases.log、
production-footprint.json、final-original/为正式实现验收。此前经过候选后GPU降低而CPU越界的
candidate-footprint.json继续保留。本轮未提交，整体目标仍开放。
