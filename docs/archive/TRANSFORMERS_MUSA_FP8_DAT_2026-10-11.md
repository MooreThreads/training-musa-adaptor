# FP8 .dat 字节卸载与恢复

[逐 ID 台账](../PATCH_LEDGER.md) · [safetensors offload 验证](TRANSFORMERS_MUSA_FP8_CHECKPOINT_2026-10-11.md)

## 缺口与实现

Accelerate1.12.0的offload_weight先执行weight.cpu().numpy()，FP8 E4M3在写文件前就报unsupported ScalarType。其load_offloaded_weight把index里的dtype直接交给NumPy，不能读取FP8 dtype名。此前HF自有safetensors卸载路径通过，不能推广到这两个.dat函数。

新增普通AttrPatch：

- `transformers.fp8.offload-read-bytes`：对普通dict且已知FP8 dtype的metadata，复制描述、将读取dtype设为uint8，调用捕获的原生reader，然后view为真实FP8。原metadata不变，I/O错误不重试。
- `transformers.fp8.offload-write-bytes`：plain Tensor/Parameter、非空strided非nested、无梯度FP8，index为普通dict或None时，交给原writer一个uint8视图。成功后才将真实FP8 dtype写入调用方index，返回原index。不会把数值转换成FP16/FP32。梯度、空张量、其它dtype及不支持的输入仍委托原函数。

写入ID显式requires读取ID，二者是同一模块不同属性；只选writer不会自动启用reader，也不会写出当前配置无法恢复的新格式。需要单独选择时应同时选择两个ID。reader可独立读取已有文件。

索引dtype为原FP8名称，shape与原张量一致；原生writer负责文件操作。若I/O失败，调用方index不发布错误的uint8标签；文件可能部分写入，这是原生I/O边界，不宣称文件级事务。已有自定义别名不会被无条件覆盖；仅对accelerate.utils前缀下仍指向原函数的别名进行rebind，覆盖utils导出和utils.modeling调用点。HF自己的safetensors函数未被替换。

## 版本与范围

精确门控Accelerate1.12.0、torch/torch_musa2.7.1。CPU暂存属于MUSA卸载流程，因此字节格式修复同时覆盖CPU张量和设备张量。

对照Accelerate固定版本：1.11.0 `9a81156b4b46943fa64d098701c48c98c5f20243`、1.12.0 `61ff83394592db1052be9e64ab46beb21d794d69`、1.13.0 `e6ee1337014f6f97c3cf58f806aa28a0109f09a5`，两个函数AST相同。相邻版本源码一致不等于都已运行验收，未扩大门控。

当前设备栈验证E4M3FN、E5M2、E4M3FNUZ、E5M2FNUZ、E8M0FNU；缺失dtype时不会伪造它，reader将未知标签委托原函数。

## 验证

单元逐格式覆盖全部256个payload编码、转置、切片和标量；检查文件实际字节、dtype/shape、index身份与其它条目、原metadata不变。另测None索引、BF16原路径、梯度/空输入拒绝、丢失文件、writer错误不重试及reader前置拒绝。

真实MUSA脚本先导入Accelerate，再安装adaptor，检查utils和utils.modeling别名一致。五种格式在MUSA上构造所有编码并完成.dat往返。进一步使用真实FP8Experts和accelerate.disk_offload：生成实际.dat文件和index.json，batched/grouped输出与卸载前完全一致，执行后参数仍为meta。

脚本使用自己创建并清理的/dev/shm目录，只验证文件格式与计算契约，不是物理磁盘吞吐基准。没有声称完整大模型、二进制checkpoint所有转换路径、多rank或训练恢复已验收。

原始失败、源码审计和运行日志在相邻报告development/20261011-fp8-dat/。测试为tests/test_fp8_offload.py及tests/fp8_offload_smoke.py；原始Transformers测试未修改。

最终专用/签名回归134 passed、台账399 passed，均0 skipped；quick-check、mypy（79个源文件）、git diff --check通过。源码/测试快照及SHA256见相邻报告accepted-source/和final-result.json。本轮未提交commit。
