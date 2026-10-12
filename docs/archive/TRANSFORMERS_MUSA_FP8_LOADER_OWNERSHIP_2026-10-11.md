# FP8 安装前 loader 所有权修复

[逐 ID 台账](../PATCH_LEDGER.md) · [FP8 专家实现](TRANSFORMERS_MUSA_FP8_EXPERT_BLOCK_2026-10-11.md)

## 问题与修改

原来的三个 FP8 线性工厂只检查 loader 是否 callable，随后捕获这个对象用于检测“安装后替换”。如果用户在安装 adaptor 前已经替换公共 `load_finegrained_fp8_kernel`，这个自定义 loader 也会被当作原生路径，符合输入条件时本地组合计算抢先执行。工厂级反例在动态 block、静态 block 和 tensor-scale 三条路径上均失败。

新增无状态 `_native_loader` 判断：仅接受来自 `transformers.integrations.finegrained_fp8`、名称为 `load_finegrained_fp8_kernel` 且没有包装链的普通 Python 函数。来源/名称不同的函数、callable 对象，以及通过 functools.wraps 保留原生元数据的包装器都会让工厂返回 None。该判断依据已核对版本的公开 loader 契约，不把 callable 等同于原生实现。

三个线性工厂与专家查询工厂共用该判定；没有新增 patch ID，也没有修改量化、累加、梯度算法、门控版本或运行时 provider 委托逻辑。工厂不执行 loader；拒绝时保留原目标。保留安装后替换和已加载 provider 的原有检查。

## 实际验证

- 修复前：三个安装前自定义 loader 回归均失败，见 `before.log`。
- 增加普通函数及 functools.wraps 包装器两类反例，三种线性工厂分别验证。
- 真实 MUSA 进程以 AUTOLOAD=0 启动，先导入 HF 并设置自定义公共 loader，再显式安装仅选中三个线性 ID 的 adaptor。三者均记录 skipped，原公开线性函数对象不变。
- 动态、静态和 tensor-scale 共 6 次调用保留 provider 输出对象及原始 tensor/scale/block 参数；原生计算未被替换。测试自定义 provider 的可微输出，输入梯度精确为 2。
- 工厂没有试调用 loader；撤销保留用户 loader；重新安装后包装器类型同样被保留。
- 线性、专家和签名联合回归：126 passed、0 skipped，包含三个既有线性设备 smoke、新所有权设备 smoke，以及专家 ONLY 设备验证。合成成功桩已明确模拟原生 loader 的名称/来源；拒绝桩保持自定义身份，没有绕过新判定。

测试环境 torch/torch_musa2.7.1，HF5.16.1，MTT S5000。源代码对照 HF 5.15.1/5.16.1/5.17.0 的固定提交，三个公开 loader AST 一致且无装饰器；具体 SHA 和摘录见相邻报告 `development/20261011-fp8-loader-ownership/loader-source-audit.json`。运行证据及前后对照在同目录。

本次保护范围是公共 loader 的上述替换方式；不宣称覆盖任意修改过的框架源码或所有可能的函数改写。完整模型量化、FP16 SiLU 和其它剩余适配仍未据此关闭。

quick-check、mypy（77 个源文件）、文档检查和 git diff --check 通过。最终源码摘要与结果见相邻报告 `development/20261011-fp8-loader-ownership/final-result.json`；本轮尚未提交 commit。

测试脚本的循环闭包经 B023 检查发现并修正；最终 quick-check 通过，真实 provider 所有权用例在最终测试代码上另跑 1 passed、0 skipped（与上述126项重叠）。初始质量日志保留，最终结果使用 `quality-final.log` 与 `ownership-final.log`。
