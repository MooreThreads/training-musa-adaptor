# 图像归一化整数参数兼容

原始 image feature extraction 用例的 image_mean=[0,0,0]、image_std=[1,1,1] 在进入处理器前被
ImagesKwargs 的 strict float 类型校验拒绝。新增 `transformers.images.integer-normalization-values`，
在 BaseImageProcessor.preprocess 的原生参数边界，仅当 valid_kwargs 是原始 ImagesKwargs 时，
对这两个字段做无损整数→float 转换。其它字段和原处理/校验流程全部交给捕获的方法。

限制为 plain int 且绝对值≤2^53，或包含整数且所有成员都是该范围 plain int/float 的 plain
list/tuple；保留容器类型，不改调用方列表。bool、混合非法内容、过大整数、float-only 容器、None
均保留原对象和原验证。自定义 schema 不转换。没有放宽 huggingface_hub 的全局类型规则，
也没有修改上游测试参数或归一化数学。

固定 HF5.15.1/5.16.1/5.17.0 的 BaseImageProcessor.preprocess 签名一致，均在处理参数前调用
validate_typed_dict。完整函数、commit、哈希见相邻报告
`development/20261012-image-numeric/audit.json`。运行时门控保持精确 HF5.16.1/MUSA2.7.1。

原始 `test_image_processing_small_model_pt` 冻结复跑现为 **1 passed、0 skipped**，原断言未改。
CPU/MUSA 原生 ViTImageProcessor 验证整数 scalar/list/tuple 与显式 float 参数的输出；验证范围
只涉及普通 ImagesKwargs，不宣称任意自定义处理器或所有数值 scalar 类型均支持。
单元覆盖转换边界、对象身份、调用方不变、自定义 schema、异常传播和版本拒绝。

证据目录 `development/20261012-image-numeric/after/` 保存原始 JUnit 和冻结源码；device.log
保存独立实际处理器结果。后续联合回归结果另记。整体适配目标尚未完成，本轮改动未提交。

联合首轮540 passed、1 failed，失败仅因真实设备测试预期错误的异常基类；库实际抛 StrictDataclassFieldValidationError。按真实契约修正后设备测试1 passed，六组整数/浮点输出逐位一致，非法输入仍被原生 strict 校验拒绝。代码lint/格式、mypy82文件及git diff --check通过；完整文档检查仍有并行缺失链接。最终源码指纹和结果保存在final-result.json。

## 预处理函数所有权续审

原工厂沿 inspect.unwrap 取得 ImagesKwargs，可能把第三方已有包装器也纳入参数转换。新增两个
反例在修复前均失败：预先包装的方法未拒绝，非函数目标触发AttributeError。现在只接受模块/
qualname符合已审计原生方法且未包装的普通函数，未知或替换目标返回None，不改写调用方的
自定义预处理语义。该元数据判断是兼容性守卫，不是防伪源码认证。

最终真实处理器、边界、签名和台账联合543 passed；原始 image-feature-extraction 节点再次
1 passed、0 skipped。源码指纹见ownership-source.json，反例与回归分别在ownership-before.log、
ownership-after.log；原始冻结复跑在ownership-original/。本轮未提交。
