# Qwen3-VL RMSNorm：镜像实现与官方 5.16.1 的差异

[Transformers 指南](../guides/transformers.md) · [测试与验证](../testing.md) · [补丁台账](../PATCH_LEDGER.md)

## 范围与现场

2026-11-13 全量 adaptor UT 中，RMSNorm 的混合 dtype 输出断言失败；
2026-11-16 在 worker35020 的 `brnelast_bridge_test` 容器重新检查，包元数据仍为
`transformers 5.16.1`、`torch / torch-musa 2.9.0.post1`，镜像文件仍有下述定制实现。
本记录只讨论 `Qwen3VLTextRMSNorm.forward`，不推广到全部模型或全部 RMSNorm 后端。

镜像内文件：

```text
/usr/local/lib/python3.12/site-packages/transformers/models/qwen3_vl/modeling_qwen3_vl.py
```

2026-11-16 源码 SHA256：

```text
1fbe8cc3a8f40ddf31a31f0ebb0fcabef0dff7ab170c79b72f52c04d3f528a5f
```

版本号相同不代表源码相同。本轮未追溯这项改写的作者或具体镜像构建步骤。

## 官方实现与镜像改写

[官方 Transformers v5.16.1 源码](https://github.com/huggingface/transformers/blob/v5.16.1/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L365)
仍使用链式实现；以下省略函数签名的类型注解：

```python
def forward(self, hidden_states):
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
    return self.weight * hidden_states.to(input_dtype)
```

镜像文件第 401–402 行增加无条件提前返回：

```python
def forward(self, hidden_states):
    # MUSA_FUSED_RMSNORM
    return torch.rms_norm(
        hidden_states, (hidden_states.size(-1),), self.weight, self.variance_epsilon
    )
```

原链式代码仍保留在第 403–407 行，但不会执行：前面的调用成功则直接返回，
失败则向上传播异常，没有回退到下面代码的分支。

## 已观察到的 dtype 差异

| 输入 / weight | 官方链式实现 | 当前镜像调用路径 |
|---|---|---|
| BF16 输入、FP32 weight | 归一化结果转回 BF16 后，与 FP32 weight 相乘，输出 FP32 | `torch.rms_norm` 输出 BF16；原 MUSA UT 在此触发 dtype 断言 |

当时另用 CPU 对照同样的 BF16 输入和 FP32 weight：`torch.rms_norm` 返回 BF16，
显式链式参考返回 FP32。因此本问题的直接证据是调用实现和输出契约不同，
不能仅据此判定 torch_musa 的版本升级产生了底层回归。

adaptor 的 `transformers.qwen3-vl.text-rms-norm.fused-torch` 补丁只在同设备、
输入与 weight 同为 FP16/BF16 时选择融合调用。dtype 不匹配时会委托给捕获的原始
`forward`。在此镜像中，捕获到的原始方法已经包含提前返回，所以关闭该补丁或进入
其委托分支，都不会恢复官方链式实现。

## 可能的精度影响与尚未验证项

- **输出精度已发生变化。** 混合 dtype 场景中，官方返回 FP32，镜像返回 BF16，
  可能使最终乘法结果及下游中间值更早舍入，改变下游 dtype 提升和运算路径。
- **融合与链式计算的舍入位置可能不同。** 官方先将归一化结果转回输入 dtype，
  再乘 weight；融合实现可能采用不同的中间计算和舍入顺序。不能只比较数学公式就认定数值等价。
- **梯度和训练轨迹可能受影响。** 前向差异可能传入反向并影响参数更新；当前没有
  这一镜像改写与官方版本的配对梯度、optimizer 更新或长程 loss / 收敛对照，影响幅度未知。
- **输出 dtype 不等于内部累加 dtype。** 返回 BF16 不能单独证明内部统计量降低精度，
  也不能据此断言 FP32 参数及其梯度都被转成 BF16。具体内部累加方式需要独立核对后端实现。

历史失败用例在同 dtype BF16 场景中，已通过输出有限、输入梯度存在且有限，以及前向
最大绝对误差小于 `2e-2` 的检查；随后在混合 dtype 输出断言处失败。
这些有限性与局部误差检查不证明梯度等价、混合 dtype 等价或训练收敛一致，
也没有证据将本次差异描述为已发生 NaN 或已证实的训练精度下降。

## UT 移除与当前覆盖边界

按用户本轮要求，2026-11-16 从
`tests/integration/test_rms_norm_musa.py` 删除失败方法
`TestRMSNormMusa.test_forward_backward_and_delegation`。
该方法同时覆盖同 dtype 前反向有限性、前向参考误差、混合 dtype 输出和 FP32 输入委托；
删除的是整个方法，这些检查均不再由该文件执行。

其余三项测试保留：自动激活且不加载 Megatron、总开关禁用、按补丁 ID 禁用。
删除后只做了收集检查，结果为 **3 tests collected**；本轮未重新执行这三项硬件测试。

**移除用例不等于修复镜像差异或数值验收通过。** 本轮未修改安装的 Transformers、
Torch/MUSA 或 adaptor 的生产 RMSNorm 实现，也没有通过更改 dtype 断言来消除差异。
历史硬件验证保留其原始软件栈和输入范围，不能扩展为当前镜像混合 dtype 路径已验收。

后续如果要声明与官方等价，需要在隔离进程中使用一致权重和输入，分别验证前向、
输入/weight 梯度、autocast、参数更新及所需训练轨迹，并单独报告 dtype 和误差。
