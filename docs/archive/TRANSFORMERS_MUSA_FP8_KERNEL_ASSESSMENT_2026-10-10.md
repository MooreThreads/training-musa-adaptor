# Finegrained FP8 内核语义与开发指导（2026-10-10）

当前两个 FP8Linear 原始节点仍因缺少匹配的 Hub kernel 失败。本轮完成官方 v4 源码核对和独立数值原型，**未交付新的 FP8 运行时补丁**。早期不等价候选已从源码及测试目录撤回并归档，不在根注册表中，不应作为实现模板。

## 为什么旧候选必须撤回

旧候选只反量化权重后执行普通矩阵乘，跳过原 API 的激活 FP8 量化；还捕获 ImportError 后切换实现、错误地使用已废弃的 output_dtype，并拒绝所有 requires_grad 权重。其唯一测试只证明 meta 输入委托错误，没有验证真实数值；根 MODULES/SUITES 也未注册它。静态测试绿色不能证明该候选可用。

归档在相邻报告 `development/20261010-fp8-kernel-assessment/rejected-candidate.py` 与 rejected-candidate-test.py，仅保留失败分析。生产目录中的 fp8_fallback.py 和对应伪验收测试已移除。

## 必须以 v4 为准

HF 5.16.1 的 Hub mapping 请求 version=4。官方仓库实际分支：

- v4：`3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8`
- main：`0fc209e04af4db8fb02cc9416d44a9a28d4b2c71`

两者接口不同。v4 的 matmul_2d 才是当前调用方契约；不能拿 main 的旧 w8a8_fp8_matmul 实现代替。固定文件和 SHA256 在报告 v4/source-audit.json，下载仅用于审计，没有执行 CUDA artifact 或复制上游模块作为生产实现。本地 torch_kernels 0.1.0 的 GEMM 只封装普通 torch.mm，没有发现 FP8 专用接口。

## 动态 block FP8 的精确顺序

对每一输入行、每个 K block：

1. 将原激活转 FP32，计算原始 `s_a = max(abs(a)) / 448`。
2. 仅在除法分母中使用 `max(s_a, 1e-12)`，然后转 E4M3。
3. E4M3 激活与 E4M3 权重做点积，使用 FP32 累加；乘回**原始** s_a 和对应权重块 scale。
4. 累加所有 K block，再转换为 input.dtype。
5. HF 在转换后的输出上执行 bias.add_。HF 当前 output_dtype 参数已经废弃，函数实际传给 kernel 的是 input.dtype，不能重新启用该参数的效果。

注意 utils.py 注释中“scale floored”不够精确：代码返回的仍是未截断 s_a。极小激活是必要反例。尾块必须保留 ceil(N/block_n)、ceil(K/block_k) 的尺度索引语义；原调用还要求 A/B 连续。

v4 还有不同的 per-tensor、static activation scale、MXFP8/FP4、batched 和 grouped 路由。本轮数值原型只覆盖上述动态 block 路径，不是整个 provider 的替代。

## 独立数值证据

报告 block_reference_probe_v2.py：MUSA 原语组合与 CPU double 逐列/逐 K-block 参考比较，包含 FP32、BF16、FP16、N/K 尾块、极小激活和零激活。CPU 参考不调用 MUSA 候选，也不以普通未量化 linear 当作真值。

| 场景 | MUSA 组合最大误差 | 跳过激活量化的误差 |
|---|---:|---:|
| FP32 | 2.38e-7 | 0.04087 |
| BF16 | 0 | 0.03906 |
| FP16 | 0 | 0.04492 |
| 尾块 | 2.38e-7 | 0.06550 |
| 极小激活（配合放大权重尺度） | 7.45e-9 | 1.33306 |
| 零激活 | 0 | 0 |

这证明包含激活量化的组合有可行性，尚未证明原始 FP8Linear 的运行、吞吐、所有边界或训练能力。

## 反向契约不可简化

v4 源码没有 register_autograd/backward 注册。使用当前 torch.library.triton_op 的独立 CPU 探针确认：核心输入 requires_grad 时，前向输出仍可 requires_grad，但 backward 会报告未注册公式。不能因此拒绝所有带梯度参数的前向，FP8Linear 构造器本身就创建了 requires_grad 权重。

同时，核心 matmul 不要求梯度时，外部 bias.add_ 可以正常给 bias 求梯度；独立探针得到每列梯度 2。未来实现必须把 bias 运算留在正确的 autograd 边界之外，保留 bias-only 梯度。不得返回假零梯度，不能以“整个函数无 backward”抹去已有的 bias 行为。

## 下一步实现与验收

1. 采用执行前的明确输入/后端能力判断，不调用原 kernel 失败后再切换。已有加载成功或被用户替换的 provider 必须保留其所有权与错误。
2. 先按上述已核实动态 block 契约设计独立 AttrPatch；不能伪造 Hub 的全功能 bundle 来冒充 grouped/batched/MX 支持。完整目标仍需逐项补齐这些路径。
3. 保留 plain/subclass/DTensor、设备、dtype、输出 dtype、bias、AMP 状态、RNG、非法参数和异常行为；FP32 累加不能被外层 autocast 悄悄变成 BF16 中间输出。
4. 分别验证核心 backward 的拒绝与 bias-only 梯度；任何新增真实输入/权重梯度能力都需独立公式和数值验收，不能凭前向通过宣称训练支持。
5. 扩展本轮原型到原测试的 128×128 blocks，添加输入/权重/scale 形状、静态 scale、per-tensor、空输入、非连续、非有限值及已加载 provider 的边界；受支持/不受支持路径必须清晰。
6. 在普通 AttrPatch 注册、ONLY/DISABLE、签名与版本门控回归通过后，运行原始 FP8Linear 节点及独立数值测试；再评估内存、同步和 Python block-loop 代价。不要把仅形状通过作为验收。

## 环境与收尾

默认 HF 缓存和项目挂载的 df 均报告可用空间 0；本轮小源码写入仍成功，但大下载和编译存在真实资源风险。只清理了本任务此前创建失败的 `/tmp/tma-hf-extras-mvshhhq_`，当前隔离测试环境和所有已有模型缓存/报告均保留。后续较大验收需要可用磁盘空间。

撤回候选后的 quick-check、mypy（72 个源码文件）通过，见 quality-after-withdrawal.log、mypy-after-withdrawal.log。既有已验收适配未撤回；本轮没有宣称两个 FP8Linear 失败已关闭。

后续进展：正确的 [动态 block FP8 实现](TRANSFORMERS_MUSA_FP8_BLOCK_2026-10-10.md)已通过两个原始线性层节点和独立数值/梯度边界/图回放验收。本文保留此前候选撤回与语义分析，不能把被撤回代码重新启用。
