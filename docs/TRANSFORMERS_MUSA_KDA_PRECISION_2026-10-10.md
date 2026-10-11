# GLM5 Next KDA FP32 精度修复（2026-10-10）

本轮继续定位原始 `Glm5NextModelTest::test_recurrent_layers_mask_padding_on_continued_forward` 的 MUSA 失败。冻结正式补丁后原节点已通过；没有改上游源码、断言、容差、mask 或缓存行为。独立反向验收已通过：长度 7/65 的输出、最终状态与六类输入梯度均对照 CPU double 递归参考通过，False→True→False 精度缓存恢复完全一致。最终冻结源码复验同样通过，见 `kda-precision-final.log` 与 `kda-final-evidence.json`。

## 根因与修改

当前 Triton 3.2 MUSA 后端的 `default_dot_input_precision` 是 tf32。只关闭 Torch/muDNN TF32 并不能影响这些 Triton 默认 dot。已有 `triton.fla.fp32-chunk-ieee` 为八个 GDN/公共状态核注入局部 IEEE 编译选项，本轮发现两项遗漏：

- KDA 另外使用自己的 W/U、块间内积、反向核以及 GLA 输出核，未在白名单中。
- KDA W/U 重算无需保存 gated query 时合法地传 `q=None`。原代码用 dict.get 的默认参数选择 k，只处理 q 键不存在的情况，导致有效 k 没有参与精度检查。

在同一 ID 上将明确的内核名单从 8 扩展到 14；q 为 None 时检查 k。新增六个目标：

| 模块 | JIT 内核 |
|---|---|
| fla.ops.kda.wy_fast | recompute_w_u_fwd_kda_kernel |
| fla.ops.kda.chunk_intra | chunk_kda_fwd_kernel_inter_solve_fused |
| fla.ops.kda.chunk_intra | chunk_kda_bwd_kernel_intra |
| fla.ops.kda.chunk_bwd | chunk_kda_bwd_kernel_dAv |
| fla.ops.kda.chunk_bwd | chunk_kda_bwd_kernel_wy_dqkg_fused |
| fla.ops.gla.chunk | chunk_gla_fwd_kernel_o |

保留触发条件：BT=64、plain MUSA FP32 Tensor、mudnn.allow_tf32=False。保留显式 `TRITON_F32_DEFAULT` 和 launch 精度参数的优先级。其他 kernel、设备、dtype、chunk 大小及 TF32=True 委托原路径；不重试失败 kernel，不修改全局编译器或环境。两项编译选项作为 JIT 特化参数区分缓存。

这不是把 KDA 改写为 CPU 或递归计算；所有 tensor、autograd 与状态仍沿原 FLA 路径。IEEE 可能有性能代价，首次特化编译较慢；本轮只有小输入前向测量，不宣称训练提速。

## 源码与版本

门控保持 Triton ==3.2.0、fla-core ==0.5.2、torch_musa ==2.7.1；实际 torch 为 2.7.1，Transformers 5.16.1（93c8b7b485963a10800c91f55304db6be211c2bd），硬件 MTT S5000。

对照 PyPI 官方 fla-core 0.5.1/0.5.2 sdist，校验发行档案 SHA256，再读取 KDA W/U、intra、forward、backward 和 GLA 源码。当前安装的五份目标/调用方文件与 0.5.2 档案逐字节一致。0.5.1/0.5.2 同名 kernel 的 AST 不同，不能据名称相同扩大门控；部分 Python 调用链相同。发行 URL、档案哈希、文件哈希、目标比较见报告证据 `kda-source-audit/`。既有 Triton JIT option/cache 核查见 2026-10-08 GDN 精度记录。

## 证据与复现

证据根目录：相邻 `transformers-musa-report/development/20261010-recurrent-padding/`。独立检出本仓库需另取该报告目录。

- `current/`：本轮起始 MUSA 原始失败，最大 logits 偏差约 5.47e-5。
- `no-tf32.log`：单独关闭 Torch TF32 仍失败。
- `ieee-solve.log`：三角求解常量本来就是 ieee，单改常量不能修复其他默认 dot。
- `launch_probe.json`：记录有效 FP32 k 存在但 q=None 的 W/U 启动未收到 IEEE 选项；GLA 输出等其它启动参数一并保留。
- `musa-ieee-fixed/`：只补部分内核的中间失败，未删除。
- `musa-ieee-r2/`：最终六内核加 q=None 修复的冻结源码、事件、命令、JUnit；原节点 1 passed。
- `kda-0.pt` 至 `kda-2.pt`：实际模型 full/prefill/continued 输入，用于固定数据重放，避免随机模型差异干扰归因。
- `tests/kda_precision_smoke.py`：独立 CPU double 逐 token 递归参考；覆盖长度 7/65、最终状态、q/k/v/g/beta/初始状态梯度与 False→True→False 精度缓存切换。
- `gdn-regression.log`：已有 GDN 长度 7/65 输出、状态、六类梯度及缓存切换通过，最大梯度差约 7.16e-7。

验收使用以下命令（在 adaptor checkout 执行）：

```bash
TRAINING_MUSA_ADAPTOR_AUTOLOAD=1 TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
  MUSA_VISIBLE_DEVICES=0 python tests/kda_precision_smoke.py
python -m pytest tests/test_fla_precision_launch.py tests/test_patch_signatures.py \
  tests/test_ledger.py -q -m 'not musa'
bash scripts/ci/quick-check.sh
python -m mypy src
```

三个固定模型输入的重放结果见 `fixed-input-replay.json`：补丁前输出误差最高约 8.33e-7、状态误差最高约 8.16e-6；补丁后分别降至 2.66e-10、1.84e-9。比较保持相同 Q/K/V/g/beta/initial state，参考为 CPU double 逐 token 递归。

KDA 独立参考误差（`kda-precision-gradients-r2.log`）：最大输出差 1.49e-8、最终状态差 7.81e-8、梯度差 9.08e-7；最终冻结源码复验最大输出/状态/梯度差分别为 1.81e-8、7.81e-8、9.91e-7。同样输入启用原生 TF32 后输出差约 9.83e-5/1.19e-4。并未放宽断言。

静态与契约检查：487 passed / 1 deselected（独立设备脚本负责被排除的设备验收），quick-check 与 mypy（69 源码文件）通过。

预热成本：固定 `[2,71,2,16]` 模型输入、每组 3 次预热和 10 次同步采样，旧策略中位数 12.17ms，新策略两组中位数 12.66/12.57ms。见 `precision-benchmark.json`。这是共享开发环境的主机计时小算子样本，包含调度开销；不能推广为完整训练吞吐或大输入成本。

## 范围与后续

本轮不会将一个 GLM5 Next 节点通过推广为所有 KDA/GVA、CP、变长、gate fusion、state_v_first 或全部模型通过。BT=32 不在本补丁触发范围。共享 GLA 输出核采用相同 FP32/BT=64 精度规则，但本轮模型验收来自 KDA 调用链，不是 GLA 全模型验收。

诊断时另发现显式 `adaptor.install()` 早于 `import torch` 可触发 torch 半初始化目标查找异常，原日志 `launch-probe.log` 保留；该入口问题与本次数值修复独立，仍需单独回归与处理。
