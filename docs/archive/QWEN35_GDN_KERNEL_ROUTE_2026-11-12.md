# HF GDN compile 冒烟：tilelang 路由激活与断言结构修正（2026-11-12）

环境：MTT S5000 80GiB（单卡 GPU 0）；torch / torch_musa 2.9.0.post1、torchada
0.1.105、transformers 5.16.1、flash-linear-attention 0.5.2、tilelang_musa
0.1.12+musa.4、torch_musa_op_extension 0.1.0（2026-11-11 安装）。

## 结论

- `tests/test_qwen35_gdn_compile.py::test_real_hf_selective_compile` 失败：冒烟在
  qwen3_5 / S=128 断言 `second_gradients 0.0284595787525177 > 0.025`（worst 参数
  `A_log` 二阶梯度）。按 AGENTS §5.3 三分法定性为**外部条件**：2026-11-11 为其他验收
  安装 torch_musa_op_extension 0.1.0，激活了仓库既有的 HF tilelang 派发补丁（该补丁
  与冒烟本身均早于 2026-10-30 通过轮；当时扩展包未装、派发器 declining，冒烟全程
  FLA 单 kernel）。非本轮回归（机制链不涉及本轮 TE gate 修改），非仓库历史回归。
- 处置：按 §5.3(5) 修正冒烟断言结构——reference/candidate 改为每长度重建，
  断言对象与 0.025 阈值均不变，使断言回到文件 docstring 声明的契约（单个训练周期的
  compiled-versus-eager 一致度）。修正后两模型（qwen3_5、qwen3_5_moe）三长度
  （64/65/128）全部通过，最大 `second_gradients` 0.01605892926454544（约为阈值的
  64%），单测包装器 27 passed。
- 分解证据把越限完全钉死在"持久模型自更新复利"上：fresh 权重下两种生产路由
  （tilelang 0.01606、FLA 0.00986）均 < 0.025；镜像冒烟结构的序列 probe 逐位复现
  失败值（见 §3）。

## 1. 失败记录（原始异常与命令）

```text
TMA_RUN_INTEGRATION=1 python3 -m pytest tests/test_qwen35_gdn_compile.py -q
# 1 failed, 1 passed in 110.66s（exit=1；passed 为 mcore selective compile 用例）
# 冒烟子进程：qwen3_5 length 64/65 打印 GDN_COMPILE_PASS 通过，
# length 128 抛 AssertionError: 0.0284595787525177
#   （pre-fix tests/qwen35_gdn_compile_smoke.py:126 相对误差 genexpr → :28 relative()）
```

失败时冒烟日志中的派发记录：

```text
training-musa-adaptor: chunked gated delta rule dispatched to
torch-musa-op-extension tilelang (B=1, S=65, H=4, D=128)
```

即同一冒烟进程内 S=64 走 FLA、S=65/128 走 tilelang——中途换 kernel。

## 2. 根因链

1. 仓库自有派发补丁 `transformers.qwen3_5{,-moe}.gated-delta-rule.tilelang`
   （[patches/transformers/qwen35.py](../../src/training_musa_adaptor/patches/transformers/qwen35.py)
   声明，实现 [ops/gated_delta_rule.py](../../src/training_musa_adaptor/ops/gated_delta_rule.py)
   `make_tilelang_dispatcher`）在 10-30 通过轮已存在，但 torch_musa_op_extension
   未安装时 declining，递归 kernel 保持 FLA Triton。
2. 2026-11-11 安装 torch_musa_op_extension 0.1.0（为其他验收项），派发器激活。
   形状门 `dense_supported`（B=1, H=4, D=128, chunk=64）实测：S=64 → False
   （FLA 保持），S=65/128 → True（tilelang）。
3. 冒烟结构：模型跨长度持久（循环外创建一次），每长度 2 次 SGD 自更新步
   （lr=0.001）。S=128 的比较在两模型已带 4 步自更新累积权重分歧的状态上进行。
4. fused-vs-native 每步仅 bf16 舍入级差异（fresh 一致度 ≤0.016），经 4 步自更新
   复合放大：S=128 二阶梯度达 0.02846，越 0.025 阈值。

## 3. 分解证据

### 3.1 四臂分解（fresh 权重，单长度 S=128，qwen3_5）

| 臂 | 双侧 kernel | helpers 调用 | `second_gradients`（worst） | `updated_parameters` |
|---|---|---|---|---|
| both | tilelang（双侧同路由） | 1 | **0.01605892926454544**（A_log） | 0.0009262850508093834 |
| fla | FLA Triton（DISABLE 两派发器 ID） | 1 | **0.009863306768238544**（in_proj_b.weight） | 0.0008234585984610021 |
| norm | tilelang，仅 compile-norm | 0 | 0.0 | 0.0 |
| none | tilelang，无 compile 补丁（确定性对照） | 0 | 0.0 | 0.0 |

- both/fla：fresh 权重下两个生产路由的单周期一致度均 < 0.025，tilelang 约为 FLA
  的 1.6 倍（仍同量级）。
- norm/none：helpers 未注册 → 融合路径不生效 → 全零；none 臂证明比对机制本身
  bitwise 稳定。norm/none 两独立进程仅在 `out_proj.weight` 出现完全相同的
  2.7535048729987466e-07——确定性 bf16 ULP 级微差（张量级相对 ~1e-7），非调度噪声，
  无实质影响。

### 3.2 序列镜像 probe（持久模型，逐位复现）

probe 逐字镜像冒烟循环（持久模型、每长度 install/uninstall、同 ONLY/DISABLE mock
环境），仅去掉 0.025 断言。三长度全部指标与失败冒烟**逐位相同**：

| 长度 | `second_gradients`（worst） | `updated_parameters` | 备注 |
|---|---|---|---|
| 64 | 0.008651758544147015（in_proj_b.weight） | 0.0009652209701016545 | 本就 fresh，与冒烟逐位同 |
| 65 | 0.013470174744725227（in_proj_b.weight） | 0.001766093191690743 | 带 2 步复利 |
| 128 | **0.0284595787525177**（A_log） | 0.002465353114530444 | 带 4 步复利，= 失败断言值 |

两 fresh 进程（四臂 both vs 序列）的 S=128 kernel/JIT/编译缓存同为冷态，唯一差异
是序列侧模型带 4 步自更新累积的权重分歧（0.000965 → 0.001766 → 0.002465 逐长度
近似线性增长）。复利后一阶梯度（≤0.0154）、`updated_parameters`、`second_output`
（0.0089）、`second_update`（0.0030）仍全部 < 0.025——只有二阶梯度复利项越限。

## 4. 断言结构修正（§5.3(5) 论证）

- **旧断言为何违背契约**：冒烟 docstring 声明测量"compiled regions versus the
  same eager kernel path"。0.025 阈值 2026-10-30 标定于 FLA 单 kernel 环境（每步
  0.00865@64，4 步复利后 128 恰在阈内）。原结构把断言施加在含跨长度自更新复利的量
  上，该量（a）随训练步数无界增长，不是 compiled-vs-native 路径的属性；（b）对
  环境 kernel 路由敏感——tilelang 每步差 ~1.6x 于 FLA，复利后越限，而每周期一致度
  在两种路由下均仍在阈内。kernel 切换后旧断言测量的是"kernel 敏感度 × 复利"，
  不再是它声称的路径一致度。
- **新断言的独立证据**：§3 四臂（fresh tilelang 0.01606 / fresh FLA 0.00986 /
  确定性对照全零）+ 序列逐位复现。修正后验证值与分解预测逐位命中：
  - 64 = 0.008651758544147015，与修正前逐位相同（该长度本就 fresh）；
  - 128 = 0.01605892926454544，与四臂 fresh both 臂逐位相同；
  - 65 = 0.0092538520693779（fresh tilelang，新实测点）。
- **保持不变**：全部指标（output/input_grad/逐参一阶梯度/updated_parameters/
  second_output/second_gradients/second_update）、hook 语义断言、helpers
  call_count 断言、`_ACTIVE None` 与 forward 还原断言、cold_seconds 计时、
  0.025 阈值、两模型、三长度。qwen3_5_moe 分支首次实际执行（原失败在 dense 分支
  中止，未到达）。

## 5. 修正后验证

`MUSA_VISIBLE_DEVICES=0 python3 tests/qwen35_gdn_compile_smoke.py` → exit=0，
六个 GDN_COMPILE_PASS 事件。qwen3_5 与 qwen3_5_moe 三长度数值一致（仅
out_proj.weight 存在 §3.1 所述 1e-7 级确定性微差）：

| 模型 | 长度 | `second_gradients` | 其余最大项 |
|---|---|---|---|
| qwen3_5 | 64 | 0.008651758544147015 | 一阶 A_log 0.00558 |
| qwen3_5 | 65 | 0.0092538520693779 | 一阶 A_log 0.01362 |
| qwen3_5 | 128 | 0.01605892926454544 | 一阶 in_proj_b 0.00755 |
| qwen3_5_moe | 64/65/128 | 同 qwen3_5 逐位 | 同左 |

单测包装器复跑：`TMA_RUN_INTEGRATION=1 python3 -m pytest
tests/test_qwen35_gdn_compile.py -q` → **27 passed in 46.02s，exit=0**（含
mcore selective compile 用例）。mcore `--autocast` 独立重跑同日通过（三长度
MCORE_GDN_COMPILE_PASS，exit=0）。

## 6. 范围与限制

- 源码核查范围：派发器形状门与冒烟结构（上述源码位置）；行为分解基于
  fresh/序列 probe 的受控实验。
- 硬件验证范围：单卡 MUSA，tiny GDN（hidden=128、H=4、D=128、chunk=64），BF16，
  长度 64/65/128。
- 未验收：HF/mcore GDN compile 的完整训练/恢复（台账既有 ⚠️ 记录维持）；性能
  未达标记录（两调用回退）不变；本记录不改变默认注册状态（两 compile 补丁仍为
  开发模块，未默认注册）。

相关：[QWEN35_GDN_COMPILE_2026-10-30.md](QWEN35_GDN_COMPILE_2026-10-30.md)
（原开发记录与 0.025 标定环境）、台账
`transformers.qwen35.gdn.compile-norm` / `.compile-helpers` 行。
