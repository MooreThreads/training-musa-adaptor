> 新基础镜像 `v2.2.0-rc5-20261016` 请先读 [RC5 依赖核对与训练 SOP](MEGATRON_BRIDGE_RC5_QWEN_EXAMPLE_2026-10-19.md)。
> 下文版本与结果保留为历史记录；RC5 已有的 torchada / MATE / TileLang / TVM FFI 不按旧清单降级或重复重装。

> 历史环境与操作记录。当前使用方法见原目录的 README；本文不作为发布支持承诺。

# 上游单测 sweep：在 MUSA 上跑 Megatron-Core 和 Megatron-Bridge 的单元测试

用 training-musa-adaptor 作为补丁系统，批量跑上游 Megatron-LM（core）和 Megatron-Bridge
的单元测试。每个测试文件单独起一个进程，带超时，结果落成 JSON。

本目录：

| 文件 | 作用 |
|---|---|
| `sweep_megatron.py` | 跑 Megatron-Core 的 `tests/unit_tests`：每个文件一个 8 卡 torchrun 会话 |
| `sweep_bridge.py` | 跑 Megatron-Bridge 的 `tests/unit_tests`：每个文件一个 pytest 进程，4 个 worker 各用 2 张卡 |
| `tma_pytest.py` | pytest 入口：先显式启用补丁再跑 pytest，所以镜像里不用安装本包 |
| `mcore_shim.py` | 让 Megatron 源码目录"看起来像装过"：生成带版本号的 dist-info 和 `megatron` 链接 |

## 0. 什么时候用哪个

| 目的 | 做法 |
|---|---|
| 确认补丁没有弄坏上游测试 | 跑 `--engine new` 全量，看汇总（第 6 节）是否与第 8 节的预期结果一致 |
| 只想跑一两个文件 | 用 `--list` 或 `--only`（第 4 节），几分钟出结果 |
| 判断某个失败是不是补丁造成的 | 同一批文件再跑一遍 `--engine none`（不带任何补丁），看同一个用例的结果 |
| 单个用例调试 | 不用 sweep，直接 pytest（第 7 节） |

## 1. 前置条件

- 8 × MTT S5000，**8 张卡都空闲**：两个脚本启动时用 `mthreads-gmi` 检查，有占用就拒绝启动
  （`--allow-busy` 可以强行跳过，一般不要用）。Megatron 与 Bridge 两套都占满 8 卡，不能同时跑。
- 镜像、路径变量、以及三份代码（本仓库、Megatron-LM、Megatron-Bridge）的获取方式，见
  [`examples/megatron_bridge/qwen3_vl/README.md`](../../examples/megatron_bridge/qwen3_vl/README.md)
  的第 1–3 节。本 SOP 假设已按那里的做法准备好：
  ```bash
  export CODE=$WORKDIR/code
  # $CODE/training-musa-adaptor  $CODE/Megatron-LM-core_v0.19.0  $CODE/Megatron-Bridge-0.4.2
  ```
- 以 root 运行（容器里没有普通用户的 passwd 项时，非 root 会在 `getpwuid` 处报错）。
- 容器里要先补齐下面 1.1、1.2 两项。training-suite 镜像（v2.1.7、v2.2.0-rc3 都一样）**不带**这些，
  不补的话 sweep 能启动，但结果全错或极慢（现象见第 9 节）。

**不需要**安装本包、也不需要 venv：`--engine new` 时脚本把本仓库的 `src/` 加到 `PYTHONPATH`，
并通过 `tma_pytest.py` 在导入 torch 和 Megatron 之前调用 `install()`。

### 1.1 补装 Python 包

```bash
python3 -m pip install --no-deps \
    torchada==0.1.86 \
    nvidia-modelopt==0.44.0 pulp==3.3.2 \
    qwen-vl-utils==0.0.14 megatron-energon==6.0.1 multi-storage-client==1.1.0 \
    diffusers==0.40.0 webdataset==1.0.2 braceexpand==0.1.7 s3fs==2026.9.0 \
    bracex==3.0.1 wcmatch==11.0.1 defusedxml==0.7.1 xattr==1.3.0 \
    pynvml==13.0.1 nvidia-ml-py==13.610.43
python3 -c 'import torchada, modelopt.torch.quantization, qwen_vl_utils, megatron.energon; print("OK")'
```

- `torchada`：本包的 torch.cuda 兼容层，Megatron 和 Bridge 都要。没有它 `install()` 直接报
  `MusaUnavailable`，每个文件 15 秒内失败。
- 其余是 Megatron-Bridge 的依赖。最关键的是 `nvidia-modelopt`：Bridge 在 `auto_bridge.py` 里无条件
  `import modelopt`，没有它连 Bridge 的 conftest 都加载不了（每个文件 rc=4、没有任何用例结果）。
- **必须带 `--no-deps`**：`nvidia-modelopt 0.44.0` 声明要 `torch>=2.8`，不加的话 pip 会把镜像里的
  torch 2.7.1 升级掉，torch_musa 随之不可用。装完 `pip check` 会报 modelopt 要 torch>=2.8、s3fs 要
  更新的 fsspec 等版本约束不满足，属预期，不影响测试。
- 版本号与此前验证用的容器一致；需要能访问 pip 源，装在容器里，影响该容器内所有 Python 进程。
- 可选：`pytest-mock` 和 `pytest-timeout` 镜像里也没有。Megatron 有 11 个测试文件用到 pytest-mock 的
  `mocker`（Bridge 没有），没有它时这些用例因找不到 fixture 报错；`pytest-timeout` 只影响少数带
  `@pytest.mark.timeout` 的用例（Megatron 4 个文件、Bridge 5 个），没有它时该标记被忽略，不影响通过与否。
  需要时 `python3 -m pip install pytest-mock`。

### 1.2 准备 `/opt/data`（Megatron 测试数据）

Megatron 的 `tests/unit_tests/conftest.py` 里有一个 session 级、自动生效的 fixture `ensure_test_data`：
只要 `/opt/data` 不存在或为空，它就在**每个测试文件开始前**（8 个 rank 各自）从 GitHub 重新下载
`datasets.zip` 和 `tokenizers.zip`。目录不存在时下载完也写不进去，异常被吞掉、只打印一行（`-q` 下看不到），
下次还会再下。实测每个文件因此多花 3~5 分钟（`test_basic` 175 秒，补好后 20 秒；时间全在第一个用例的
setup 里），364 个文件累计接近一天；需要这些数据的用例也会失败。

一次性准备好，fixture 看到目录非空就直接跳过：

```bash
mkdir -p /opt/data && cd /opt/data
# 就是 conftest 自己下载的那两个文件（共约 13 MB，实测 5 秒）；GitHub 不通时用别处拷来的同名文件即可
# md5：datasets.zip 7e2a617480cfa3638a2cd1a2ed6258c3  tokenizers.zip 3240f4d9f35ea18ed39979f144efb947
wget https://github.com/NVIDIA/Megatron-LM/releases/download/v2.5/datasets.zip
wget https://github.com/NVIDIA/Megatron-LM/releases/download/v2.5/tokenizers.zip
python3 -m zipfile -e datasets.zip .       # 镜像里没有 unzip
python3 -m zipfile -e tokenizers.zip .
rm datasets.zip tokenizers.zip
ls /opt/data                                # 应看到 datasets  tokenizers（约 46 MB）
```

`/opt/data` 在容器里，不在挂载目录上，**换容器后要重新做**。只影响 Megatron 单测，Bridge 不需要。

## 2. 两个引擎

`--engine` 控制这次跑哪套补丁，两个脚本含义相同：

| 值 | 含义 |
|---|---|
| `new` | 启用 training-musa-adaptor |
| `none` | 不启用任何补丁，即镜像原样 |

`none` 用来说明补丁的必要性：不带补丁时，Megatron-Core 0.19 在 Python 3.10 上连
`tests/unit_tests/conftest.py` 都导入不了（`ImportError: cannot import name 'override' from 'typing'`），
整个文件在 15 秒内失败。

## 3. Megatron-Core 单测

```bash
cd $CODE/training-musa-adaptor/scripts/ut_sweep
python3 sweep_megatron.py \
    --ml $CODE/Megatron-LM-core_v0.19.0 \
    --engine new \
    --out $WORKDIR/sweeps/meg-new
```

- `--ml` 是 Megatron-LM 源码目录；不给 `--list` 时，跑其 `tests/unit_tests` 下全部 `test_*.py`
  （core_v0.19.0 共 364 个文件）。
- 版本文件会自动生成在 `<out>/meta/`，读取 `--ml` 目录里的 `package_info.py`，不需要手工准备。
- 每个文件：8 卡 torchrun、单文件超时 900 秒（`--timeout` 可改）、pytest 打出最终汇总后
  120 秒内 torchrun 还没退出就判为"退出阶段卡死"并强制结束，结果不受影响。
- 已完成的文件会跳过，中断后重新执行同一条命令即可续跑；重跑全部用 `--force`。
- 耗时：core 0.19 一轮约 1.5 小时。请用 `nohup ... &` 放后台。

## 4. Megatron-Bridge 单测

```bash
cd $CODE/training-musa-adaptor/scripts/ut_sweep
python3 sweep_bridge.py \
    --bridge $CODE/Megatron-Bridge-0.4.2 \
    --ml $CODE/Megatron-LM-core_v0.19.0 \
    --engine new \
    --out $WORKDIR/sweeps/br-new
```

- 默认跑 `tests/unit_tests` 下除 `diffusion` 之外的全部文件（v0.4.2 共 214 个；含 `diffusion` 是 250 个）。
- 4 个 worker 各占一对卡（`0,1;2,3;4,5;6,7`，`--groups` 可改），只跑不带 `pleasefixme` 标记的用例。
- Megatron-Core 通过 `<out>/mcore_shim/` 提供（一个 `megatron` 链接加版本文件），不把整个 Megatron 目录放上路径，
  否则它的 `examples/`、`tools/` 会遮住 Bridge 自己的同名包。
- 有些 Bridge 测试写死了端口 29500，并行时会冲突。脚本会把冲突的文件挑出来单独重跑一遍，
  冲突时的原始记录保留在 `<out>/results_port_collision/`。
- 耗时：约 20 分钟。

## 5. 只跑一部分

两个脚本都支持：

```bash
--only <路径子串>       # 只跑路径里含该子串的文件，例如 --only transformer/moe
--list <文件>           # 文件里每行一个测试路径，相对 Megatron 或 Bridge 的根目录
--limit N               # 只取前 N 个
```

例如只跑一个 Megatron 文件：
```bash
python3 sweep_megatron.py --ml $CODE/Megatron-LM-core_v0.19.0 --engine new \
    --only unit_tests/test_basic.py --out $WORKDIR/sweeps/one
```

## 6. 看结果

每次 sweep 的输出目录：

```
<out>/
├── manifest.json          # 这次的命令行、版本、引擎、文件数
├── results/<slug>.json    # 每个文件一条记录：rc、耗时、通过/失败计数、失败用例列表
├── results/<slug>.log     # 该文件的完整 pytest 输出（Megatron 是 rank 0 的输出）
└── logs/ 或 scratch/      # 原始日志和各 worker 的工作目录
```

终端会逐个打印 `[序号/总数] PASS|FAIL|TIMEOUT rc=… 耗时 {计数} :: 文件`。

**汇总**（总用例数，加上所有非 PASS 的文件）：
```bash
python3 - $WORKDIR/sweeps/br-new/results <<'EOF'
import collections, glob, json, sys
tot, status, bad = collections.Counter(), collections.Counter(), []
for p in sorted(glob.glob(sys.argv[1] + "/*.json")):
    r = json.load(open(p)); c = r["counts"]
    for k in ("passed", "failed", "skipped"):
        tot[k] += c.get(k, 0)
    tot["error"] += c.get("error", 0) + c.get("errors", 0)
    s = "TIMEOUT" if r["timed_out"] else ("PASS" if r["rc"] == 0 else "FAIL")
    status[s] += 1
    if s != "PASS":
        bad.append(f'{s:7} rc={r["rc"]} failed={c.get("failed", 0)} :: {r["slug"]}')
print(sum(status.values()), "files", dict(status), dict(tot))
print("\n".join(bad))
EOF
```
某个文件具体哪些用例失败，看它的 `results/<slug>.json` 里的 `summary`，或者 `results/<slug>.log`。

## 7. 直接用 pytest 跑单个文件

不想经过 sweep 时，用同样的入口即可（补丁靠 `tma_pytest` 启用）：

```bash
cd $CODE/Megatron-LM-core_v0.19.0
env PYTHONPATH=<版本文件目录>:$PWD:$CODE/training-musa-adaptor/src:$CODE/training-musa-adaptor/scripts/ut_sweep \
    TORCH_DEVICE_BACKEND_AUTOLOAD=1 TRAINING_MUSA_ADAPTOR_ENABLED=1 \
  python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
    -m tma_pytest tests/unit_tests/test_basic.py -o addopts= -q -p no:cacheprovider
```

`<版本文件目录>` 可以直接用某次 sweep 生成的 `<out>/meta`。Bridge 是普通 pytest（不用 torchrun）：
要在一个临时目录里运行，因为它的 conftest 会在当前目录创建并删除 `./nemo_experiments`；
`PYTHONPATH` 用 `<bridge>/src:<out>/mcore_shim:<bridge>`，只暴露 2 张卡（`MUSA_VISIBLE_DEVICES=0,1`）。

## 8. 预期结果与已知失败

在 worker35020 上，Megatron-Bridge 0.4.2 + Megatron-Core 0.19.1 的一轮全量结果约为
**4772 通过 / 72 失败 / 19 错误**。这些失败大多不是补丁造成的：

| 原因 | 说明 |
|---|---|
| nvrx 需要更新的 glibc | 镜像里的 glibc 版本不够，相关文件导入失败 |
| transformers 4.57 没有原生 NemotronH | 相关模型测试无法加载 |
| MT-TE 2.0 缺少 TE ≥ 2.7 的 API | Bridge 用到了新接口 |
| Megatron-Core 0.19 与 Bridge 钉住的 0.17.1 语义不同 | 少量用例的断言依赖旧行为 |
| 测试断言 `device.type == "cuda"` | 在 MUSA 上必然失败 |
| 其余 | 端口冲突、multi-storage-client 未配置、发行 tarball 不是 git 检出等 |

其中还有 1 个来自 deepspeed 补丁：`deepspeed.zero.grad-norm.fp32` 在镜像自带的 vendor DeepSpeed 上找不到
`get_norm_dtype`（该补丁只在社区版 0.19.7 上验证过），会让 `models/test_param_mapping.py` 里 1 个用到
modelopt 的用例失败。
**看到几十个失败不代表出了问题**，判断标准是汇总数字与上面一致、失败的文件没有超出第 6 节汇总里已知的那些。

## 9. 常见问题

| 现象 | 原因与处理 |
|---|---|
| `refusing to start: devices in use ...` | 卡上有别的任务。等它结束，或确认无关后加 `--allow-busy` |
| 每个文件 15 秒失败，日志里是 `MusaUnavailable: ... requires torchada` | 没装 torchada，见 1.1 |
| Megatron 每个文件都要 3 分钟以上，连 `test_basic` 也是；`--durations` 显示时间全在第一个用例的 `setup` | `/opt/data` 没准备，conftest 每个文件都在重新下载测试数据，见 1.2 |
| Bridge 每个文件 10 秒内 rc=4、没有用例结果，日志里是 `No module named 'modelopt'` | 没装 Bridge 的依赖，见 1.1 |
| 每个文件 15 秒就失败，日志里是 `ImportError ... 'override' from 'typing'` | 补丁没有生效。检查是否用了 `--engine new`；若是 `none` 则属正常 |
| `fixture 'mocker' not found` | 没装 `pytest-mock`（Megatron 有 11 个文件用到），见第 1 节 |
| 某个文件一直不结束 | 单文件超时 900 秒后会自动结束并记为 `TIMEOUT`；分布式测试偶尔在退出阶段卡死，脚本会在 pytest 打出汇总 120 秒后强制结束 |
| Bridge 有文件报端口占用 `EADDRINUSE` | 脚本会自动串行重跑一次，看 `results_port_collision/` |

## 10. 本 SOP 的验证状态

在 worker35020 上验证（2026-09-29，training-suite v2.1.7 容器，已补装 1.1 的包、已有 `/opt/data`）。
用镜像自带的 `/usr/bin/python3`、`--engine new`，与此前用 venv 加
entry point 的 sweep 跑同样的文件，逐用例对比：

| 项目 | 结果 |
|---|---|
| Megatron 3 个文件（`test_basic`、`transformer/test_attention_packed_seq`、`fusions/test_swiglu_fusion`），`new` 对原 sweep | ✅ 通过数逐项一致（1、8、2 passed），0 回归、0 修复 |
| Megatron `--engine none` | ✅ 3 个文件都在 15 秒内失败：`ImportError: cannot import name 'override' from 'typing'` |
| Bridge 3 个文件（`training/utils/test_train_utils`、`qwen_vl/.../test_rope`、`models/test_param_mapping`），`new` 对原 sweep | ✅ 83、4、49 passed + 1 failed 逐项一致，0 回归、0 修复、1 个两边都失败 |
| Bridge `--engine none` | ✅ 3 个文件都在启动时失败，没有用例结果 |
| 第 7 节的直接 pytest 命令（Megatron `test_basic`） | ✅ 1 passed |
| 新容器全量 Bridge（214 个文件，第 4 节命令） | ✅ 约 20 分钟跑完，4772 passed / 72 failed / 19 error，与第 8 节完全一致；4 个端口冲突的文件已自动串行重跑（2026-09-30） |
| 新容器全量 Megatron（364 个文件，第 3 节命令） | ⏳ 进行中 |
| 新容器（training-suite v2.2.0-rc3，按 1.1、1.2 补齐后）：Megatron 同样 3 个文件、Bridge 同样 3 个文件，`--engine new` | ✅ 与上面逐项一致（1、8、2 passed；83、49 passed + 1 failed、4 passed）；第 7 节命令 1 passed（2026-09-30） |
| 新容器上不补 1.1、1.2 | ❌ Megatron 每个文件 `MusaUnavailable`；补了 torchada 但没有 `/opt/data` 时 `test_basic` 需 175 秒；Bridge 每个文件 rc=4（缺 modelopt） |
| `pip install pytest-mock` | ⚠️ 没有实际执行 |
| `--groups`、`--workers`、`--experimental`、`--env`、`--force`、`--allow-busy` 等参数 | ⚠️ 未验证 |
