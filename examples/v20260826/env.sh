# 要创建软链，将数据集挂载地址链接到jsonl文件中实际视频地址
# ln -s  /mnt/data/vsai-tk-det /mnt/data/cpfs
set -x

# 挂载要求：
# 挂载路径：/mnt/data/nas/
# 用户路径：/user-ml/luke.gao/
# 文件集类型：nas
# URI：nas://29f3cf4a832-fkk33.cn-wulanchabu.nas.aliyuncs.com
# 只读：否
# 挂载路径：/mnt/data/vsai-tk-det
# 用户路径：/vsai-train-data-sws/vsai-tk-det/
# 文件集类型：cpfs
# URI：bmcpfs://cpfs-29000ukj78d13mrwdoy8j-vpc-ejjaye.cn-wulanchabu.cpfs.aliyuncs.com
# 只读：否

# 基础镜像：


# 仓库地址：https://mlgiti.djicorp.com/plugins/gitiles/mlops_training_platform/+/refs/heads/benchmark/
cd /mnt/workspace/my_efs_root/final_new_gpu_test/mlops_training_platform/sft


# 安装ms-swift 和 megatron
cd Megatron-LM-core_r0.16.1/
pip install -e .
cd ../ms-swift-4.2.0
pip install uv
pip install -e .


cd /mnt/workspace/my_efs_root/final_new_gpu_test/mlops_training_platform/sft

# ============================================================================
# 追加：01_qwen_3.5_9B_1gpu_bs1_ga2_8k.sh 所需的运行环境
# ============================================================================

# ---- 系统依赖：ffmpeg（torchcodec 后端）+ 缺失的 blas/lapack/libGL ----
# apt 安装 ffmpeg 会拉 libgl1；本机 EFS 环境 libGL.so.1.7.0 存在旧硬链接
# 会在 dpkg 备份阶段报 "Invalid cross-device link"，需要绕过后手动补链
apt-get update
apt-get install -y --fix-missing ffmpeg libblas3 liblapack3 || true

# 补上 apt 装不下去的 libGL / libblas / liblapack（放到 /usr/local/lib/extra）
mkdir -p /tmp/deb_extract /usr/local/lib/extra
cd /tmp
apt-get download libgl1 libblas3 liblapack3
for f in libgl1_*.deb libblas3_*.deb liblapack3_*.deb; do
    dpkg -x "$f" /tmp/deb_extract/
done
cp -av /tmp/deb_extract/usr/lib/x86_64-linux-gnu/libGL.so.1.7.0        /usr/local/lib/extra/
cp -av /tmp/deb_extract/usr/lib/x86_64-linux-gnu/blas/libblas.so.3.12.0 /usr/local/lib/extra/
cp -av /tmp/deb_extract/usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3.12.0 /usr/local/lib/extra/
ln -sf libGL.so.1.7.0      /usr/local/lib/extra/libGL.so.1
ln -sf libblas.so.3.12.0   /usr/local/lib/extra/libblas.so.3
ln -sf liblapack.so.3.12.0 /usr/local/lib/extra/liblapack.so.3
echo "/usr/local/lib/extra" > /etc/ld.so.conf.d/extra.conf
ldconfig
rm -f /tmp/libgl1_*.deb /tmp/libblas3_*.deb /tmp/liblapack3_*.deb
ffmpeg -version | head -1   # 校验

# ---- Python 依赖 ----
# torchcodec 必须匹配当前 torch 2.9（0.16.0 是给 torch 2.10+ 的，会报
# undefined symbol: torch_list_size），0.9.1 对应 torch 2.9
# flash-linear-attention 提供 `fla` 包，脚本模型侧需要
# qwen-vl-utils 是 Qwen3.5-VL 的图像/视频前处理工具（自带 av 后端）
pip install "torchcodec==0.9.1"
pip install "flash-linear-attention==0.5.0"
pip install "qwen-vl-utils"
pip install tilelang

cd /mnt/workspace/my_efs_root/final_new_gpu_test/mlops_training_platform/sft

# ============================================================================
# 追加：05_qwen3.5_35b.sh 所需的额外环境（MoE 训练）
# ============================================================================
# 05 脚本用的是 MoE 模型（moe_grouped_gemm / moe_permute_fusion / EP=4），
# Megatron 会走 TransformerEngine 路径，必须装 TE。
# 另外 swift.megatron 依赖 mcore-bridge，1.6.x 需要 megatron>=0.17 的
# `megatron.core.models.hybrid`，本仓库固定 Megatron-LM-core_r0.16.1，
# 只能装 1.0.2（>=1.0.2 是 ms-swift 4.2.0 的下限）。

# ---- 编译期工具（TE 从源码编译 pytorch bindings 时需要）----
pip install wheel setuptools cmake ninja pybind11

# ---- TransformerEngine 2.17.0（torch 2.9+cu130 / H20 sm_90）----
# 参考: /mnt/workspace/my_efs_root/install-claude-olivier/install-te-pytorch.sh
#
# 与该脚本的差异：
#   * 本机 CUDA 13.0（那份脚本是 12.8）→ CUDA_HOME=/usr/local/cuda
#   * 无独立 cudnn wheel（cu13），用 nvidia.cudnn 装出来的 wheel 目录
#   * TE-cu13 有预编译的 C++/CUDA 层（transformer-engine-cu13 wheel），
#     只有 pytorch bindings（transformer_engine_torch）需要现场编译，
#     大概 1~2 分钟；因此 --no-build-isolation 让它看到当前解释器的
#     torch/cudnn。
#   * NVTE_WITH_NCCL_EP=0：TE 2.17 默认 include torch 2.10+ 才有的
#     nccl_dev_cap.hpp，torch 2.9 缺该 header，关掉即可（EP 分支不影响
#     常规训练）。
#   * NVTE_CUDA_ARCHS=90 / TORCH_CUDA_ARCH_LIST=9.0：只编 sm_90，避免
#     编几十分钟。
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export CUDNN_PATH="$(python -c 'import nvidia.cudnn; print(list(nvidia.cudnn.__path__)[0])')"
export CPATH="$CUDNN_PATH/include:${CPATH:-}"
export LIBRARY_PATH="$CUDNN_PATH/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CUDNN_PATH/lib:${LD_LIBRARY_PATH:-}"
export NVTE_FRAMEWORK=pytorch
export NVTE_CUDA_ARCHS=90
export TORCH_CUDA_ARCH_LIST=9.0
export NVTE_WITH_NCCL_EP=0
export MAX_JOBS=16
pip install --no-cache-dir --no-build-isolation "transformer_engine[pytorch]==2.17.0"

# TE 冒烟测试（bf16 + fp8 Linear 前反向）
python - <<'PY'
import torch, transformer_engine.pytorch as te, transformer_engine
from transformer_engine.common.recipe import Format, DelayedScaling
print(f"transformer_engine=={transformer_engine.__version__}")
x = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16)
linear = te.Linear(128, 256, bias=True).cuda().to(torch.bfloat16)
y = linear(x); y.sum().backward()
print(f"  bf16 Linear OK: out={tuple(y.shape)} {y.dtype}")
linear.zero_grad()
with te.fp8_autocast(enabled=True, fp8_recipe=DelayedScaling(fp8_format=Format.HYBRID)):
    y = linear(x)
y.sum().backward()
print(f"  fp8 Linear OK: out={tuple(y.shape)} {y.dtype}")
print("TE SMOKE TEST PASSED")
PY

# ---- mcore-bridge 1.0.2（配合 Megatron-LM-core_r0.16.1）----
# 1.6.x 依赖 megatron.core.models.hybrid（0.17+ 才有），会 ImportError。
pip install "mcore-bridge==1.0.2"

# ---- 修复：把 transformers 拉回 5.5.4 ----
# mcore-bridge 1.0.2 声明 transformers<5.4.0，装完会把 transformers 降到 5.3.0，
# 但 5.3.0 里 qwen3_5_moe.get_rope_index 与 ms-swift packing 路径不兼容
# （packing_row 中每条样本调 get_rope_index，会撞 shape mismatch:
#   value tensor [3, 3204] cannot be broadcast to indexing result [3, 724]）。
# 强行升回 5.5.4；pip 会打依赖冲突警告，运行时 mcore-bridge 无碍。
pip install "transformers==5.5.4"

# 快速 sanity：确认 swift.megatron 能加载
python -c "from swift.megatron import MegatronSftArguments; print('swift.megatron OK')"

# ============================================================================
# 追加：06_qwen3.5_122b.sh 所需的额外环境（Megatron LoRA + flash-attn 后端）
# ============================================================================
# 06 用 `--attention_backend flash` 走 flash-attn（H20 上 TE 2.17 的 cuDNN
# fused-attn 反向有 RESHAPE_MODE BAD_PARAM bug，脚本里显式 NVTE_FUSED_ATTN=0
# 关闭 fused，必须提供 flash-attn 兜底）。

# ---- flash-attn 2.8.3.post1（sm_90 / torch 2.9+cu130）----
# 编译期依赖（wheel/ninja 前面已装，这里补 packaging/psutil/einops）
pip install packaging psutil einops
# 只编 sm_90，MAX_JOBS 拉高；~10 分钟；--no-build-isolation 让它看到当前 torch。
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=9.0
export MAX_JOBS=16
pip install --no-build-isolation "flash-attn==2.8.2"

# flash-attn 冒烟测试
python - <<'PY'
import torch, flash_attn
from flash_attn import flash_attn_func
print(f"flash_attn=={flash_attn.__version__}")
q = torch.randn(1, 128, 4, 64, device='cuda', dtype=torch.bfloat16)
k = torch.randn(1, 128, 4, 64, device='cuda', dtype=torch.bfloat16)
v = torch.randn(1, 128, 4, 64, device='cuda', dtype=torch.bfloat16)
o = flash_attn_func(q, k, v)
print(f"  flash_attn_func OK: out={tuple(o.shape)} {o.dtype}")
print("FLASH-ATTN SMOKE TEST PASSED")
PY

pip install flash-attn-4==4.0.0b11 "nvidia-cutlass-dsl[cu13]==4.4.2"
# 说明：
#   * TE 2.17 的 dot_product_attention/backends.py 会 import
#     `flash_attn.cute.interface`，那个模块由 flash-attn-4 提供
#     （文件路径落在 flash_attn/cute/，与 flash-attn 2.x 共享同一命名空间）。
#     所以 flash-attn-4 必须在 flash-attn 2.8.2 之后装，
#     否则会被 2.8.2 的重装动作清掉。
#   * nvidia-cutlass-dsl 必须钉 4.4.2：4.6.2/4.7.0 里 cutlass.cute.core 移除了
#     `ThrMma`，flash_attn/cute 的 utils.py/block_sparse_utils.py 依赖它，
#     不钉版本 import 会 AttributeError。
python -c "from flash_attn.cute.interface import _flash_attn_fwd; print('flash_attn.cute.interface OK')"
cd /mnt/workspace/my_efs_root/final_new_gpu_test/mlops_training_platform/sft