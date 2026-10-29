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