# Continued-pretrain / DPO 数据

脚本使用本地切片，不在训练时访问 Hub：

| 用途 | 数据集 | 本地文件 | 许可证 / revision |
|---|---|---|---|
| continued-pretrain | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) `wikitext-2-raw-v1` | `/home/mount/sam.chen/datasets/ms_swift_preference/raw/wikitext2-train.parquet` | CC-BY-SA-3.0/GFDL，`b08601e04326c79dfdd32d625aee71d232d685c3` |
| DPO | [trl-lib/ultrafeedback_binarized](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized) | `/home/mount/sam.chen/datasets/ms_swift_preference/raw_hf2/data/train-00000-of-00001.parquet` | 数据集卡未声明许可证，`47124cb5778f5d50de1c7676a412828f3ea7c555` |

当前脚本默认每次取 256 条。`DATA_LIMIT` 可调整切片大小；`PT_SOURCE` 和 `DPO_SOURCE`
可覆盖文件路径。DPO 转换保留真实 chosen/rejected 对，不从 SFT 答案伪造负样本。

下载文件约 6.1 MB 和 130.7 MB。视觉 DPO 数据 `openbmb/RLAIF-V-Dataset` 单个 parquet
约 1.1 GB，本轮没有下载；需要视觉偏好训练时应另行准备包含 `videos` 的偏好数据。
