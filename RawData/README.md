# Tahoe 原始数据

表达来源为 Hugging Face 的 `tahoebio/Tahoe-100M`，固定版本为 `2dc57900b7981cfcf5e211527169a0b006546a95`。

| 位置 | 数据 |
|---|---|
| 服务器 `<DATA_ROOT>/RawData/Tahoe/full_expression/` | 已下载 3,388 个 Parquet，从 `train-00000-of-03388.parquet` 到 `train-03387-of-03388.parquet` |
| 服务器 `<DATA_ROOT>/RawData/Tahoe/metadata/` | 逐细胞 `obs_metadata.parquet` |
| 本机 `RawData/Tahoe/metadata/` | 供查阅的样本、药物、细胞系和基因元数据及下载记录 |

[下载脚本](../scripts/download_tahoe_full.sh) · [纳入与数据流程](../docs/handover/data_and_preprocessing.md) · [VAE 数据包](../ProcessedData/tahoe_full_vae/README.md)
