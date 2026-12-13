# VAE 数据包
服务器目录为 `<DATA_ROOT>/ProcessedData/tahoe_full_vae/`，包含 1,650,465 个训练 DMSO 和 241,106 个验证 DMSO，各 212 个分片。划分单位是细胞系。312,689 个测试 DMSO 在同级的 `tahoe_full_vae_test/test/`，共 212 个分片，与训练包使用相同的基因轴及分片格式。

| 文件 | 用途 |
|---|---|
| genes.csv | 14,000 列的顺序，与[冻结基因轴](../../Runs/Tahoe_full_features_20261121/gene_axis_14000.csv)一致 |
| strata.csv | stratum 对应的细胞系、plate、角色和对照细胞数 |
| shards.csv | 分片编号、角色、行数及非零计数 |
| train/NNN.npz、validation/NNN.npz | 共用一套 CSR 行指针 indptr 与列索引 indices；counts 是整数原始计数，log1p_cp10k 为按本细胞的 14,000 基因总计数归一化后的 float32 输入，library_size 为归一化分母 |
| 同编号 .parquet | 与 NPZ 行顺序一致，记录 plate、BARCODE_SUB_LIB_ID、stratum |
| P512/、P768/ | 历史 Stage-0 纯 Reactome 掩码目录；PertRake 终版使用的 768 模块 Reactome + MSigDB C3 稀疏掩码（107,855 连接）位于 `Runs/pertrake_mask_768/` |
| complete.json | 实际细胞数、分片数、基因数和两组潜空间配置 |

在包根目录读取一个训练分片：
```python
import numpy as np
from scipy.sparse import csr_matrix, load_npz

with np.load("train/000.npz") as shard:
    shape = (len(shard["indptr"]) - 1, 14000)
    x = csr_matrix((shard["log1p_cp10k"], shard["indices"], shard["indptr"]), shape=shape)
    counts = csr_matrix((shard["counts"], shard["indices"], shard["indptr"]), shape=shape)
mask = load_npz("../../Runs/pertrake_mask_768/mask.npz")
```

PertRake 终版采用 7.40M 稀疏控制态 VAE（`Runs/pertrake_mask_768`，768 通路/调控模块 + 256 残差潜变量），完整架构与 16 模型消融结果见 [VAE 定版](../../docs/vae_specification.md)。服务器测试包的 `shards.csv`、`strata.csv` 和 `complete.json` 记录测试分片和角色。
