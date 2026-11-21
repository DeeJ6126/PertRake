# VAE 数据包
服务器目录为 /home/shy/CellDee/ProcessedData/tahoe_full_vae。训练与验证的表达分片各存放在 train/ 和 validation/。划分单位是细胞系。测试细胞系在最终推理时编码。

| 文件 | 用途 |
|---|---|
| genes.csv | 14,000 列的顺序，与[冻结基因轴](../../Runs/Tahoe_full_features_20261121/gene_axis_14000.csv)一致 |
| strata.csv | stratum 对应的细胞系、plate、角色和对照细胞数 |
| shards.csv | 分片编号、角色、行数及非零计数 |
| train/NNN.npz、validation/NNN.npz | 共用一套 CSR 行指针 indptr 与列索引 indices；counts 是整数原始计数，log1p_cp10k 为按本细胞的 14,000 基因总计数归一化后的 float32 输入，library_size 为归一化分母 |
| 同编号 .parquet | 与 NPZ 行顺序一致，记录 plate、BARCODE_SUB_LIB_ID、stratum |
| P512/、P768/ | 各自含二值 mask.npz、成员等权 score_weights.npz、按活性方差排序的 pathways.csv |
| complete.json | 实际细胞数、分片数、基因数和两组潜空间配置 |

在包根目录读取一个训练分片：
```python
import numpy as np
from scipy.sparse import csr_matrix, load_npz

with np.load("train/000.npz") as shard:
    shape = (len(shard["indptr"]) - 1, 14000)
    x = csr_matrix((shard["log1p_cp10k"], shard["indices"], shard["indptr"]), shape=shape)
    counts = csr_matrix((shard["counts"], shard["indices"], shard["indptr"]), shape=shape)
mask = load_npz("P512/mask.npz")
```

VAE A 为 512 通路＋512 残差，B 为 768 通路＋256 残差。两组使用相同分片、种子、更新预算和早停规则；对验证细胞系的重建损失等权平均，选择 checkpoint 并比较结构。
