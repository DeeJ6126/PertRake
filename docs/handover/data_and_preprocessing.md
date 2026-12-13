# 全量 Tahoe 的数据与预处理

[回到项目索引](../index.md) · [冻结的划分与评分协议](../../Runs/Tahoe_full_axis_split_20261121/划分与评分协议.md)

## 来源与纳入规则

- 表达来源为 Hugging Face 的 `tahoebio/Tahoe-100M`，固定到 `2dc57900b7981cfcf5e211527169a0b006546a95`。服务器已有 3,388 个 Parquet 表达分片和官方逐细胞元数据。下载位置、命名、字段分别见[下载脚本](../../scripts/download_tahoe_full.sh)和[原始数据入口](../../RawData/README.md)。
- 候选池使用 14 块板、24 小时处理和 `pass_filter == "full"` 的细胞。剂量为 0.05、0.5、5 μM。**合格的实验条件是药物原始标签 × 细胞系 × 剂量 × plate**，要求该条件至少有 100 个扰动细胞，且同系同板至少有 100 个 DMSO。某标签与细胞系在三个剂量上都至少有一块合格板时纳入，各剂量使用自己的合格板。已有的合格条件使用全部细胞。
- 最终得到 48 条细胞系、376 个处理标签、353 个药物划分组、16,998 个三剂量齐全的标签–细胞系组合，共 92,338,638 个扰动细胞。模型输入和逐条件评价保留实际药物标签。母体分组用于一起留出同一母体的形式，并在约定的汇总轴上计算指标。[药物母体表](../../Runs/Tahoe_full_drug_identity_20261121/parent_groups.csv) · [标签到母体](../../Runs/Tahoe_full_drug_identity_20261121/drug_label_to_parent.csv)

## 四种留出任务共用一份训练池

药物组按 **265／44／44** 划分，细胞系按 **36／6／6** 划分，分别对应训练、验证、测试。旧六系的 62／13／13 个药物组沿用原角色，新增药物根据扰动细胞数分档抽样。验证和测试细胞系各来自六种器官，且这些器官在训练系中有代表。三类名单和组合构造均已落盘。随机种子为 20261121。

| 任务 | 留出规则 | 验证扰动细胞 | 测试扰动细胞 |
|---|---|---:|---:|
| 新药 | 留出母体，细胞系在训练中出现 | 8,256,281 | 8,720,462 |
| 新细胞系 | 留出整个细胞系，药物母体在训练中出现 | 7,410,030 | 9,958,991 |
| 新组合 | 两个轴均在训练中出现，留出指定的母体 × 细胞系格子 | 2,081,863 | 1,935,371 |
| 双新 | 同时留出母体和细胞系 | 1,181,295 | 1,674,484 |

新组合在 36 条训练线上按 12 个三线组抽取，每组各选 10 个验证母体和 10 个测试母体。每个格子内的实际标签、剂量和板一起留出。两种验证轴与测试轴的交叉区域作为补充评价。最终训练池有 8,719 个标签–细胞系组合、48,325,263 个扰动细胞。DMSO 独立按细胞系归属，三份数据分别有 **1,650,465／241,106／312,689** 个细胞。[条件角色表](../../Runs/Tahoe_full_axis_split_20261121/condition_roles.csv) · [各角色规模](../../Runs/Tahoe_full_axis_split_20261121/final_role_counts.csv)

生成输入准备时，用去除首尾空白的官方药物标签与细胞系匹配条件角色，再按 plate 和剂量应用合格条件表。剂量与单位来自 `drugname_drugconc`。现有抽取代码用 `plate、sample、cell_line_id` 匹配条件，用板内 `BARCODE_SUB_LIB_ID` 处理细胞身份和质控。服务端的 `audits/dose_coverage/plate_counts.csv` 提供板级合格依据，`audits/full_axis_split/condition_roles.csv` 提供服务器端角色。两表分工见[特征抽取实现](../../celldrifting/vae/features.py)。复现全量编码、训练与评测时，直接从仓库已冻结的 `Runs/Tahoe_full_*` 清单出发即可，无需回溯早期六细胞系阶段的过渡划分表。

## 14,000 个基因与通路

1. 先用 48 条入选细胞系的检出信息建立 36,446 个共同检出基因候选。之后的 HVG 和 DEG 排名在训练表达上拟合。
2. 从训练 DMSO 按同系同板抽样，取得 462,203 个细胞。按板做 Seurat v3 方差标准化，以跨板中位名次为主取前 10,000 个 HVG。
3. 在 29,726 个训练条件上对扰动与同系同板 DMSO 做 Wilcoxon 与 BH 校正。每组最多 500 个扰动细胞和等量 DMSO；扰动抽样总数为 14,251,725。排除已入选 HVG 后，按共同响应与药物特异响应两榜交替取各 2,000 个基因。最终按 `gene_index` 固定 14,000 列，每列对应 Ensembl ID 和 Tahoe token。[基因筛选明细](../../Runs/Tahoe_full_features_20261121/基因轴筛选记录.md) · [冻结列顺序](../../Runs/Tahoe_full_features_20261121/gene_axis_14000.csv)
4. **PertRake 终版解码掩码（`Runs/pertrake_mask_768/`）**：在 14,000 基因轴上合并人类 Reactome 通路（匹配基因数 5–400、覆盖率 ≥20%）与 MSigDB C3 转录因子靶点集（5–400 基因），按 Szymkiewicz–Simpson 重叠度（交集 / 较小集合大小）贪心选取低冗余的 768 个模块（78 条 Reactome + 690 条 MSigDB C3，共 107,855 条非零连接，覆盖 9,002 个基因；参见 `scripts/build_pertrake_mask.py`）。早期的纯 Reactome 方差排序掩码（`Runs/Tahoe_full_features_20261121/pathway_rank.csv` 与 `P768/`）保留作为 Stage-0 历史对照。

这里的 4,000 个额外 DEG 属于模型输入基因的筛选结果。生成模型正式评分另按每个评价条件选择前 50 个合格 DEG，定义见[评测交接](modeling_and_evaluation.md)。

## 现有数据产物

| 服务器路径（相对 `<DATA_ROOT>`） | 内容 |
|---|---|
| `RawData/Tahoe/full_expression/`、`RawData/Tahoe/metadata/` | 表达 Parquet 和官方 metadata；表达中的 `genes` 和 `expressions` 为每行对齐的 token 与计数 |
| `audits/dose_coverage/`、`audits/full_axis_split/`、`audits/gene_intersection/` | 板级计数与覆盖、冻结的划分、共同检出和词表映射 |
| `features/v1/` 与 `features/v1/pathways/` | 已完成的特征统计、筛选结果和通路排名。通路脚本使用该目录中的 Reactome GMT |
| `ProcessedData/tahoe_full_vae/`、`ProcessedData/tahoe_full_vae_test/` | 三套 DMSO CSR 分片。每份 `NNN.npz` 和同名 `.parquet` 的行顺序一致；PertRake 终版 768 模块稀疏掩码随仓发布于 `Runs/pertrake_mask_768/`（历史 `P768/` 掩码仅作归档参考） |

VAE 包保存原始计数和 14,000 基因轴内的 log1p CP10k，`library_size` 是这 14,000 列的计数和。读取 NPZ 的 CSR 示例见[数据包格式](../../ProcessedData/tahoe_full_vae/README.md)。特征筛选阶段所用 CP10k 分母记录在[基因轴筛选记录](../../Runs/Tahoe_full_features_20261121/基因轴筛选记录.md)，生成评分沿用冻结的 14,000 基因轴内归一化。
