# 处理数据（ProcessedData）

全量 Tahoe-100M 的 DMSO 训练、验证、测试分片与扰动潜变量缓存存放于 `<DATA_ROOT>/ProcessedData/`（通过 `CELLDRIFTING_ROOT` 或 `--root` 指定）。

- **推荐复现起点**：直接基于仓库中已冻结的清单文件开始构建数据集、编码潜变量、训练和评测，无需依赖任何历史六细胞系归档文件：
  - 划分与条件角色：[Runs/Tahoe_full_axis_split_20261121/condition_roles.csv](../Runs/Tahoe_full_axis_split_20261121/condition_roles.csv)
  - 药物母体归并：[Runs/Tahoe_full_drug_identity_20261121/drug_label_to_parent.csv](../Runs/Tahoe_full_drug_identity_20261121/drug_label_to_parent.csv)
  - 14,000 冻结基因轴与通路排序：[Runs/Tahoe_full_features_20261121/gene_axis_14000.csv](../Runs/Tahoe_full_features_20261121/gene_axis_14000.csv)
- **数据包格式与流程文档**：
  - [全库 Tahoe VAE 数据包格式](tahoe_full_vae/README.md)
  - [数据与预处理流程](../docs/handover/data_and_preprocessing.md)
  - [建模与评测说明](../docs/handover/modeling_and_evaluation.md)
