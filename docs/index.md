# CellDrifting 文档索引

CellDrifting 根据药物分子表示、剂量和同细胞系、同板的 DMSO 对照，预测 24 小时小分子处理后的单细胞表达分布。全量 Tahoe-100M 基准覆盖 48 条细胞系、353 个药物母体组和 3 个剂量（`0.05 / 0.5 / 5.0 μM`），在统一协议 `v2-2a` 下评估新药（`new_drug`）、新细胞系（`new_line`）、已知组合（`combo`）和双新（`double_new`）四项任务。

## 导航

| 主题 | 文档 |
|---|---|
| 仓库总览、安装、运行命令与验证/测试主表 | [README](../README.md) |
| 项目概览与模块分工 | [项目概览](handover/project_overview.md) |
| 数据来源、划分口径、14,000 基因轴与数据包格式 | [数据与预处理](handover/data_and_preprocessing.md) |
| Pathway-Residual VAE 定版架构、权重与消融成绩 | [VAE 定版说明](vae_specification.md) · [VAE 消融详表](vae_ablation_table.md) |
| CellDrifting 生成建模、统一评分协议与对比基线 | [建模与评测](handover/modeling_and_evaluation.md) · [基线使用说明](../celldrifting/baselines/README.md) |
| 交互式可视化流程图（HTML） | [总体流程](pipeline.html) · [数据与划分](data_and_split.html) · [CellDrifting 生成器](celldrifting_generator.html) · [评测器与基线](evaluator_and_baselines.html) |

## 冻结清单与数据说明

| 内容 | 入口 |
|---|---|
| 原始表达分片与元数据说明 | [RawData README](../RawData/README.md) |
| 处理后数据集与 DMSO 分片说明 | [ProcessedData README](../ProcessedData/README.md) · [VAE 数据包格式](../ProcessedData/tahoe_full_vae/README.md) |
| 基因轴与通路排名清单 | [基因轴筛选记录](../Runs/Tahoe_full_features_20261121/基因轴筛选记录.md) · [gene_axis_14000.csv](../Runs/Tahoe_full_features_20261121/gene_axis_14000.csv) · [pathway_rank.csv](../Runs/Tahoe_full_features_20261121/pathway_rank.csv) |
| 药物母体归并与三剂量覆盖 | [drug_label_to_parent.csv](../Runs/Tahoe_full_drug_identity_20261121/drug_label_to_parent.csv) · [parent_groups.csv](../Runs/Tahoe_full_drug_identity_20261121/parent_groups.csv) · [dose_triplets.csv](../Runs/Tahoe_full_drug_identity_20261121/dose_triplets.csv) |
| 官方划分角色表与规模汇总 | [划分与评分协议](../Runs/Tahoe_full_axis_split_20261121/划分与评分协议.md) · [condition_roles.csv](../Runs/Tahoe_full_axis_split_20261121/condition_roles.csv) · [final_role_counts.csv](../Runs/Tahoe_full_axis_split_20261121/final_role_counts.csv) |
