# PertRake 文档索引（冻结精简架构版）

> **命名与归档说明**：原设计名称 `CellDrifting` 已随 Stage 2 Drifting 退役（现正式定名为 **PertRake**；Python 导入包名 `celldrifting` 暂保留以维持兼容与测试稳定）。旧版 v1（Drifting + 7-View + Route B/C + Pathway-FiLM 探索）的完整设计文档、代码快照、跑分与 v1 图稿已独立归档至 [archive_v1_celldrifting_drifting_7view/](../archive_v1_celldrifting_drifting_7view/ARCHIVE_README.md)（与早期 6 细胞系 [旧项目/](../旧项目/) 完全区分）。

PertRake 根据**纯 RDKit 分子指纹（`ecfp4_count`，2,048 维 `log1p` 标准化计数，零外部预训练模型）**、剂量和同细胞系、同板的 DMSO 对照，预测 24 小时小分子处理后的单细胞校准表达分布。全量 Tahoe-100M 基准覆盖 48 条细胞系、353 个药物母体组和 3 个剂量（`0.05 / 0.5 / 5.0 μM`），在统一协议 `v2-2a` 下评估新药（`new_drug`）、新细胞系（`new_line`）、已知药×已知系的未见配对（`combo`）和双新（`double_new`）四项等权任务。

## 导航（当前精简主线）

| 主题 | 文档 |
|---|---|
| 仓库总览、冻结精简架构、运行命令与验证/测试状态 | [README](../README.md) |
| 项目概览与模块分工（核心 vs 消融隔离） | [项目概览](handover/project_overview.md) |
| 数据来源、划分口径、14,000 基因轴与数据包格式 | [数据与预处理](handover/data_and_preprocessing.md) |
| Pathway-Structured VAE 定版架构、权重与消融成绩 | [VAE 定版说明](vae_specification.md) · [VAE 消融详表](vae_ablation_table.md) |
| 精简三组件建模、统一评分协议与对比基线 | [建模与评测](handover/modeling_and_evaluation.md) · [基线使用说明](../celldrifting/baselines/README.md) |
| 被消融 / 退役代码模块说明（`celldrifting/model/ablations/`） | [消融模块说明](../celldrifting/model/ablations/README.md) |
| 论文规划与图表状态（精简架构更新版） | [论文规划书](../figures/manuscript_5fig_master_plan.md) · [图表状态表](../figures/FIGURES_STATUS.md) |
| 交互式可视化流程图（HTML） | [数据与划分](data_and_split.html) · [评测器与基线](evaluator_and_baselines.html) *(注：旧版 v1 `pipeline.html` 与 `celldrifting_generator.html` 描述含 Stage 2 Drifting 的退役架构，已同步备份至本地归档 `archive_v1_celldrifting_drifting_7view/docs/`，待按 PertRake 精简架构重绘)* |

## 历史归档索引（严禁混淆）

| 归档目录 | 内容与时期 | 入口 |
|---|---|---|
| **v1 `CellDrifting` 旧设计归档** | 2026-11-24 ~ 2026-12-02：Full Tahoe-100M 下的 Stage 2 Drifting + 7-View + Route B/C + Pathway-FiLM 探索与完整 3-seed 消融跑分 | [ARCHIVE_README.md](../archive_v1_celldrifting_drifting_7view/ARCHIVE_README.md) · [V1_BENCHMARK_AND_ABLATION_SCORES.md](../archive_v1_celldrifting_drifting_7view/scores/V1_BENCHMARK_AND_ABLATION_SCORES.md) |
| **早期 `旧项目/`** | 2026-10 ~ 2026-11-23：早期两板六细胞系预处理、DDPM vs Drifting 探索与中期汇报 | `../旧项目/`（原封保留） |

## 冻结清单与数据说明

| 内容 | 入口 |
|---|---|
| 原始表达分片与元数据说明 | [RawData README](../RawData/README.md) |
| 处理后数据集与 DMSO 分片说明 | [ProcessedData README](../ProcessedData/README.md) · [VAE 数据包格式](../ProcessedData/tahoe_full_vae/README.md) |
| 基因轴与通路排名清单 | [基因轴筛选记录](../Runs/Tahoe_full_features_20261121/基因轴筛选记录.md) · [gene_axis_14000.csv](../Runs/Tahoe_full_features_20261121/gene_axis_14000.csv) · [pathway_rank.csv](../Runs/Tahoe_full_features_20261121/pathway_rank.csv) |
| 药物母体归并与三剂量覆盖 | [drug_label_to_parent.csv](../Runs/Tahoe_full_drug_identity_20261121/drug_label_to_parent.csv) · [parent_groups.csv](../Runs/Tahoe_full_drug_identity_20261121/parent_groups.csv) · [dose_triplets.csv](../Runs/Tahoe_full_drug_identity_20261121/dose_triplets.csv) |
| 官方划分角色表与规模汇总 | [划分与评分协议](../Runs/Tahoe_full_axis_split_20261121/划分与评分协议.md) · [condition_roles.csv](../Runs/Tahoe_full_axis_split_20261121/condition_roles.csv) · [final_role_counts.csv](../Runs/Tahoe_full_axis_split_20261121/final_role_counts.csv) |
