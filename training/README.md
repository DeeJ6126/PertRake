# 全库 Tahoe 代码入口

| 任务 | 代码 |
|---|---|
| 原始分片获取 | [下载](download_tahoe_full.sh) |
| 药物母体与划分 | [母体](build_tahoe_full_parents.py)、[药物与细胞系](split_tahoe_axes.py)、[留出组合](split_tahoe_combinations.py) |
| HVG、单条件 DEG 与全局 DEG | [特征统计](tahoe_full_features/features.py)、[全局排名](tahoe_full_features/deg_budget.py) |
| 通路排序与 VAE 数据包 | [训练 DMSO 通路方差](tahoe_full_features/pathway_ranking.py)、[生成两组训练输入](tahoe_full_features/prepare_vae_inputs.py) |

[当前项目状态](../文档索引.md) · [训练输入用法](../ProcessedData/tahoe_full_vae/README.md)。旧六细胞系实现保留于本地 training/conditional_flow_six_lines/；竞品源码位于服务器 CellDee/baselines/upstream/。
