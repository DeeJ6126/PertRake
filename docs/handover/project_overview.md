# CellDrifting 项目概览

[文档索引](../index.md) · [数据与预处理](data_and_preprocessing.md) · [建模与评测](modeling_and_evaluation.md)

## 研究目标

输入为小分子药物、剂量与匹配的同系同板 DMSO 对照细胞，输出为 24 小时处理后的单细胞表达群体（14,000 个基因，CP10K 尺度）。模型需同时还原群体均值、单细胞分布形态，以及不同药物、剂量和细胞系之间的特异性响应差异。

## 核心架构与代码组织

代码统一收归于顶层 Python 包 `celldrifting/`：

| 模块 | 职责 |
|---|---|
| `celldrifting.data` | 药物母体归并、轴划分、条件索引、原始 Parquet 流式读取、潜变量内存映射存储、多视角分子特征、训练摘要与 PCA/VAE 编码 |
| `celldrifting.vae` | 14,000 基因特征筛选、Reactome 通路排序与 768 通路 + 256 残差 Pathway-Residual VAE 训练及 DMSO 评测 |
| `celldrifting.model` | CellDrifting 主模型：群体响应锚点网络（`Route A/B/C`，主版本为 `UnifiedCellDriftingPopNet`）、单步条件 Drifting 传输网络（`AnchoredDriftingNet`）及官方三轮抽样推理接口（`CellDriftingPredictor`） |
| `celldrifting.evaluation` | 冻结的官方评测协议 `v2-2a`（参考集构建、8 项指标计算、层级等权汇总与三轮抽样评分器） |
| `celldrifting.baselines` | 全套对比基线统一入口（`PRnet`、`chemCPA v2`、`PerturbNet–Morgan`、`STATE-ST`、`Fingerprint-NN`）与防泄漏 DMSO 流式缓存 |

## 阶段进展快照

| 里程碑 | 状态 |
|---|---|
| 全量 Tahoe 划分、14,000 基因轴与 DMSO 数据包 | 已冻结（92,338,638 合格扰动细胞，训练集 48,325,263 细胞） |
| Pathway-Residual VAE 定版（`Dense2048_D512`） | 已完成训练及独立测试 DMSO 评测 |
| CellDrifting（Route C 单模型与 3 成员集成） | 验证集（`63.55 / 64.09`）与锁定测试集（`63.28 / 64.05`）均已完成并核验 |
| 全套对比基线（协议基线 + 5 类对比方法） | 验证集与锁定测试集均已完成并核验 |

## 路径与环境约定

仓库代码不包含任何个人服务器路径或硬编码目录。运行训练或评测时，通过命令行 `--root` 或环境变量 `CELLDRIFTING_ROOT` 指定数据与运行输出根目录，通过 `--vae-ckpt` 或 `CELLDRIFTING_VAE_CKPT` 指定定版 VAE 权重路径。
