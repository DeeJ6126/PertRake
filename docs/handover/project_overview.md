# PertRake 项目概览（2026-12-02 精简冻结版）

[文档索引](../index.md) · [数据与预处理](data_and_preprocessing.md) · [建模与评测](modeling_and_evaluation.md) · [v1 旧设计归档](../../archive_v1_celldrifting_drifting_7view/ARCHIVE_README.md)

## 研究目标

输入为小分子药物（纯 RDKit `ecfp4_count` 2,048 维指纹，**零外部预训练模型**）、剂量与匹配的同系同板 DMSO 对照细胞，输出为 24 小时处理后的单细胞校准表达群体（14,000 个基因，CP10K 单纯形尺度）。模型需同时还原群体均值、单细胞分布形态（稀疏度与均值–方差标度），以及不同药物、剂量和细胞系之间的特异性响应差异。

## 冻结精简架构 vs 被消融架构的清晰代码分工

代码统一收归于顶层 Python 包 `celldrifting/`（正式品牌名 **PertRake**；Python 包名 `celldrifting` 暂保留以维持导入稳定）：

| 模块 | 状态 | 职责 |
|---|---|---|
| `celldrifting.data` | **活跃核心** | 药物母体归并、轴划分、条件索引、原始 Parquet 流式读取、潜变量内存映射存储、RDKit 分子指纹、训练摘要与 PCA/VAE 编码 |
| `celldrifting.vae` | **活跃核心** | 14,000 基因特征筛选、Reactome 通路排序与 768 通路 + 256 残差 **Pathway-Structured VAE**（`Dense2048_D512`，`40.24M`，仅 DMSO 训练） |
| `celldrifting.model` | **活跃核心** | 仅保留冻结精简主线：`pop_head.py`（**Basal-Gated Population Anchor**，`StructuredPopResponseNet` + 3 标量 `AsymmetricBasalGate`，默认纯 RDKit `ecfp4_count`，`13.35M` 推理 / `14.96M` 训练）、`train_pop.py`、`infer.py`（**Calibrated `Poisson-IPF` Readout**，`0` 参数，无需 Stage 2 Drifting） |
| `celldrifting.model.ablations` | **已消融隔离** | 独立隔离所有已退役旧组件：`drifting_net.py` / `train_drifting.py`（Stage 2 Drifting）、`pathway_film.py`（`B1a/B1b`）、`drug_kernel.py`、`route_b_pop.py`、`route_c_pop.py`。**默认训练与推理链路零导入本子包**，仅用于 Fig. 4 消融复现与兼容旧 `.pt` 权重 |
| `celldrifting.evaluation` | **活跃核心** | 冻结的官方评测协议 `v2-2a`（参考集构建、8 项指标计算、四任务等权汇总与三轮抽样评分器） |
| `celldrifting.baselines` | **活跃核心** | 全套纯 RDKit 对比基线统一入口（`PRnet`、`chemCPA v2`、`PerturbNet–Morgan`、`STATE-ST`、`Fingerprint-NN`）与防泄漏 DMSO 流式缓存 |

## 阶段进展快照

| 里程碑 | 状态 |
|---|---|
| 全量 Tahoe 划分、14,000 基因轴与 DMSO 数据包 | 已冻结（92,338,638 合格扰动细胞，训练集 48,325,263 细胞） |
| Pathway-Structured VAE 定版（`Dense2048_D512`）与掩码消融 | 已完成训练、独立测试 DMSO 评测及 `HardMask vs RandomMask vs Dense` 消融 |
| 全套对比基线（协议基线 + 5 类纯 RDKit 对比方法） | 验证集与锁定测试集均已完成并核验 |
| v1 `CellDrifting`（Drifting + 7-View + Route B/C + FiLM）消融与奥卡姆剃刀精简决策 | 已完成全部 3 种子消融并归档至 [archive_v1_celldrifting_drifting_7view/](../../archive_v1_celldrifting_drifting_7view/ARCHIVE_README.md)；全票冻结精简版 **`Pure RDKit ECFP4-count Option 0`** |
| 精简冻结版 `ECFP4-count Option 0` 配套 3 种子消融与 3 项探索性生物机制分析 | 脚本已就绪，待 PI 确认后启动运行并据此刷新正文 Figs. 1–4 与主表 |

## 路径与环境约定

仓库代码不包含任何个人服务器路径或硬编码目录。运行训练或评测时，通过命令行 `--root` 或环境变量 `CELLDRIFTING_ROOT` 指定数据与运行输出根目录，通过 `--vae-ckpt` 或 `CELLDRIFTING_VAE_CKPT` 指定定版 VAE 权重路径。
