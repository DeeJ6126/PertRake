# PertRake 建模与评测说明（冻结精简架构版）

[文档索引](../index.md) · [项目概览](project_overview.md) · [数据与预处理](data_and_preprocessing.md) · [消融模块说明](../../celldrifting/model/ablations/README.md) · [正式划分与评分协议](../../Runs/Tahoe_full_axis_split_20261121/划分与评分协议.md)

## 1. 冻结精简三组件架构（`Pure RDKit ECFP4-count Option 0`）

经严格消融与奥卡姆剃刀决策，主架构不再采用旧版 `Stage 0 / Stage 1 / Stage 2` 编号，按功能清晰拆分为三部分（完整规格总参数量 `55.2M` = `40.24M` 冻结 VAE + `14.96M` 训练 / `13.35M` 推理活跃锚点 + `0` 读出参数；**100% 零外部预训练模型**，与全部 5 类基线同属纯 RDKit 分子输入类别，基线用 1,024-bit 二值 FCFP4/Morgan，主模型用 2,048 维 `log1p` ECFP4-count）：

### 1.1 Pathway-Structured VAE（`HardMaskPathwayVAE`，`40.24M` 参数，仅 DMSO 训练）
- 默认权重为 `Dense2048_D512`（14,000 输入基因 → 768 Reactome 硬掩码通路 + 256 残差 = 1,024 维潜变量），候选小模型为 `E1024_D512`（`28.00M`）。
- **在精简架构中的核心功能**：将高稀疏原始 DMSO 对照（`94.5%` 精确零值）解码为严格正、低噪且保留生物共表达结构的单细胞表达比例 $q^{(0)}_{ig} > 0$，使在对照中观测为零的基因在乘性缩放与 Poisson 抽样中保持正支撑。在单种子 7-View `test_locked combo` Top-50 强扰动条件上，直接对原始 `X_ctrl` 做 IPF（`Raw X_ctrl + IPF`）相对 `VAE + Drift OFF + Poisson-IPF` 会使 `SWD` 恶化 `+38%`（`0.18925 → 0.26111`；低三分位无明显差别 `0.10895 vs 0.10825`）。
- **科学边界表述**：在 `validation` 掩码消融（`fig4d_vae_ablation.json`）中，Reactome 硬掩码与度数匹配 `RandomMask` 在预设等效界内表现相当（且 `pert_swd_64d` 改善 `-0.0351`），相对 `Unmasked Dense` 显著降低 `pert_nll`（`-0.0097`，`val_dmso_nll -0.0095`）与 `pert_top50_deg_rmse`（`-0.0306`），但 `pert_swd_64d` 略高（`+0.0117`, CI `[0.0045, 0.0186]`）。将其定位为**稀疏生物结构先验**（实测通路偏移自编码保真度 `pw_shift_r = 0.9871`，靶通路宏 AUROC 仅 `0.554`），不将其夸大为药物靶点通路的因果证明。
- 加载接口：`celldrifting.model.load_frozen_vae`（支持 `CELLDRIFTING_VAE_CKPT` 或 `--vae-ckpt`）。

```python
from celldrifting.model import load_frozen_vae

vae = load_frozen_vae("/path/to/Dense2048_D512/best.pt", vae_dir="/path/to/ProcessedData/tahoe_full_vae", device="cuda")
```

### 1.2 Basal-Gated Population Anchor（`celldrifting.model.pop_head.StructuredPopResponseNet`，`13,347,028` 推理 / `14,958,292` 训练参数）
- **输入**：同系同板 DMSO 摘要（潜变量均值/标准差 + 64 维 PCA + 基因基础均值 `dmso_cp10k`）、**纯 RDKit `ecfp4_count`（2,048 维，`normalize_drug_views=True`）**与 3 级剂量特征（`0.05 / 0.5 / 5.0 μM`）。
- **结构**：双编码器 + 上下文交互融合（`interaction_dropout=0.35`）+ 单调剂量程序门控（`_monotonic_gate`）+ 小幅双向残差 + 低秩基因表达预测头（`main_rank=256, res_rank=128, cell_rank=64, drug_only_rank=64`）+ **3 标量 `AsymmetricBasalGate`**（对正向/负向效应分别按基础表达 `log1p(dmso_cp10k)` 做方向特异门控；7-View 底座 3 种子测试消融单独为 `new_line` 贡献 `+1.27` 分，`ECFP4-count` 同底座消融待跑核实）。
- **训练期辅助头说明**：`StructuredPopResponseNet` 在训练期保留 `1.61M` 参数的辅助 `delta_z` 潜偏移监督头；**在冻结精简架构（Option 0）的推理阶段，通过 `StructuredPopResponseNet.predict_mean()` 直接跳过 `_neural_delta_z`，不调用也不使用该分支**（单测 `tests/test_simplified_core.py` 强制断言推理零调用 `_neural_delta_z`）。

### 1.3 Calibrated `Poisson-IPF` Readout（`celldrifting.model.infer` + `ipf_balance`，`0` 学习参数）
给定 DMSO 解码得到的单细胞比例矩阵 $Q^{(0)} \in \Delta^{N \times G}$ 与群体锚点预测的目标均值 $\hat{\mu} \in \Delta^G$：
1. **Pre-Poisson 4 步截断 IPF（交替缩放，近似 I-projection）**：在行和为 1 与列均值等于 $\hat{\mu}$ 之间交替缩放 4 轮（首步对全零且目标为正的基因列补入目标支撑），将连续单细胞比例校准至目标群体边际；
2. **DMSO-Only Library-Size Poisson 采样**：仅从**同条件匹配的 DMSO 对照池**有放回抽取细胞文库大小（严禁读取扰动池文库大小），生成计数并归一，恢复单细胞零值稀疏度与基因均值–方差标度（`r = 0.9993`）；
3. **Post-Poisson 4 步截断 IPF**：再次交替缩放 4 轮以**大幅减小**有限样本（256 细胞）Poisson 采样带来的群体均值随机漂移（末步执行行归一，严格保证每个细胞行和位于 CP10K 单纯形上，列均值近似匹配 $\hat{\mu}$；首步补支撑机制亦可能填充全零正目标列）。
- **输出术语与耗时规范**：最终输出准确称为**“校准后的单细胞表达谱（calibrated expression profiles）”**，而非原始整数 UMI 计数。在 v1 7-View 模型的 NVIDIA A800 单卡实测中，无 Drifting 端到端单条件（256 细胞 × 14,000 基因）耗时为均值 `5.48 ms`（中位 `3.83 ms`）；冻结 `ECFP4-count Option 0` 的精确端到端与读出分项耗时将在后续实测并单独报告。

---

## 2. 已消融 / 退役组件与简化历史（透明披露）

以下组件已全部迁移至 [`celldrifting/model/ablations/`](../../celldrifting/model/ablations/README.md)，默认主线零导入；完整 3 种子消融数据及探索日志归档于 [`archive_v1_celldrifting_drifting_7view/scores/V1_BENCHMARK_AND_ABLATION_SCORES.md`](../../archive_v1_celldrifting_drifting_7view/scores/V1_BENCHMARK_AND_ABLATION_SCORES.md)：

1. **Stage 2 Drifting（`AnchoredDriftingNet`, `8.13M`）**：在 7-View 底座 3 种子 `test_locked` 上相对关闭 Drifting（`Option 0`）仅 `+0.007`（`63.378` vs `63.371`），7/8 均值指标差异 `≤ 1e-5` → 退役。
2. **`B1a Pathway-FiLM`（`2.36M`）及过夜实验 Track 1/2 变体**：在 7-View 底座上 `B1a` 相对 `Option 0` 仅 `+0.037`（`63.408` vs `63.371`），7/8 均值指标差异 `≤ 1e-5`（`macro SWD -0.97%`，`combo SWD -1.89%`）；过夜 `t2_ood_dropout_invvar + t1_decoder_pca64` 在验证集 3 种子上方差大（`±0.120`，`t = 0.97`）→ 退役。
3. **Route B/C 分子核先验（`drug_kernel.py`、`KernelHybridPopNet`、`UnifiedCellDriftingPopNet`）**：实测确认 `pop_C3_a_plus_basal/best.pt` 实际 `model_type='route_a'`（无核先验），且在全量测试上已被定版为单模型底座 → `Route B/C` 退役归档。
4. **7-View 分子表征（含 3 个外部预训练化学 LM）→ 纯 RDKit `ecfp4_count`**：3 种子**7 项均值指标**双簇自举（`7-View − ECFP4-count`）显示 7-View 在 `new_drug`（`+0.421`, 95% CI `[+0.017, +0.798]`）和 `combo`（`+0.091`, 95% CI `[+0.035, +0.155]`）存在微小正收益，`double_new`（`+0.113`, `[-0.223, +0.417]`）跨 0，`new_line`（`-0.107`, `[-0.286, +0.063]`）上纯 `ECFP4-count` 3/3 种子更高；同开 Drifting 的官方 8 指标总分差为 `63.378 − 63.302 = +0.076`。为彻底消除外部预训练模型依赖并与 5 类基线保持同 RDKit 输入类别，主动简化为纯 RDKit `ecfp4_count`（并在论文 Methods 中透明披露此消融后简化过程）。

---

## 3. 统一评测协议 `v2-2a`

官方评测入口位于 `celldrifting.evaluation`：
- 每条件预测 **256 个细胞**，固定三轮抽样种子 `71042 / 71043 / 71044` 评分后取平均；
- 四项任务（`new_drug`、`new_line`、已知药×已知系未见配对 `combo`、`double_new`）**等权（各 0.25）**汇总为综合分；
- 单任务包含 8 项指标：群体 `log1p MAE`、64 维 PCA `SWD`、前 50 DEG `log1p RMSE`、剂量差分 `RMSE`、DEG 方向准确率、药物特异性 Pearson、细胞系特异性 Pearson 与药物辨识度 `drug_pds`；
- 所有误差类指标以同条件官方协议基线（匹配 DMSO + 训练集平均药效）为参照换算为 `100B/(B+E)`。

## 4. 对比基线与 `--split` 切换

全部 5 类对比模型集中维护在 [celldrifting/baselines/](../../celldrifting/baselines/README.md)，均使用纯 RDKit 分子指纹：
- 覆盖全 4 任务：`Fingerprint-NN`、`PRnet`、`STATE-ST`（`6k` 主结果 + `96k` 伴随对照）；
- 仅适用已知细胞系 2 任务（`new_drug`、`combo`，其余任务及补充子集严格屏蔽为 `N/A`）：`chemCPA v2`、`PerturbNet–Morgan`。
- 主模型推理模块（`celldrifting.model.infer`）与全部基线推理入口统一通过 `--split validation|test_locked` 切换验证集与锁定测试集，默认均为 `validation`，且训练数据流默认 `allow_test=False` 严防测试集泄漏。
