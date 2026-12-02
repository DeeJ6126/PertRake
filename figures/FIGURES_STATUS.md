# `figures/` 图表文件状态对照表（2026-12-02 架构冻结后）

> **说明**：`figures/` 目录下现有 `.pptx/.png` 图稿及 JSON 数据生成于 **2026-12-01（v1 `CellDrifting` 含 Stage 2 Drifting + 7-View 版本）**，完整快照已备份至本地归档目录 `archive_v1_celldrifting_drifting_7view/figures_v1/`（详见 [ARCHIVE_README.md](../archive_v1_celldrifting_drifting_7view/ARCHIVE_README.md)）。待运行完 **PertRake** 配套 3 种子 `Pure RDKit ECFP4-count Option 0` 消融后，将按 [manuscript_5fig_master_plan.md](manuscript_5fig_master_plan.md) 统一刷新为定版 v3 图表。

| 图号 | 现有文件（v1 架构快照） | 架构变更影响 | 后续动作 |
| :---: | :--- | :--- | :--- |
| **Fig. 1** | `fig1_celldrifting_architecture_final.{pptx,png}` | **重大更新**：旧图画有已退役的 Stage 2 Drifting、7-View、Kernel Prior 及旧品牌名 | 按 **PertRake** 三组件精简架构（`Pathway-VAE` + `Basal-Gated Population Anchor [ECFP4-count]` + `Calibrated Poisson-IPF`）重绘 |
| **Fig. 2** | `fig2_benchmark_final.{pptx,png}` | **数据刷新**：原主柱为 v1 `7-View + Drifting`；需替换为 3 种子 `ECFP4-count Option 0` | 待配套 3 种子 `ECFP4-count Option 0` 跑完后重算双簇自举 CI 并刷新 |
| **Fig. 3** | `fig3_generalization_final.{pptx,png}` | **数据刷新**：原数据来自 v1 `7-View + Drifting` | 用精简主模型重导出并刷新（保持分半效应量与防 cherry-pick 规则不变） |
| **Fig. 4** | `fig4_v2.{pptx,png}` | **结构+数据更新**：4d (`fig4d_vae_ablation.json`) 保留不变；4a/4b/4c 需切换为 `ECFP4-count Option 0` 配套消融 + 奥卡姆剃刀向上消融对照（注：现有 `build_fig4_pptx.py:191` 与 `fig4_abc_plot_data.json:163` 中遗留的 `FCFP4 only` 误标须在刷图时改为 `ECFP4-count`） | 待配套 3 种子消融跑完后刷新 4a/4b/4c，保留 4d |
| **Fig. 5** | `fig5_v1.{pptx,png}` | **待核验（二次过同一预注册判据，须透明披露）**：v1 `7-View + Drifting` 版本 5a/5c 未过门；需在 `ECFP4-count Option 0` 上重验 5a & 5b（均过关方入正文，5b 主终点为总系特异残差、双向交互为次终点，两版结果均如实报告）并补 3 项探索性生物机制分析 | 精简主模型核验过锁定判据后定稿或体面归入 Extended Data |
