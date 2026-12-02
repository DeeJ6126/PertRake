# PertRake 论文 5 图全篇执行规划书（v3.1，已吸收 Astra/Fable 审计修订）

> **版本更新（2026-12-02 架构冻结）**：
> 本版替代备份于本地归档 `archive_v1_celldrifting_drifting_7view/docs/manuscript_5fig_master_plan_v1_celldrifting.md`（总览见 [ARCHIVE_README.md](../archive_v1_celldrifting_drifting_7view/ARCHIVE_README.md)）的旧版 v1/v2 `CellDrifting` 规划书。经全套 3 种子锁定消融与验证集探索，主架构正式冻结为 **零外部预训练三组件架构（`Pure RDKit ECFP4-count Option 0`）**：
> 1. **Pathway-Structured VAE**（`HardMaskPathwayVAE`，`40.24M`，仅 DMSO 训练；对 `RandomMask` 在预设界内等效且 `pert_swd_64d -0.0351` 更好，对 `Unmasked Dense` 的 `pert_nll -0.0097` 与 `DEG50 RMSE -0.0306` 更好、`SWD64 +0.0117` 略差；为乘性 IPF 提供严格正支撑，避免强扰动原始零值坍塌）
> 2. **Basal-Gated Population Anchor**（`StructuredPopResponseNet` + 3 标量 `AsymmetricBasalGate`，`13.35M` 推理活跃 / `14.96M` 训练参数，纯 RDKit `ecfp4_count` 2,048 维，与全部 5 类基线同属纯 RDKit 输入类别；推理经 `predict_mean()` 跳过辅助 `delta_z` 头）
> 3. **Calibrated `Poisson-IPF` Readout**（`0` 学习参数，4 步截断交替缩放近似 I-projection + 仅 DMSO 文库大小 Poisson 采样 + 4 步后置缩放，输出校准单细胞表达谱）
>
> **透明简化披露（正文 Methods 必写）**：原设计的 `Stage 2 Drifting`（`8.13M`）、`B1a Pathway-FiLM`（`2.36M`）、`Route B/C` 核先验及 `7-View` 预训练化学 LM 均在检视完测试消融后按奥卡姆剃刀原则朝更简、略低分方向移除；其中 `7-View` 在 7 指标双簇自举的 `new_drug`（`+0.421`, 95% CI `[+0.017, +0.798]`）与 `combo`（`+0.091`, 95% CI `[+0.035, +0.155]`）存在微小正收益，正文须如实报告并归档至 Extended Data，绝不宣称其“零作用”。

---

## 全局叙事主线（5 张主图 + 2 张核心主表 + Extended Data）

| 载体 | 当前状态 | 核心科学问题（一句话定调） | 数据口径与待办 |
| :--- | :---: | :--- | :--- |
| **Fig. 1** | **待按精简架构重绘** | PertRake 如何通过“Pathway-VAE 正支撑 × Basal-Gated 群体锚点（纯 RDKit）× 零参数 `Poisson-IPF` 校准”三组件解耦完成 14,000 基因单细胞化学扰动预测？ | 去掉旧版 Stage 2 Drifting / 7-View / Kernel Prior，改用功能命名与精准参数量（`40.24M` + `13.35M` infer [`14.96M` train] + `0`） |
| **Fig. 2** | **待刷新为 `ECFP4-count Option 0` 3 种子主结果** | 在全量 Tahoe-100M 四轴 OOD 协议（`Protocol v2-2a`）且同属纯 RDKit 输入类别下，极简三组件架构相对 5 类基线的整体与分项表现如何？ | 待跑完配套 3 种子 `ECFP4-count Option 0` 后更新条形图与双簇自举 CI（主对比为 3 种子均值 ± SD；基线标注 `single training run`；可选增补 Fable 建议的“同款 `Poisson-IPF` 读出套用于基线预测均值”解耦对照） |
| **Fig. 3** | **待刷新为 `ECFP4-count Option 0` 导出** | Fig. 2 的优势在 6 条未见细胞系、3 剂量 × 无偏分半效应分层、预设中位条件单基因响应与 44 个未见药上分别保留多少、外推边界在哪？ | 复用既有严格防 cherry-pick 规则与分半交叉验证效应量，以精简主模型重导出 |
| **Fig. 4** | **待更新为精简架构配套消融 + 简化证明** | （a）精简 `ECFP4-count Option 0` 同底座各必需组件（Gene Anchor / post-IPF / Poisson / Pathway-VAE / 3-scalar Basal Gate / 辅助 `delta_z` 头）的净贡献；（b）奥卡姆剃刀向上消融对照（`+Drifting`、`+B1a Pathway-FiLM`、`+7-View` 及同底座 `Shuffled-ECFP4` 阴性对照，注：刷图时修正旧图 `FCFP4 only` 误标）；（c）单细胞分布保真（Mean–Variance & Zeros/Cell，非 UMAP）；（d）Pathway-VAE 掩码消融（`HardMask vs RandomMask vs Dense`，已完备）。 | 待跑完配套 3 种子 `ECFP4-count Option 0` 消融队列 |
| **Fig. 5** | **待在精简主模型上核验 + 补 3 项机制分析** | 在基因表达空间（`new_line` 263 已知药 × 6 未见癌系）中，检验药理机制（5a MoA）、跨癌系特异 TF 靶基因集响应残差（5b），以及 3 项可否证探索性生物机制分析。**严格沿用已锁定 Go/No-Go 判据：5a 与 5b 均过关方入正文 Fig. 5（5b 主终点为总细胞系特异残差相关，双向去中心 `line × drug` 交互残差为必报次终点）；须同时透明报告 v1 `7-View + Drifting` 结果（5a/5c 未过）与 `ECFP4-count` 结果，明确披露这是同一预注册判据的二次核验。** | 用 `ECFP4-count Option 0` 重验 Fig. 5a/5b/5c 并执行 3 项探索性生物机制分析 |
| **Table 1 & 2** | **待汇总** | **Table 1**：精简主模型（3 种子均值 ± SD）与全部基线 4 任务 × 8 指标完整锁定测试表（附 `7-View` / `Drifting` / `FiLM` 对比行入 Extended Data）；**Table 2**：在冻结 `ECFP4-count Option 0` 上直接实测 A800 单卡端到端与分项推理耗时（替换旧版 v1 7-View 计时记录）及参数量表。 | 精简主模型跑完后一次性锁定 |

---

## 下一阶段待执行实验清单（待 PI 批准后启动）

1. **配套 3 种子 `ECFP4-count Option 0` 锁定消融队列**（仓库内脚本 [scripts/experiments/launch_ecfp4_opt0_suite.py](../scripts/experiments/launch_ecfp4_opt0_suite.py)，5 卡并行，预计约 2.5–4 小时）：
   - **主模型与向下消融（同 `ECFP4-count` 底座，3 种子 `42/43/44`）**：
     - `main_ecfp4_opt0`（复用已训 `pop_C3_fcfp4_only_seed{42,43,44}`，零重训，仅跑 `Drift OFF + Poisson-IPF` 评测）
     - `ko_basal_gate`（去掉 3 标量 `AsymmetricBasalGate`，3 种子重训 + 评测）
     - `ko_no_latent_aux`（`--lambda-latent 0.0` 去掉训练期 `delta_z` 辅助头，3 种子重训 + 评测）
     - `ko_poisson_smooth_ipf` & `ko_post_ipf_poisson`（3 种子零重训读出消融）
     - `ko_shuffled_ecfp4`（376 药固定双射置换阴性对照，3 种子重训 + 评测）
     - `Raw X_ctrl + IPF (ECFP4)`（跨强/中/弱扰动核验 Pathway-VAE 支撑价值）
   - **向上消融（复用已有 3 种子锁定结果）**：
     - `+Drifting (ECFP4)`: 已有 `test_C3_fcfp4_only_seed{42,43,44}` (`63.302 ± 0.070`)
     - `+7-View (Option 0 / +Drifting / +B1a FiLM)`: 已有 3 种子锁定结果（`63.371 / 63.378 / 63.408`）
   - **可选高价值解耦对照（Fable 强荐，待 PI 拍板）**：
     - **基线均值 + 同款 `Poisson-IPF` 读出**：将相同零参数 `Poisson-IPF` 套用于各基线预测群体均值，直接验证读出层作为“即插即用单细胞读出”对所有基线的普适贡献，同时彻底消除“主模型优势是否来自读出独占”的审稿质疑；
     - **真实 log-fold-change 空间无门控对照**：检验 `AsymmetricBasalGate` 的 `+1.27` 收益究竟多少来自方向特异调控、多少来自 `log1p` 伪计数几何修正。
2. **3 项可否证探索性生物机制分析**（严格限定探索性口径，开算前写死判据）：
   - **Analysis A（`AsymmetricBasalGate` 分半解剖）**：基于独立分半 DMSO 基础表达检验低基础表达区间下调抑制 vs 上调诱导的方向非对称性，拆解其 `new_line` 增益来自哪类癌种特异表达谱；
   - **Analysis B（预设基因型 × 药物对比与方差分解）**：在 6 条未见测试癌系（各有明确 DepMap 驱动基因型）上对预设靶向药组合做探索性方差分解与驱动基因关联分析（明确披露 6 系分属不同癌种的混杂边界，绝不作因果宣称）；
   - **Analysis C（单调剂量程序门控验证）**：检验 `_monotonic_gate` 随 `0.05 → 0.5 → 5.0 μM` 的程序激活曲线与实测留出条件相邻剂量差方向及幅度的对应关系。
3. **图表刷新与实测耗时**：完成上述实验后，在冻结模型上重测 A800 耗时并统一刷新 Figs. 1–4、Fig. 5（依锁定判据决定正文或 Extended Data）及 Tables 1–2。

---

## 全篇视觉与统计统一纪律（沿用不变）
1. **矢量与印刷**：全部主图采用 `python-pptx` 纯矢量生成（`.pptx` 可编辑源稿 + PowerPoint COM 3000 px PNG 导出），零 Office 阴影，180 mm 满栏印刷宽度下所有字号等效 `≥ 5.0 pt`。
2. **统计红线**：严禁对交叉 `(line × drug × dose)` 做独立样本 Wilcoxon；统一采用双簇自举 `(line, parent_group)` 报告配对差值 95% CI；3 个评估抽样种子在单观测单位内先聚合，绝不充当独立训练重复。
3. **术语红线**：
   - `ecfp4_count` 严格写作 **`ECFP4-count`（2,048-d RDKit）**，绝不误写为 `FCFP4`；
   - 后置 IPF 输出严格写作 **calibrated expression profiles**，绝不误写为原始整数 UMI counts；
   - 4 步 IPF 准确表述为**以 KL 投影为目标的 4 步截断交替缩放（raking）**，不称“精确最小 KL 投影”；
   - `HardMaskPathwayVAE` 准确报告 `fig4d_vae_ablation.json` 对 `RandomMask`（预设界内等效、`SWD64 -0.0351`）和 `Dense`（`pert_nll -0.0097`、`DEG50 -0.0306`、`SWD64 +0.0117`）的实测权衡，不宣称“零重建代价”或靶点通路因果证明。
