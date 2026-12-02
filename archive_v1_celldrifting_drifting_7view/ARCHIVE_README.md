# Legacy Archive: v1 `CellDrifting` Design (Drifting + 7-View + Route B/C Kernel + Pathway-FiLM Probes)

> **重要区分（严禁混淆三大目录）**：本目录仅归档 **Full Tahoe-100M v1 `CellDrifting` 旧设计（2026-11-24 ~ 2026-12-02 上午）** 的设计文档、代码快照、跑分与消融记录及 v1 图稿；**它与 `D:\SRTP\旧项目\` 完全独立、毫无隶属关系**。

## 三个阶段目录的清晰边界

| 目录 | 时期 | 范围与内容 | 当前状态 |
| :--- | :---: | :--- | :--- |
| **[`D:\SRTP\旧项目\`](../旧项目/)** | 2026-10 ~ 2026-11-23 | 早期两板六细胞系预处理、DDPM vs Drifting 对比与 SRTP 中期汇报资料 | **历史封存（原封不动）** |
| **`D:\SRTP\archive_v1_celldrifting_drifting_7view\`（本目录）** | 2026-11-24 ~ 2026-12-02 | Full Tahoe-100M (`Protocol v2-2a`) 下的 **v1 `CellDrifting` 架构**：包含 Stage 2 1-NFE Drifting 传输、7-View 分子表征（含 3 个预训练化学 LM）、Route B/C 多视角核先验，以及后续探索的 `Pathway-FiLM`（`B1a/B1b`）与 `Overnight` 变体 | **已通过奥卡姆剃刀消融退役并归档** |
| **主仓库根目录 (`D:\SRTP\celldrifting\`, `docs/`, `README.md`)** | 2026-12-02 起（定版冻结） | **PertRake 冻结精简架构（Pure RDKit `ECFP4-count` Option 0）**：`Pathway-VAE (40.24M)` + `Basal-Gated Population Anchor (13.35M 推理活跃 / 14.96M 训练，纯 RDKit ecfp4_count 2,048 维)` + `Calibrated Poisson-IPF Raking Readout (0 参数)` —— **100% 零外部预训练模型**，与全部 5 类基线同属纯 RDKit 输入类别 | **当前唯一主线架构** |

---

## 本归档目录结构

```text
archive_v1_celldrifting_drifting_7view/
├── ARCHIVE_README.md                         # 本说明文件（三阶段边界与退役清单）
├── docs/                                     # v1 旧设计文档快照
│   ├── README_v1_celldrifting.md             # 归档前主 README（含 Stage 2 Drifting + Route C 命令与主表）
│   ├── index_v1.md                           # 归档前文档索引
│   ├── project_overview_v1.md                # 归档前项目概览
│   ├── modeling_and_evaluation_v1.md         # 归档前两阶段建模说明
│   ├── celldrifting_generator_v1.html        # v1 生成器交互式流程图
│   ├── pipeline_v1.html                      # v1 全流程交互式流程图
│   └── manuscript_5fig_master_plan_v1_celldrifting.md  # 冻结精简前的 5 图规划书
├── code_snapshot/                            # v1 被消融模块代码快照（注：活跃仓库中仍保留于 celldrifting/model/ablations/ 以支持 Fig. 4 复现）
│   ├── drifting_net.py                       # [已消融] Stage 2 AnchoredDriftingNet (8.13M)
│   ├── train_drifting.py                     # [已消融] Stage 2 Drifting 训练入口
│   ├── drug_kernel.py                        # [已消融] Route B/C 多视角分子核岭回归先验
│   ├── route_b_pop.py                        # [已消融] Route B KernelHybridPopNet
│   ├── route_c_pop.py                        # [已消融] Route C UnifiedCellDriftingPopNet
│   ├── infer_v1_drifting.py                  # 旧版推理脚本（强制要求 --drifting-ckpt）
│   ├── train_pop_v1.py                       # 旧版群体头训练脚本（默认 4-view RDKit / route_a，支持 route_b/route_c）
│   ├── run_celldrifting_eval_v1.sh           # 旧版评测 Shell 脚本
│   └── remote_probes/                        # 远端探索与退役消融脚本
│       ├── probe_b1_pathway_film.py          # [已消融] B1a/B1b Pathway-FiLM 潜空间调制
│       ├── track1_b1_variants.py             # [已消融] 过夜实验 Track 1 (low-rank / decoder-PCA64 / exp-tilting)
│       ├── track2_stage1_variants.py         # [已消融] 过夜实验 Track 2 (OOD dropout + inv-var)
│       └── check_7v_vs_fcfp4_boot.py         # 7-View vs ECFP4-count 双簇自举检验脚本
├── scores/                                   # v1 完整跑分、消融与探索性检验原始数据及汇总
│   ├── V1_BENCHMARK_AND_ABLATION_SCORES.md   # 全部 v1 跑分与奥卡姆剃刀决策依据详表
│   ├── locked_test_summary_all9.json         # v1 锁定测试集 9 模型全指标汇总
│   ├── fig4_abc_plot_data.json               # v1 Fig. 4a/b/c 消融与分布保真绘图数据
│   ├── fig4d_vae_ablation.json               # Pathway-VAE vs RandomMask vs Dense 掩码消融（保留于新主线）
│   ├── b1a_pathway_film_test_summary.json    # B1a Pathway-FiLM vs Drifting vs Drift OFF 3-seed 测试汇总
│   ├── overnight_20261202_val_report.json    # 2026-12-02 过夜验证集实验完整 JSON（零测试集泄漏）
│   ├── phase0_disjoint_oracle_audit.json     # Phase 0 无重叠细胞分半 Oracle 诊断
│   ├── full_spectrum_4way_drift_check.log    # 强/中/弱扰动四路 Drifting 与 Raw X_ctrl+IPF 对比
│   └── table2_timing_a800_v1.json            # A800 单卡耗时拆分（含已退役 Stage 2 Drifting）
└── figures_v1/                               # v1 架构与数据对应的旧版图稿快照
    ├── fig1_celldrifting_architecture_final.{png,pptx}
    ├── fig2_benchmark_final.{png,pptx}
    ├── fig3_generalization_final.{png,pptx}
    ├── fig4_v2.{png,pptx}
    ├── fig5_v1.{png,pptx}
    └── build_fig{1,4}_pptx.py
```

---

## 核心退役决定摘要（2026-12-02 架构冻结）

经 3 种子锁定测试消融、验证集探索及独立评审交叉核验，以下 v1 组件正式退役并从默认主线中移除：

1. **Stage 2 1-NFE Drifting 传输网络 (`AnchoredDriftingNet`, 8.13M 参数)**：
   - 在 7-View 底座上，3 种子锁定测试综合分仅较关闭 Drifting（`Option 0`）高 **`+0.007`**（`63.378 ± 0.088` vs `63.371 ± 0.090`），7/8 项均值指标差异 `≤ 1e-5`（IPF 校准已锚定均值），仅 `macro SWD` 微降 `0.13769 → 0.13745 (-0.17%)`。
2. **Route B/C 分子核岭回归先验与 `UnifiedCellDriftingPopNet`**：
   - 核验 checkpoint 确认 `pop_C3_a_plus_basal/best.pt` 实际配置为 `model_type='route_a'`（无核先验 + `drug_only_rank=64` + `AsymmetricBasalGate`，仅存放于历史目录 `Runs/CellDee_RouteC/`）；`Route B/C` 保留于 `celldrifting.model.ablations` 仅用于复现旧权重与消融对照。
3. **`B1a Pathway-FiLM`（2.36M）及过夜实验 Track 1/2 变体**：
   - 在 7-View 底座上，`B1a` 虽在 3 种子测试集上略胜 Drifting（`63.408 ± 0.090` vs `63.378 ± 0.088`，`macro SWD 0.13636`），但相对 `Option 0` 净增仅 `+0.037` 且 7/8 均值指标差异 `≤ 1e-5`（`macro SWD -0.97%`，`combo SWD -1.89%`）；过夜组合 `t2_ood_dropout_invvar + t1_decoder_pca64` 在验证集 3 种子上 `63.646 ± 0.120` vs `B1a 63.569 ± 0.023`（配对 `t = 0.97`，种子 44 负增益 `-0.068`），未通过奥卡姆剃刀检验。
4. **7-View 分子特征（含 `ChemBERTa-MTR`、`ChemBERTa-MLM`、`MolFormer` 三款预训练化学语言模型）**：
   - **诚实说明**：7-View 并非完全无效——3 种子**7 项均值指标**双簇自举显示其在 `new_drug`（`+0.421`, 95% CI `[+0.017, +0.798]`）和 `combo`（`+0.091`, 95% CI `[+0.035, +0.155]`）上存在微小但统计不为零的正增益（`double_new` CI 跨 0，`new_line` 上纯 `ECFP4-count` 反而在 3/3 种子上略高 `68.25` vs `68.13`）；同开 Drifting 的官方 8 指标总分差为 `63.378 − 63.302 = +0.076`。
   - **精简理由**：全部 5 类对比基线（`PRnet`、`Fingerprint-NN`、`STATE-ST`、`chemCPA v2`、`PerturbNet–Morgan`）均只使用纯 RDKit 指纹（1,024-bit 二值 FCFP4/Morgan）。去掉 3 个外部预训练化学 LM 后，主模型实现 **100% 零外部预训练依赖**，与全部基线同属纯 RDKit 输入类别，同时大幅简化工程复现链路。
