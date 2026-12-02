# v1 `CellDrifting`（Drifting + 7-View + Route B/C + Pathway-FiLM）完整跑分与消融档案

> **数据口径说明**：所有指标均直接核自锁定评估 JSON 与服务器实验日志（协议 `v2-2a`，4 任务等权 `0.25`，3 抽样种子 `71042/71043/71044`，14,000 基因）。区分 **单训练种子** 与 **3 独立训练种子（`42 / 43 / 44`，报告均值 ± 样本 SD）**。

---

## 1. v1 主基准成绩（`test_locked`，`locked_test_summary_all9.json`）

> 注：下表中 `CellDrifting (v1, single, s42)` 对应 `Runs/CellDee_RouteC/pop_C3_a_plus_basal/best.pt`（实测 `model_type='route_a'` + `drug_only_rank=64` + `AsymmetricBasalGate`，7-View）配 `drifting_C_swd_transport` + `Poisson-IPF`；其 3 种子均值见第 2 节（`63.378 ± 0.088`）。

| Model | Scope | Training Runs | Overall | `combo` | `new_line` | `new_drug` | `double_new` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CellDrifting (v1, 3-member ensemble)** | All 4 tasks | 3-member ens. | **64.054** | **73.703** | **69.556** | **56.794** | **56.164** |
| **CellDrifting (v1, single, s42)** | All 4 tasks | 1 run (s42) | **63.280** | 73.140 | 68.115 | 56.496 | 55.369 |
| Fingerprint-NN (0-param, RDKit) | All 4 tasks | Deterministic | 52.792 | 57.739 | 57.413 | 48.004 | 48.012 |
| Protocol Baseline (DMSO + train mean Δ) | All 4 tasks | Deterministic | 52.413 | 55.251 | 50.248 | 53.405 | 50.746 |
| PerturbNet–Morgan (RDKit) | Seen lines (2 tasks) | 1 run | N/A | 56.329 | N/A | 49.552 | N/A |
| PRnet (RDKit) | All 4 tasks | 1 run | 48.889 | 53.510 | 49.404 | 47.654 | 44.986 |
| chemCPA v2 (RDKit) | Seen lines (2 tasks) | 1 run | N/A | 50.516 | N/A | 47.726 | N/A |
| STATE-ST (6k, primary, RDKit) | All 4 tasks | 1 run | 44.175 | 45.666 | 44.845 | 43.453 | 42.735 |
| STATE-ST (96k, companion, RDKit) | All 4 tasks | 1 run | 39.588 | 42.432 | 40.213 | 38.373 | 37.334 |

---

## 2. v1 完整 3-Seed（`42/43/44`）组件与读出消融（`test_locked`）

来源：`Runs/Fig4_ablation/` 与 `b1a_pathway_film_test_summary.json`。所有行均为 3 个独立训练种子的精确均值 ± SD。

| Variant | Active Components | Overall (mean ± SD) | `combo` | `new_line` | `new_drug` | `double_new` | Macro SWD (↓) | Macro DEG RMSE (↓) | `nl` Line Spec r | `nd` Drug Spec r | `nd` Drug PDS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`7-View + B1a Pathway-FiLM`** | VAE + 7V Anchor + FiLM (2.36M) + PIPF | **63.408 ± 0.090** | 73.139 | 68.165 | 56.721 | 55.606 | **0.13636** | 0.2668 | 0.3369 | 0.0300 | 0.5122 |
| **`7-View + Stage 2 Drifting`** | VAE + 7V Anchor + Drifting (8.13M) + PIPF | 63.378 ± 0.088 | 73.094 | 68.132 | 56.698 | 55.587 | 0.13745 | 0.2668 | 0.3369 | 0.0300 | 0.5122 |
| **`7-View Option 0 (Drift OFF)`** | VAE + 7V Anchor + PIPF (**无 Stage 2**) | 63.371 ± 0.090 | 73.071 | 68.130 | 56.693 | 55.589 | 0.13769 | 0.2668 | 0.3369 | 0.0300 | 0.5122 |
| **`ECFP4-count + Drifting`** *(注: 目录旧名 `fcfp4_only`)* | VAE + **纯 RDKit `ecfp4_count`** + Drifting + PIPF | 63.302 ± 0.070 | 73.028 | **68.253** | 56.394 | 55.531 | 0.13803 | 0.2683 | **0.3442** | 0.0212 | **0.5184** |
| **`7-View + Shuffled FP`** *(376药双射置换阴性对照)* | VAE + 7V(打乱指纹) + PIPF | 63.116 ± 0.070 | 73.071 | 68.174 | 56.024 | 55.194 | 0.13957 | 0.2696 | 0.3385 | 0.0056 | 0.5121 |
| **`KO Basal Gate (7-View)`** | 去掉 3 标量 `AsymmetricBasalGate` | 62.861 ± 0.093 | 72.735 | 66.858 | 56.551 | 55.300 | 0.13796 | 0.2748 | 0.2852 | 0.0251 | 0.5106 |
| **`KO Poisson (Smooth-IPF)`** | Drift OFF + 无 Poisson 采样（连续均值） | 59.020 ± 0.092 | 68.184 | 63.515 | 52.652 | 51.728 | 0.47163 | 0.2668 | 0.3369 | 0.0300 | 0.5122 |
| **`KO post-IPF (Poisson only)`** | Drift OFF + Poisson 后不做二次 IPF | 57.086 ± 0.039 | 64.256 | 60.589 | 52.377 | 51.121 | 0.13878 | 0.2827 | 0.1419 | 0.0082 | 0.5141 |
| **`KO Gene Anchor (Drift + Shared-Poisson)`** | 仅潜空间锚点 + Drifting + Poisson（无基因均值锚点） | 53.458 ± 0.020 | 59.085 | 54.389 | 51.442 | 48.916 | 0.15865 | 0.4000 | 0.1703 | 0.0047 | 0.5109 |
| **`KO Gene Anchor (Drift + Native Decode)`** | 仅潜空间锚点 + Drifting + 连续解码 | 53.283 ± 0.025 | 60.838 | 53.738 | 50.966 | 47.592 | 0.48705 | 0.3898 | 0.1854 | 0.0125 | 0.5082 |

### 关键诊断结论（均基于 7-View 底座 3 种子实测；`ECFP4-count Option 0` 同底座消融待跑核实）
1. **为何保留 3 个精简核心组件**：
   - 去掉 **Gene Anchor**（组合对照：`KO Gene Anchor [Drift + Shared-Poisson]` vs `7-View Option 0`）：`-9.91` 分（`DEG RMSE 0.2668 → 0.4000`）；
   - 去掉 **post-IPF**（同底座配对）：`-6.29` 分（`nl Line Spec r 0.3369 → 0.1419`）；
   - 去掉 **Poisson 读出**（同底座配对）：`-4.35` 分（`SWD 0.13769 → 0.47163`，恶化 `3.43×`）；
   - 去掉 **3 标量 `AsymmetricBasalGate`**（7-View 底座配对）：`-0.51` 分（`new_line` 单任务暴跌 `-1.27` 分，`nl Line Spec r 0.3369 → 0.2852`）；
   - **Pathway-VAE + Poisson-IPF 完整路径对比 `Raw X_ctrl + IPF`**：见第 3 节，在单种子 7-View `test_locked combo` Top-50 强扰动上，两条完整路径之间 `SWD` 差 `+38%`（`0.18925 → 0.26111`；该对比同时改变 VAE 正支撑与额外 Poisson 再采样，低三分位无明显差异 `0.10895 vs 0.10825`）。
2. **为何退役 Stage 2 Drifting / `B1a Pathway-FiLM`**（7-View 底座）：
   - `Drifting (8.13M)` 相对 `Option 0` 仅 `+0.007`；`B1a (2.36M)` 相对 `Option 0` 仅 `+0.037`；两者的 7 项均值指标与 `Option 0` 差异 `≤ 1e-5`（`macro SWD` 分别改善 `-0.17%` 与 `-0.97%`，`B1a` 的 `combo SWD` 改善 `-1.89%`）。
3. **为何将 7-View 精简为纯 RDKit `ECFP4-count`（诚实双簇自举与口径区分）**：
   - **同开 Drifting 的官方 8 指标总分差**：`7-View + Drifting (63.378)` − `ECFP4-count + Drifting (63.302)` = **`+0.076`**（注：不可把 `7-View OFF 63.371` 直接减 `ECFP4 + Drifting 63.302 = +0.069` 当成纯特征差，冻结版 `ECFP4-count OFF` 仍待配套运行确认）。
   - **3 种子 2,000 次 `(parent_group × cell_line)` 配对双簇自举**（`check_7v_vs_fcfp4_boot.py`，**7 项均值指标**任务分差 `7-View − ECFP4-count`，四任务等权均值 `+0.1295`）：
     - `new_drug (44×36)`: `+0.421`, 95% CI `[+0.017, +0.798]`（未跨 0；`DEG/MAE/Sign` 显著，`PDS` 与 `Spec r` 跨 0）
     - `combo`: `+0.091`, 95% CI `[+0.035, +0.155]`（未跨 0）
     - `double_new`: `+0.113`, 95% CI `[-0.223, +0.417]`（跨 0）
     - `new_line`: `-0.107`, 95% CI `[-0.286, +0.063]`（跨 0，`ECFP4-count` 3/3 种子反超）
   - 结论：**不能宣称 7-View 零贡献**，而是为了消除全部 3 个外部预训练化学 LM、与全部 5 类基线保持同 RDKit 输入类别，主动接受微小均值分数代价换取零外部预训练极简架构。

---

## 3. 全谱系 4 路 Drifting 与 `Raw X_ctrl + IPF` 诊断（单种子 7-View `test_locked combo`, 223 条件；三档各按效应强度均匀分箱取 60 条件，另取 Top-50 最强扰动）

来源：`full_spectrum_4way_drift_check.log`（注：`Raw X_ctrl + IPF` 对真实原始 DMSO 计数直接做 4 步 IPF，无 VAE 解码、无额外 Poisson 再采样，保留原始计数零模式）。

| Effect Regime | DMSO Control SWD | Raw `X_ctrl` + IPF | **VAE + Drift OFF + PIPF (保留)** | VAE + Drift ON + PIPF (退役) | Pure Latent Drift (No Anchor) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Low tertile (`n=60`) | 0.13737 | 0.10895 | 0.10825 | 0.10819 | 0.12033 |
| Mid tertile (`n=60`) | 0.16625 | 0.11855 | 0.10714 | 0.10715 | 0.12427 |
| High tertile (`n=60`) | 0.24580 | 0.17424 | **0.13851** | 0.13650 | 0.16310 |
| **Top-50 strongest** | 0.39671 | **0.26111** | **0.18925** (`-27.5%` vs Raw) | 0.18680 (`-1.3%` vs OFF) | 0.23234 |

---

## 4. 验证集探索与退役变体档案（`validation` ONLY，零 `test_locked` 偷看）

### 4.1 Route B 验证集探索（`Runs/RouteB_PathwayVAE/`）
- **B1 (`Pathway-FiLM`)**（全量 `13,094` 验证条件，等权 4 任务综合分）：
  - `Drift OFF (Option 0)`: `63.542` (`macroSWD = 0.14188`)
  - `Stage 2 Drifting (8.13M)`: `63.551` (`macroSWD = 0.14152`)
  - `B1b Pathway-FiLM-Gated`: `63.545` (`macroSWD = 0.14177`) — 门控在 OOD 过拟合
  - `B1a Pathway-FiLM (2.36M)`: `63.583` (`macroSWD = 0.14036`) — 全 4 任务均胜 Drifting，但 3 种子锁定测试仅 `+0.037` vs `Option 0`，经奥卡姆剃刀退役。
  - *口径备注*：早期 2026-11-25 验证 JSON 中记录的 `65.071 / 65.061` 使用了旧版非等权任务权重，按当前 Protocol `v2-2a` 严格四任务等权换算后即为上述 `63.551 / 63.542`。
- **B2 (VAE 通路微调 — NO-GO)**：核实现有 `HardMaskPathwayVAE` (`Dense2048_D512`) 通路偏移自编码保真度已达 `pw_shift_r = 0.9871`；额外对齐损失 / `ScoreSkip` 反而同时恶化 `dmso_nll`、`swd64` 与 `target_pw_auc`（`0.550 → 0.520`）。
- **B3 (Stage 1 Reactome 瓶颈药物头 — NO-GO)**：`b3b` 仅将 `val new_drug PDS` 从 `0.5577` 推至 `0.5613 (+0.0036)`，但导致 `combo` 下跌 `-0.37`。

### 4.2 2026-12-02 过夜验证实验（`overnight_20261202_val_report.json` & `phase0_disjoint_oracle_audit.json`）
- **Phase 0 无重叠细胞分半 Oracle (`n=40`)**：在严格无细胞重叠下，强扰动 bin 中 `B1a` 协方差误差 `Cov = 5.629` 高于无重叠 `ORACLE-Z HalfA/B = 3.418 / 3.430`（`DMSO-Null = 3.414`），证实协方差差距真实存在；但低秩/协方差调制在验证集上未能有效跨 OOD 泛化。
- **Phase 1–2 全量 13,094 条件验证集排名**：
  - `t2_ood_dropout_invvar + t1_decoder_pca64`: `63.6758`, `macroSWD = 0.13990`
  - `t2_ood_dropout_invvar + b1a`: `63.6580`, `macroSWD = 0.14057`
  - `basePop + t1_decoder_pca64`: `63.5990`, `macroSWD = 0.13974`
  - `basePop + t1_shared_lr16_diaginnov`: `63.5863`, `macroSWD = 0.14023`
  - `b1a_baseline`: `63.5825`, `macroSWD = 0.14036`
  - `NB-gate` (`2/4` 胜率) 与 `Exp-Tilting` (`0/4`) 均在 Phase 1 淘汰。
- **Phase 3 3-Seed 验证集检验（淘汰依据）**：
  - `t2_ood_dropout_invvar + t1_decoder_pca64`: **`63.6458 ± 0.1202`** vs `b1a_baseline`: **`63.5686 ± 0.0230`**（配对 `t = 0.97`，高种子方差且 `seed 44` 为负增益 `-0.068`）→ **直接淘汰，未触碰 `test_locked`**。

---

## 5. Pathway-VAE 掩码消融成绩（`fig4d_vae_ablation.json`，保留于新主线）

在 `validation` 72 个扰动条件上（3 种子 `HardMask` vs 5 掩码 × 2 初始化 `RandomMask` vs 3 种子 `Unmasked Dense`；预设等效界 `δ_NLL=0.003`, `δ_RMSE=0.02`, `δ_SWD=0.01`）：
- `HardMaskPathwayVAE` (`40.24M`): `val_dmso_nll = 0.14445 ± 0.00015`, `pert_nll = 0.14430 ± 0.00011`, `pert_top50_deg_rmse = 0.5490 ± 0.0008`, `pert_swd_64d = 0.5051 ± 0.0024`, `target_pw_auroc = 0.5540 ± 0.0036`
- `RandomMask-VAE` (`40.24M`, `n=10`): `val_dmso_nll = 0.14382 ± 0.00013`, `pert_nll = 0.14362 ± 0.00013`, `pert_top50_deg_rmse = 0.5517 ± 0.0021`, `pert_swd_64d = 0.5402 ± 0.0023`, `target_pw_auroc = 0.5191 ± 0.0483`
- `Unmasked Dense-VAE` (`40.61M`, `n=3`): `val_dmso_nll = 0.15397 ± 0.00040`, `pert_nll = 0.15402 ± 0.00037`, `pert_top50_deg_rmse = 0.5795 ± 0.0014`, `pert_swd_64d = 0.4933 ± 0.0036`
- **诚实定位**：相对 `RandomMask`，`HardMask` 在 `pert_nll (+0.00068, CI [+0.00061, +0.00076])` 与 `pert_top50_deg_rmse (-0.0028, CI [-0.0062, +0.0009])` 上落入预设等效界，且 `pert_swd_64d` 显著改善（`-0.0351, CI [-0.0408, -0.0297]`）；相对 `Unmasked Dense`，`HardMask` 显著改善 `pert_nll`（`-0.0097, CI [-0.0100, -0.0094]`；`val_dmso_nll -0.0095`）与 `pert_top50_deg_rmse`（`-0.0306, CI [-0.0347, -0.0264]`），但 `pert_swd_64d` 略差（`+0.0117, CI [+0.0045, +0.0186]`，超出等效界）。因此不宣称“零重建代价”，而是如实定位为带上述指标权衡的稀疏结构先验（不夸大为靶点通路因果证明）。

---

## 6. v1 单卡 A800 推理耗时参考（`table2_timing_a800_v1.json`，基于 v1 7-View 模型实测）

- 单条件（256 细胞 × 14,000 基因，NVIDIA A800 80GB）：
  - v1 完整链路（含已退役 Drifting `1.560 ms`）：实测端到端 `9.93 ± 0.42 ms`（中位 `9.78 ms`；GPU 分项之和 `5.454 ms`，其中 `stage1_pop_anchor = 2.473 ms`, `stage2_1nfe_drifting = 1.560 ms`, `stage0_vae_decode = 0.838 ms`, `poisson_sampling = 0.124 ms`, 单次 `ipf_4steps = 0.459 ms`）
  - v1 无 Drifting 链路（`celldrifting_nodrift_ipf`）：实测端到端均值 **`5.48 ms`**（中位 **`3.83 ms`**）。
  - *注：冻结 `ECFP4-count Option 0`（启用 `predict_mean()` 跳过 `delta_z` 后）的端到端与读出（含 pre/post 两次 IPF）分项耗时须在新模型上直接重测，不再以 v1 差值推算。*
