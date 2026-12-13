# Reproducing PertRake Figures and Analyses

This directory documents the exact software versions, pinned upstream baseline commits, panel-by-panel source data, and verified rendering workflows for the final PertRake manuscript (`22.36M` stored / `20.75M` inference-active parameters: `7.40M` PertRake VAE + `14.96M / 13.35M` Basal-Gated Population Anchor + `0` Calibrated Poisson-IPF parameters).

## 1. Panel-by-Panel Source Data and Supplementary Tables

All compact numerical tables and summaries underlying **Main Figures 1–7** and **Extended Data Figures 1–8** are released under `figures/source_data/` and `figures/supplementary/`:

| Figure / Panels | Source Data Path(s) |
| :--- | :--- |
| **Main Fig. 1** | Vector architecture schematic (`figures/scripts/render_main_fig1_2_3_4_6_7.py --only fig1`) |
| **Main Fig. 2 & Supplementary Table 1** | `figures/source_data/cluster_bootstrap_pertrake.json`, `figures/source_data/locked_test_summary_pertrake.json`, `figures/source_data/fig2d_scaling_1x3.csv`, `figures/supplementary/Supplementary_Table_1_Tahoe100M_Full_Benchmark.csv` |
| **Main Fig. 3** | `figures/source_data/cluster_bootstrap_pertrake.json` (3a per-line profiles), `figures/source_data/pertrake_fig3/fig3a_per_line_pertrake.json`, `fig3b_dose_effect_strat.json`, `fig3c_v4_4tasks_summary.json`, `fig3c_v4_4tasks_scatters.json`, `fig3d_v4_ecdf_pds.json` |
| **Main Fig. 4** | `figures/source_data/fig4a_cluster_bootstrap.json`, `figures/source_data/fig4b_full_4task_summary.json`, `figures/source_data/pertrake_fig4c_3x3.json`, `figures/source_data/fig4c_all_baselines.json`, `figures/source_data/pertrake_new_figs/exp2_vae_bio_referee_summary.json` |
| **Main Fig. 5** | `figures/source_data/pertrake_new_figs/fig5a_l1_surface.csv`, `fig5a_swd_surface.csv`, `fig5a_validation_summary.json`, `fig5b_ed6b_h4_umap.json`, `fig5c_q5_hallmark_delta_sd.csv`, `fig5c_q5_summary.json`, `fig5d_dose_gate_3seed.json`, `fig5e_counterfactual_anova.json`, `fig5f_split_half_budget.json` |
| **Main Fig. 6** | `figures/source_data/pertrake_new_figs/fig6a_moa_retrieval_ci.json`, `figures/source_data/extended_data/ed8c_scaffold_disjoint_retrieval.json`, `figures/source_data/pertrake_fig5/{fig6b_seed_summary,fig5_all4tasks_tf_hm_dose,fig6d_crossline_clustered,fig5e_opentargets_reactome}.json`, `figures/source_data/fig6_external_3x3/fig6fgh_task_metrics.csv`, `figures/source_data/fig6_external_3x3/{sciplex3,op3,mixseq}_summary.json` |
| **Main Fig. 7** | `figures/source_data/pertrake_fig6/fig7_seed_cases.json` |
| **Extended Data Fig. 1** | `figures/source_data/extended_data/ed1_latency_and_params_a800.json`, `figures/source_data/locked_test_summary_pertrake.json` |
| **Extended Data Fig. 2** | `figures/source_data/extended_data/ed2ab_controlled_ablations.json`, `ed2_linear_ridge_test_locked.json`, `ed2_true_zero_vae_summary.json`, `ed2_n2048_variance_reduction.json`, `figures/source_data/locked_test_summary_pertrake.json` |
| **Extended Data Fig. 3** | `figures/source_data/extended_data/ed3_cellgemma_comparison.json` |
| **Extended Data Fig. 4** | `figures/source_data/extended_data/ed4_ed7b_count_bins_and_paired_dmso.json`, `ed2_n2048_variance_reduction.json` |
| **Extended Data Fig. 5** | `figures/source_data/pertrake_new_figs/exp2_vae_bio_referee_summary.json`, `figures/source_data/fig4d_16vae_ablation_summary.json` |
| **Extended Data Fig. 6** | `figures/source_data/pertrake_new_figs/ed6a_plate12_trajectories.json`, `figures/source_data/pertrake_new_figs/fig5b_ed6b_h4_umap.json` |
| **Extended Data Fig. 7** | `figures/source_data/extended_data/ed7a_raking_kl_381.json`, `figures/source_data/extended_data/ed4_ed7b_count_bins_and_paired_dmso.json` |
| **Extended Data Fig. 8** | `figures/source_data/extended_data/ed8ab_collectri_regulons.json`, `figures/source_data/extended_data/ed8c_scaffold_disjoint_retrieval.json` |

## 2. Software Environments and Upstream Baseline Revisions

The PyTorch environment used Linux, Python 3.10.12 (also verified on Python 3.12 / 3.13 for unit tests and figure rendering), PyTorch 2.7.0, CUDA 12.6, and NVIDIA A800 80 GB GPUs. CellFlow used a separate JAX environment (JAX/JAXlib 0.6.2, Flax 0.10.7, Diffrax 0.7.0). Exact pinned upstream commits for all five deep baselines (`CellFlow`, `PerturbNet`, `PRnet`, `chemCPA`, `STATE`) are listed in [`upstream-revisions.tsv`](upstream-revisions.tsv); frozen package lists are recorded in [`pytorch-linux.freeze.txt`](pytorch-linux.freeze.txt), [`cellflow-linux.freeze.txt`](cellflow-linux.freeze.txt), and [`render-windows.txt`](render-windows.txt).

## 3. Reproducing All 15 Figures from `figures/source_data/`

All figure scripts consume `figures/source_data/` strictly read-only and write outputs exclusively to `--out-dir` (default: `figures/rendered/`).

```bash
pip install -e ".[figures]"
# Or on Windows with pinned rendering dependencies (desktop PowerPoint required only for --export-png):
# python -m pip install -r figures/reproduction/render-windows.txt

# Cross-platform: builds Main Fig. 5 + Extended Data Figs. 1–8 (.png) and Main Figs. 1–4, 6–7 (.pptx)
python figures/scripts/render_all_figures.py --out-dir figures/rendered

# On Windows with desktop PowerPoint installed, also export Main Figs. 1–4, 6–7 to 3,200 px wide PNG with collision checks:
python figures/scripts/render_all_figures.py --out-dir figures/rendered --export-png
```

## 4. Core Experiment Workflows

### Validation-set 7 × 7 `[k_pre, k_post]` raking convergence scan (Fig. 5a)

The `[4, 4]` raking schedule is selected on all **5,762 validation *New line* conditions** (6 validation lines: `HS-578T`, `HepG2/C3A`, `NCI-H23`, `RKO`, `SK-MEL-2`, `hTERT-HPNE`) across 3 training seeds (`42, 43, 44`) × 3 sampling draws (`71042, 71043, 71044`) using the production `celldrifting.model.ipf_balance` operator and official `plate → drug → dose → parent_group → line` hierarchy:

```bash
for seed in 42 43 44; do
  python scripts/run_fig5a_validation_grid.py score \
      --root "$CELLDRIFTING_ROOT" \
      --vae-ckpt "$CELLDRIFTING_VAE_CKPT" \
      --pop-ckpt "$CELLDRIFTING_ROOT/Runs/pertrake_anchor/seed${seed}/best.pt" \
      --train-seed "$seed" \
      --out "$CELLDRIFTING_ROOT/Runs/fig5a_validation_7x7"
done
python scripts/run_fig5a_validation_grid.py combine \
    --root "$CELLDRIFTING_ROOT" \
    --out "$CELLDRIFTING_ROOT/Runs/fig5a_validation_7x7"
```

Official hierarchical validation means confirm convergence at `[4, 4]` (`L1 = 4.94 × 10^-7`, `SWD = 0.1191`; indistinguishable from `[6, 6]`, `ΔSWD = 8.3 × 10^-9`).

### Control-only 16-model VAE ablation (Fig. 4d & Extended Data Fig. 5)

The exact 768-module Reactome + MSigDB C3 sparse mask (`107,855` edges, `9,002` covered genes; `78` Reactome + `690` MSigDB C3 TFT modules) is shipped directly under `Runs/pertrake_mask_768/` and can also be rebuilt bit-for-bit alongside 5 Maslov–Sneppen degree-matched random masks from the pinned 2,855-pathway `Reference/ReactomePathways.gmt` and MSigDB v2024.1.Hs `c3.tft.v2024.1.Hs.symbols.gmt` via `scripts/build_pertrake_mask.py --genes-csv Runs/Tahoe_full_features_20261121/gene_axis_14000.csv --reactome-gmt Reference/ReactomePathways.gmt --msigdb-c3-gmt /path/to/c3.tft.v2024.1.Hs.symbols.gmt --out-dir Runs/pertrake_masks --verify-paper-counts`. Train PertRake VAE (`n = 3`), Random VAE (`5 masks × 2 seeds`), and parameter-matched Dense VAE (`n = 3`, `7.39M`) with `scripts/train_pertrake_vae.py`.

### Data scaling (Fig. 2d), external benchmarks (Fig. 6f–h), and bootstrap aggregation

- **Tahoe-100M data scaling with strict per-subset VAE retraining (Fig. 2d)**: `scripts/run_data_scaling.py` (`--mode prepare_splits`, `--mode matched_line`, `--mode drug_combo`), using the frozen 265-pair `figures/reproduction/scaling_combo_001_pairs.csv` manifest (`PYTHONHASHSEED=42` if recomputing via NetworkX). CellFlow scaling curves execute in the separate JAX environment (`cellflow-linux.freeze.txt`).
- **Independent external benchmarks (sci-Plex3, OP3, MIX-Seq; Fig. 6f–h)**: see [`scripts/external_benchmark/README.md`](../../scripts/external_benchmark/README.md) (`prepare_cohort.py`, `prepare_expression.py`, `run_external_pertrake.py`, plus bundled `mixseq_sample_sheet.csv`, `mixseq_structures.csv`, and `sciplex3_drug_smiles.csv`).
- **Multi-seed Tahoe-100M cluster bootstrap (Fig. 2 & Supplementary Table 1)**: `scripts/experiments/compute_pertrake_fig2_bootstrap.py` (consumes `--raw-out` Parquets from `celldrifting.model.infer`, `celldrifting.evaluation.evaluate --score-baselines`, and baseline runners; supports `--state96-json` and `--supp-table-csv`).
- **Matched-seed single-cell and mechanistic analyses**: `figures/scripts/reproduce_seed_suite.sh`

## 5. Statistical Units and Evaluation Protocol

All Tahoe-100M learned models are trained across 3 random seeds (`42, 43, 44`) and evaluated across 3 independent 256-cell sampling draws (`71042, 71043, 71044`) per condition (with `STATE-ST 96k` sensitivity and PRnet/STATE-ST Open Targets Reactome analyses in `fig5e_opentargets_reactome.json` evaluated on seed 42). Main-benchmark 95% confidence intervals use 2,000 paired cluster bootstrap resamples: two-way resampling across both cell-line and drug-parent clusters on *Combo*, *New line*, and *Double new*, and drug-parent cluster resampling holding the 36 seen cell lines fixed on *New drug*, recomputing Protocol Baseline reference constants inside every resample.
