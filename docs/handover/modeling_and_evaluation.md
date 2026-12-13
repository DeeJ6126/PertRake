# PertRake Modeling & Evaluation Guide

[Documentation Index](../index.md) · [Project Overview](project_overview.md) · [Data & Preprocessing](data_and_preprocessing.md) · [Isolated Legacy Modules](../../celldrifting/model/ablations/README.md)

## 1. Two-Stage Decoupled Architecture (`22.36M` Stored / `20.75M` Active)

1. **PertRake VAE (`HardMaskPathwayVAE`, `7,400,671` parameters, control-only)**:
   - Trained solely on training DMSO control cells (`14,000 → 256 → 1,024 → 512` factorized encoder; `768` sparse Reactome + MSigDB C3 modules covering `107,855` edges + `256` residual latents; `256 → 128 → 14,000` residual decoder).
   - Maps sparse baseline control counts onto smooth, strictly positive baseline proportions $Q_0 > 0$, preserving cell-to-cell heterogeneity while preventing zero-locking of silent genes under multiplicative scaling.
   - Loaded via `celldrifting.model.load_frozen_vae` (automatically resolves custom `mask_dir` and parameter-matched `UnmaskedDenseVAE` checkpoints).
2. **Basal-Gated Population Anchor (`StructuredPopResponseNet`, `14,958,292` stored / `13,347,028` active)**:
   - Predicts post-treatment target gene proportions $\hat{\pi}_{\text{pert}} \in \Delta^{G-1}$ from 2,048-d `log1p`-standardized chiral RDKit `ecfp4_count` fingerprints, matched DMSO pool statistics (frozen PertRake VAE latent stats + 64D PCA + baseline means), and dose features (`0.05`, `0.5`, `5.0 µM`).
   - Combines a monotonic-plus-biphasic dose gate, four low-rank branches (ranks `64, 256, 128, 64`), and a 3-scalar `AsymmetricBasalGate` ($c_+, c_- > 0$, $s_0 \in (0, 1)$).
   - At inference, `StructuredPopResponseNet.predict_mean()` skips the `1.61M` training-only auxiliary latent shift head (verified by `tests/test_simplified_core.py`).
3. **Calibrated Poisson-IPF Readout (`celldrifting.model.infer` + `ipf_balance`, `0` learnable parameters)**:
   - Fixed `[4, 4]` schedule selected on all `5,762` validation *New line* conditions (`L1 = 4.94 × 10^-7`, `SWD = 0.1191`):
     1. 4 pre-Poisson IPF steps alternating column-mean alignment to $\hat{\pi}_{\text{pert}}$ and row simplex normalization to produce $\tilde{Q}$;
     2. Poisson count sampling $C_{i,g} \sim \operatorname{Poisson}(L_i \tilde{Q}_{i,g})$ with empirical library sizes $L_i$ drawn with replacement from matched DMSO control pools, naturally recovering droplet scRNA-seq overdispersion ($\operatorname{Var}(C_{i,g}) = \mathbb{E}[\lambda_{i,g}] + \operatorname{Var}(\lambda_{i,g})$);
     3. 4 post-Poisson IPF steps (with first-step empty-column imputation) and scaling by $10^4$ to output calibrated single-cell CP10K profiles $\hat{X}_{\text{pert}}$.
   - Single-condition A800 latency (batch size 1, 256 cells × 14,000 genes): `2.56 ms` median with cached $Q_0$, `3.46–4.18 ms` cold-start from raw DMSO cells (`15–25×` faster than CellFlow's `63.63 ms`).

## 2. Evaluation Protocol & Baselines

- **Tahoe-100M primary benchmark (`celldrifting.evaluation`)**: 4 equal-weight tasks (*Combo* `1,322`, *New line* `5,762`, *New drug* `5,562`, *Double new* `984`; `13,630` total test conditions), 8 metrics (Population MAE, 64D PCA SWD, Top-50 DEG RMSE, ΔDose RMSE, DEG Sign Acc, Drug Spec r, Line Spec r, Drug PDS), 3 training seeds (`42, 43, 44`) × 3 sampling draws (`71042, 71043, 71044`), and 2,000-resample paired cluster bootstrap 95% CIs (two-way cell-line × drug-parent resampling on *Combo*, *New line*, and *Double new*; drug-parent cluster resampling holding the 36 seen cell lines fixed on *New drug*).
- **Baselines (`celldrifting.baselines`)**: `Protocol Baseline`, `Fingerprint-NN`, `CellFlow`, `PerturbNet–Morgan` (seen lines only), `PRnet`, `chemCPA` (seen lines only), and `STATE-ST` (`6k` steps + `96k` seed-42 sensitivity run). Exact pinned upstream revisions are recorded in `figures/reproduction/upstream-revisions.tsv`.
- **External benchmarks (`scripts/external_benchmark/`)**: Independent 3-seed × 3-draw retraining on dataset-specific 2,000 training HVGs for `sci-Plex3`, `OP3` (primary human PBMC), and `MIX-Seq` (20 unseen cancer cell lines).
