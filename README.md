# PertRake

**PertRake: Calibrated Poisson raking enables efficient single-cell perturbation prediction**

[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)

**PertRake** decouples single-cell chemical perturbation prediction into two stages linked by an explicit population target on a 14,000-gene axis: a neural **Basal-Gated Population Anchor** predicts expected post-treatment gene proportions in aggregated population space, a control-only **PertRake VAE** maps matched DMSO control cells onto smooth strictly positive baseline proportions, and a parameter-free **Calibrated Poisson-IPF** readout aligns those cells to the target proportions while drawing empirical control library sizes to recover droplet scRNA-seq overdispersion.

---

## Architecture Overview

PertRake requires no external pretrained chemical language models and uses only standard 2D RDKit `ecfp4_count` fingerprints (2,048-d `log1p`-standardized), dose, and matched DMSO control cells (`22.36M` stored parameters; `20.75M` inference-active excluding the `1.61M` training-only anchor latent head, or `20.22M` when also excluding the `0.53M` VAE log-variance head during deterministic mean encoding; `2.56 ms` cached / `3.46–4.18 ms` cold-start per 256-cell × 14,000-gene condition on a single NVIDIA A800 GPU).

| Module | Code Location | Parameters | Role |
| :--- | :--- | :---: | :--- |
| **1. PertRake VAE** (`HardMaskPathwayVAE`) | `celldrifting.vae.hardmask_model` | `7.40M` (`7,400,671`) | Control-only pathway-and-residual VAE trained on DMSO cells (factorized encoder `14,000 → 256 → 1,024 → 512`, 768 sparse Reactome + MSigDB C3 modules covering 107,855 edges across 9,002 genes shipped in `Runs/pertrake_mask_768/`, plus 256 residual latents with `256 → 128 → 14,000` residual decoder). Outputs smooth strictly positive baseline proportions $Q_0 > 0$. |
| **2. Basal-Gated Population Anchor** (`StructuredPopResponseNet`) | `celldrifting.model.pop_head` | `14.96M` stored / `13.35M` active (`14,958,292` / `13,347,028`) | Fuses RDKit `ecfp4_count` fingerprints, matched DMSO pool statistics, and dose features with a monotonic-plus-biphasic dose gate, four low-rank gene branches, and a 3-scalar `AsymmetricBasalGate` to predict target gene proportions $\hat{\pi}_{\text{pert}}$. Skips the `1.61M` training-only latent shift head at inference via `predict_mean()`. |
| **3. Calibrated Poisson-IPF Readout** (`ipf_balance` + Poisson draw) | `celldrifting.model.infer` | `0` learnable | Fixed `[4, 4]` schedule selected on all 5,762 validation *New line* conditions: 4 pre-Poisson iterative proportional fitting (IPF) steps → Poisson count sampling with empirical matched-DMSO library sizes $L_i$ → 4 post-Poisson IPF steps and CP10K scaling. |

> **Package naming note**: The Python import package name `celldrifting` is preserved for checkpoint and test-suite compatibility. Historical exploratory modules (Stage 2 Drifting, Pathway-FiLM, and Route B/C kernel priors) are isolated in `celldrifting.model.ablations` and are not imported by default training or inference.

---

## Benchmark Summary

### 1. Tahoe-100M Dual-Axis Holdout Benchmark (13,630 Test Conditions)

Filtered cohort: 92.3M treated cells across 48 cancer cell lines (13 organs), 353 deduplicated drug parents, and 3 doses (`0.05`, `0.5`, `5.0 µM`), split disjointly along both cell-line (`36 / 6 / 6`) and drug-parent (`265 / 44 / 44`) axes (29,726 training conditions; 13,630 test conditions). Learned models aggregate 3 training seeds (`42, 43, 44`) × 3 independent 256-cell draws (`71042, 71043, 71044`). Full 8-metric scores and 2,000-resample paired cluster bootstrap 95% confidence intervals (two-way cell-line × drug-parent resampling on *Combo*, *New line*, and *Double new*; drug-parent cluster resampling holding the 36 seen cell lines fixed on *New drug*) are provided in [Supplementary_Table_1_Tahoe100M_Full_Benchmark.csv](figures/supplementary/Supplementary_Table_1_Tahoe100M_Full_Benchmark.csv).

| Model | Params | A800 Latency (ms) | Overall (0–100) | *Combo* | *New line* | *New drug* | *Double new* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PertRake** | **22.36M (20.75M active)** | **2.56 / 3.46–4.18** | **63.62 ± 0.05** | **73.17** | **68.88** | **56.51** | **55.93** |
| Linear Ridge + $Q_0$ + IPF *(ablation)* | — | — | 58.99 | 66.03 | 61.16 | 55.16 | 53.60 |
| Fingerprint-NN | 0 | — | 52.79 | 57.74 | 57.41 | 48.00 | 48.01 |
| CellFlow | 35.35M | 63.63 | 52.68 ± 0.01 | 56.71 | 55.34 | 49.48 | 49.20 |
| Protocol Baseline | 0 | — | 52.41 | 55.25 | 50.25 | 53.41 | 50.75 |
| PerturbNet–Morgan *(seen lines only)* | 12.82M | 12.19 | — | 56.35 | — | 49.36 | — |
| PRnet | 10.99M | 10.75 | 48.83 ± 0.06 | 53.33 | 49.28 | 47.70 | 45.00 |
| chemCPA *(seen lines only)* | 11.50M | 10.02 | — | 50.56 | — | 48.04 | — |
| STATE-ST (6k steps) | 45.68M | 11.04 | 44.24 ± 0.07 | 45.77 | 44.88 | 43.55 | 42.77 |

*Even replacing PertRake's neural anchor with linear ridge regression (`58.99`) surpasses every tested end-to-end deep baseline across all four tasks (see `figures/source_data/extended_data/ed2_linear_ridge_test_locked.json`).*

### 2. Independent External Dataset Retraining (2,000 Training HVGs Each)

| Dataset | Platform & System | Task | PertRake SWD (↓) | PertRake DEG RMSE (↓) | Source Data |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **sci-Plex3** | 3' sci-RNA-seq cancer lines | *New drug* (`n = 108`) | `0.299` | `1.088` | [fig6fgh_task_metrics.csv](figures/source_data/fig6_external_3x3/fig6fgh_task_metrics.csv) |
| **OP3** | 10x primary human PBMC | *New drug* (`n = 379`) | `0.316` | `0.840` | [fig6fgh_task_metrics.csv](figures/source_data/fig6_external_3x3/fig6fgh_task_metrics.csv) |
| **MIX-Seq** | 10x multiplexed cancer lines (20 unseen lines) | *New line* (`n = 118`) | `0.245` | `0.440` (`Line Spec r = 0.268`) | [fig6fgh_task_metrics.csv](figures/source_data/fig6_external_3x3/fig6fgh_task_metrics.csv) |

---

## Installation & Platform Requirements

- **Unit tests and figure reproduction**: Python 3.10+ on Linux, macOS, or Windows (tested on Python 3.10 Linux and Python 3.13 Windows).
- **Full Tahoe-100M training and benchmarking**: Linux + CUDA GPU (tested with PyTorch 2.7.0 / CUDA 12.6 on NVIDIA A800 80 GB; see [pytorch-linux.freeze.txt](figures/reproduction/pytorch-linux.freeze.txt)). CellFlow uses a separate JAX environment ([cellflow-linux.freeze.txt](figures/reproduction/cellflow-linux.freeze.txt)).

```bash
git clone https://github.com/DeeJ6126/PertRake.git
cd PertRake
pip install -e ".[dev]"

# Optional extras by workflow:
# pip install -e ".[chemistry]"    # RDKit ECFP4 featurization
# pip install -e ".[figures]"      # Reproducing Main Figs. 1–7 & Extended Data Figs. 1–8
# pip install -e ".[external]"     # External sci-Plex3 / OP3 / MIX-Seq & scaling-split scripts
# pip install -e ".[baselines]"    # PyTorch neural baseline comparators
```

Set the workspace data root and canonical PertRake VAE checkpoint (or pass `--root` and `--vae-ckpt` explicitly):

```bash
export CELLDRIFTING_ROOT="/path/to/tahoe_workspace"
export CELLDRIFTING_VAE_CKPT="${CELLDRIFTING_ROOT}/Runs/pertrake_vae/seed42/best.pt"
```

---

## End-to-End Reproduction Pipeline (Tahoe-100M)

The repository ships the frozen Tahoe-100M dual-axis split manifests (`Runs/Tahoe_full_axis_split_20261121/`), canonical drug-parent tables (`Runs/Tahoe_full_drug_identity_20261121/`), fixed 14,000-gene axis (`Runs/Tahoe_full_features_20261121/gene_axis_14000.csv`), and exact 768-module Reactome + MSigDB C3 sparse decoder mask (`Runs/pertrake_mask_768/`, SHA-256 `f29a1476017f98cd3d9729ba16ed857ce59eab84db796dd8102aadcec88f83f3`). If `CELLDRIFTING_ROOT` points to a separate storage directory outside this repository clone, first copy or symlink those four `Runs/` subdirectories into `${CELLDRIFTING_ROOT}/Runs/`.

### 1. Download Raw Tahoe-100M & Build Cohort, DMSO Shards, Features, and PCA

```bash
# 1a. Download pinned Tahoe-100M 3,388 expression shards AND RawData/Tahoe/metadata/obs_metadata.parquet
CELLDRIFTING_ROOT="${CELLDRIFTING_ROOT}" bash scripts/download_tahoe_full.sh

# 1b. Derive plate_counts.csv from obs_metadata.parquet and shard train/val/test DMSO CSR pools
python -m celldrifting.vae.prepare_inputs --root "${CELLDRIFTING_ROOT}" --build-plate-counts
python -m celldrifting.vae.prepare_inputs --root "${CELLDRIFTING_ROOT}" --workers 8
python -m celldrifting.vae.prepare_inputs --root "${CELLDRIFTING_ROOT}" --test --workers 8

# 1c. Build indexed perturbation cohort, RDKit ECFP4-count drug features, and 64D training PCA
python -m celldrifting.data.cohort --root "${CELLDRIFTING_ROOT}" --workers 16
python -m celldrifting.data.drug_features --root "${CELLDRIFTING_ROOT}" --extract-rdkit
python -m celldrifting.data.fit_pca --root "${CELLDRIFTING_ROOT}" --workers 8
```

### 2. Train Control-Only PertRake VAE (`7.40M`), Encode Latents & Build Training Summaries

The exact 768-module mask is shipped in `Runs/pertrake_mask_768/`. It can also be rebuilt bit-for-bit alongside 5 Maslov–Sneppen degree-matched random masks from the pinned 2,855-pathway Reactome GMT shipped in `Reference/ReactomePathways.gmt` and MSigDB v2024.1.Hs `c3.tft.v2024.1.Hs.symbols.gmt`:

```bash
python scripts/build_pertrake_mask.py \
    --genes-csv Runs/Tahoe_full_features_20261121/gene_axis_14000.csv \
    --reactome-gmt Reference/ReactomePathways.gmt \
    --msigdb-c3-gmt /path/to/c3.tft.v2024.1.Hs.symbols.gmt \
    --out-dir Runs/pertrake_masks \
    --verify-paper-counts
```

```bash
# 2a. Train control-only PertRake VAE across seeds 42, 43, 44 (pass --arm dense for the 7.39M Dense VAE ablation)
for seed in 42 43 44; do
  python scripts/train_pertrake_vae.py \
      --root "${CELLDRIFTING_ROOT}" \
      --arm pertrake \
      --mask-dir "${CELLDRIFTING_ROOT}/Runs/pertrake_mask_768" \
      --out-dir "${CELLDRIFTING_ROOT}/Runs/pertrake_vae/seed${seed}" \
      --seed "${seed}"
done

# 2b. Encode DMSO splits and Option-C perturbation cohort into ProcessedData/tahoe_full_gen/latents_pertrake_vae
python -m celldrifting.data.encode --root "${CELLDRIFTING_ROOT}" --checkpoint "${CELLDRIFTING_VAE_CKPT}" --all

# 2c. Build official validation & locked-test references (consumes eval_reference/pca_64.npz)
python -m celldrifting.evaluation.build_reference --root "${CELLDRIFTING_ROOT}" --split validation --workers 8
python -m celldrifting.evaluation.build_reference --root "${CELLDRIFTING_ROOT}" --split test_locked --workers 8

# 2d. Build cached training summaries & DMSO library distributions (passing pca_64.npz for dmso_pca64.npy)
python -m celldrifting.data.build_train_summaries \
    --root "${CELLDRIFTING_ROOT}" \
    --mode all \
    --pca-path "${CELLDRIFTING_ROOT}/ProcessedData/tahoe_full_gen/eval_reference/pca_64.npz" \
    --workers 8
```

### 3. Train Basal-Gated Population Anchor & Evaluate with `[4, 4]` Calibrated Poisson-IPF

```bash
for seed in 42 43 44; do
  CELLDRIFTING_ROOT="${CELLDRIFTING_ROOT}" CELLDRIFTING_VAE_CKPT="${CELLDRIFTING_VAE_CKPT}" \
    bash scripts/run_simplified_train_eval.sh --split test_locked --seed "${seed}"
done
```

### 4. Validation-Set 7 × 7 `[k_pre, k_post]` Raking Convergence Scan (Fig. 5a)

```bash
for seed in 42 43 44; do
  python scripts/run_fig5a_validation_grid.py score \
      --root "${CELLDRIFTING_ROOT}" \
      --vae-ckpt "${CELLDRIFTING_VAE_CKPT}" \
      --pop-ckpt "${CELLDRIFTING_ROOT}/Runs/pertrake_anchor/seed${seed}/best.pt" \
      --train-seed "${seed}" \
      --out "${CELLDRIFTING_ROOT}/Runs/fig5a_validation_7x7"
done
python scripts/run_fig5a_validation_grid.py combine \
    --root "${CELLDRIFTING_ROOT}" \
    --out "${CELLDRIFTING_ROOT}/Runs/fig5a_validation_7x7"
```

### 5. Data Scaling (Fig. 2d), External Benchmarks (Fig. 6f–h), & Cluster Bootstrap

```bash
# Tahoe-100M nested data scaling (uses bundled figures/reproduction/scaling_combo_001_pairs.csv for exact
# combo_001 reproducibility; pass PYTHONHASHSEED=42 if recomputing via NetworkX; matched_line retrains
# a 7.40M VAE + anchor per cell-line subset; CellFlow scaling runs separately in its JAX environment)
PYTHONHASHSEED=42 python scripts/run_data_scaling.py --mode prepare_splits --root "${CELLDRIFTING_ROOT}"
python scripts/run_data_scaling.py --mode matched_line --root "${CELLDRIFTING_ROOT}"
python scripts/run_data_scaling.py --mode drug_combo --root "${CELLDRIFTING_ROOT}"

# Independent 3x3 external benchmarks (see scripts/external_benchmark/README.md for cohort & expression/PCA prep;
# uses the pinned 2,855-pathway Reference/ReactomePathways.gmt + MSigDB v2024.1.Hs c3.tft.v2024.1.Hs.symbols.gmt)
python scripts/external_benchmark/run_external_pertrake.py \
    --dataset all --data-root /path/to/external_data --out-dir "${CELLDRIFTING_ROOT}/Runs/external_pertrake" \
    --reactome-gmt Reference/ReactomePathways.gmt \
    --c3-tft-gmt /path/to/c3.tft.v2024.1.Hs.symbols.gmt

# Populate Runs/benchmark_raw_parquets/ for all 8 models before running cluster bootstrap:
RAW_DIR="${CELLDRIFTING_ROOT}/Runs/benchmark_raw_parquets"
mkdir -p "${RAW_DIR}"
# 1) PertRake seeds 42, 43, 44 (from Step 3 outputs):
for seed in 42 43 44; do
  cp "${CELLDRIFTING_ROOT}/Runs/pertrake_anchor/seed${seed}/official_test_locked_v2_poisson_ipf_raw.parquet" \
     "${RAW_DIR}/pertrake_s${seed}_raw.parquet"
done
# 2) Protocol Baseline, Fingerprint-NN, PRnet, chemCPA, PerturbNet-Morgan, and STATE-ST 6k/96k:
CELLDRIFTING_ROOT="${CELLDRIFTING_ROOT}" bash scripts/run_baselines_eval.sh --split test_locked --raw-dir "${RAW_DIR}"
# 3) CellFlow seeds 42, 43, 44 (exported from the separate JAX environment as prediction dirs and scored via):
#    python -m celldrifting.evaluation.evaluate --reference-dir "${CELLDRIFTING_ROOT}/ProcessedData/tahoe_full_gen/eval_reference/test_locked" \
#      --prediction-dir /path/to/cellflow_s${seed}_preds --scale cp10k --raw-out "${RAW_DIR}/cellflow_s${seed}_raw.parquet"

# Multi-seed Tahoe-100M paired cluster bootstrap (2,000 resamples) + locked summary + Supplementary Table 1
python scripts/experiments/compute_pertrake_fig2_bootstrap.py \
    --raw-dir "${RAW_DIR}" \
    --state96-json "${CELLDRIFTING_ROOT}/Runs/Baselines_3seed/state_st_96k_s42/official_test_v2_native.json" \
    --supp-table-csv "${CELLDRIFTING_ROOT}/Runs/bootstrap_summary/Supplementary_Table_1_Tahoe100M_Full_Benchmark.csv" \
    --out-dir "${CELLDRIFTING_ROOT}/Runs/bootstrap_summary"
```

### 6. Baseline Comparators, Figure Reproduction, & Unit Tests

Pinned upstream commit hashes for all five deep baselines (`CellFlow`, `PerturbNet`, `PRnet`, `chemCPA`, `STATE`) are recorded in [figures/reproduction/upstream-revisions.tsv](figures/reproduction/upstream-revisions.tsv). PyTorch baseline training and evaluation commands (including `--raw-out`) are documented in [celldrifting/baselines/README.md](celldrifting/baselines/README.md); once checkpoints are trained under `Runs/Baselines_3seed/`, evaluate them directly via the per-model runners or `scripts/run_baselines_eval.sh` (CellFlow is trained and evaluated separately in the JAX environment documented in [figures/reproduction/cellflow-linux.freeze.txt](figures/reproduction/cellflow-linux.freeze.txt)).

```bash
# Reproduce all 7 Main Figures and all 8 Extended Data Figures read-only from figures/source_data/
python figures/scripts/render_all_figures.py --out-dir figures/rendered

# Run the complete unit, exact parameter-count, mask-integrity, and anti-leakage test suite
pytest -v tests/
```

---

## Repository Layout

```text
PertRake/
├── README.md
├── LICENSE                                  # MIT License
├── pyproject.toml
├── celldrifting/                            # Core PertRake Python package
│   ├── data/                                # Dual-axis splits, cohort indexing, raw reader, latent store, RDKit ECFP4, PCA, encoding
│   ├── vae/                                 # PertRake VAE (HardMaskPathwayVAE), parameter-matched UnmaskedDenseVAE, shard prep
│   ├── model/                               # Active core: pop_head.py, train_pop.py, infer.py, ipf_balance
│   │   └── ablations/                       # Isolated legacy modules (Stage 2 Drifting, Pathway-FiLM, Route B/C)
│   ├── evaluation/                          # Official dual-axis evaluator (8 metrics, 4 equal-weight tasks, 3 draws)
│   └── baselines/                           # Unified wrappers for CellFlow, PerturbNet-Morgan, PRnet, chemCPA, STATE-ST, Fingerprint-NN
├── scripts/                                 # Training, validation-grid, data-scaling, bootstrap, and external-benchmark scripts
├── tests/                                   # Unit, exact parameter-count, mask-SHA, isolation, and anti-leakage pytest suite
├── figures/
│   ├── reproduction/                        # Reproduction guide, pinned upstream commits, input manifest, environment freezes
│   ├── source_data/                         # Compact JSON/CSV/Parquet source data for Main Figs. 1–7 and Extended Data Figs. 1–8
│   ├── supplementary/                       # Supplementary Table 1 full benchmark CSV
│   └── scripts/                             # Read-only figure renderers (render_all_figures.py) and aggregation scripts
├── Runs/                                    # Shipped 768-module sparse mask (pertrake_mask_768/) & frozen Tahoe-100M split/gene manifests
└── docs/                                    # Architecture, preprocessing, and evaluation documentation
```

---

## Documentation & Provenance

- [Figure Reproduction Guide & Upstream Commits](figures/reproduction/README.md) · [upstream-revisions.tsv](figures/reproduction/upstream-revisions.tsv)
- [Supplementary Table 1 (Full Tahoe-100M Benchmark)](figures/supplementary/Supplementary_Table_1_Tahoe100M_Full_Benchmark.csv)
- [Documentation Index](docs/index.md) · [PertRake VAE Specification](docs/vae_specification.md)
- [Baselines Guide](celldrifting/baselines/README.md) · [Isolated Legacy Modules](celldrifting/model/ablations/README.md)

## License

Released under the [MIT License](LICENSE).
