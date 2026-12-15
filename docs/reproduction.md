# End-to-End Reproduction Guide

This guide documents the complete pipeline to reproduce the Tahoe-100M dual-axis benchmark, validation raking scan, data scaling sweeps, external dataset retraining, baseline comparisons, cluster bootstrap intervals, and manuscript figures from scratch.

## Workspace Setup

The repository ships four small reference directories required for exact split and gene-axis reproduction:

- `Runs/Tahoe_full_axis_split_20261121/` (dual-axis cell line and drug parent holdout manifests)
- `Runs/Tahoe_full_drug_identity_20261121/` (canonical drug parent mappings)
- `Runs/Tahoe_full_features_20261121/gene_axis_14000.csv` (the 14,000-gene training axis)
- `Runs/pertrake_mask_768/` (the 768-module Reactome and MSigDB C3 sparse binary decoder mask, SHA-256 `f29a1476017f98cd3d9729ba16ed857ce59eab84db796dd8102aadcec88f83f3`)

Full Tahoe-100M training and benchmarking was run on Linux with PyTorch 2.7.0 and CUDA 12.6 on an NVIDIA A800 80 GB GPU (frozen environment in [pytorch-linux.freeze.txt](../figures/reproduction/pytorch-linux.freeze.txt)). CellFlow runs in a separate JAX environment ([cellflow-linux.freeze.txt](../figures/reproduction/cellflow-linux.freeze.txt)).

Set the workspace data root and canonical PertRake VAE checkpoint path before running the steps below. If `CELLDRIFTING_ROOT` points outside your repository clone, copy or symlink the four `Runs/` subdirectories above into `${CELLDRIFTING_ROOT}/Runs/`.

```bash
export CELLDRIFTING_ROOT="/path/to/tahoe_workspace"
export CELLDRIFTING_VAE_CKPT="${CELLDRIFTING_ROOT}/Runs/pertrake_vae/seed42/best.pt"
```

---

## 1. Download Tahoe-100M and Build Preprocessing Caches

Download all 3,388 Tahoe-100M expression shards and `obs_metadata.parquet`, prepare DMSO control shards, index the perturbation cohort, extract RDKit chiral ECFP4-count drug features, and fit the training 64D PCA projection:

```bash
# 1a. Download Tahoe-100M expression shards and metadata
CELLDRIFTING_ROOT="${CELLDRIFTING_ROOT}" bash scripts/download_tahoe_full.sh

# 1b. Build plate counts and sharded train, validation, and test DMSO pools
python -m celldrifting.vae.prepare_inputs --root "${CELLDRIFTING_ROOT}" --build-plate-counts
python -m celldrifting.vae.prepare_inputs --root "${CELLDRIFTING_ROOT}" --workers 8
python -m celldrifting.vae.prepare_inputs --root "${CELLDRIFTING_ROOT}" --test --workers 8

# 1c. Build indexed perturbation cohort, RDKit ECFP4-count features, and 64D training PCA
python -m celldrifting.data.cohort --root "${CELLDRIFTING_ROOT}" --workers 16
python -m celldrifting.data.drug_features --root "${CELLDRIFTING_ROOT}" --extract-rdkit
python -m celldrifting.data.fit_pca --root "${CELLDRIFTING_ROOT}" --workers 8
```

---

## 2. Train PertRake VAE, Encode Latents, and Build Summaries

The 768-module sparse decoder mask is shipped in `Runs/pertrake_mask_768/`. It can also be reconstructed identically alongside five Maslov–Sneppen degree-matched random masks from the shipped Reactome GMT (`Reference/ReactomePathways.gmt`) and MSigDB v2024.1.Hs `c3.tft.v2024.1.Hs.symbols.gmt`:

```bash
python scripts/build_pertrake_mask.py \
    --genes-csv Runs/Tahoe_full_features_20261121/gene_axis_14000.csv \
    --reactome-gmt Reference/ReactomePathways.gmt \
    --msigdb-c3-gmt /path/to/c3.tft.v2024.1.Hs.symbols.gmt \
    --out-dir Runs/pertrake_masks \
    --verify-paper-counts
```

Train the control-only PertRake VAE (`7.40M` parameters) across seeds 42, 43, and 44, encode the DMSO and perturbation cohorts, build validation and test evaluation references, and cache training summaries and DMSO library size distributions:

```bash
# 2a. Train control PertRake VAE (pass --arm dense for the 7.39M unmasked Dense VAE ablation)
for seed in 42 43 44; do
  python scripts/train_pertrake_vae.py \
      --root "${CELLDRIFTING_ROOT}" \
      --arm pertrake \
      --mask-dir "${CELLDRIFTING_ROOT}/Runs/pertrake_mask_768" \
      --out-dir "${CELLDRIFTING_ROOT}/Runs/pertrake_vae/seed${seed}" \
      --seed "${seed}"
done

# 2b. Encode DMSO splits and perturbation cohort
python -m celldrifting.data.encode --root "${CELLDRIFTING_ROOT}" --checkpoint "${CELLDRIFTING_VAE_CKPT}" --all

# 2c. Build validation and held-out test evaluation references
python -m celldrifting.evaluation.build_reference --root "${CELLDRIFTING_ROOT}" --split validation --workers 8
python -m celldrifting.evaluation.build_reference --root "${CELLDRIFTING_ROOT}" --split test_locked --workers 8

# 2d. Build cached training summaries and empirical DMSO library distributions
python -m celldrifting.data.build_train_summaries \
    --root "${CELLDRIFTING_ROOT}" \
    --mode all \
    --pca-path "${CELLDRIFTING_ROOT}/ProcessedData/tahoe_full_gen/eval_reference/pca_64.npz" \
    --workers 8
```

---

## 3. Train Population Anchor and Evaluate with [4, 4] Poisson-IPF

Train the basal-gated population anchor (`14.96M` stored, `13.35M` active at inference) across seeds 42, 43, and 44 and evaluate each seed across three independent 256-cell draws (`71042`, `71043`, `71044`):

```bash
for seed in 42 43 44; do
  CELLDRIFTING_ROOT="${CELLDRIFTING_ROOT}" CELLDRIFTING_VAE_CKPT="${CELLDRIFTING_VAE_CKPT}" \
    bash scripts/run_simplified_train_eval.sh --split test_locked --seed "${seed}"
done
```

---

## 4. Validation Raking Convergence Scan (Fig. 5a)

Scan all 49 combinations of pre- and post-sampling raking iterations across all 5,762 validation *New line* conditions:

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

---

## 5. Data Scaling, External Benchmarks, and Cluster Bootstrap

### Nested data scaling (Fig. 2d)

Uses the bundled pair manifest in `figures/reproduction/scaling_combo_001_pairs.csv` (pass `PYTHONHASHSEED=42` if regenerating via NetworkX). The cell line sweep retrains both PertRake VAE and the population anchor for each subset:

```bash
PYTHONHASHSEED=42 python scripts/run_data_scaling.py --mode prepare_splits --root "${CELLDRIFTING_ROOT}"
python scripts/run_data_scaling.py --mode matched_line --root "${CELLDRIFTING_ROOT}"
python scripts/run_data_scaling.py --mode drug_combo --root "${CELLDRIFTING_ROOT}"
```

### Independent external dataset retraining (Fig. 6f–h)

See [scripts/external_benchmark/README.md](../scripts/external_benchmark/README.md) for sci-Plex3, OP3, and MIX-Seq cohort preparation on each dataset's 2,000 training highly variable genes:

```bash
python scripts/external_benchmark/run_external_pertrake.py \
    --dataset all \
    --data-root /path/to/external_data \
    --out-dir "${CELLDRIFTING_ROOT}/Runs/external_pertrake" \
    --reactome-gmt Reference/ReactomePathways.gmt \
    --c3-tft-gmt /path/to/c3.tft.v2024.1.Hs.symbols.gmt
```

### Baseline comparators and 2,000-resample cluster bootstrap (Fig. 2b–c, Supplementary Table 1)

Upstream commit hashes for all five deep baselines (`CellFlow`, `PerturbNet`, `PRnet`, `chemCPA`, and `STATE`) are recorded in [upstream-revisions.tsv](../figures/reproduction/upstream-revisions.tsv), with per-model PyTorch training commands in [celldrifting/baselines/README.md](../celldrifting/baselines/README.md).

```bash
RAW_DIR="${CELLDRIFTING_ROOT}/Runs/benchmark_raw_parquets"
mkdir -p "${RAW_DIR}"

# 1) PertRake seeds 42, 43, and 44 from Step 3
for seed in 42 43 44; do
  cp "${CELLDRIFTING_ROOT}/Runs/pertrake_anchor/seed${seed}/official_test_locked_v2_poisson_ipf_raw.parquet" \
     "${RAW_DIR}/pertrake_s${seed}_raw.parquet"
done

# 2) Deterministic and PyTorch baselines
CELLDRIFTING_ROOT="${CELLDRIFTING_ROOT}" bash scripts/run_baselines_eval.sh --split test_locked --raw-dir "${RAW_DIR}"

# 3) CellFlow seeds 42, 43, and 44 exported from the JAX environment
# python -m celldrifting.evaluation.evaluate \
#     --reference-dir "${CELLDRIFTING_ROOT}/ProcessedData/tahoe_full_gen/eval_reference/test_locked" \
#     --prediction-dir /path/to/cellflow_s${seed}_preds \
#     --scale cp10k \
#     --raw-out "${RAW_DIR}/cellflow_s${seed}_raw.parquet"

# 4) Compute 2,000-resample paired cluster bootstrap CIs and Supplementary Table 1
python scripts/experiments/compute_pertrake_fig2_bootstrap.py \
    --raw-dir "${RAW_DIR}" \
    --state96-json "${CELLDRIFTING_ROOT}/Runs/Baselines_3seed/state_st_96k_s42/official_test_v2_native.json" \
    --supp-table-csv "${CELLDRIFTING_ROOT}/Runs/bootstrap_summary/Supplementary_Table_1_Tahoe100M_Full_Benchmark.csv" \
    --out-dir "${CELLDRIFTING_ROOT}/Runs/bootstrap_summary"
```

---

## 6. Figure Reproduction and Unit Tests

All seven main figures and eight extended data figures can be rendered read-only from the bundled `figures/source_data/` files without downloading Tahoe-100M:

```bash
# Verify 3-seed provenance across all multi-seed source data files and render all figures
python figures/scripts/render_all_figures.py --out-dir figures/rendered

# Run the unit, parameter-count, mask-integrity, standalone-inference, and anti-leakage test suite
pytest -v tests/
```
