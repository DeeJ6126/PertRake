# PertRake — Single-Cell Chemical Perturbation Prediction on Full Tahoe-100M

> **Naming Notice**: The previous project name **`CellDrifting`** has been retired following the 2026-12-02 Occam's Razor architecture freeze (Stage 2 Drifting, `Pathway-FiLM`, Route B/C kernel prior, and pretrained chemical LMs in 7-View were removed). The frozen simplified framework is officially named **PertRake** (*Perturbation + Raking*: population-anchored prediction of single-cell perturbation responses). The Python import package name `celldrifting` is temporarily retained in this commit for backward-compatible checkpoint/test stability and will be aliased/migrated cleanly in a dedicated package-rename pass.  
> **Legacy Archive**: Complete design docs, code snapshots, benchmark/ablation logs, and v1 figures of the superseded `CellDrifting` (Drifting + 7-View) design are archived separately in [`archive_v1_celldrifting_drifting_7view/`](archive_v1_celldrifting_drifting_7view/ARCHIVE_README.md) (strictly separated from the earlier `旧项目/` archive).

**PertRake** is a decoupled, zero-external-pretraining framework for predicting single-cell transcriptional responses to small-molecule chemical perturbations from matched DMSO controls, pure RDKit molecular fingerprints (`ecfp4_count`, 2,048-d `log1p`-standardized counts), and dose, evaluated on the **Full Tahoe-100M** benchmark (14 plates, 48 cell lines, 353 drug parent groups, 3 doses: `0.05 / 0.5 / 5.0 μM`, 14,000 genes).

---

## Frozen Simplified Architecture (`Pure RDKit ECFP4-count Option 0`)

- **100% Zero External Pretrained Models** — matched RDKit molecular input class with all 5 benchmark baselines (baselines use 1,024-bit binary FCFP4/Morgan RDKit fingerprints; our model uses 2,048-d `log1p` ECFP4-count RDKit fingerprints — zero external chemical LMs).
- **Total Parameters (documented full spec)**: `55.2M` (`40.24M` frozen Pathway-VAE + `14.96M` training / `13.35M` inference-active Population Anchor [`14,958,292` / `13,347,028`] + `0` learnable readout parameters).

| Core Module | Code Location | Parameters | Role & Empirical Justification |
| :--- | :--- | :---: | :--- |
| **1. Pathway-Structured VAE (`HardMaskPathwayVAE`)** | `celldrifting.vae` | `40.24M` (frozen, DMSO-only) | 768 Reactome hard-masked pathways + 256 residual dims (`Dense2048_D512`). Supplies strictly positive, low-noise single-cell DMSO proportions so genes observed as zero in raw DMSO (`94.5%` exact zeros) retain support under multiplicative scaling; on single-seed 7-View `test_locked combo` Top-50 strongest perturbations, `Raw X_ctrl + IPF` degraded SWD by `+38%` vs `VAE + Drift OFF + Poisson-IPF` (low tertile unchanged: `0.10895` vs `0.10825`). On `validation` VAE mask ablation (`fig4d_vae_ablation.json`), equivalent to `RandomMask` within preset bounds (and better `pert_swd_64d -0.0351`), better `pert_nll (-0.0097)` & `pert_top50_deg_rmse (-0.0306)` than `Unmasked Dense` (`pert_swd_64d +0.0117` worse); autoencoder pathway-shift fidelity `pw_shift_r = 0.9871` (target-pathway AUROC `0.554`). |
| **2. Basal-Gated Population Anchor (`StructuredPopResponseNet`)** | `celldrifting.model.pop_head` | `13.35M` infer (`14.96M` train) | Predicts perturbed 14,000-gene population means from DMSO summaries, pure RDKit `ecfp4_count` (2,048-d, `normalize_drug_views=True`), monotonic dose-program gate + biphasic residual, low-rank gene head (`main_rank=256, res_rank=128, cell_rank=64, drug_only_rank=64`), and **3-scalar `AsymmetricBasalGate`** (`new_line +1.27` pts on the 7-View 3-seed base; matched `ECFP4-count` ablation queued). Retains a `1.61M` training-time auxiliary `delta_z` head bypassed via `predict_mean()` during Option 0 inference. |
| **3. Calibrated `Poisson-IPF` Readout** | `celldrifting.model.infer` (`ipf_balance`) | `0` learnable | 4-step truncated pre-Poisson IPF (alternating scaling targeting KL projection) → DMSO-only library-size Poisson draw (`r = 0.9993` gene mean–variance) → 4-step post-Poisson IPF (reduces finite-sample Poisson mean drift; last step enforces exact row simplex closure and approximate column-mean fit). Outputs **calibrated single-cell expression profiles** on the 14,000-gene CP10K simplex (not raw integer UMI counts). *(v1 7-View A800 end-to-end single-condition latency without Drifting: `5.48 ms` mean / `3.83 ms` median; frozen `ECFP4-count` timing to be re-measured directly.)* |

### Clearly Separated Ablated / Superseded Modules (`celldrifting.model.ablations`)

Retained solely for **Fig. 4 ablation reproducibility** and legacy checkpoint loading — **NOT imported by default training or inference**:
- `drifting_net.py` / `train_drifting.py` (`8.13M`): v1 Stage 2 Drifting (`+0.007` overall over 7-View Option 0; 7/8 mean metrics differ by `≤ 1e-5`).
- `pathway_film.py` (`2.36M`): Route B `B1a/B1b` Pathway-FiLM (`+0.037` overall over 7-View Option 0; 7/8 mean metrics differ by `≤ 1e-5`; `macro SWD -0.97%`, `combo SWD -1.89%`; archived end-to-end probe runner in `archive_v1_celldrifting_drifting_7view/code_snapshot/remote_probes/`).
- `drug_kernel.py`, `route_b_pop.py`, `route_c_pop.py`: Multi-view kernel ridge prior and Route B/C population heads.
- `7-View` features (`ChemBERTa-MTR`, `ChemBERTa-MLM`, `MolFormer`): Retired to eliminate all external pretrained chemical LMs and match the RDKit input class of all baselines. *(Transparent disclosure: on 3-seed **7-metric** double-cluster bootstrap `7-View − ECFP4-count`, 7-View had small positive non-zero CIs on `new_drug` `+0.421 [+0.017, +0.798]` and `combo` `+0.091 [+0.035, +0.155]`, crossed 0 on `double_new` `+0.113 [-0.223, +0.417]`, and trailed pure `ECFP4-count` on 3/3 seeds for `new_line` `-0.107 [-0.286, +0.063]`; matched 8-metric difference with Drifting ON was `63.378 − 63.302 = +0.076`. Full details in [`archive_v1_celldrifting_drifting_7view/scores/V1_BENCHMARK_AND_ABLATION_SCORES.md`](archive_v1_celldrifting_drifting_7view/scores/V1_BENCHMARK_AND_ABLATION_SCORES.md).)*

---

## Repository Layout

```text
SRTP/
├── README.md                                 # Active simplified architecture overview & commands
├── pyproject.toml
├── celldrifting/                             # PertRake codebase (import path temporarily retained as celldrifting)
│   ├── __init__.py                           # Root path resolution (CELLDRIFTING_ROOT), atomic IO
│   ├── data/                                 # Tahoe parent/axis splits, cohort indexing, raw reader, latent store, RDKit features, PCA, VAE encoding
│   ├── vae/                                  # Pathway-Structured VAE (HardMaskPathwayVAE), gene selection & DMSO evaluation
│   ├── model/                                # ACTIVE CORE ONLY:
│   │   ├── __init__.py                       #   ipf_balance, compute_effect_cp10k, load_frozen_vae
│   │   ├── pop_head.py                       #   StructuredPopResponseNet + AsymmetricBasalGate + predict_mean()
│   │   ├── train_pop.py                      #   Population Anchor trainer (defaults to audited frozen route_a config)
│   │   ├── infer.py                          #   Calibrated Poisson-IPF single-cell inference (skips delta_z; no Drifting needed)
│   │   └── ablations/                        # ABLATED / LEGACY v1 MODULES (Fig. 4 & legacy checkpoints only):
│   │       ├── README.md                     #   Summary of every retired module and exact 3-seed ablation rationale
│   │       ├── drifting_net.py               #   [ABLATED] Stage 2 AnchoredDriftingNet
│   │       ├── train_drifting.py             #   [ABLATED] Stage 2 Drifting trainer
│   │       ├── pathway_film.py               #   [ABLATED] B1a/B1b PathwayFiLMModulator
│   │       ├── drug_kernel.py                #   [ABLATED] Multi-view kernel ridge prior
│   │       ├── route_b_pop.py                #   [ABLATED] Route B KernelHybridPopNet
│   │       └── route_c_pop.py                #   [ABLATED] Route C UnifiedCellDriftingPopNet
│   ├── evaluation/                           # Locked Protocol v2-2a evaluator (4 equal-weight tasks, 3 sampling seeds, 8 metrics)
│   └── baselines/                            # All 5 RDKit baseline runners + anti-leakage DMSO data stream (--split validation|test_locked)
├── scripts/                                  # Portable CLI entrypoints (run_simplified_train_eval.sh, run_celldrifting_eval.sh, run_baselines_eval.sh, ...)
├── tests/                                    # Unit, simplified-core isolation/parameter-count, checkpoint-portability, and anti-leakage pytest suite
├── docs/                                     # Updated architecture & handover documentation
├── figures/                                  # Manuscript plan & figure source scripts (see figures/FIGURES_STATUS.md)
├── archive_v1_celldrifting_drifting_7view/   # Local archive of superseded v1 CellDrifting (Drifting + 7-View) docs, code, scores & v1 figures
└── 旧项目/                                    # Separate historical archive of pre-Full-Tahoe (2026-10~11) early 6-line exploration (untouched)
```

---

## Installation & Data Root

```bash
pip install -e ".[dev]"
# Optional extras for RDKit chemistry featurization or baseline training:
# pip install -e ".[chemistry,baselines,dev]"
```

Resolve workspace paths via `--root` or `CELLDRIFTING_ROOT`:

```bash
export CELLDRIFTING_ROOT="/path/to/tahoe_workspace"
export CELLDRIFTING_VAE_CKPT="Runs/vae/Dense2048_D512/best.pt"
```

---

## Quickstart Commands (Frozen Simplified Architecture)

### 1. Build Evaluation Reference (`validation` or `test_locked`)
```bash
python -m celldrifting.evaluation.build_reference --root "$CELLDRIFTING_ROOT" --split validation --workers 8
# Locked test reference (run only once when freezing models):
python -m celldrifting.evaluation.build_reference --root "$CELLDRIFTING_ROOT" --split test_locked --workers 8
```

### 2. Train & Evaluate Simplified Architecture (Audited Frozen `ECFP4-count` Recipe + `Poisson-IPF`)
No Stage 2 training and no external pretrained chemical models are required:

```bash
# Train Basal-Gated Population Anchor (exact audited pop_C3_fcfp4_only recipe; --require-val enforces val-selected best.pt)
python -m celldrifting.model.train_pop \
    --root "${CELLDRIFTING_ROOT}" \
    --model-type route_a \
    --views ecfp4_count \
    --normalize-drug-views \
    --drug-only-rank 64 \
    --interaction-dropout 0.35 \
    --basal-gating \
    --drug-weight-decay 0.10 \
    --drug-mixup-prob 0.15 \
    --cell-mixup-prob 0.10 \
    --lambda-drug-pds 0.25 \
    --lambda-log1p-l1 2.0 \
    --lambda-dose-delta 1.5 \
    --deg-weight-scale 6.0 \
    --ema-decay 0.995 \
    --epochs 45 \
    --require-val \
    --seed 42 \
    --out-dir "${CELLDRIFTING_ROOT}/Runs/Simplified_ECFP4_Opt0/seed42"

# Evaluate with Pathway-VAE DMSO decoding + Calibrated Poisson-IPF (no --drifting-ckpt needed; skips delta_z via predict_mean)
python -m celldrifting.model.infer \
    --root "${CELLDRIFTING_ROOT}" \
    --split validation \
    --pop-ckpt "${CELLDRIFTING_ROOT}/Runs/Simplified_ECFP4_Opt0/seed42/best.pt" \
    --out "${CELLDRIFTING_ROOT}/Runs/Simplified_ECFP4_Opt0/seed42/official_val_v2_poisson_ipf.json"

# Or run both in one command:
CELLDRIFTING_ROOT=/path/to/tahoe_workspace bash scripts/run_simplified_train_eval.sh --split validation --seed 42
```

### 3. Evaluate All Baselines (`validation` or `test_locked`)
```bash
CELLDRIFTING_ROOT=/path/to/tahoe_workspace bash scripts/run_baselines_eval.sh --split validation
CELLDRIFTING_ROOT=/path/to/tahoe_workspace bash scripts/run_baselines_eval.sh --split test_locked
```

### 4. Run Unit, Isolation & Anti-Leakage Tests
```bash
pytest -v tests/
```

---

## Verified Benchmark & Ablation Status (Protocol `v2-2a`, 4-Task Equal Weight)

> **Reporting Transparency**:
> - Baseline scores below are locked official 3-sampling-seed evaluations on `test_locked` (`v2-2a`, `TASK_WEIGHTS = 0.25`).
> - Completed 3-training-seed (`42/43/44`) `test_locked` diagnostics for `7-View Option 0` (`63.37 ± 0.09`), `7-View + Drifting` (`63.38 ± 0.09`), `7-View + B1a Pathway-FiLM` (`63.41 ± 0.09`), and `ECFP4-count + Drifting` (`63.30 ± 0.07`) are listed below.
> - **Pending Matched Confirmation**: The dedicated 3-seed matched ablation suite for the frozen **`Pure RDKit ECFP4-count Option 0`** configuration (`Drift OFF`, plus matched `KO_BasalGate`, `KO_NoLatentAux`, `KO_Poisson`, `KO_post-IPF`, `Shuffled-ECFP4`) is staged and awaiting execution approval; those cells will be populated upon completion (never extrapolated from `ECFP4-count + Drifting`).

### Locked Test Split (`test_locked`) — Completed Verified Runs

| Model | Input Features | Runs | Overall | `combo` | `new_line` | `new_drug` | `double_new` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ECFP4-count` + Drifting *(3-seed, pre-Option-0 ref)*** | Pure RDKit `ecfp4_count` (2,048-d) | 3 seeds | **63.30 ± 0.07** | 73.03 | **68.25** | 56.39 | 55.53 |
| *`[Legacy v1]` 7-View Option 0 (Drift OFF)* | 7-View (4 RDKit + 3 Chem LMs) | 3 seeds | 63.37 ± 0.09 | 73.07 | 68.13 | 56.69 | 55.59 |
| *`[Legacy v1]` 7-View + Stage 2 Drifting* | 7-View (4 RDKit + 3 Chem LMs) | 3 seeds | 63.38 ± 0.09 | 73.09 | 68.13 | 56.70 | 55.59 |
| *`[Legacy v1]` 7-View + B1a Pathway-FiLM* | 7-View (4 RDKit + 3 Chem LMs) | 3 seeds | 63.41 ± 0.09 | 73.14 | 68.16 | 56.72 | 55.61 |
| Fingerprint-NN (0-param) | Pure RDKit (binary FP) | Determ. | 52.79 | 57.74 | 57.41 | 48.00 | 48.01 |
| Protocol Baseline (DMSO + train mean Δ) | None | Determ. | 52.41 | 55.25 | 50.25 | 53.41 | 50.75 |
| PerturbNet–Morgan | Pure RDKit Morgan | 1 run | N/A | 56.33 | N/A | 49.55 | N/A |
| PRnet | Pure RDKit FCFP4 | 1 run | 48.89 | 53.51 | 49.40 | 47.65 | 44.99 |
| chemCPA v2 | Pure RDKit FCFP4 | 1 run | N/A | 50.52 | N/A | 47.73 | N/A |
| STATE-ST (6k, primary) | Pure RDKit FCFP4 | 1 run | 44.17 | 45.67 | 44.85 | 43.45 | 42.73 |
| STATE-ST (96k, companion) | Pure RDKit FCFP4 | 1 run | 39.59 | 42.43 | 40.21 | 38.37 | 37.33 |

Full v1 archive (including 3-member ensemble `64.05`, all 3-seed knockouts, validation probes, and double-cluster bootstrap CIs): [V1_BENCHMARK_AND_ABLATION_SCORES.md](archive_v1_celldrifting_drifting_7view/scores/V1_BENCHMARK_AND_ABLATION_SCORES.md).

---

## Documentation

The matched-seed figure workflow includes checkpoint locations, upstream versions, statistical reductions and commands to redraw the manuscript panels. [Figure reproduction guide](figures/reproduction/README.md).

- [Documentation Index](docs/index.md)
- [Project Overview](docs/handover/project_overview.md) & [Modeling & Evaluation](docs/handover/modeling_and_evaluation.md)
- [Ablated Modules Guide (`celldrifting/model/ablations/`)](celldrifting/model/ablations/README.md)
- [Legacy v1 `CellDrifting` Archive](archive_v1_celldrifting_drifting_7view/ARCHIVE_README.md)
- [Baselines Guide](celldrifting/baselines/README.md)
- [VAE Specification](docs/vae_specification.md) & [VAE Ablation Table](docs/vae_ablation_table.md)
