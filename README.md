# CellDrifting

**CellDrifting** is a two-stage generative framework for predicting single-cell transcriptional responses to small-molecule chemical perturbations from matched DMSO controls, drug chemistry, and dose, evaluated on the **Full Tahoe-100M** benchmark (14 plates, 48 cell lines, 353 drug parent groups, 3 doses: `0.05 / 0.5 / 5.0 μM`, 14,000 genes).

The repository provides:
1. **Pathway-Residual VAE** (`celldrifting.vae`) — 768 Reactome pathway + 256 residual latent dimensions (`Dense2048_D512`, 14,000 genes).
2. **CellDrifting Model** (`celldrifting.model`) — population-level response anchor (`UnifiedCellDriftingPopNet` with molecular multi-view kernel prior and basal gating) paired with single-step conditional drifting transport (`AnchoredDriftingNet`) and IPF mean calibration.
3. **Locked Official Evaluator** (`celldrifting.evaluation`) — Protocol `v2-2a` evaluating 4 generalization axes (`new_drug`, `new_line`, `combo`, `double_new`) over 3 fixed sampling seeds (`71042 / 71043 / 71044`) and 8 population/distributional/specificity metrics.
4. **Unified Baseline Suite** (`celldrifting.baselines`) — all baseline comparators (`PRnet`, `chemCPA v2`, `PerturbNet–Morgan`, `STATE-ST`, and `Fingerprint-NN`) in a single folder, each supporting `--split validation|test_locked`.

---

## Repository Layout

```text
CellDrifting/
├── README.md
├── pyproject.toml
├── celldrifting/
│   ├── __init__.py          # Root path resolution (CELLDRIFTING_ROOT), atomic IO
│   ├── data/                # Tahoe parent/axis splits, cohort indexing, raw reader, latent store, drug features, PCA, VAE encoding
│   ├── vae/                 # Pathway-residual VAE architecture, feature selection, training & DMSO evaluation
│   ├── model/               # CellDrifting core (population head, drifting net, drug kernel, train & infer CLIs)
│   ├── evaluation/          # Locked Protocol v2-2a evaluator (protocol, metrics, aggregate, build_reference, evaluate)
│   └── baselines/           # All 5 baseline runners + shared data stream & native drug features (--split validation|test_locked)
├── scripts/                 # Portable shell entrypoints (download, VAE, CellDrifting eval, Baselines eval)
├── tests/                   # Unified unit, checkpoint-portability, and anti-leakage pytest suite
├── docs/                    # Interactive HTML architecture diagrams and technical documentation
├── RawData/README.md        # Raw Tahoe-100M shard layout
├── ProcessedData/           # Processed dataset READMEs and frozen DMSO shard manifests
└── Runs/                    # Frozen Full-Tahoe split, drug-parent, and 14,000-gene axis manifests
```

---

## Installation & Data Root

```bash
pip install -e ".[dev]"
# Optional extras for chemistry featurization or baseline training:
# pip install -e ".[chemistry,baselines,dev]"
```

All entrypoints resolve the data/run workspace via `--root` or the `CELLDRIFTING_ROOT` environment variable (defaulting to the repository root in editable/checkout mode; for standard wheel installs, explicitly set `CELLDRIFTING_ROOT` or pass `--root`). To point to an external dataset/checkpoint directory without modifying code:

```bash
export CELLDRIFTING_ROOT="/path/to/tahoe_workspace"
export CELLDRIFTING_VAE_CKPT="Runs/vae/Dense2048_D512/best.pt"
```

Optional compiled Wilcoxon kernels (`celldrifting/evaluation/wilcoxon_eval.cpp` and `celldrifting/vae/wilcoxon.cpp`) can be built into sibling `.so` libraries on Linux/GCC (`g++ -O3 -shared -fPIC ...`) for faster reference construction; pure-Python fallbacks work out of the box.

---

## Quickstart Commands

### 1. Build Evaluation Reference (`validation` or `test_locked`)
```bash
python -m celldrifting.evaluation.build_reference --root "$CELLDRIFTING_ROOT" --split validation --workers 8
# Locked test reference (run only once when freezing models):
python -m celldrifting.evaluation.build_reference --root "$CELLDRIFTING_ROOT" --split test_locked --workers 8
```

### 2. Train & Evaluate CellDrifting
```bash
# Stage 1: Population response anchor (Route C)
python -m celldrifting.model.train_pop \
    --root "${CELLDRIFTING_ROOT}" \
    --model-type route_c \
    --kernel-prior "${CELLDRIFTING_ROOT}/ProcessedData/tahoe_full_gen/summaries/drug_kernel_prior_v2_all.npz" \
    --out-dir "${CELLDRIFTING_ROOT}/Runs/CellDrifting_RouteC/pop_C3_a_plus_basal"

# Stage 2: Single-step conditional drifting transport
POP_CKPT="${CELLDRIFTING_ROOT}/Runs/CellDrifting_RouteC/pop_C3_a_plus_basal/best.pt"
DRIFTING_DIR="${CELLDRIFTING_ROOT}/Runs/CellDrifting_RouteC/drifting_C_swd_transport"
python -m celldrifting.model.train_drifting \
    --root "${CELLDRIFTING_ROOT}" \
    --pop-ckpt "${POP_CKPT}" \
    --out-dir "${DRIFTING_DIR}"

# Official evaluation (switch between validation and test_locked via --split)
OUT_JSON="${CELLDRIFTING_ROOT}/Runs/CellDrifting_RouteC/official_val_v2_single_full.json"
python -m celldrifting.model.infer \
    --root "${CELLDRIFTING_ROOT}" \
    --split validation \
    --pop-ckpt "${POP_CKPT}" \
    --drifting-ckpt "${DRIFTING_DIR}/best.pt" \
    --readout-mode poisson_ipf \
    --out "${OUT_JSON}"
```

### 3. Evaluate All Baselines (`validation` or `test_locked`)
Every baseline in `celldrifting/baselines/` uses the same `--split` flag (`validation` by default; `test_locked` opt-in). See [celldrifting/baselines/README.md](celldrifting/baselines/README.md) for per-model training and evaluation commands, or run the unified launcher:

```bash
CELLDRIFTING_ROOT=/path/to/tahoe_workspace bash scripts/run_baselines_eval.sh --split validation
CELLDRIFTING_ROOT=/path/to/tahoe_workspace bash scripts/run_baselines_eval.sh --split test_locked
```

### 4. Run Unit & Anti-Leakage Tests
```bash
pytest -v tests/
```

---

## Official Benchmark Results (Protocol `v2-2a`, 4-Task Equal Weight)

All scores below are native official 3-seed evaluations under Protocol `v2-2a` (`TASK_WEIGHTS = 0.25` per task). Models whose architecture requires a learned cell-line embedding (`chemCPA v2`, `PerturbNet–Morgan`) are explicitly masked as `N/A` on unseen cell-line tasks (`new_line`, `double_new`, and `Overall`). `STATE-ST` is trained strictly from scratch (`init_from=None`) on the 14,000-gene Tahoe axis; both the Stage-A-selected `6k` primary checkpoint and the `96k` companion checkpoint are reported.

### Validation Split (`validation`)

| Model | Scope | Overall | `new_drug` | `new_line` | `combo` | `double_new` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **CellDrifting (Route C, 3-member ensemble)** | All 4 tasks | **64.09** | **57.55** | **68.08** | **74.33** | **56.40** |
| **CellDrifting (Route C, single)** | All 4 tasks | **63.55** | 57.35 | 67.18 | 73.72 | 55.95 |
| Fingerprint-NN (0-param) | All 4 tasks | 52.90 | 48.26 | 56.59 | 58.50 | 48.24 |
| Protocol Baseline (DMSO + train mean effect) | All 4 tasks | 52.63 | 53.65 | 50.46 | 55.49 | 50.92 |
| PerturbNet–Morgan | Known cell lines (2 tasks) | N/A | 50.08 | N/A | 57.48 | N/A |
| PRnet | All 4 tasks | 49.35 | 48.42 | 48.91 | 54.62 | 45.45 |
| chemCPA v2 | Known cell lines (2 tasks) | N/A | 48.07 | N/A | 51.11 | N/A |
| STATE-ST (6k, primary) | All 4 tasks | 44.31 | 43.70 | 44.74 | 45.92 | 42.88 |
| STATE-ST (96k, companion) | All 4 tasks | 39.96 | 38.44 | 40.37 | 43.35 | 37.68 |

### Locked Test Split (`test_locked`)

| Model | Scope | Overall | `new_drug` | `new_line` | `combo` | `double_new` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **CellDrifting (Route C, 3-member ensemble)** | All 4 tasks | **64.05** | **56.79** | **69.56** | **73.70** | **56.16** |
| **CellDrifting (Route C, single)** | All 4 tasks | **63.28** | 56.50 | 68.12 | 73.14 | 55.37 |
| Fingerprint-NN (0-param) | All 4 tasks | 52.79 | 48.00 | 57.41 | 57.74 | 48.01 |
| Protocol Baseline (DMSO + train mean effect) | All 4 tasks | 52.41 | 53.41 | 50.25 | 55.25 | 50.75 |
| PerturbNet–Morgan | Known cell lines (2 tasks) | N/A | 49.55 | N/A | 56.33 | N/A |
| PRnet | All 4 tasks | 48.89 | 47.65 | 49.40 | 53.51 | 44.99 |
| chemCPA v2 | Known cell lines (2 tasks) | N/A | 47.73 | N/A | 50.52 | N/A |
| STATE-ST (6k, primary) | All 4 tasks | 44.17 | 43.45 | 44.85 | 45.67 | 42.73 |
| STATE-ST (96k, companion) | All 4 tasks | 39.59 | 38.37 | 40.21 | 42.43 | 37.33 |

---

## Documentation

- [Documentation Index](docs/index.md)
- [Baselines Guide](celldrifting/baselines/README.md)
- [VAE Specification](docs/vae_specification.md) & [VAE Ablation Table](docs/vae_ablation_table.md)
- Interactive HTML Walkthroughs: [Pipeline](docs/pipeline.html) · [Data & Splits](docs/data_and_split.html) · [CellDrifting Generator](docs/celldrifting_generator.html) · [Evaluator & Baselines](docs/evaluator_and_baselines.html)
