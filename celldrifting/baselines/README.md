# CellDrifting Baselines (`celldrifting.baselines`)

All PyTorch and deterministic baseline comparators on the Full Tahoe-100M benchmark live in this package, sharing a single leakage-guarded streaming & DMSO pool layer (`data_stream.py`), native molecular featurization (`drug_native.py`), and a unified `--split` evaluation switch (`validation` by default; `test_locked` opt-in).

## Comparator Roster & Task Applicability

| Comparator | Runner Module | Drug Input | Applicable Tasks | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Fingerprint-NN** | `fingerprint_nn_runner.py` | 1024-bit FCFP4 (Tanimoto 1-NN) | All 4 tasks | 0-parameter train-only delta transfer (`B_1nn_log1p`). |
| **PRnet** | `prnet_runner.py` | 1024-bit FCFP4 × `log10(dose_nM + 1)` | All 4 tasks | Upstream PRnet PGM wrapper. |
| **chemCPA v2** | `chemcpa_runner.py` | Standardized RDKit 200d descriptors | `new_drug`, `combo` only | Learned cell-line embedding; `new_line`, `double_new`, `overall`, and `supplements` masked to `null`. |
| **PerturbNet–Morgan** | `perturbnet_runner.py` | 1024-bit FCFP4 + dose one-hot | `new_drug`, `combo` only | Line-conditioned scVI + upstream `cINN`; `new_line`, `double_new`, `overall`, and `supplements` masked to `null`. |
| **STATE-ST** | `state_st_runner.py` | 1024-bit FCFP4 + dose | All 4 tasks | Upstream `StateTransitionPerturbationModel` trained strictly from scratch (`init_from=None`); `6k` primary + `96k` companion. |

## Strict Anti-Leakage Guarantees
- Training and Stage-A internal selection exclusively read `role == 'train'` conditions and `dmso_tv_csr` (`train`/`validation` DMSO pools; `DMSOPoolStore(..., allow_test=False)` by default).
- Test-split DMSO pools (`dmso_test_csr`) are only unlocked when `--split test_locked` is explicitly passed to an `eval` subcommand via `open_eval_dmso_store(root, split='test_locked')`.

## Training CLI Examples (3 Seeds: `42, 43, 44`)

Canonical checkpoint layout matches [`figures/reproduction/input-manifest.tsv`](../../figures/reproduction/input-manifest.tsv) (`Runs/Baselines_3seed/<model>_s{42,43,44}/best.pt`), with exact training configurations matching Supplementary Note 2. Repeat for `SEED in 42 43 44`:

```bash
SEED=42

# PRnet (hidden_dim=256 -> 10.99M params, 96k steps)
python -m celldrifting.baselines.prnet_runner train \
  --root "$CELLDRIFTING_ROOT" --mode full --hidden-dim 256 --max-steps 96000 --seed "$SEED" \
  --out-dir "$CELLDRIFTING_ROOT/Runs/Baselines_3seed/prnet_s${SEED}"

# chemCPA v2 (C_tahoe_drug25: reg_adversary=25.0, reg_adversary_cov=10.0, 120k steps)
python -m celldrifting.baselines.chemcpa_runner train \
  --root "$CELLDRIFTING_ROOT" --mode full --preset C_tahoe_drug25 --max-steps 120000 --seed "$SEED" \
  --out-dir "$CELLDRIFTING_ROOT/Runs/Baselines_3seed/chemcpa_s${SEED}"

# PerturbNet-Morgan (C_pn_z32_nb: z=32, scVI 256x2 / 48k steps, cINN 256x8 / 64k steps -> 12.82M params)
python -m celldrifting.baselines.perturbnet_runner train \
  --root "$CELLDRIFTING_ROOT" --mode full --preset C_pn_z32_nb --scvi-steps 48000 --flow-steps 64000 --seed "$SEED" \
  --out-dir "$CELLDRIFTING_ROOT/Runs/Baselines_3seed/perturbnet_s${SEED}"

# STATE-ST (6k primary across seeds 42, 43, 44)
python -m celldrifting.baselines.state_st_runner train \
  --root "$CELLDRIFTING_ROOT" --mode full --preset A_st_h512_L4_s64 \
  --max-steps 6000 --seed "$SEED" \
  --out-dir "$CELLDRIFTING_ROOT/Runs/Baselines_3seed/state_st_6k_s${SEED}"

# STATE-ST (96k sensitivity companion, seed 42; required by run_baselines_eval.sh and --state96-json)
python -m celldrifting.baselines.state_st_runner train \
  --root "$CELLDRIFTING_ROOT" --mode full --preset A_st_h512_L4_s64 \
  --max-steps 96000 --seed 42 \
  --out-dir "$CELLDRIFTING_ROOT/Runs/Baselines_3seed/state_st_96k_s42"
```

## Evaluation CLI Examples (JSON + Raw Parquet for Cluster Bootstrap)

Switch between `validation` and `test_locked` by changing `--split`. Pass `--raw-out` to emit per-condition/per-group raw Parquet files consumed by `scripts/experiments/compute_pertrake_fig2_bootstrap.py` (or run `bash scripts/run_baselines_eval.sh --split test_locked` to evaluate all PyTorch/deterministic baselines across seeds 42, 43, 44 in one call):

```bash
SEED=42
SPLIT=test_locked
SUFFIX=test
RAW_DIR="$CELLDRIFTING_ROOT/Runs/benchmark_raw_parquets"

# PRnet
python -m celldrifting.baselines.prnet_runner eval \
  --root "$CELLDRIFTING_ROOT" --split "$SPLIT" \
  --ckpt "$CELLDRIFTING_ROOT/Runs/Baselines_3seed/prnet_s${SEED}/best.pt" \
  --out-native "$CELLDRIFTING_ROOT/Runs/Baselines_3seed/prnet_s${SEED}/official_${SUFFIX}_v2_native.json" \
  --raw-out "$RAW_DIR/prnet_s${SEED}_raw.parquet"

# chemCPA v2
python -m celldrifting.baselines.chemcpa_runner eval \
  --root "$CELLDRIFTING_ROOT" --split "$SPLIT" \
  --ckpt "$CELLDRIFTING_ROOT/Runs/Baselines_3seed/chemcpa_s${SEED}/best.pt" \
  --out-native "$CELLDRIFTING_ROOT/Runs/Baselines_3seed/chemcpa_s${SEED}/official_${SUFFIX}_v2_native.json" \
  --raw-out "$RAW_DIR/chemcpa_v2_s${SEED}_raw.parquet"

# PerturbNet-Morgan
python -m celldrifting.baselines.perturbnet_runner eval \
  --root "$CELLDRIFTING_ROOT" --split "$SPLIT" \
  --ckpt "$CELLDRIFTING_ROOT/Runs/Baselines_3seed/perturbnet_s${SEED}/best.pt" \
  --out-native "$CELLDRIFTING_ROOT/Runs/Baselines_3seed/perturbnet_s${SEED}/official_${SUFFIX}_v2_native.json" \
  --raw-out "$RAW_DIR/perturbnet_morgan_s${SEED}_raw.parquet"

# STATE-ST (FP32 eval)
python -m celldrifting.baselines.state_st_runner eval \
  --root "$CELLDRIFTING_ROOT" --split "$SPLIT" --no-bf16 \
  --ckpt "$CELLDRIFTING_ROOT/Runs/Baselines_3seed/state_st_6k_s${SEED}/best.pt" \
  --out-native "$CELLDRIFTING_ROOT/Runs/Baselines_3seed/state_st_6k_s${SEED}/official_${SUFFIX}_v2_native.json" \
  --raw-out "$RAW_DIR/state_st_6k_s${SEED}_raw.parquet"

# Fingerprint-NN (deterministic, 0 learnable parameters)
python -m celldrifting.baselines.fingerprint_nn_runner eval \
  --root "$CELLDRIFTING_ROOT" --split "$SPLIT" --preset B_1nn_log1p \
  --out-native "$CELLDRIFTING_ROOT/Runs/Baselines_3seed/fingerprint_nn/official_${SUFFIX}_v2_native.json" \
  --raw-out "$RAW_DIR/fingerprint_nn_raw.parquet"
```

## Upstream Third-Party Repositories

Upstream baseline repositories are expected under `<CELLDRIFTING_ROOT>/baselines/upstream/` (matching [`figures/reproduction/upstream-revisions.tsv`](../../figures/reproduction/upstream-revisions.tsv)):

| Directory | Pinned Commit / Source |
| :--- | :--- |
| `baselines/upstream/PRnet` | `f19174bde3ed2633f54c7831799cc38c4ffc7a0d` |
| `baselines/upstream/chemCPA` | `43e830eb0958c54e4aa64442c17ec0fed19b3f15` |
| `baselines/upstream/PerturbNet` | `e1375b2ca71c87d5b7277c45648ed06fe335a38d` |
| `baselines/upstream/STATE` | `9bbfe78a434a55205e4de834e1ea99f85f7a3add` (Arc Institute `arc-state` `v0.11.3`, `StateTransitionPerturbationModel`, trained from scratch with `init_from=None`) |
