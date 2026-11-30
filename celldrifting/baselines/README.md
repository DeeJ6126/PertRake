# CellDrifting Baselines (`celldrifting.baselines`)

All baseline comparators on the Full Tahoe-100M benchmark live in this package, sharing a single leakage-guarded streaming & DMSO pool layer (`data_stream.py`), native molecular featurization (`drug_native.py`), and a unified `--split` evaluation switch (`validation` by default; `test_locked` opt-in).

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

## Evaluation CLI Examples

Switch between `validation` and `test_locked` by changing `--split`:

```bash
# PRnet
python -m celldrifting.baselines.prnet_runner eval \
  --root "$CELLDRIFTING_ROOT" --split validation \
  --ckpt Runs/Baselines_v2/prnet_full/best.pt \
  --out-native Runs/Baselines_v2/prnet_full/official_val_v2_native.json

# chemCPA v2
python -m celldrifting.baselines.chemcpa_runner eval \
  --root "$CELLDRIFTING_ROOT" --split validation \
  --ckpt Runs/Baselines_v2/chemcpa_v2_full/best.pt \
  --out-native Runs/Baselines_v2/chemcpa_v2_full/official_val_v2_native.json

# PerturbNet-Morgan
python -m celldrifting.baselines.perturbnet_runner eval \
  --root "$CELLDRIFTING_ROOT" --split validation \
  --ckpt Runs/Baselines_v2/perturbnet_full/best.pt \
  --out-native Runs/Baselines_v2/perturbnet_full/official_val_v2_native.json

# STATE-ST (FP32 eval)
python -m celldrifting.baselines.state_st_runner eval \
  --root "$CELLDRIFTING_ROOT" --split validation --no-bf16 \
  --ckpt Runs/Baselines_v2/state_st_full_6k/best.pt \
  --out-native Runs/Baselines_v2/state_st_full_6k/official_val_v2_native.json

# Fingerprint-NN
python -m celldrifting.baselines.fingerprint_nn_runner eval \
  --root "$CELLDRIFTING_ROOT" --split validation --preset B_1nn_log1p \
  --out-native Runs/Baselines_v2/fingerprint_nn_full/official_val_v2_native.json
```

## Upstream Third-Party Repositories

Upstream baseline repositories are expected under `<CELLDRIFTING_ROOT>/baselines/upstream/`:

| Directory | Pinned Commit / Source |
| :--- | :--- |
| `baselines/upstream/PRnet` | `f19174bde3ed2633f54c7831799cc38c4ffc7a0d` |
| `baselines/upstream/chemCPA` | `43e830eb0958c54e4aa64442c17ec0fed19b3f15` |
| `baselines/upstream/PerturbNet` | `e1375b2ca71c87d5b7277c45648ed06fe335a38d` |
| `baselines/upstream/STATE` | Arc Institute `arc-state` `v0.11.3` (`StateTransitionPerturbationModel`, trained from scratch with `init_from=None`) |
