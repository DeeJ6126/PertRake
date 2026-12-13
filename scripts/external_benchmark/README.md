# External Benchmark Preparation and PertRake Retraining (Fig. 6f)

This directory reproduces PertRake's independent three-seed retraining and multi-draw evaluation across the three external scRNA-seq perturbation benchmarks reported in Fig. 6f:

| Dataset | Generalization Axis | Test Conditions | Raw Public Input |
| :--- | :--- | ---: | :--- |
| **sci-Plex3** | Unseen drugs (9 OOD compounds × 3 lines × 4 doses) | 108 | `SrivatsanTrapnell2020_sciplex3.h5ad` |
| **OP3** | Unseen drugs (144 compounds, 24 h PBMC) | 379 | `adata_train.h5ad` (Kaggle Open Problems 2023) |
| **MIX-Seq** | Unseen cell lines (12 structured compounds, 24 h) | 118 | `McFarlandTsherniak2020_mixseq.h5ad` |

Bundled curated metadata shipped in this directory:
- `mixseq_sample_sheet.csv` — MIX-Seq 24 h channel/plate mapping table.
- `mixseq_structures.csv` — canonical SMILES for the 12 MIX-Seq drugs with published structures (`BRD3379` lacks a published structure and is excluded from `used_conditions.csv`, reducing the MIX-Seq test cohort from 132 to 118 conditions while preserving `cond_id` alignment with `rows.parquet`).
- `sciplex3_drug_smiles.csv` — curated SMILES table for the 188 chemCPA-matched sci-Plex3 drugs plus control.

## 1. Prepare Each External Dataset

Install the optional external dependencies (`pip install -e ".[external]"`), then prepare each dataset under a common `<EXT_ROOT>` directory:

```bash
EXT_ROOT=/path/to/external_data

# (a) sci-Plex3 (single step: cohort, 2,000 train-only HVGs, DEGs, raw UMI counts, ECFP4, 64D PCA)
python scripts/external_benchmark/prepare_expression.py sciplex3 \
  /path/to/SrivatsanTrapnell2020_sciplex3.h5ad \
  "${EXT_ROOT}/sciplex3" --gpu 0

# (b) OP3 (Step 1: cohort + structures + used_conditions.csv; Step 2: 2,000 train-only HVGs + 64D PCA)
python scripts/external_benchmark/prepare_cohort.py op3 \
  /path/to/op3_adata_train.h5ad "${EXT_ROOT}/op3"
python scripts/external_benchmark/prepare_expression.py op3 \
  /path/to/op3_adata_train.h5ad "${EXT_ROOT}/op3" --gpu 0

# (c) MIX-Seq (Step 1: cohort + bundled mixseq_structures.csv -> 118-cond used_conditions.csv; Step 2: HVGs + PCA)
python scripts/external_benchmark/prepare_cohort.py mixseq \
  /path/to/McFarlandTsherniak2020_mixseq.h5ad "${EXT_ROOT}/mixseq"
python scripts/external_benchmark/prepare_expression.py mixseq \
  /path/to/McFarlandTsherniak2020_mixseq.h5ad "${EXT_ROOT}/mixseq" --gpu 0
```

## 2. Retrain and Evaluate PertRake (3 Seeds × 3 Draws)

Requires the pinned 2,855-pathway **Reactome GMT shipped in [`Reference/ReactomePathways.gmt`](../../Reference/ReactomePathways.gmt)** (column 2 = `R-HSA-...`, CC0 1.0 Public Domain) together with **MSigDB v2024.1.Hs `c3.tft.v2024.1.Hs.symbols.gmt`** to construct each dataset's exact 768-module sparse biological mask on its 2,000 HVGs:

```bash
python scripts/external_benchmark/run_external_pertrake.py \
  --dataset all \
  --data-root "${EXT_ROOT}" \
  --out-dir Runs/external_pertrake \
  --reactome-gmt Reference/ReactomePathways.gmt \
  --c3-tft-gmt /path/to/c3.tft.v2024.1.Hs.symbols.gmt \
  --gpu 0
```

## 3. External Comparator Baselines

External comparator baselines (CellFlow, PRnet, chemCPA, PerturbNet-Morgan, and STATE-ST) are trained on these identical prepared cohorts using the pinned upstream repositories listed in [`figures/reproduction/upstream-revisions.tsv`](../../figures/reproduction/upstream-revisions.tsv) (with CellFlow executed in its separate JAX environment from [`figures/reproduction/cellflow-linux.freeze.txt`](../../figures/reproduction/cellflow-linux.freeze.txt)). All final per-model external benchmark metrics rendered in Fig. 6f are archived in [`figures/source_data/fig6_external_3x3/fig6fgh_task_metrics.csv`](../../figures/source_data/fig6_external_3x3/fig6fgh_task_metrics.csv).
