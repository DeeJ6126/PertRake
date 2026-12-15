# PertRake Documentation Index

**PertRake: Calibrated Poisson raking enables efficient single-cell perturbation prediction**

PertRake predicts single-cell transcriptional responses to chemical perturbations from matched DMSO control cells, 2D RDKit `ecfp4_count` fingerprints (2,048-d `log1p`-standardized), and dose on a 14,000-gene axis (`22.36M` stored / `20.75M` inference-active parameters). The Tahoe-100M dual-axis holdout benchmark covers 48 cancer cell lines, 353 deduplicated drug parents, and 3 doses (`0.05`, `0.5`, `5.0 µM`) across *Combo*, *New line*, *New drug*, and *Double new* tasks, complemented by independent retraining on sci-Plex3, OP3, and MIX-Seq.

## Core Documentation

| Topic | Document |
|---|---|
| Repository overview, installation & quickstart inference | [README.md](../README.md) |
| Full Tahoe-100M end-to-end training & benchmark reproduction | [Reproduction Guide](reproduction.md) |
| Architecture & module overview | [Project Overview](handover/project_overview.md) |
| Dataset curation, dual-axis splits & 14,000-gene axis | [Data & Preprocessing](handover/data_and_preprocessing.md) |
| PertRake VAE (`7.40M`) specification & 16-model ablation | [VAE Specification](vae_specification.md) · [Historical Width/Depth Ablation Table](vae_ablation_table.md) |
| Decoupled modeling, `[4, 4]` Poisson-IPF & evaluation protocol | [Modeling & Evaluation](handover/modeling_and_evaluation.md) · [Baselines Guide](../celldrifting/baselines/README.md) |
| Isolated legacy exploratory modules (`celldrifting.model.ablations`) | [Ablations README](../celldrifting/model/ablations/README.md) |
| Figure reproduction guide, source data & pinned upstream baseline commits | [Figure Reproduction Guide](../figures/reproduction/README.md) · [upstream-revisions.tsv](../figures/reproduction/upstream-revisions.tsv) |
| Supplementary Table 1 (full 8-metric × 4-task benchmark) | [Supplementary_Table_1_Tahoe100M_Full_Benchmark.csv](../figures/supplementary/Supplementary_Table_1_Tahoe100M_Full_Benchmark.csv) |

## Frozen Tahoe-100M Data Manifests

| Resource | Path |
|---|---|
| Raw & processed dataset manifests | [RawData README](../RawData/README.md) · [ProcessedData README](../ProcessedData/README.md) · [VAE Shard Format](../ProcessedData/tahoe_full_vae/README.md) |
| 14,000-gene axis & pathway ranking | [gene_axis_14000.csv](../Runs/Tahoe_full_features_20261121/gene_axis_14000.csv) · [pathway_rank.csv](../Runs/Tahoe_full_features_20261121/pathway_rank.csv) |
| Drug parent canonicalization & dose triplets | [drug_label_to_parent.csv](../Runs/Tahoe_full_drug_identity_20261121/drug_label_to_parent.csv) · [parent_groups.csv](../Runs/Tahoe_full_drug_identity_20261121/parent_groups.csv) · [dose_triplets.csv](../Runs/Tahoe_full_drug_identity_20261121/dose_triplets.csv) |
| Dual-axis holdout split roles & counts | [condition_roles.csv](../Runs/Tahoe_full_axis_split_20261121/condition_roles.csv) · [final_role_counts.csv](../Runs/Tahoe_full_axis_split_20261121/final_role_counts.csv) |
