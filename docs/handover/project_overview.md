# PertRake Project Overview

[Documentation Index](../index.md) · [Data & Preprocessing](data_and_preprocessing.md) · [Modeling & Evaluation](modeling_and_evaluation.md)

## Overview

PertRake predicts calibrated single-cell transcriptional responses (`256` cells × `14,000` genes on the CP10K simplex) to chemical perturbations from matched DMSO control cells, 2D RDKit `ecfp4_count` fingerprints (`2,048`-d `log1p`-standardized), and dose. By linking a population-space neural anchor to a parameter-free calibrated Poisson iterative proportional fitting (`Poisson-IPF`) readout through an explicit target gene proportion vector $\hat{\pi}_{\text{pert}}$, PertRake decouples high-SNR population mean learning from low-SNR single-cell count reconstruction.

## Package Structure (`celldrifting/`)

The Python import package name `celldrifting` is preserved for checkpoint and test compatibility:

| Subpackage | Status | Responsibility |
|---|---|---|
| `celldrifting.data` | Active core | Dual-axis holdout splits, cohort indexing, streaming raw reader, memmapped latent store, RDKit `ecfp4_count` features, training summaries, PCA & VAE encoding |
| `celldrifting.vae` | Active core | 14,000-gene selection, `HardMaskPathwayVAE` (`7.40M` PertRake VAE with 768 Reactome/MSigDB C3 sparse modules + 256 residual latents), and parameter-matched `UnmaskedDenseVAE` (`7.39M`) |
| `celldrifting.model` | Active core | `pop_head.py` (`StructuredPopResponseNet` + `AsymmetricBasalGate`, `14.96M` training / `13.35M` inference-active), `train_pop.py`, `infer.py` (`[4, 4]` calibrated `Poisson-IPF` readout, `0` learnable parameters) |
| `celldrifting.model.ablations` | Isolated legacy | Historical exploratory modules (`drifting_net.py`, `pathway_film.py`, `drug_kernel.py`, `route_b_pop.py`, `route_c_pop.py`); zero imports during default training or inference |
| `celldrifting.evaluation` | Active core | Official dual-axis evaluator (`8` metrics, `4` equal-weight tasks, `3` independent 256-cell draws, paired cluster bootstrap: two-way cell-line × drug-parent on *Combo*/*New line*/*Double new*, drug-parent clusters with fixed seen lines on *New drug*) |
| `celldrifting.baselines` | Active core | Unified wrappers for `CellFlow`, `PerturbNet–Morgan`, `PRnet`, `chemCPA`, `STATE-ST`, and `Fingerprint-NN` with strict split isolation (`--split validation|test_locked`) |

## Path Conventions

Repository code contains no hardcoded machine-specific paths. Configure the data root and VAE checkpoint via `--root` / `--vae-ckpt` or `CELLDRIFTING_ROOT` / `CELLDRIFTING_VAE_CKPT`.
