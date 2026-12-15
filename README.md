# PertRake

**PertRake: Calibrated Poisson raking enables efficient single-cell perturbation prediction**

[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-DeeJ6126%2FPertRake-black.svg)](https://huggingface.co/DeeJ6126/PertRake)

PertRake predicts single-cell transcriptional responses to chemical perturbations by decoupling population mean estimation from single-cell count reconstruction across 14,000 genes. Grounded in the observation that short chemical exposures remodel gene expression atop existing control co-expression, PertRake pairs a basal-gated neural population anchor with a control variational autoencoder and a calibrated Poisson iterative proportional fitting (Poisson-IPF) readout with empirical library size sampling. Requiring only matched DMSO control cells, 2D RDKit ECFP4 count fingerprints, and compound dose, the framework preserves native co-expression and droplet overdispersion while operating with 22.36M stored parameters (20.75M active at inference) and millisecond single-condition runtime.

![PertRake framework overview](docs/assets/fig1_overview.png)

---

## Installation and System Requirements

PertRake runs on Linux, macOS, and Windows with Python 3.10 or newer. Standalone inference, unit tests, and figure rendering run on either CPU or CUDA GPU (tested on Linux Python 3.10 and Windows Python 3.13). Full Tahoe-100M training and benchmarking was conducted on Linux with PyTorch 2.7.0 and CUDA 12.6 on an NVIDIA A800 80 GB GPU ([pytorch-linux.freeze.txt](figures/reproduction/pytorch-linux.freeze.txt)).

```bash
git clone https://github.com/DeeJ6126/PertRake.git
cd PertRake
pip install -e ".[inference]"
```

Installation takes roughly 1 to 2 minutes on a standard workstation. Additional optional extras are available by workflow:

- `pip install -e ".[dev]"` for running the `pytest` suite
- `pip install -e ".[figures]"` for rendering all main and extended data figures from `figures/source_data/`
- `pip install -e ".[external]"` for sci-Plex3, OP3, MIX-Seq, and data scaling experiments
- `pip install -e ".[baselines]"` for PyTorch baseline comparators (CellFlow uses a separate JAX environment documented in [cellflow-linux.freeze.txt](figures/reproduction/cellflow-linux.freeze.txt))

---

## Pretrained Weights and Quickstart

Pretrained Tahoe-100M checkpoints (208 MB total, MIT License; trained on `tahoebio/Tahoe-100M`, CC0-1.0) are hosted on Hugging Face at [**`DeeJ6126/PertRake`**](https://huggingface.co/DeeJ6126/PertRake). The release bundles the frozen 7.40M control PertRake VAE, all three 14.96M population anchor seeds (42, 43, and 44), the 768-module sparse decoder mask, the 14,000-gene axis, all training standardization statistics, and a 256-cell DMSO control sample from held-out brain cell line H4 so you can run single-cell inference without downloading Tahoe-100M.

### Command-line demo

```bash
python scripts/predict_perturbation.py --model-dir DeeJ6126/PertRake --demo
```

After downloading the weights, the demo completes in under 1 second on GPU or about 5 to 10 seconds on CPU, generating 256 calibrated single-cell CP10K profiles for unseen cell line H4 treated with 5.0 µM Trametinib:

```text
[Demo] Cell line: H4 (plate10), Drug: Trametinib, Dose: 5.0 uM
[OK] Generated cells_cp10k=(256, 14000) (float32), mean_row_sum=10000.00, mean_L1_err=3.56e-07, raking_kl=0.1793 nats
```

### Python API on custom data

Pass any raw non-negative DMSO UMI count matrix aligned to `tahoe100m/gene_axis_14000.csv`, a compound SMILES string, and a concentration in `{0.05, 0.5, 5.0}` µM:

```python
from celldrifting.model.standalone import PertRakePipeline, load_example_h4_dmso
from huggingface_hub import hf_hub_download

# Load a single anchor seed (default, seeds=(42,)) or the 3-seed ensemble (seeds=(42, 43, 44))
pipe = PertRakePipeline.from_pretrained("DeeJ6126/PertRake", seeds=(42,), device="cuda")

demo_path = hf_hub_download("DeeJ6126/PertRake", "examples/sample_dmso_h4_256cells.npz")
dmso_csr, lib_sizes, _ = load_example_h4_dmso(demo_path)

trametinib_smiles = "CC(O)=Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1"
out = pipe.predict(
    dmso_csr,
    smiles=trametinib_smiles,
    dose_uM=5.0,
    library_sizes=lib_sizes,
    n_cells=256,
    seed=71042,
)
# out["cells_cp10k"]: (256, 14000) float32 calibrated single-cell CP10K matrix
# out["target_pi"]:   (14000,) float32 predicted target population gene proportions
# out["raking_kl"]:   float, floored inference Raking KL divergence in nats
```

**Scope notes.** The Tahoe-100M checkpoints encode three discrete dose tiers (`0.05`, `0.5`, and `5.0 µM`) and expect inputs ordered identically to `gene_axis_14000.csv`. On unseen small molecules, 2D chemical fingerprints alone limit compound-specific ranking across all tested methods, and fixed-support raking cannot synthesize de novo cell lineages under extreme manifold shifts; high `raking_kl` values flag such conditions directly at inference.

---

## Architecture Overview

| Module | Implementation | Parameters | Role |
| :--- | :--- | :---: | :--- |
| **PertRake VAE** (`HardMaskPathwayVAE`) | `celldrifting.vae.hardmask_model` | 7.40M (7,400,671) | Control-only pathway and residual VAE using 768 sparse Reactome and MSigDB C3 modules (107,855 edges across 9,002 genes) and 256 residual latents to map raw DMSO cells onto smooth positive baseline proportions $Q_0 > 0$. |
| **Population Anchor** (`StructuredPopResponseNet`) | `celldrifting.model.pop_head` | 14.96M stored / 13.35M active | Combines 2,048-d chiral ECFP4 count fingerprints, DMSO pool summaries, and dose features via a monotonic-plus-biphasic dose gate, four low-rank gene branches, and an asymmetric basal gate to predict $\hat{\pi}_{\text{pert}}$. |
| **Poisson-IPF Readout** (`ipf_balance`) | `celldrifting.model.infer` | 0 learnable | Executes four pre-sampling raking steps, discrete Poisson count sampling with empirical matched DMSO library sizes, and four post-sampling raking steps scaled to CP10K. |

> **Package naming note.** The Python import package name `celldrifting` is kept for checkpoint and test-suite compatibility. Legacy exploratory ablation modules are isolated under `celldrifting.model.ablations` and are not imported by standard training or inference.

---

## Reproducing the Manuscript

- **Full Tahoe-100M training, validation scan, scaling, external retraining, and bootstrap pipeline:** [docs/reproduction.md](docs/reproduction.md)
- **Baseline upstream revisions and training wrappers:** [upstream-revisions.tsv](figures/reproduction/upstream-revisions.tsv) and [celldrifting/baselines/README.md](celldrifting/baselines/README.md)
- **Read-only figure rendering** (all seven main figures and eight extended data figures from bundled `figures/source_data/`, with automated 3-seed provenance verification):

```bash
python figures/scripts/render_all_figures.py --out-dir figures/rendered
```

- **Automated test suite** (unit, exact parameter-count, mask SHA-256, standalone inference, and anti-leakage checks):

```bash
pytest -v tests/
```

---

## Repository Layout

```text
PertRake/
├── README.md
├── LICENSE
├── pyproject.toml
├── celldrifting/                            # Core PertRake Python package
│   ├── data/                                # Dual-axis splits, cohort indexing, RDKit ECFP4, PCA, latent encoding
│   ├── vae/                                 # PertRake VAE (HardMaskPathwayVAE), UnmaskedDenseVAE, shard prep
│   ├── model/                               # pop_head.py, train_pop.py, infer.py, standalone.py, ipf_balance
│   │   └── ablations/                       # Isolated exploratory ablation modules
│   ├── evaluation/                          # Eight-metric dual-axis benchmark evaluator
│   └── baselines/                           # Wrappers for CellFlow, PerturbNet-Morgan, PRnet, chemCPA, STATE-ST, Fingerprint-NN
├── scripts/                                 # Standalone HF inference CLI, training, validation scan, scaling, bootstrap, external benchmarks
├── tests/                                   # Unit, parameter-count, mask-integrity, standalone inference, and anti-leakage tests
├── figures/
│   ├── reproduction/                        # Reproduction guide, upstream commits, environment freezes
│   ├── source_data/                         # Source data for Main Figs. 1–7 and Extended Data Figs. 1–8
│   ├── supplementary/                       # Supplementary Table 1 CSV
│   └── scripts/                             # Read-only figure renderers and aggregation scripts
├── Runs/                                    # Shipped 768-module sparse mask and Tahoe-100M split/gene manifests
└── docs/                                    # Reproduction guide, architecture documentation, and overview figure
```

---

## Documentation

- [Documentation Index](docs/index.md) · [End-to-End Reproduction Guide](docs/reproduction.md)
- [PertRake VAE Specification](docs/vae_specification.md) · [Figure Reproduction Guide](figures/reproduction/README.md)
- [Supplementary Table 1](figures/supplementary/Supplementary_Table_1_Tahoe100M_Full_Benchmark.csv) · [Baselines Guide](celldrifting/baselines/README.md)

## Citation

If you use PertRake in your research, please cite:

> Jiang, X., Shen, Y., Cao, G., Feng, C. & Chen, M. PertRake: Calibrated Poisson raking enables efficient single-cell perturbation prediction. Manuscript submitted (2026). Code: https://github.com/DeeJ6126/PertRake; Weights: https://huggingface.co/DeeJ6126/PertRake.

## License

PertRake code and pretrained weights are released under the [MIT License](LICENSE). Pretrained Tahoe-100M checkpoints are trained on the public `tahoebio/Tahoe-100M` dataset (CC0-1.0).
