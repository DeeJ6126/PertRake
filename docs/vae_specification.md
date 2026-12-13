# PertRake VAE Specification (`7.40M`)

PertRake uses a compact, control-only pathway-and-residual variational autoencoder (**PertRake VAE**, `7,400,671` stored parameters) trained solely on DMSO control cells on the frozen 14,000-gene axis (`celldrifting.vae.hardmask_model.HardMaskPathwayVAE`, preset `PERTRAKE_VAE_CONFIG`). Its role is to map sparse raw control counts (`~94%` exact zeros) onto smooth, strictly positive baseline gene proportions $Q_0 > 0$ so that silent or sparsely detected genes retain non-zero support under multiplicative proportional fitting while preserving cell-to-cell co-expression heterogeneity.

## Architecture Breakdown

| Component | Configuration | Parameters |
|---|---|---:|
| Factorized encoder trunk | `14,000 → 256 → 1,024 → 512` (LayerNorm, SiLU, dropout `0.1`) | `4,375,040` (`4.38M`) |
| Posterior mean & log-variance heads | `512 → 1,024` (`768` sparse modules + `256` residual dims) | `1,050,624` (`1.05M`; `4.90M` encoder active at mean inference) |
| Sparse masked module decoder | `768 × 14,000` binary mask (`78` Reactome pathways + `690` MSigDB C3 TFT sets; `107,855` non-zero edges covering `9,002 / 14,000` genes, `64.3%`) | `107,855` |
| Compact residual decoder | `256 → 128 → 14,000` (LayerNorm, SiLU, dropout `0.1`) | `1,839,152` |
| Gene bias & NB inverse dispersions | `14,000` bias + `14,000` $\log \theta_g$ | `28,000` |
| **Total PertRake VAE** | | **`7,400,671` (`7.40M`)** |

## Training & 16-Model Bottleneck Ablation

- **Optimization**: AdamW (`peak LR = 0.01`, `weight decay = 1e-5`, 75-step linear warmup, cosine decay to `0.001`, batch size `2,560`, `50` epochs, bf16 autocast, gradient clip `5.0`, posterior Gaussian noise s.d. `0.05`, $\beta_{\text{path}} = 4 \times 10^{-4}$, $\beta_{\text{res}} = 2 \times 10^{-3}$ with 160-step warmup, $\lambda_{\text{res}} = 10^{-4}$, $\lambda_{\text{align}} = 100$).
- **Bottleneck ablation (Fig. 4d & Extended Data Fig. 5)**: Compared 3 PertRake VAE seeds (`7.40M`), 10 Maslov–Sneppen degree- and coverage-matched **Random VAE** checkpoints (`5` rewired masks × `2` seeds, `7.40M`), and 3 parameter-matched unmasked **Dense VAE** checkpoints (`celldrifting.vae.hardmask_model.UnmaskedDenseVAE`, `7,391,120` parameters, matched within `0.13%`). PertRake VAE outperforms Dense VAE across independent non-Reactome/non-C3 baseline and downstream metrics, while matching Random VAE closely, indicating that the sparse mask primarily provides structured bottleneck regularization.
- **Training & mask construction scripts**: `scripts/build_pertrake_mask.py` and `scripts/train_pertrake_vae.py`.

See [vae_ablation_table.md](vae_ablation_table.md) for earlier width/depth exploration records.
