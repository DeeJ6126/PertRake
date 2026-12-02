"""[ABLATED / EXPERIMENTAL] Lightweight Pathway-FiLM latent modulator (Route B probe B1a/B1b).

Evaluated as a 2.36M replacement for Stage 2 Drifting (8.13M). Although B1a outperformed
Drifting across all 4 tasks on validation and test_locked (63.408 +/- 0.090 vs 63.378 +/- 0.088),
its net gain over the zero-parameter Option 0 baseline (63.371 +/- 0.090) was +0.037 overall
with <= 1e-5 difference on all 7 mean metrics (SWD -0.46% to -1.89%), and it was retired by
Occam's Razor. Retained here solely for ablation reproducibility.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .. import LATENT_DIM
from ..pop_head import DrugViewEncoder


class PathwayFiLMModulator(nn.Module):
    """Per-pathway diagonal FiLM (+ optional low-rank state-gated interaction) in VAE latent space."""

    def __init__(self, view_dims, latent_dim=LATENT_DIM, hidden_dim=384, drug_dim=64,
                 drug_view_dim=32, dropout=0.1, state_rank=0, jitter_std=0.0,
                 source_mode='dmso_transport'):
        super().__init__()
        if source_mode != 'dmso_transport':
            raise ValueError(f'PathwayFiLMModulator only supports source_mode="dmso_transport", got {source_mode!r}')
        self.source_mode = source_mode
        self.jitter_std = jitter_std
        self.state_rank = state_rank
        self.config = dict(view_dims=dict(view_dims), latent_dim=latent_dim, hidden_dim=hidden_dim,
                           drug_dim=drug_dim, drug_view_dim=drug_view_dim, dropout=dropout,
                           state_rank=state_rank, source_mode=source_mode, jitter_std=jitter_std)
        self.drug_encoder = DrugViewEncoder(view_dims, drug_view_dim, drug_dim, dropout, 0.05, 0.10)
        in_dim = latent_dim * 3 + drug_dim + 4
        self.cond_mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.film_head = nn.Linear(hidden_dim, 2 * latent_dim)
        nn.init.zeros_(self.film_head.weight)
        nn.init.zeros_(self.film_head.bias)

        if state_rank > 0:
            self.state_in = nn.Linear(latent_dim, state_rank)
            self.state_cond = nn.Linear(hidden_dim, 2 * state_rank)
            self.state_out = nn.Linear(state_rank, latent_dim)
            nn.init.zeros_(self.state_out.weight)
            nn.init.zeros_(self.state_out.bias)

    def forward(self, x0, controls, drug_feats, dose_feats, anchor_z, group=None):
        drug = self.drug_encoder(drug_feats)[0] if isinstance(drug_feats, dict) else drug_feats
        ctrl_mean = controls.float().mean(dim=1)
        ctrl_std = controls.float().var(dim=1, unbiased=False).add(1e-6).sqrt()
        cond = self.cond_mlp(torch.cat((anchor_z.float(), ctrl_mean, ctrl_std, drug.float(), dose_feats.float()), dim=-1))
        gamma, beta = self.film_head(cond).chunk(2, dim=-1)
        scale = torch.exp(0.7 * torch.tanh(gamma))

        z_c = x0.float() - anchor_z[:, None].float()
        out = anchor_z[:, None].float() + beta[:, None] + scale[:, None] * z_c
        if self.state_rank > 0:
            sg, sb = self.state_cond(cond).chunk(2, dim=-1)
            h = F.silu((1.0 + 0.5 * torch.tanh(sg[:, None])) * self.state_in(z_c) + sb[:, None])
            out = out + self.state_out(h)
        return out
