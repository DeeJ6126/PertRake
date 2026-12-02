"""[ABLATED / LEGACY v1] Single-step Drifting around a frozen population latent anchor.

Retired from the frozen simplified architecture (3-seed test_locked delta vs Option 0:
+0.007 overall; 7/8 mean metrics identical to 5 decimals; 8.13M parameters). Retained
solely for Fig. 4 ablation reproducibility and loading legacy v1 checkpoints.
"""

import math

import torch
from torch import nn

from .. import LATENT_DIM
from ..pop_head import DrugViewEncoder

TEMPERATURES = (0.02, 0.05, 0.2)
TRANSPORT_TEMPERATURES = (0.1, 0.3, 0.8)


class _AdaLNBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(2 * width, width))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 3 * width))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, h, condition):
        params = self.modulation(condition)
        if h.ndim == 3:
            params = params.unsqueeze(-2)
        shift, scale, gate = params.chunk(3, dim=-1)
        return h + gate * self.mlp((1 + scale) * self.norm(h) + shift)


class AnchoredDriftingNet(nn.Module):
    """Transform a latent source cloud conditioned on a matched DMSO point set."""

    def __init__(self, view_dims=None, latent_dim=LATENT_DIM, hidden_dim=512, attention_dim=256,
                 drug_dim=64, drug_view_dim=32, depth=3, dropout=0.1,
                 source_mode='noise', jitter_std=0.02):
        super().__init__()
        if source_mode not in ('noise', 'dmso_transport'):
            raise ValueError(f'Unknown Drifting source mode {source_mode!r}')
        self.source_mode, self.jitter_std = source_mode, jitter_std
        self.config = dict(view_dims=dict(view_dims or {}), latent_dim=latent_dim, hidden_dim=hidden_dim,
                           attention_dim=attention_dim, drug_dim=drug_dim, drug_view_dim=drug_view_dim,
                           depth=depth, dropout=dropout, source_mode=source_mode, jitter_std=jitter_std)
        self.drug_encoder = (DrugViewEncoder(view_dims, drug_view_dim, drug_dim, dropout, 0.05, 0.10)
                             if view_dims else None)
        self.cond = nn.Sequential(nn.LayerNorm(latent_dim + drug_dim + 4),
                                  nn.Linear(latent_dim + drug_dim + 4, hidden_dim))
        self.source = nn.Linear(latent_dim, hidden_dim)
        self.before = _AdaLNBlock(hidden_dim, dropout)
        self.after = nn.ModuleList(_AdaLNBlock(hidden_dim, dropout) for _ in range(depth - 1))
        self.points = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, attention_dim))
        self.query = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, attention_dim))
        self.attention = nn.MultiheadAttention(attention_dim, 4, dropout=dropout, batch_first=True)
        self.merge = nn.Linear(attention_dim, hidden_dim)
        self.residual_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, latent_dim))
        nn.init.normal_(self.residual_head[-1].weight, std=1e-3 / math.sqrt(hidden_dim))
        nn.init.zeros_(self.residual_head[-1].bias)

    def forward(self, x0, controls, drug_feats, dose_feats, anchor_z, group=None):
        """Accept flat cells with group IDs, or (groups, cells, latent) noise.

        For grouped noise, features, doses and anchors each have one row per
        group. Cross-attention shares the projected point set across queries.
        """
        drug = self.drug_encoder(drug_feats)[0] if isinstance(drug_feats, dict) else drug_feats
        condition = self.cond(torch.cat((anchor_z, drug, dose_feats), dim=-1))
        h = self.before(self.source(x0), condition)
        points = self.points(controls)
        query = self.query(h)
        if x0.ndim == 2:
            points = points[group]
            attended = self.attention(query[:, None], points, points, need_weights=False)[0][:, 0]
        else:
            attended = self.attention(query, points, points, need_weights=False)[0]
            anchor_z = anchor_z[:, None]
        h = h + self.merge(attended)
        for block in self.after:
            h = block(h, condition)
        base = x0.float() if self.source_mode == 'dmso_transport' else anchor_z
        return base + self.residual_head(h).float()


@torch.no_grad()
def multi_temp_drift(estimate, real, temperatures=TEMPERATURES):
    """Condition-wise Algorithm 2 with RMS distance and self-repulsion masking."""
    if estimate.dtype in (torch.float16, torch.bfloat16):
        estimate = estimate.float()
    real = real.to(estimate)
    if estimate.shape[-2] == 1:
        return torch.zeros_like(estimate)
    with torch.autocast(estimate.device.type, enabled=False):
        normalizer = math.sqrt(estimate.shape[-1])
        pos = torch.cdist(estimate, real) / normalizer
        neg = torch.cdist(estimate, estimate) / normalizer
        mask = torch.eye(estimate.shape[-2], device=estimate.device, dtype=torch.bool)
        distances = torch.cat((pos, neg.masked_fill(mask, torch.inf)), dim=-1)
        field = torch.zeros_like(estimate)
        for temperature in temperatures:
            logits = -distances / temperature
            affinity = ((logits.log_softmax(-1) + logits.log_softmax(-2)) * 0.5).exp()
            a_pos, a_neg = affinity.split((pos.shape[-1], neg.shape[-1]), dim=-1)
            field += (a_pos * a_neg.sum(-1, keepdim=True)) @ real
            field -= (a_neg * a_pos.sum(-1, keepdim=True)) @ estimate
    return field / len(temperatures)
