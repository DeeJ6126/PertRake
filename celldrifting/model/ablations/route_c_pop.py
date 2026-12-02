"""[ABLATED / LEGACY v1] Unified population response with basal expression and molecular priors.

Superseded by the simplified Basal-Gated Population Anchor (StructuredPopResponseNet
with AsymmetricBasalGate on pure RDKit ecfp4_count); retained for v1 ablation and
legacy checkpoint loading.
"""

import torch
from torch import nn
from torch.nn import functional as F

from ...evaluation.protocol import N_PCA
from .. import LATENT_DIM, N_GENES, compute_effect_cp10k
from ..pop_head import AsymmetricBasalGate, _dose_mlp, _PopulationResponseBase


class UnifiedCellDriftingPopNet(_PopulationResponseBase):
    def __init__(self, view_dims, n_genes=N_GENES, latent_dim=LATENT_DIM, hidden_dim=512,
                 view_dim=256, main_rank=256, res_rank=128, cell_rank=64, drug_only_rank=64,
                 basal_rank=64, basal_cell_dim=128, basal_input_dropout=0.40, dropout=0.25,
                 feature_noise_std=0.05, view_dropout=0.10, interaction_dropout=0.35, pca_dim=N_PCA,
                 normalize_drug_views=True, use_cell_quantiles=True, use_basal_gating=True,
                 kernel_prior_path=None, *, views=None):
        super().__init__()
        if views is not None and list(views) != list(view_dims):
            raise ValueError('Configured views must match the population view dimensions')
        kernel_prior_path = str(kernel_prior_path) if kernel_prior_path is not None else None
        self.config = dict(view_dims=dict(view_dims), n_genes=n_genes, latent_dim=latent_dim,
                           hidden_dim=hidden_dim, view_dim=view_dim, main_rank=main_rank, res_rank=res_rank,
                           cell_rank=cell_rank, drug_only_rank=drug_only_rank, basal_rank=basal_rank,
                           basal_cell_dim=basal_cell_dim, basal_input_dropout=basal_input_dropout,
                           dropout=dropout, feature_noise_std=feature_noise_std, view_dropout=view_dropout,
                           interaction_dropout=interaction_dropout, pca_dim=pca_dim,
                           normalize_drug_views=normalize_drug_views, use_cell_quantiles=use_cell_quantiles,
                           use_basal_gating=use_basal_gating, kernel_prior_path=kernel_prior_path,
                           views=list(view_dims))
        self.use_cell_quantiles = use_cell_quantiles
        self.basal_cell_dim = basal_cell_dim
        cell_dim = (4 if use_cell_quantiles else 2) * latent_dim + pca_dim + max(basal_cell_dim, 0)
        if basal_cell_dim > 0:
            self.basal_cell_norm = nn.LayerNorm(n_genes)
            self.basal_cell_proj = nn.Sequential(nn.Dropout(basal_input_dropout), nn.Linear(n_genes, basal_cell_dim),
                                                 nn.SiLU(), nn.Dropout(dropout))
        self._init_neural_heads(view_dims, cell_dim, n_genes, latent_dim, hidden_dim, view_dim,
                                main_rank, res_rank, cell_rank, dropout, feature_noise_std, view_dropout,
                                normalize_drug_views, drug_only_rank, interaction_dropout)
        joint_dim = hidden_dim + 64
        self.basal_rank = basal_rank
        if basal_rank > 0:
            self.basal_prop_dir = nn.Linear(hidden_dim, basal_rank)
            self.basal_prop_gate = _dose_mlp(joint_dim, basal_rank, min(128, hidden_dim))
            self.W_basal_prop = nn.Parameter(torch.zeros(basal_rank, n_genes))
        self.has_kernel_prior = kernel_prior_path is not None
        if self.has_kernel_prior:
            self.cell_gain_proj = _dose_mlp(joint_dim, cell_rank, hidden_dim)
            self.W_cell_gain = nn.Parameter(torch.zeros(cell_rank, n_genes))
            self.cell_gain_z = _dose_mlp(joint_dim, latent_dim, hidden_dim)
            self.prior_scale_gene = nn.Linear(joint_dim + 1, 1)
            self.prior_scale_z = nn.Linear(joint_dim + 1, 1)
            for layer in (self.prior_scale_gene, self.prior_scale_z, self.cell_gain_z[-1]):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        self.basal_gate = AsymmetricBasalGate() if use_basal_gating else None

    def _encode_cell(self, dmso_z_mean, dmso_z_std, dmso_pca64, *, dmso_z_iqr=None, dmso_z_skew=None,
                     dmso_cp10k=None):
        features = [dmso_z_mean, dmso_z_std, dmso_pca64]
        if self.use_cell_quantiles:
            features.extend(torch.zeros_like(dmso_z_mean) if value is None else value
                            for value in (dmso_z_iqr, dmso_z_skew))
        if self.basal_cell_dim > 0:
            if dmso_cp10k is None:
                raise ValueError('Basal cell encoding requires dmso_cp10k')
            basal = self.basal_cell_norm(torch.log1p(dmso_cp10k.float().clamp_min(0.0)))
            features.append(self.basal_cell_proj(F.normalize(basal.float(), dim=-1, eps=1e-6)))
        return self.cell_encoder(torch.cat(features, dim=-1))

    def _response_context(self, dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats, dose_feats, dose_idx,
                          dmso_z_iqr, dmso_z_skew, dmso_cp10k, prior_sim):
        h_c, h_d, h_cd, weights = self._context(dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats,
                                                dmso_z_iqr=dmso_z_iqr, dmso_z_skew=dmso_z_skew,
                                                dmso_cp10k=dmso_cp10k)
        h_rho, joint, gate = self._dose_context(h_cd, dose_feats, dose_idx)
        joint_cell = torch.cat((h_c, h_rho), dim=-1)
        confidence = torch.cat((joint_cell, prior_sim[:, None]), dim=-1) if self.has_kernel_prior else None
        return h_d, h_cd, h_rho, joint, gate, joint_cell, confidence, weights

    def _fused_latent(self, h_cd, joint, dose_idx, gate, joint_cell, confidence, prior_z):
        delta_z = self._neural_delta_z(h_cd, joint, dose_idx, gate).float()
        if self.has_kernel_prior:
            gain = 1.0 + 0.5 * self.cell_gain_z(joint_cell).float().tanh()
            scale = F.softplus(self.prior_scale_z(confidence).float())
            delta_z = delta_z + scale * gain * prior_z.float()
        return delta_z

    def predict_latent(self, dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats, dose_feats, dose_idx,
                       *, dmso_z_iqr=None, dmso_z_skew=None, dmso_cp10k=None, prior_gene=None,
                       prior_z=None, prior_sim=None):
        _, h_cd, _, joint, gate, joint_cell, confidence, _ = self._response_context(
            dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats, dose_feats, dose_idx,
            dmso_z_iqr, dmso_z_skew, dmso_cp10k, prior_sim)
        return self._fused_latent(h_cd, joint, dose_idx, gate, joint_cell, confidence, prior_z)

    def forward(self, dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats, dose_feats, dose_idx, dmso_cp10k,
                *, dmso_z_iqr=None, dmso_z_skew=None, prior_gene=None, prior_z=None, prior_sim=None):
        h_d, h_cd, h_rho, joint, gate, joint_cell, confidence, weights = self._response_context(
            dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats, dose_feats, dose_idx,
            dmso_z_iqr, dmso_z_skew, dmso_cp10k, prior_sim)
        delta = self._neural_delta(h_d, h_cd, h_rho, joint, dose_idx, gate, joint_cell)
        if self.basal_rank > 0:
            b = torch.log1p(dmso_cp10k.float().clamp_min(0.0))
            gate_b = self.basal_prop_gate(torch.cat((h_d, h_rho), dim=-1)).sigmoid()
            prop = ((gate_b * self.basal_prop_dir(h_d)) @ self.W_basal_prop).float()
            delta = delta + prop * (b / (1.0 + b))
        if self.has_kernel_prior:
            gain = 1.0 + 0.5 * (self.cell_gain_proj(joint_cell) @ self.W_cell_gain).float().tanh()
            scale = F.softplus(self.prior_scale_gene(confidence).float())
            delta = delta + scale * gain * prior_gene.float()
        if self.basal_gate is not None:
            delta = self.basal_gate(delta, dmso_cp10k)
        delta_z = self._fused_latent(h_cd, joint, dose_idx, gate, joint_cell, confidence, prior_z)
        return dict(delta_log1p=delta, pred_cp10k=compute_effect_cp10k(dmso_cp10k, delta),
                    delta_z=delta_z, view_weights=weights, dose_gate=gate)
