"""[ABLATED / LEGACY v1] Cell-state modulation of a molecular kernel prior with a neural residual.

Superseded by the simplified Basal-Gated Population Anchor (StructuredPopResponseNet
with AsymmetricBasalGate on pure RDKit ecfp4_count); retained for ablation & checkpoint loading.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ...evaluation.protocol import N_PCA
from .. import LATENT_DIM, N_GENES, compute_effect_cp10k
from ..pop_head import DrugViewEncoder, ResidualMLP, _dose_mlp, _PopulationResponseBase


class KernelHybridPopNet(_PopulationResponseBase):
    def __init__(self, view_dims, n_genes=N_GENES, latent_dim=LATENT_DIM, hidden_dim=512,
                 view_dim=256, main_rank=128, res_rank=64, cell_rank=64, dropout=0.25,
                 feature_noise_std=0.05, view_dropout=0.10, interaction_dropout=0.35, pca_dim=N_PCA,
                 normalize_drug_views=True, kernel_prior_path=None, *, views=None):
        super().__init__()
        if views is not None and list(view_dims) != list(views):
            raise ValueError('Configured views must match the population view dimensions')
        self.kernel_prior_path = str(kernel_prior_path) if kernel_prior_path is not None else None
        self.config = dict(view_dims=dict(view_dims), views=list(view_dims), n_genes=n_genes,
                           latent_dim=latent_dim, hidden_dim=hidden_dim, view_dim=view_dim,
                           main_rank=main_rank, res_rank=res_rank, cell_rank=cell_rank, dropout=dropout,
                           feature_noise_std=feature_noise_std, view_dropout=view_dropout,
                           interaction_dropout=interaction_dropout, pca_dim=pca_dim,
                           normalize_drug_views=normalize_drug_views, kernel_prior_path=self.kernel_prior_path)
        cell_dim = 2 * latent_dim + pca_dim
        self.cell_encoder = nn.Sequential(nn.LayerNorm(cell_dim), nn.Linear(cell_dim, hidden_dim),
                                          nn.SiLU(), nn.Dropout(dropout), ResidualMLP(hidden_dim, dropout))
        self.drug_encoder = DrugViewEncoder(view_dims, view_dim, hidden_dim, dropout,
                                            feature_noise_std, view_dropout, normalize_views=normalize_drug_views)
        self.dose_encoder = _dose_mlp(4, 64, 64)
        self.interaction = nn.Sequential(nn.Linear(3 * hidden_dim, hidden_dim), nn.SiLU(),
                                         ResidualMLP(hidden_dim, dropout), nn.LayerNorm(hidden_dim))
        self.inter_drop = nn.Dropout(interaction_dropout)
        joint_dim = hidden_dim + 64
        self.cell_gain_proj = _dose_mlp(joint_dim, cell_rank, hidden_dim)
        self.W_cell_gain = nn.Parameter(torch.zeros(cell_rank, n_genes))
        self.cell_gain_z = _dose_mlp(joint_dim, latent_dim, hidden_dim)
        self.prior_scale_gene = nn.Linear(joint_dim + 1, 1)
        self.prior_scale_z = nn.Linear(joint_dim + 1, 1)
        self.cell_dose_bg = _dose_mlp(joint_dim, cell_rank, hidden_dim)
        self.W_cell_gene = nn.Parameter(torch.empty(cell_rank, n_genes))
        self.u_dir = nn.Linear(hidden_dim, main_rank)
        self.W_main = nn.Parameter(torch.empty(main_rank, n_genes))
        self.gate_net = _dose_mlp(hidden_dim, 3 * main_rank, hidden_dim)
        self.biphasic_net = _dose_mlp(joint_dim, main_rank, hidden_dim)
        self.res_gate_net = _dose_mlp(65, 1, min(128, hidden_dim))
        self.r_dose = _dose_mlp(joint_dim, res_rank, hidden_dim)
        self.W_res_gene = nn.Parameter(torch.zeros(res_rank, n_genes))
        self.latent_direction = nn.Linear(hidden_dim, latent_dim)
        self.latent_gate_logits = nn.Parameter(torch.zeros(main_rank, latent_dim))
        self.latent_residual = _dose_mlp(joint_dim, latent_dim, hidden_dim)
        with torch.no_grad():
            coords = torch.arange(latent_dim)
            self.latent_gate_logits[coords % main_rank, coords] = 3.0
        # Small initial residuals train the confidence gate from the first update.
        nn.init.normal_(self.W_main, std=1e-3 / math.sqrt(main_rank))
        nn.init.normal_(self.latent_direction.weight, std=1e-3 / math.sqrt(hidden_dim))
        nn.init.zeros_(self.latent_direction.bias)
        nn.init.normal_(self.W_cell_gene, std=1.0 / math.sqrt(cell_rank))
        for layer in (self.prior_scale_gene, self.prior_scale_z, self.cell_gain_z[-1],
                      self.cell_dose_bg[-1], self.biphasic_net[-1], self.latent_residual[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def _prior_context(self, h_c, h_rho, prior_sim):
        cell_dose = torch.cat((h_c, h_rho), dim=-1)
        sim = prior_sim[:, None]
        confidence = torch.cat((cell_dose, sim), dim=-1)
        res_gate = self.res_gate_net(torch.cat((h_rho, sim), dim=-1)).float().sigmoid()
        return cell_dose, confidence, res_gate

    def _delta_z(self, h_cd, joint, gate, cell_dose, confidence, res_gate, prior_z):
        gain = 1.0 + 0.5 * self.cell_gain_z(cell_dose).float().tanh()
        scale = F.softplus(self.prior_scale_z(confidence).float() + 0.5413)
        latent_gate = gate @ self.latent_gate_logits.softmax(dim=0)
        residual = self.latent_direction(h_cd) * latent_gate + self.latent_residual(joint)
        return scale * gain * prior_z + res_gate * residual.float()

    def predict_latent(self, dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats, dose_feats, dose_idx,
                       *, prior_gene=None, prior_z, prior_sim):
        h_c, _, h_cd, _ = self._context(dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats)
        h_rho, joint, gate = self._dose_context(h_cd, dose_feats, dose_idx)
        cell_dose, confidence, res_gate = self._prior_context(h_c, h_rho, prior_sim)
        return self._delta_z(h_cd, joint, gate, cell_dose, confidence, res_gate, prior_z)

    def forward(self, dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats, dose_feats, dose_idx, dmso_cp10k,
                *, prior_gene, prior_z, prior_sim):
        h_c, _, h_cd, weights = self._context(dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats)
        h_rho, joint, gate = self._dose_context(h_cd, dose_feats, dose_idx)
        cell_dose, confidence, res_gate = self._prior_context(h_c, h_rho, prior_sim)

        gain = 1.0 + 0.5 * (self.cell_gain_proj(cell_dose) @ self.W_cell_gain).float().tanh()
        scale = F.softplus(self.prior_scale_gene(confidence).float() + 0.5413)
        cell_bg = self.cell_dose_bg(cell_dose) @ self.W_cell_gene
        main = (gate * self.u_dir(h_cd)) @ self.W_main
        residual = self.r_dose(joint) @ self.W_res_gene
        delta = scale * gain * prior_gene + cell_bg.float() + res_gate * (main.float() + residual.float())
        return dict(delta_log1p=delta, pred_cp10k=compute_effect_cp10k(dmso_cp10k, delta),
                    delta_z=self._delta_z(h_cd, joint, gate, cell_dose, confidence, res_gate, prior_z),
                    view_weights=weights, dose_gate=gate)
