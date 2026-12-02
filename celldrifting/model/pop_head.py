"""Active core: Basal-Gated Structured Population Anchor (pure RDKit ECFP4-count).

Note: ``StructuredPopResponseNet`` retains a training-time auxiliary ``delta_z``
head (unused at inference in the frozen simplified Option 0 architecture) so the
13.35M inference-active gene anchor matches the audited training objective.
Superseded Route B / Route C variants are isolated in ``celldrifting.model.ablations``.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from ..data.drug_features import MODELS, RDKIT_VIEWS, load_drug_feature_views
from ..evaluation.protocol import DOSES, N_PCA
from . import LATENT_DIM, N_GENES, compute_effect_cp10k, encode_dose_features

SIMPLIFIED_VIEWS = ('ecfp4_count',)
DEFAULT_VIEWS = SIMPLIFIED_VIEWS
RDKIT_ALL_VIEWS = RDKIT_VIEWS
ALL_PURE_VIEWS = RDKIT_VIEWS + tuple(MODELS)
FROZEN_SIMPLIFIED_MODEL_CONFIG = dict(
    normalize_drug_views=True,
    drug_only_rank=64,
    interaction_dropout=0.35,
    use_basal_gating=True,
)


class ResidualMLP(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(),
                                 nn.Dropout(dropout), nn.Linear(dim, dim))

    def forward(self, x):
        return x + self.net(x)


class DrugViewEncoder(nn.Module):
    """Fuse named, independently normalized molecular structure views."""

    def __init__(self, view_dims, view_dim, hidden_dim, dropout, feature_noise_std, view_dropout,
                 normalize_views=False):
        super().__init__()
        if not view_dims or min(view_dims.values()) < 1:
            raise ValueError('Supply at least one nonempty drug feature view')
        self.feature_noise_std = feature_noise_std
        self.view_dropout = view_dropout
        self.normalize_views = normalize_views
        self.proj = nn.ModuleDict({
            name: nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, view_dim), nn.SiLU(), nn.Dropout(dropout))
            for name, dim in view_dims.items()
        })
        self.view_logits = nn.Linear(view_dim, 1)
        self.fuse = nn.Sequential(nn.Linear(view_dim, hidden_dim), ResidualMLP(hidden_dim, dropout))

    def forward(self, features):
        views = []
        for name, project in self.proj.items():
            x = features[name]
            if self.training and self.feature_noise_std:
                x = x + self.feature_noise_std * torch.randn_like(x)
            if self.normalize_views:
                x = F.normalize(x, dim=-1, eps=1e-6)
            views.append(project(x))
        views = torch.stack(views, dim=-2)
        logits = self.view_logits(views).squeeze(-1)
        if self.training and self.view_dropout:
            draws = torch.rand(logits.shape, device=logits.device)
            active = draws >= self.view_dropout
            active.scatter_(-1, draws.argmax(dim=-1, keepdim=True), True)
            logits = logits.masked_fill(~active, -torch.inf)
        weights = logits.float().softmax(dim=-1)
        return self.fuse((views * weights.to(views.dtype).unsqueeze(-1)).sum(dim=-2)), weights


def _dose_mlp(input_dim, output_dim, hidden_dim):
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, output_dim))


def _monotonic_gate(raw):
    a0, d1, d2 = raw.chunk(3, dim=-1)
    s1 = a0 + F.softplus(d1)
    return torch.stack((a0, s1, s1 + F.softplus(d2)), dim=1).sigmoid()


class AsymmetricBasalGate(nn.Module):
    """Modulate positive and negative effects independently by basal expression."""

    def __init__(self):
        super().__init__()
        initial_c = math.log(math.expm1(0.15))
        self.raw_c_neg = nn.Parameter(torch.tensor(initial_c, dtype=torch.float32))
        self.raw_c_pos = nn.Parameter(torch.tensor(initial_c, dtype=torch.float32))
        self.raw_s0 = nn.Parameter(torch.tensor(math.log(0.25 / 0.75), dtype=torch.float32))

    def forward(self, delta_raw, dmso_cp10k):
        b = torch.log1p(dmso_cp10k.float().clamp_min(0.0))
        g_neg = b / (b + F.softplus(self.raw_c_neg).clamp_min(1e-4))
        s0 = self.raw_s0.sigmoid()
        g_pos = s0 + (1.0 - s0) * (b / (b + F.softplus(self.raw_c_pos).clamp_min(1e-4)))
        delta = delta_raw.float()
        return torch.where(delta >= 0, g_pos, g_neg) * delta


class _PopulationResponseBase(nn.Module):
    def _encode_cell(self, dmso_z_mean, dmso_z_std, dmso_pca64):
        return self.cell_encoder(torch.cat((dmso_z_mean, dmso_z_std, dmso_pca64), dim=-1))

    def _context(self, dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats, **cell_inputs):
        h_c = self._encode_cell(dmso_z_mean, dmso_z_std, dmso_pca64, **cell_inputs)
        h_d, weights = self.drug_encoder(drug_feats)
        inter = self.inter_drop(self.interaction(torch.cat((h_c, h_d, h_c * h_d), dim=-1)))
        return h_c, h_d, h_c + h_d + inter, weights

    def _dose_context(self, h_cd, dose_feats, dose_idx):
        h_rho = self.dose_encoder(dose_feats)
        joint = torch.cat((h_cd, h_rho), dim=-1)
        all_gates = _monotonic_gate(self.gate_net(h_cd).float())
        monotonic = all_gates[torch.arange(len(h_cd), device=h_cd.device), dose_idx]
        return h_rho, joint, monotonic + 0.15 * self.biphasic_net(joint).float().tanh()

    def monotonic_dose_gates(self, dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats, **cell_inputs):
        """Sensitivity for all three doses, with shape (batch, dose, program)."""
        _, _, h_cd, _ = self._context(dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats, **cell_inputs)
        return _monotonic_gate(self.gate_net(h_cd).float())

    def _init_neural_heads(self, view_dims, cell_dim, n_genes, latent_dim, hidden_dim, view_dim,
                           main_rank, res_rank, cell_rank, dropout, feature_noise_std, view_dropout,
                           normalize_drug_views, drug_only_rank, interaction_dropout):
        self.cell_encoder = nn.Sequential(nn.LayerNorm(cell_dim), nn.Linear(cell_dim, hidden_dim),
                                          nn.SiLU(), nn.Dropout(dropout), ResidualMLP(hidden_dim, dropout))
        self.drug_encoder = DrugViewEncoder(view_dims, view_dim, hidden_dim, dropout,
                                            feature_noise_std, view_dropout, normalize_views=normalize_drug_views)
        self.dose_encoder = _dose_mlp(4, 64, 64)
        self.interaction = nn.Sequential(nn.Linear(3 * hidden_dim, hidden_dim), nn.SiLU(),
                                         ResidualMLP(hidden_dim, dropout), nn.LayerNorm(hidden_dim))
        self.inter_drop = nn.Dropout(interaction_dropout)
        joint_dim = hidden_dim + 64
        self.dose_global_bias = nn.Parameter(torch.zeros(len(DOSES), n_genes))
        self.cell_dose_bg = _dose_mlp(joint_dim, cell_rank, hidden_dim)
        self.W_cell_gene = nn.Parameter(torch.empty(cell_rank, n_genes))
        self.u_dir = nn.Linear(hidden_dim, main_rank)
        self.W_main = nn.Parameter(torch.empty(main_rank, n_genes))
        self.gate_net = _dose_mlp(hidden_dim, 3 * main_rank, hidden_dim)
        self.biphasic_net = _dose_mlp(joint_dim, main_rank, hidden_dim)
        self.r_dose = _dose_mlp(joint_dim, res_rank, hidden_dim)
        self.W_res_gene = nn.Parameter(torch.zeros(res_rank, n_genes))

        self.latent_bias = nn.Parameter(torch.zeros(len(DOSES), latent_dim))
        self.latent_direction = nn.Linear(hidden_dim, latent_dim)
        self.latent_gate_logits = nn.Parameter(torch.zeros(main_rank, latent_dim))
        self.latent_residual = _dose_mlp(joint_dim, latent_dim, hidden_dim)
        with torch.no_grad():
            coords = torch.arange(latent_dim)
            self.latent_gate_logits[coords % main_rank, coords] = 3.0
        nn.init.normal_(self.W_main, std=0.1 / math.sqrt(main_rank))
        nn.init.normal_(self.W_cell_gene, std=1.0 / math.sqrt(cell_rank))
        for head in (self.cell_dose_bg, self.biphasic_net, self.latent_residual):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.drug_only_rank = drug_only_rank
        if drug_only_rank > 0:
            self.drug_only_dir = nn.Linear(hidden_dim, drug_only_rank)
            self.drug_only_gate = _dose_mlp(joint_dim, drug_only_rank, min(128, hidden_dim))
            self.W_drug_only = nn.Parameter(torch.zeros(drug_only_rank, n_genes))

    def _neural_delta_z(self, h_cd, joint, dose_idx, gate):
        g_z = gate @ self.latent_gate_logits.softmax(dim=0)
        return self.latent_bias[dose_idx] + g_z * self.latent_direction(h_cd) + self.latent_residual(joint)


    def _neural_delta(self, h_d, h_cd, h_rho, joint, dose_idx, gate, cell_dose):
        cell = self.cell_dose_bg(cell_dose) @ self.W_cell_gene
        main = (gate * self.u_dir(h_cd)) @ self.W_main
        residual = self.r_dose(joint) @ self.W_res_gene
        delta = self.dose_global_bias[dose_idx] + cell.float() + main.float() + residual.float()
        if self.drug_only_rank > 0:
            drug_gate = self.drug_only_gate(torch.cat((h_d, h_rho), dim=-1)).sigmoid()
            delta = delta + ((drug_gate * self.drug_only_dir(h_d)) @ self.W_drug_only).float()
        return delta


class StructuredPopResponseNet(_PopulationResponseBase):
    """Predict gene and pert-standardized latent shifts from pool summaries."""

    def __init__(self, view_dims, n_genes=N_GENES, latent_dim=LATENT_DIM, hidden_dim=512,
                 view_dim=256, main_rank=256, res_rank=128, cell_rank=64, dropout=0.25,
                 feature_noise_std=0.05, view_dropout=0.10, pca_dim=N_PCA, *,
                 normalize_drug_views=False, drug_only_rank=0, interaction_dropout=0.0, use_basal_gating=False):
        super().__init__()
        self.config = dict(view_dims=dict(view_dims), n_genes=n_genes, latent_dim=latent_dim,
                           hidden_dim=hidden_dim, view_dim=view_dim, main_rank=main_rank,
                           res_rank=res_rank, cell_rank=cell_rank, dropout=dropout,
                           feature_noise_std=feature_noise_std, view_dropout=view_dropout, pca_dim=pca_dim,
                           normalize_drug_views=normalize_drug_views, drug_only_rank=drug_only_rank,
                           interaction_dropout=interaction_dropout)
        self._init_neural_heads(view_dims, 2 * latent_dim + pca_dim, n_genes, latent_dim, hidden_dim,
                                view_dim, main_rank, res_rank, cell_rank, dropout, feature_noise_std,
                                view_dropout, normalize_drug_views, drug_only_rank, interaction_dropout)
        self.basal_gate = AsymmetricBasalGate() if use_basal_gating else None
        if use_basal_gating:
            self.config['use_basal_gating'] = use_basal_gating

    def predict_latent(self, dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats, dose_feats, dose_idx):
        """Compute the anchor shift without allocating any gene-head outputs."""
        _, _, h_cd, _ = self._context(dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats)
        _, joint, gate = self._dose_context(h_cd, dose_feats, dose_idx)
        return self._neural_delta_z(h_cd, joint, dose_idx, gate)

    def predict_mean(self, dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats, dose_feats, dose_idx, dmso_cp10k):
        """Predict perturbed CP10K population mean without invoking the auxiliary delta_z head."""
        h_c, h_d, h_cd, _ = self._context(dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats)
        h_rho, joint, gate = self._dose_context(h_cd, dose_feats, dose_idx)
        cell_dose = torch.cat((h_c, h_rho), dim=-1)
        delta = self._neural_delta(h_d, h_cd, h_rho, joint, dose_idx, gate, cell_dose)
        if self.basal_gate is not None:
            delta = self.basal_gate(delta, dmso_cp10k)
        return compute_effect_cp10k(dmso_cp10k, delta)

    def forward(self, dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats, dose_feats, dose_idx, dmso_cp10k):
        h_c, h_d, h_cd, weights = self._context(dmso_z_mean, dmso_z_std, dmso_pca64, drug_feats)
        h_rho, joint, gate = self._dose_context(h_cd, dose_feats, dose_idx)
        cell_dose = torch.cat((h_c, h_rho), dim=-1)
        delta = self._neural_delta(h_d, h_cd, h_rho, joint, dose_idx, gate, cell_dose)
        if self.basal_gate is not None:
            delta = self.basal_gate(delta, dmso_cp10k)
        return dict(delta_log1p=delta, pred_cp10k=compute_effect_cp10k(dmso_cp10k, delta),
                    delta_z=self._neural_delta_z(h_cd, joint, dose_idx, gate), view_weights=weights, dose_gate=gate)


class _PopulationInputs:
    """Gather population inputs by explicit pool and molecular-axis keys."""

    def __init__(self, directory, views, device, *, kernel_prior_path=None, include_quantiles=False,
                 include_basal_in_latent=False):
        self.include_quantiles = bool(include_quantiles)
        self.include_basal_in_latent = bool(include_basal_in_latent)
        views = (views,) if isinstance(views, str) else tuple(views)
        matrices, _, lookup = load_drug_feature_views(directory / 'drug_features', views=views)
        self.views = {name: torch.as_tensor(x, device=device) for name, x in matrices.items()}
        self.view_dims = {name: x.shape[1] for name, x in self.views.items()}
        self.lookup = pd.Index(sorted(lookup, key=lookup.__getitem__))
        summaries = directory / 'summaries'
        self.has_kernel_prior = kernel_prior_path is not None
        if self.has_kernel_prior:
            resolved_prior = Path(kernel_prior_path)
            if not resolved_prior.exists():
                basename = str(kernel_prior_path).replace('\\', '/').rsplit('/', 1)[-1]
                for candidate in (directory / kernel_prior_path, summaries / basename):
                    if candidate.exists():
                        resolved_prior = candidate
                        break
            with np.load(resolved_prior) as archive:
                if not np.array_equal(archive['drug_labels'], self.lookup.to_numpy()):
                    raise ValueError('Kernel prior drug labels differ from the frozen drug axis')
                self.prior = {key: torch.as_tensor(archive[key], dtype=torch.float32, device=device)
                              for key in ('gene_prior_full', 'z_prior_full', 'sim_full',
                                          'gene_prior_lopo', 'z_prior_lopo', 'sim_lopo')}
        with np.load(summaries / 'latent_summaries.npz') as archive:
            self.pool_ids = pd.Index(archive['dmso_pool_ids'])
            self.pool = {name: torch.as_tensor(archive[name], dtype=torch.float32, device=device) for name in
                         ('dmso_z_mean', 'dmso_z_std', 'dmso_in_pert_z_mean')}
            mean = self.pool['dmso_z_mean']
            if 'dmso_z_q25' in archive and 'dmso_z_q75' in archive:
                q25, q75 = (torch.as_tensor(archive[key], device=device, dtype=mean.dtype)
                            for key in ('dmso_z_q25', 'dmso_z_q75'))
                self.pool.update(dmso_z_iqr=q75 - q25, dmso_z_skew=0.5 * (q75 + q25) - mean)
            elif self.include_quantiles:
                self.pool.update(dmso_z_iqr=torch.zeros_like(mean), dmso_z_skew=torch.zeros_like(mean))
        for name, file in (('dmso_cp10k', 'dmso_gene_means.npy'), ('dmso_pca64', 'dmso_pca64.npy')):
            self.pool[name] = torch.as_tensor(np.load(summaries / file), dtype=torch.float32, device=device)
        self.device = device

    def bind(self, conditions):
        return _PopulationRows(self, conditions)


class _PopulationRows:
    def __init__(self, data, conditions):
        self.data = data
        # Gene and PCA arrays are indexed by pool ID. Latent rows have their own explicit ID axis.
        self.pool_ids = conditions.dmso_pool_id.to_numpy()
        pools = data.pool_ids.get_indexer(self.pool_ids)
        drugs = data.lookup.get_indexer(conditions.drug)
        if (pools < 0).any() or (drugs < 0).any():
            raise ValueError('Condition refers to an unknown DMSO pool or drug label')
        self.pools = torch.as_tensor(pools, device=data.device)
        self.gene_pools = torch.as_tensor(self.pool_ids, dtype=torch.long, device=data.device)
        self.drugs = torch.as_tensor(drugs, device=data.device)
        dose, idx = encode_dose_features(conditions.dose.to_numpy())
        self.dose, self.dose_idx = dose.to(data.device), idx.to(data.device)

    def drugs_at(self, rows):
        return {name: values[self.drugs[rows]] for name, values in self.data.views.items()}

    def pert_baseline(self, rows):
        return self.data.pool['dmso_in_pert_z_mean'][self.pools[rows]]

    def batch(self, rows, *, latent_only=False, lopo_mask=None):
        names = ('dmso_z_mean', 'dmso_z_std')
        if self.data.include_quantiles:
            names += ('dmso_z_iqr', 'dmso_z_skew')
        result = {name: self.data.pool[name][self.pools[rows]] for name in names}
        gene_pools = self.gene_pools[rows]
        result.update(dmso_pca64=self.data.pool['dmso_pca64'][gene_pools], drug_feats=self.drugs_at(rows),
                      dose_feats=self.dose[rows], dose_idx=self.dose_idx[rows])
        if not latent_only or self.data.include_basal_in_latent:
            result['dmso_cp10k'] = self.data.pool['dmso_cp10k'][gene_pools]
        if self.data.has_kernel_prior:
            drugs, doses = self.drugs[rows], result['dose_idx']
            mask = (torch.as_tensor(lopo_mask, dtype=torch.bool, device=self.data.device)
                    if lopo_mask is not None else None)
            for name, key in (('prior_gene', 'gene_prior'), ('prior_z', 'z_prior'), ('prior_sim', 'sim')):
                full = self.data.prior[key + '_full']
                index = drugs if full.ndim == 1 else (drugs, doses)
                values = full[index]
                if mask is not None:
                    chosen = mask if values.ndim == 1 else mask[:, None]
                    values = torch.where(chosen, self.data.prior[key + '_lopo'][index], values)
                result[name] = values
        return result


def population_input_kwargs(model):
    config = model.config
    return dict(views=config['view_dims'], kernel_prior_path=config.get('kernel_prior_path'),
                include_quantiles=bool(config.get('use_cell_quantiles', False)),
                include_basal_in_latent=config.get('basal_cell_dim', 0) > 0)


def _load_population(path, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model_class = StructuredPopResponseNet
    model_type = state.get('model_type', 'route_a')
    if model_type == 'route_b':
        from .ablations.route_b_pop import KernelHybridPopNet

        model_class = KernelHybridPopNet
    elif model_type == 'route_c':
        from .ablations.route_c_pop import UnifiedCellDriftingPopNet

        model_class = UnifiedCellDriftingPopNet
    model = model_class(**state['config']).to(device)
    model.load_state_dict(state['model'])
    return model.eval().requires_grad_(False)
