"""Upstream chemCPA ComPert trainer & official protocol v2-2a predictor on Full Tahoe-100M.

Uses official ComPert (known line covariates, amortized structure-and-dose doser,
RDKit 2D train-standardized descriptors, GaussianNLLLoss + alternating adversaries).
Evaluates natively on `new_drug` and `combo`; `new_line` and `double_new` (plus `mean4`)
are explicitly N/A (None) since native ComPert indexes cell lines categorically.
"""

import argparse
import copy
import importlib.util
import sys
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import DEFAULT_ROOT, GEN_DIR, atomic_path, write_json
from ..evaluation import metrics
from ..evaluation.evaluate import evaluate_predictions
from ..evaluation.protocol import N_PRED_CELLS
from .data_stream import (DMSOPoolStore, StreamingTahoePertDataset, build_internal_splits,
                          build_internal_val_cache, load_allowed_dmso_libraries,
                          log1p_samples_to_cp10k, open_eval_dmso_store,
                          resolve_eval_split, score_internal_cache,
                          shared_poisson_from_intensity)
from .drug_native import NATIVE_DRUG_FILE

CHEMCPA_SUPPORTED_TASKS = ('new_drug', 'combo')
CHEMCPA_NA_TASKS = ('new_line', 'double_new')

CHEMCPA_PRESETS = {
    # Pinned upstream chemCPA Sci-Plex from-scratch RDKit configuration (config/model/hparams/default.yaml + sciplex.yaml).
    'A_upstream_sciplex': dict(
        decoder_activation='ReLU',
        dim=32,
        autoencoder_width=256,
        autoencoder_depth=4,
        dosers_width=64,
        dosers_depth=3,
        embedding_encoder_width=128,
        embedding_encoder_depth=4,
        adversary_width=128,
        adversary_depth=3,
        autoencoder_lr=0.0015751320499779737,
        dosers_lr=0.0015751320499779737,
        adversary_lr=0.0011926173789223548,
        autoencoder_wd=6.251373574521742e-7,
        dosers_wd=6.251373574521742e-7,
        adversary_wd=9.846738873614555e-6,
        adversary_steps=3,
        reg_adversary=9.100951626404369,
        reg_adversary_cov=16.165583124257587,
        penalty_adversary=0.4550475813202185,
    ),
    'B_tahoe_bal': dict(
        decoder_activation='ReLU',
        dim=32,
        autoencoder_width=256,
        autoencoder_depth=4,
        dosers_width=64,
        dosers_depth=3,
        embedding_encoder_width=128,
        embedding_encoder_depth=4,
        adversary_width=128,
        adversary_depth=3,
        autoencoder_lr=1e-3,
        dosers_lr=1e-3,
        adversary_lr=1e-3,
        autoencoder_wd=6.25e-7,
        dosers_wd=6.25e-7,
        adversary_wd=1e-5,
        adversary_steps=2,
        reg_adversary=10.0,
        reg_adversary_cov=10.0,
        penalty_adversary=0.45,
    ),
    'C_tahoe_drug25': dict(
        decoder_activation='ReLU',
        dim=32,
        autoencoder_width=256,
        autoencoder_depth=4,
        dosers_width=64,
        dosers_depth=3,
        embedding_encoder_width=128,
        embedding_encoder_depth=4,
        adversary_width=128,
        adversary_depth=3,
        autoencoder_lr=1e-3,
        dosers_lr=1e-3,
        adversary_lr=1e-3,
        autoencoder_wd=6.25e-7,
        dosers_wd=6.25e-7,
        adversary_wd=1e-5,
        adversary_steps=2,
        reg_adversary=25.0,
        reg_adversary_cov=10.0,
        penalty_adversary=0.45,
    ),
}


def load_upstream_compert(root=DEFAULT_ROOT):
    """Import ComPert directly from upstream chemCPA without requiring chemCPA pip install."""
    model_path = Path(root) / 'baselines' / 'upstream' / 'chemCPA' / 'chemCPA' / 'model.py'
    if 'chemCPA' not in sys.modules:
        pkg = ModuleType('chemCPA')
        pkg.__path__ = [str(model_path.parent)]
        sys.modules['chemCPA'] = pkg
    spec = importlib.util.spec_from_file_location('chemCPA.model', model_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ComPert


def encode_dose_for_chemcpa(dose_uM):
    """Convert uM doses into bounded positive log10(nM + 1) scalars (0 stays 0 for controls)."""
    dose = torch.as_tensor(dose_uM, dtype=torch.float32)
    is_pert = dose > 0
    val = torch.log10((dose * 1000.0).clamp_min(0.0) + 1.0)
    return torch.where(is_pert, val, torch.zeros_like(val))


class NativeChemCPAWrapper(nn.Module):
    """Thin wrapper around upstream ComPert for Full Tahoe streaming and zero-shot new_drug/combo."""

    def __init__(self, rdkit_matrix, n_lines=36, *, x_dim=14000, decoder_activation='ReLU', hparams=None, root=DEFAULT_ROOT):
        super().__init__()
        ComPert = load_upstream_compert(root)
        emb = torch.as_tensor(rdkit_matrix, dtype=torch.float32)
        drug_emb_layer = nn.Embedding.from_pretrained(emb, freeze=True)
        default_hparams = dict(
            dim=256,
            dosers_width=64,
            dosers_depth=2,
            dosers_lr=1e-3,
            dosers_wd=1e-7,
            autoencoder_width=512,
            autoencoder_depth=4,
            adversary_width=128,
            adversary_depth=3,
            reg_adversary=1.0,
            reg_adversary_cov=1.0,
            penalty_adversary=3.0,
            autoencoder_lr=1e-3,
            adversary_lr=3e-4,
            autoencoder_wd=1e-6,
            adversary_wd=1e-4,
            adversary_steps=3,
            batch_size=1024,
            step_size_lr=45,
            embedding_encoder_width=512,
            embedding_encoder_depth=2,
        )
        if hparams:
            default_hparams.update(hparams)
        self.hparams = default_hparams
        self.config = dict(
            x_dim=int(x_dim),
            n_drugs=int(emb.shape[0]),
            n_lines=int(n_lines),
            decoder_activation=str(decoder_activation),
            hparams=default_hparams,
        )
        self.compert = ComPert(
            num_genes=int(x_dim),
            num_drugs=int(emb.shape[0]),
            num_covariates=[int(n_lines)],
            device='cpu',
            seed=0,
            doser_type='amortized',
            decoder_activation=str(decoder_activation),
            hparams=default_hparams,
            drug_embeddings=drug_emb_layer,
            use_drugs_idx=True,
        )

    def encode_drug_shift(self, drug_idx, dose_uM):
        """Amortized drug+dose representation masked to 0 when dose_uM == 0 (control)."""
        scaled_dose = encode_dose_for_chemcpa(dose_uM).to(drug_idx.device)
        self.compert.device = drug_idx.device
        shift = self.compert.compute_drug_embeddings_(drugs_idx=drug_idx, dosages=scaled_dose)
        mask = (dose_uM > 0).to(shift.dtype).unsqueeze(-1)
        return shift * mask

    def forward(self, x_basal, drug_idx, dose_uM, line_idx):
        latent_basal = self.compert.encoder(x_basal)
        cov_emb = self.compert.covariates_embeddings[0](line_idx)
        drug_shift = self.encode_drug_shift(drug_idx, dose_uM)
        latent_treated = latent_basal + drug_shift + cov_emb
        raw = self.compert.decoder(latent_treated)
        dim = raw.size(1) // 2
        mean = raw[:, :dim]
        var = F.softplus(raw[:, dim:]) + 1e-4
        return mean, var, latent_basal

    @torch.no_grad()
    def sample_cells(self, x_ctrl, drug_idx, dose_uM, line_idx, *, generator=None, pre_sample_only=False):
        mean, var, _ = self.forward(x_ctrl, drug_idx, dose_uM, line_idx)
        if pre_sample_only:
            return log1p_samples_to_cp10k(mean)
        eps = torch.randn(mean.shape, device=mean.device, dtype=torch.float32, generator=generator)
        return log1p_samples_to_cp10k(mean + torch.sqrt(var) * eps)


def verify_amortized_unseen_drug_doser(wrapper, unseen_drug_idx, known_line_idx, device):
    """Assert unseen drug at 0.05/0.5/5.0 uM runs through amortized doser with distinct dose shifts."""
    wrapper.eval()
    with torch.no_grad():
        shifts = []
        d_t = torch.tensor([int(unseen_drug_idx)], dtype=torch.long, device=device)
        for dose in (0.05, 0.5, 5.0):
            z_t = torch.tensor([dose], dtype=torch.float32, device=device)
            s = wrapper.encode_drug_shift(d_t, z_t)
            if not torch.isfinite(s).all():
                raise RuntimeError('Non-finite shift from amortized doser on unseen drug')
            shifts.append(s)
        d01 = float((shifts[1] - shifts[0]).abs().max().item())
        d12 = float((shifts[2] - shifts[1]).abs().max().item())
        if d01 <= 1e-6 or d12 <= 1e-6:
            raise RuntimeError(f'Amortized doser failed dose sensitivity on unseen drug: diffs=({d01}, {d12})')
        # Also verify full forward on dummy ctrl cell + known line.
        x = torch.zeros((1, wrapper.config['x_dim']), dtype=torch.float32, device=device)
        l_t = torch.tensor([int(known_line_idx)], dtype=torch.long, device=device)
        mean, var, _ = wrapper.forward(x, d_t, torch.tensor([0.5], dtype=torch.float32, device=device), l_t)
        if mean.shape != x.shape or var.shape != x.shape:
            raise RuntimeError('Unexpected output shape from chemCPA unseen-drug check')


def _save_chemcpa_checkpoint(path, wrapper, rdkit_matrix, line_names, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as partial:
        torch.save(dict(
            config=wrapper.config,
            rdkit_matrix=np.asarray(rdkit_matrix, dtype=np.float32),
            line_names=list(line_names),
            model=wrapper.state_dict(),
            meta=meta,
        ), partial)


def load_chemcpa_checkpoint(path, device='cuda', root=DEFAULT_ROOT):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ckpt['config']
    wrapper = NativeChemCPAWrapper(
        ckpt['rdkit_matrix'],
        n_lines=cfg['n_lines'],
        x_dim=cfg['x_dim'],
        decoder_activation=cfg.get('decoder_activation', 'linear'),
        hparams=cfg['hparams'],
        root=root,
    )
    wrapper.load_state_dict(ckpt['model'])
    wrapper.compert.device = torch.device(device)
    return wrapper.to(device).eval().requires_grad_(False), list(ckpt['line_names']), ckpt.get('meta', {})


def _chemcpa_optimizer_groups(wrapper):
    compert = wrapper.compert
    ae_params = (list(compert.encoder.parameters()) + list(compert.decoder.parameters())
                 + list(compert.drug_embedding_encoder.parameters()) + list(compert.covariates_embeddings.parameters()))
    doser_params = list(compert.dosers.parameters())
    adv_params = list(compert.adversary_drugs.parameters()) + list(compert.adversary_covariates.parameters())
    return ae_params, doser_params, adv_params


def verify_chemcpa_implementation_gate(wrapper, batch):
    """Hard implementation gate verifying upstream ComPert parity, finite positive var, and 3-optimizer updates."""
    device = next(wrapper.parameters()).device
    clone = copy.deepcopy(wrapper).to(device)
    clone.compert.device = device
    clone.requires_grad_(True)
    x = batch['x'].to(device)
    d_idx = batch['drug_idx'].to(device)
    l_idx = batch['line_idx'].to(device)
    dose = batch['dose'].to(device)
    is_ctrl = batch['is_ctrl'].to(device)
    if int(x.shape[0]) < 4:
        raise RuntimeError('Implementation gate batch requires >= 4 rows (for BatchNorm & pert/ctrl checks)')

    clone.eval()
    with torch.no_grad():
        wr_m, wr_v, _ = clone.forward(x, d_idx, dose, l_idx)
        if not (torch.isfinite(wr_m).all() and torch.isfinite(wr_v).all() and (wr_v > 0).all()):
            raise RuntimeError('Non-finite or non-positive variance from chemCPA forward')
        if wrapper.config.get('decoder_activation') == 'ReLU' and float(wr_m.min().item()) < -1e-6:
            raise RuntimeError(f'Expected ReLU non-negative mean head, got min={float(wr_m.min().item())}')

        pert_mask = dose > 0
        if not bool(pert_mask.any()):
            raise RuntimeError('Implementation gate batch must contain perturbed rows (dose > 0)')
        oh = F.one_hot(l_idx[pert_mask], num_classes=clone.config['n_lines']).float()
        sd = encode_dose_for_chemcpa(dose[pert_mask]).to(device)
        up_out, _ = clone.compert.predict(
            genes=x[pert_mask], drugs_idx=d_idx[pert_mask], dosages=sd, covariates=[oh],
        )
        x_dim = clone.config['x_dim']
        mean_diff = float((up_out[:, :x_dim] - wr_m[pert_mask]).abs().max().item())
        var_diff = float(((up_out[:, x_dim:] + 1e-4) - wr_v[pert_mask]).abs().max().item())
        if mean_diff > 1e-5 or var_diff > 1e-5:
            raise RuntimeError(f'Upstream ComPert parity failed: mean_diff={mean_diff}, var_diff={var_diff}')
        ctrl_mask = ~pert_mask
        if bool(ctrl_mask.any()):
            ctrl_shift = float(clone.encode_drug_shift(d_idx[ctrl_mask], dose[ctrl_mask]).abs().max().item())
            if ctrl_shift > 1e-7:
                raise RuntimeError(f'Expected zero drug shift on control cells, got {ctrl_shift}')

    clone.train()
    ae_params, doser_params, adv_params = _chemcpa_optimizer_groups(clone)
    opt_ae = torch.optim.Adam(ae_params, lr=clone.hparams['autoencoder_lr'], weight_decay=clone.hparams['autoencoder_wd'])
    opt_doser = torch.optim.Adam(doser_params, lr=clone.hparams['dosers_lr'], weight_decay=clone.hparams['dosers_wd'])
    opt_adv = torch.optim.Adam(adv_params, lr=clone.hparams['adversary_lr'], weight_decay=clone.hparams['adversary_wd'])
    crit = nn.GaussianNLLLoss()
    init_ae = [p.detach().clone() for p in ae_params]
    init_doser = [p.detach().clone() for p in doser_params]
    init_adv = [p.detach().clone() for p in adv_params]

    n_steps = max(6, int(clone.hparams['adversary_steps']) * 2)
    gpu_batch = dict(x=x, drug_idx=d_idx, line_idx=l_idx, dose=dose, is_ctrl=is_ctrl)
    for s in range(n_steps):
        info = chemcpa_train_step(clone, gpu_batch, (opt_ae, opt_doser, opt_adv), s, crit)
        if not np.isfinite(info['loss']):
            raise RuntimeError(f'Implementation gate hit non-finite loss at step {s}: {info}')

    ae_delta = max(float((p.detach() - p0).abs().max().item()) for p, p0 in zip(ae_params, init_ae))
    doser_delta = max(float((p.detach() - p0).abs().max().item()) for p, p0 in zip(doser_params, init_doser))
    adv_delta = max(float((p.detach() - p0).abs().max().item()) for p, p0 in zip(adv_params, init_adv))
    if ae_delta <= 0.0 or doser_delta <= 0.0 or adv_delta <= 0.0:
        raise RuntimeError(f'Optimizer update failed in gate: ae={ae_delta}, doser={doser_delta}, adv={adv_delta}')
    return dict(
        parity_mean_diff=mean_diff,
        parity_var_diff=var_diff,
        ae_delta=ae_delta,
        doser_delta=doser_delta,
        adv_delta=adv_delta,
    )


def _score_combo_drug_metrics(sub_manifest, pred_cells_cp10k, real_means):
    mf = sub_manifest.copy().reset_index(drop=True)
    mf['task'] = mf['internal_role']
    mf['local_idx'] = np.arange(len(mf))
    pred_means = pred_cells_cp10k.mean(axis=1)
    r_sub = real_means[sub_manifest.local_idx.to_numpy()]
    drug_spec, drug_pds = metrics._drug_tables(
        mf, pred_means, r_sub, metrics._drug_correlations, metrics._drug_pds_values,
    )
    return (
        float(drug_spec.loc[drug_spec.valid, 'model_value'].mean()),
        float(drug_pds.loc[drug_pds.valid, 'model_value'].mean()),
    )


def diagnose_chemcpa_internal_drug_swap(
    wrapper, internal_cache_npz, internal_manifest, dmso_store, drug_to_idx, line_to_idx, seed, device,
    batch_conds=16,
):
    """Run non-filtering drug-swap sensitivity & adversary gradient diagnostics on internal_combo."""
    sub = internal_manifest[internal_manifest.internal_role == 'internal_combo'].copy().reset_index(drop=True)
    if sub.empty:
        return {}
    swapped = sub.copy()
    rng = np.random.default_rng(int(seed) + 991)
    for (_, _), grp in swapped.groupby(['line', 'dose'], sort=True):
        if len(grp) >= 2:
            drugs = grp['drug'].to_numpy().copy()
            perm = np.roll(np.arange(len(drugs)), 1)
            if len(drugs) > 2:
                perm = rng.permutation(len(drugs))
                if np.all(drugs[perm] == drugs):
                    perm = np.roll(np.arange(len(drugs)), 1)
            swapped.loc[grp.index, 'drug'] = drugs[perm]

    real_means = internal_cache_npz['real_means']
    true_samp = _predict_supported_cells(wrapper, sub, dmso_store, drug_to_idx, line_to_idx, seed, device, batch_conds=batch_conds, pre_sample_only=False)
    swap_samp = _predict_supported_cells(wrapper, swapped, dmso_store, drug_to_idx, line_to_idx, seed, device, batch_conds=batch_conds, pre_sample_only=False)
    true_mean = _predict_supported_cells(wrapper, sub, dmso_store, drug_to_idx, line_to_idx, seed, device, batch_conds=batch_conds, pre_sample_only=True)
    swap_mean = _predict_supported_cells(wrapper, swapped, dmso_store, drug_to_idx, line_to_idx, seed, device, batch_conds=batch_conds, pre_sample_only=True)

    r_s_true, pds_s_true = _score_combo_drug_metrics(sub, true_samp, real_means)
    r_s_swap, pds_s_swap = _score_combo_drug_metrics(sub, swap_samp, real_means)
    r_m_true, pds_m_true = _score_combo_drug_metrics(sub, true_mean, real_means)
    r_m_swap, pds_m_swap = _score_combo_drug_metrics(sub, swap_mean, real_means)
    mean_swap_diff = float(np.mean(np.abs(np.log1p(true_mean) - np.log1p(swap_mean))))

    # Measure adversary gradient norms & line accuracy on a small DMSO mini-batch matching checkpoint weights.
    pick = sub.head(min(32, len(sub)))
    ctrls = np.stack([
        dmso_store.sample_pool_dense(int(r.dmso_pool_id), 8, np.random.default_rng([int(seed), int(r.cond_id), 31]),
                                     n_genes=wrapper.config['x_dim'])
        for r in pick.itertuples(index=False)
    ], axis=0).reshape(-1, wrapper.config['x_dim'])
    X = torch.from_numpy(ctrls).to(device)
    D = torch.tensor(np.repeat([drug_to_idx[d] for d in pick.drug], 8), dtype=torch.long, device=device)
    L = torch.tensor(np.repeat([line_to_idx[l] for l in pick.line], 8), dtype=torch.long, device=device)
    Z = torch.tensor(np.repeat(pick.dose.to_numpy(dtype=np.float32), 8), dtype=torch.float32, device=device)

    was_training = wrapper.training
    req_grads = [p.requires_grad for p in wrapper.parameters()]
    wrapper.eval()
    wrapper.requires_grad_(True)
    try:
        lb = wrapper.compert.encoder(X)
        ac = wrapper.compert.adversary_covariates[0](lb)
        ad = wrapper.compert.adversary_drugs(lb)
        lc = wrapper.compert.loss_adversary_covariates[0](ac, L)
        tgt = torch.zeros_like(ad)
        tgt[torch.arange(len(X), device=device), D] = 1.0
        ld = wrapper.compert.loss_adversary_drugs(ad, tgt)
        gc = torch.autograd.grad(lc, lb, retain_graph=True)[0]
        gd = torch.autograd.grad(ld, lb, retain_graph=False)[0]
        with torch.no_grad():
            sh = wrapper.encode_drug_shift(D, Z)
        out = dict(
            combo_r_sample=r_s_true,
            combo_r_sample_swap=r_s_swap,
            delta_r_sample=float(r_s_true - r_s_swap),
            combo_pds_sample=pds_s_true,
            delta_pds_sample=float(pds_s_true - pds_s_swap),
            combo_r_mean=r_m_true,
            combo_r_mean_swap=r_m_swap,
            delta_r_mean=float(r_m_true - r_m_swap),
            combo_pds_mean=pds_m_true,
            delta_pds_mean=float(pds_m_true - pds_m_swap),
            mean_drug_swap_log1p_diff=mean_swap_diff,
            grad_norm_drug=float(gd.norm().item()),
            grad_norm_cov=float(gc.norm().item()),
            adv_cov_acc=float((ac.argmax(dim=1) == L).float().mean().item()),
            basal_norm=float(lb.norm(dim=-1).mean().item()),
            shift_norm=float(sh.norm(dim=-1).mean().item()),
        )
    finally:
        for p, rg in zip(wrapper.parameters(), req_grads):
            p.requires_grad_(rg)
        wrapper.train(was_training)
    return out


def _predict_supported_cells(wrapper, manifest, dmso_store, drug_to_idx, line_to_idx, seed, device,
                             batch_conds=16, pre_sample_only=False, dmso_libraries=None):
    out = np.full((len(manifest), N_PRED_CELLS, wrapper.config['x_dim']), 10000.0 / wrapper.config['x_dim'],
                  dtype=np.float32)
    supported_tasks = {'new_drug', 'combo', 'internal_new_drug', 'internal_combo'}
    task_col = 'internal_role' if 'internal_role' in manifest.columns else 'task'
    sup_mask = manifest[task_col].isin(supported_tasks).to_numpy()
    sup_indices = np.flatnonzero(sup_mask)
    if not len(sup_indices):
        return out

    pools = manifest.dmso_pool_id.to_numpy()
    doses = manifest.dose.to_numpy(dtype=np.float32)
    t_gen = torch.Generator(device=device)

    with torch.inference_mode():
        for start in range(0, len(sup_indices), batch_conds):
            sel = sup_indices[start:start + batch_conds]
            m = len(sel)
            ctrls = np.stack([
                dmso_store.sample_pool_dense(int(pools[idx]), N_PRED_CELLS,
                                             np.random.default_rng([int(seed), int(manifest.cond_id.iloc[idx]), 13]),
                                             n_genes=wrapper.config['x_dim'])
                for idx in sel
            ], axis=0)
            ctrl_t = torch.from_numpy(ctrls.reshape(m * N_PRED_CELLS, -1)).to(device)
            d_idxs = np.array([drug_to_idx[manifest.drug.iloc[idx]] for idx in sel], dtype=np.int64)
            l_idxs = np.array([line_to_idx[manifest.line.iloc[idx]] for idx in sel], dtype=np.int64)
            d_t = torch.as_tensor(np.repeat(d_idxs, N_PRED_CELLS), dtype=torch.long, device=device)
            l_t = torch.as_tensor(np.repeat(l_idxs, N_PRED_CELLS), dtype=torch.long, device=device)
            z_t = torch.as_tensor(np.repeat(doses[sel], N_PRED_CELLS), dtype=torch.float32, device=device)
            t_gen.manual_seed((int(seed) * 1000003 + int(sel[0])) & 0x7FFFFFFFFFFFFFFF)
            cp = wrapper.sample_cells(ctrl_t, d_t, z_t, l_t, generator=t_gen, pre_sample_only=pre_sample_only)
            out[sel] = cp.cpu().numpy().reshape(m, N_PRED_CELLS, -1)

    if pre_sample_only and dmso_libraries is not None:
        out[sup_indices] = shared_poisson_from_intensity(
            out[sup_indices], pools[sup_indices], dmso_libraries, seed, device=device
        )
    return out


class ChemCPAOfficialPredictor:
    """Official 3-seed predictor for native ComPert on supported tasks (new_drug, combo)."""

    def __init__(self, wrapper, manifest, dmso_store, drug_to_idx, line_to_idx, device,
                 *, poisson_sensitivity=False, dmso_libraries=None, cond_batch=16):
        self.wrapper = wrapper.eval()
        self.manifest = manifest.reset_index(drop=True)
        self.ids = pd.Index(self.manifest.cond_id)
        self.dmso_store = dmso_store
        self.drug_to_idx = drug_to_idx
        self.line_to_idx = line_to_idx
        self.device = device
        self.poisson_sensitivity = poisson_sensitivity
        self.dmso_libraries = dmso_libraries
        self.cond_batch = cond_batch

    def __call__(self, seed, cond_ids):
        rows = self.ids.get_indexer(cond_ids)
        if np.any(rows < 0):
            raise ValueError('Requested cond_id missing from validation manifest')
        sub = self.manifest.iloc[rows]
        return _predict_supported_cells(
            self.wrapper, sub, self.dmso_store, self.drug_to_idx, self.line_to_idx,
            seed, self.device, batch_conds=self.cond_batch,
            pre_sample_only=self.poisson_sensitivity,
            dmso_libraries=self.dmso_libraries if self.poisson_sensitivity else None,
        )


def mask_chemcpa_na_tasks(report):
    """Set unsupported zero-shot unseen-line tasks, supplements, and outer mean4 to explicit None (N/A)."""
    for t in CHEMCPA_NA_TASKS:
        if t in report.get('tasks', {}):
            report['tasks'][t] = None
    for s in list(report.get('supplements', {})):
        report['supplements'][s] = None
    report['overall_score'] = None
    report['supported_tasks'] = list(CHEMCPA_SUPPORTED_TASKS)
    report['na_tasks'] = list(CHEMCPA_NA_TASKS)
    report['na_reason'] = 'Native chemCPA uses indexed cell-line embeddings and does not natively generalize to unseen cell lines.'
    return report


def chemcpa_train_step(wrapper, batch, optimizers, step_idx, criterion):
    """Execute one alternating adversary or autoencoder/doser step matching upstream chemCPA."""
    opt_ae, opt_doser, opt_adv = optimizers
    x = batch['x']
    d_idx = batch['drug_idx']
    l_idx = batch['line_idx']
    dose = batch['dose']
    is_ctrl = batch['is_ctrl']
    compert = wrapper.compert
    adv_steps = int(wrapper.hparams['adversary_steps'])

    if step_idx % adv_steps == 0:
        opt_adv.zero_grad(set_to_none=True)
        with torch.no_grad():
            latent_basal = compert.encoder(x)
        latent_basal.requires_grad_(True)
        adv_drugs_pred = compert.adversary_drugs(latent_basal)
        targets = torch.zeros((len(x), compert.num_drugs), dtype=torch.float32, device=x.device)
        pert_mask = ~is_ctrl
        if pert_mask.any():
            p_rows = torch.nonzero(pert_mask, as_tuple=False).squeeze(-1)
            targets[p_rows, d_idx[p_rows]] = 1.0
        adv_drugs_loss = compert.loss_adversary_drugs(adv_drugs_pred, targets)
        adv_cov_pred = compert.adversary_covariates[0](latent_basal)
        adv_cov_loss = compert.loss_adversary_covariates[0](adv_cov_pred, l_idx)

        grad_d = torch.autograd.grad(adv_drugs_pred.sum(), latent_basal, create_graph=True)[0]
        grad_c = torch.autograd.grad(adv_cov_pred.sum(), latent_basal, create_graph=True)[0]
        penalty = (grad_d.square().mean() + grad_c.square().mean()) * float(wrapper.hparams['penalty_adversary'])
        loss_adv = adv_drugs_loss + adv_cov_loss + penalty
        loss_adv.backward()
        opt_adv.step()
        return dict(mode='adv', loss=float(loss_adv.item()), adv_drugs=float(adv_drugs_loss.item()),
                    adv_cov=float(adv_cov_loss.item()))

    opt_ae.zero_grad(set_to_none=True)
    opt_doser.zero_grad(set_to_none=True)
    mean, var, latent_basal = wrapper.forward(x, d_idx, dose, l_idx)
    recon_loss = criterion(mean, x, var)

    adv_drugs_pred = compert.adversary_drugs(latent_basal)
    targets = torch.zeros((len(x), compert.num_drugs), dtype=torch.float32, device=x.device)
    pert_mask = ~is_ctrl
    if pert_mask.any():
        p_rows = torch.nonzero(pert_mask, as_tuple=False).squeeze(-1)
        targets[p_rows, d_idx[p_rows]] = 1.0
    adv_drugs_loss = compert.loss_adversary_drugs(adv_drugs_pred, targets)
    adv_cov_loss = compert.loss_adversary_covariates[0](compert.adversary_covariates[0](latent_basal), l_idx)

    loss_ae = (recon_loss
               - float(wrapper.hparams['reg_adversary']) * adv_drugs_loss
               - float(wrapper.hparams['reg_adversary_cov']) * adv_cov_loss)
    loss_ae.backward()
    torch.nn.utils.clip_grad_norm_(
        list(compert.encoder.parameters()) + list(compert.decoder.parameters())
        + list(compert.drug_embedding_encoder.parameters()) + list(compert.covariates_embeddings.parameters()),
        1.0,
    )
    torch.nn.utils.clip_grad_norm_(compert.dosers.parameters(), 1.0)
    opt_ae.step()
    opt_doser.step()
    return dict(mode='ae', loss=float(recon_loss.item()), total=float(loss_ae.item()),
                adv_drugs=float(adv_drugs_loss.item()), adv_cov=float(adv_cov_loss.item()))


def train_chemcpa(
    root=DEFAULT_ROOT,
    out_dir=None,
    *,
    mode='full',
    preset=None,
    reg_adversary=1.0,
    reg_adversary_cov=None,
    lr=1e-3,
    max_steps=40000,
    batch_size=1024,
    num_workers=4,
    eval_every=5000,
    seed=42,
    device='cuda',
):
    root = Path(root)
    gen = root / GEN_DIR
    out_dir = Path(out_dir) if out_dir is not None else root / 'Runs' / 'Baselines_v2' / (
        f'chemcpa_{mode}_{preset}' if preset else f'chemcpa_{mode}'
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)

    with np.load(gen / 'drug_features' / NATIVE_DRUG_FILE) as df:
        drug_labels = df['drug_labels']
        splits = df['splits']
        rdkit_matrix = df['chemcpa_rdkit']
    drug_to_idx = {str(lbl): i for i, lbl in enumerate(drug_labels)}

    conditions = pd.read_parquet(gen / 'cohort' / 'conditions.parquet')
    dmso_pools = pd.read_parquet(gen / 'cohort' / 'dmso_pools.parquet')
    dmso_store = DMSOPoolStore(gen / 'summaries' / 'dmso_tv_csr', dmso_pools, allowed_roles=('train',))

    train_lines = sorted(conditions[conditions.role == 'train'].line.unique())
    line_to_idx = {l: i for i, l in enumerate(train_lines)}

    internal_cache_npz = None
    internal_manifest = None
    pca = None
    allowed_cond_ids = None
    cache_npz_path = out_dir.parent / 'internal_val_cache.npz'
    if mode == 'internal':
        split_path = out_dir.parent / 'internal_splits.parquet'
        if split_path.is_file():
            internal_df = pd.read_parquet(split_path)
        else:
            internal_df = build_internal_splits(conditions, seed=42)
            internal_df.to_parquet(split_path, index=False)
        allowed_cond_ids = internal_df[internal_df.internal_role == 'internal_train'].cond_id.to_numpy()
        if not cache_npz_path.is_file():
            build_internal_val_cache(root, cache_npz_path, internal_df, dmso_store, seed=42)
        internal_cache_npz = np.load(cache_npz_path)
        internal_manifest = pd.read_parquet(cache_npz_path.with_suffix('.parquet')).sort_values('local_idx')
        pca_path = gen / 'eval_reference' / 'pca_64.npz'
        with np.load(pca_path) as arc:
            pca = {k: arc[k] for k in ('center', 'basis', 'scale', 'directions')}
        internal_supported_drugs = set(internal_df[internal_df.internal_role == 'internal_new_drug'].drug.unique())
        unseen_drug_idx = drug_to_idx[sorted(internal_supported_drugs)[0]]
    else:
        val_drug_idxs = [i for i, s in enumerate(splits) if str(s) == 'validation']
        unseen_drug_idx = val_drug_idxs[0]

    if preset is not None:
        if preset not in CHEMCPA_PRESETS:
            raise ValueError(f'Unknown chemCPA preset {preset!r}; expected one of {tuple(CHEMCPA_PRESETS)}')
        spec = dict(CHEMCPA_PRESETS[preset])
        decoder_activation = spec.pop('decoder_activation', 'ReLU')
        hparams = spec
    else:
        decoder_activation = 'linear'
        reg_cov = float(reg_adversary) if reg_adversary_cov is None else float(reg_adversary_cov)
        hparams = dict(
            reg_adversary=float(reg_adversary),
            reg_adversary_cov=reg_cov,
            autoencoder_lr=float(lr),
            dosers_lr=float(lr),
            adversary_lr=float(lr) * 0.3,
        )

    wrapper = NativeChemCPAWrapper(
        rdkit_matrix, n_lines=len(train_lines), decoder_activation=decoder_activation, hparams=hparams, root=root,
    ).to(device)
    wrapper.compert.device = device
    verify_amortized_unseen_drug_doser(wrapper, unseen_drug_idx, 0, device)

    ae_params, doser_params, adv_params = _chemcpa_optimizer_groups(wrapper)
    opt_ae = torch.optim.Adam(ae_params, lr=wrapper.hparams['autoencoder_lr'], weight_decay=wrapper.hparams['autoencoder_wd'])
    opt_doser = torch.optim.Adam(doser_params, lr=wrapper.hparams['dosers_lr'], weight_decay=wrapper.hparams['dosers_wd'])
    opt_adv = torch.optim.Adam(adv_params, lr=wrapper.hparams['adversary_lr'], weight_decay=wrapper.hparams['adversary_wd'])
    criterion = nn.GaussianNLLLoss()

    n_params = sum(p.numel() for p in wrapper.parameters() if p.requires_grad)
    torch.manual_seed(seed)
    t0 = time.time()
    step = 0
    cells_drawn = 0
    epoch = 0
    best_sel = -1e9
    history = []
    ae_loss_acc = []
    gate_result = None

    while step < max_steps:
        ds = StreamingTahoePertDataset(
            gen / 'cohort',
            conditions,
            drug_to_idx,
            line_to_idx,
            allowed_cond_ids=allowed_cond_ids,
            dmso_store=dmso_store,
            dmso_fraction=0.10,
            batch_size=batch_size,
            shuffle_buffer=16384,
            seed=seed,
            epoch=epoch,
        )
        loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=num_workers, prefetch_factor=2 if num_workers else None)
        for batch in loader:
            if gate_result is None:
                gate_result = verify_chemcpa_implementation_gate(wrapper, batch)
                print(f'[chemCPA {mode} preset={preset or "custom"}] impl_gate PASSED: '
                      f'mean_diff={gate_result["parity_mean_diff"]:.2e} var_diff={gate_result["parity_var_diff"]:.2e} '
                      f'deltas=({gate_result["ae_delta"]:.2e}, {gate_result["doser_delta"]:.2e}, {gate_result["adv_delta"]:.2e})',
                      flush=True)
            wrapper.train()
            gpu_batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            info = chemcpa_train_step(wrapper, gpu_batch, (opt_ae, opt_doser, opt_adv), step, criterion)
            if not np.isfinite(info['loss']):
                raise RuntimeError(f'Non-finite chemCPA loss at step {step}: {info}')
            if info['mode'] == 'ae':
                ae_loss_acc.append(info['loss'])
            step += 1
            cells_drawn += len(gpu_batch['x'])

            if step % 500 == 0 or step == max_steps:
                elapsed = time.time() - t0
                avg_recon = float(np.mean(ae_loss_acc)) if ae_loss_acc else float('nan')
                ae_loss_acc.clear()
                tag = preset or f'reg={wrapper.hparams["reg_adversary"]} lr={wrapper.hparams["autoencoder_lr"]}'
                print(f'[chemCPA {mode} {tag}] step={step}/{max_steps} epoch={epoch} '
                      f'cells={cells_drawn:,} cps={cells_drawn/elapsed:.0f} recon_nll={avg_recon:.4f}', flush=True)

            if mode == 'internal' and (step % eval_every == 0 or step == max_steps):
                wrapper.eval()
                pred_cp = _predict_supported_cells(wrapper, internal_manifest, dmso_store, drug_to_idx, line_to_idx, 71042, device)
                ev = score_internal_cache(internal_cache_npz, internal_manifest, pred_cp, pca,
                                          tasks=('internal_new_drug', 'internal_combo'))
                sel = ev['mean_selection_index']
                diag = diagnose_chemcpa_internal_drug_swap(
                    wrapper, internal_cache_npz, internal_manifest, dmso_store, drug_to_idx, line_to_idx, 71042, device,
                )
                history.append(dict(step=step, mean_selection_index=sel, tasks=ev['tasks'], swap_diag=diag))
                print(f'[chemCPA {mode} {preset or "custom"}] internal_eval step={step} sel_2task={sel:.3f} '
                      + ' '.join(f'{k}={v["selection_index"]:.2f}' for k, v in ev['tasks'].items())
                      + f' | swap_diag dr_s={diag.get("delta_r_sample", 0.0):+.4f} dr_m={diag.get("delta_r_mean", 0.0):+.4f} '
                      + f'grad=(d:{diag.get("grad_norm_drug", 0.0):.2e},c:{diag.get("grad_norm_cov", 0.0):.2e}) '
                      + f'adv_cov_acc={diag.get("adv_cov_acc", 0.0):.3f}', flush=True)
                if sel > best_sel:
                    best_sel = sel
                    _save_chemcpa_checkpoint(out_dir / 'best.pt', wrapper, rdkit_matrix, train_lines,
                                             dict(step=step, cells_drawn=cells_drawn, best_sel=best_sel, preset=preset))

            if step >= max_steps:
                break
        epoch += 1

    final_diag = None
    if cache_npz_path.is_file() and cache_npz_path.with_suffix('.parquet').is_file():
        if internal_cache_npz is None:
            internal_cache_npz = np.load(cache_npz_path)
            internal_manifest = pd.read_parquet(cache_npz_path.with_suffix('.parquet')).sort_values('local_idx')
        wrapper.eval()
        final_diag = diagnose_chemcpa_internal_drug_swap(
            wrapper, internal_cache_npz, internal_manifest, dmso_store, drug_to_idx, line_to_idx, 71042, device,
        )
        print(f'[chemCPA {mode} {preset or "custom"}] final_swap_diag '
              f'r_mean={final_diag.get("combo_r_mean", 0.0):.4f} delta_r_mean={final_diag.get("delta_r_mean", 0.0):+.4f} '
              f'delta_r_sample={final_diag.get("delta_r_sample", 0.0):+.4f} '
              f'shift/basal={final_diag.get("shift_norm", 0.0):.3f}/{final_diag.get("basal_norm", 0.0):.3f} '
              f'grad=(d:{final_diag.get("grad_norm_drug", 0.0):.2e},c:{final_diag.get("grad_norm_cov", 0.0):.2e})',
              flush=True)

    elapsed = time.time() - t0
    meta = dict(
        mode=mode,
        preset=preset,
        decoder_activation=decoder_activation,
        hparams=wrapper.hparams,
        reg_adversary=float(wrapper.hparams['reg_adversary']),
        reg_adversary_cov=float(wrapper.hparams['reg_adversary_cov']),
        lr=float(wrapper.hparams['autoencoder_lr']),
        steps=step,
        epochs_started=epoch,
        cells_drawn=int(cells_drawn),
        wall_seconds=float(elapsed),
        gpu_hours=float(elapsed / 3600.0),
        n_trainable_params=int(n_params),
        best_internal_sel=float(best_sel) if mode == 'internal' else None,
        impl_gate=gate_result,
        final_swap_diag=final_diag,
        history=history,
    )
    _save_chemcpa_checkpoint(out_dir / 'last.pt', wrapper, rdkit_matrix, train_lines, meta)
    if mode == 'full':
        _save_chemcpa_checkpoint(out_dir / 'best.pt', wrapper, rdkit_matrix, train_lines, meta)
    write_json(out_dir / 'train_summary.json', meta)
    return out_dir / 'best.pt'


def eval_official_chemcpa(root=DEFAULT_ROOT, *, ckpt, out_native, out_poisson=None,
                          raw_out=None, split='validation', device='cuda', cond_batch=16):
    spec = resolve_eval_split(split)
    root = Path(root)
    gen = root / GEN_DIR
    ref = gen / 'eval_reference' / spec['ref_name']
    manifest = pd.read_parquet(ref / 'public_manifest.parquet').sort_values('local_idx')
    dmso_pools = pd.read_parquet(gen / 'cohort' / 'dmso_pools.parquet')
    dmso_store = open_eval_dmso_store(root, split, dmso_pools)

    with np.load(gen / 'drug_features' / NATIVE_DRUG_FILE) as df:
        drug_to_idx = {str(lbl): i for i, lbl in enumerate(df['drug_labels'])}

    wrapper, line_names, meta = load_chemcpa_checkpoint(ckpt, device=device, root=root)
    line_to_idx = {l: i for i, l in enumerate(line_names)}
    predictor = ChemCPAOfficialPredictor(wrapper, manifest, dmso_store, drug_to_idx, line_to_idx,
                                         torch.device(device), poisson_sensitivity=False, cond_batch=cond_batch)
    report_native = mask_chemcpa_na_tasks(evaluate_predictions(ref, predictor, scale='cp10k', batch_size=32, raw_out=raw_out))
    report_native['model_meta'] = dict(model='chemCPA', split=spec['ref_name'], readout='native_gaussian',
                                       n_trainable_params=meta.get('n_trainable_params'),
                                       gpu_hours=meta.get('gpu_hours'), cells_drawn=meta.get('cells_drawn'))
    Path(out_native).parent.mkdir(parents=True, exist_ok=True)
    write_json(Path(out_native), report_native)

    if out_poisson is not None:
        dmso_libs, _ = load_allowed_dmso_libraries(root, allowed=spec['allowed_roles'])
        sens_pred = ChemCPAOfficialPredictor(wrapper, manifest, dmso_store, drug_to_idx, line_to_idx,
                                             torch.device(device), poisson_sensitivity=True,
                                             dmso_libraries=dmso_libs, cond_batch=cond_batch)
        report_pois = mask_chemcpa_na_tasks(evaluate_predictions(ref, sens_pred, scale='cp10k', batch_size=32))
        report_pois['model_meta'] = dict(model='chemCPA', split=spec['ref_name'],
                                         readout='shared_poisson_from_mean_intensity')
        write_json(Path(out_poisson), report_pois)
    return report_native


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    tr = sub.add_parser('train')
    tr.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    tr.add_argument('--out-dir', type=Path)
    tr.add_argument('--mode', choices=('internal', 'full'), required=True)
    tr.add_argument('--preset', choices=tuple(CHEMCPA_PRESETS.keys()))
    tr.add_argument('--reg-adversary', type=float, default=1.0)
    tr.add_argument('--reg-adversary-cov', type=float)
    tr.add_argument('--lr', type=float, default=1e-3)
    tr.add_argument('--max-steps', type=int, default=40000)
    tr.add_argument('--batch-size', type=int, default=1024)
    tr.add_argument('--num-workers', type=int, default=4)
    tr.add_argument('--eval-every', type=int, default=5000)
    tr.add_argument('--seed', type=int, default=42)
    tr.add_argument('--device', default='cuda')

    ev = sub.add_parser('eval')
    ev.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    ev.add_argument('--ckpt', type=Path, required=True)
    ev.add_argument('--out-native', type=Path, required=True)
    ev.add_argument('--out-poisson', type=Path)
    ev.add_argument('--raw-out', type=Path)
    ev.add_argument('--split', choices=('validation', 'test_locked'), default='validation')
    ev.add_argument('--device', default='cuda')
    ev.add_argument('--cond-batch', type=int, default=16)

    args = parser.parse_args(argv)
    if args.cmd == 'train':
        train_chemcpa(root=args.root, out_dir=args.out_dir, mode=args.mode,
                      preset=args.preset, reg_adversary=args.reg_adversary,
                      reg_adversary_cov=args.reg_adversary_cov, lr=args.lr, max_steps=args.max_steps,
                      batch_size=args.batch_size, num_workers=args.num_workers,
                      eval_every=args.eval_every, seed=args.seed, device=args.device)
    else:
        eval_official_chemcpa(root=args.root, ckpt=args.ckpt, out_native=args.out_native,
                              out_poisson=args.out_poisson, raw_out=args.raw_out, split=args.split,
                              device=args.device, cond_batch=args.cond_batch)


if __name__ == '__main__':
    main()
