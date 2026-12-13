"""Upstream PerturbNet-Morgan (MSB 2025) trainer & official protocol v2-2a predictor.

Stage 1 trains a cell-line-conditioned scVI VAE (`LineConditionedSCVI`, structurally aligned
with `scvi.module.VAE(encode_covariates=True, deeply_inject_covariates=True,
use_observed_lib_size=True, use_batch_norm='both', dispersion='gene', decoder_dropout=0.0)`)
over frozen 14,000-gene raw integer UMI counts, mixing perturbed training conditions with
matched-line raw integer UMI DMSO controls (`dmso_fraction=0.10` from `tahoe_full_vae/train`).
Stage 2 freezes Stage 1 and trains upstream PerturbNet `ConditionalFlatCouplingFlow` (`cINN`)
conditioned on full-coverage RDKit FCFP4/Morgan + log10(dose_nM + 1) + known cell_line one-hot.
Reported explicitly as `PerturbNet-Morgan` and natively evaluated on `new_drug` and `combo`
(`new_line`, `double_new`, `overall_score` = N/A).
"""

import argparse
import copy
import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

from .. import DEFAULT_ROOT, GEN_DIR, atomic_path, write_json
from ..data.raw_reader import RoleFileReader, _iter_sorted_rows
from ..evaluation.evaluate import evaluate_predictions
from ..evaluation.protocol import N_PRED_CELLS
from .data_stream import (build_internal_splits, build_internal_val_cache, DMSOPoolStore,
                          load_allowed_dmso_libraries, resolve_eval_split, score_internal_cache,
                          shard_file_ids, shared_poisson_from_intensity)
from .drug_native import NATIVE_DRUG_FILE

PERTURBNET_SUPPORTED_TASKS = ('new_drug', 'combo')
PERTURBNET_NA_TASKS = ('new_line', 'double_new')

PERTURBNET_PRESETS = {
    'A_pn_z10_nb': dict(
        n_latent=10,
        n_hidden=128,
        n_layers=1,
        dropout_rate=0.1,
        likelihood='nb',
        flow_n_flows=6,
        flow_hidden_dim=128,
        flow_hidden_depth=2,
        flow_emb_dim=64,
        scvi_lr=1e-3,
        flow_lr=1e-4,
    ),
    'B_pn_z10_zinb': dict(
        n_latent=10,
        n_hidden=128,
        n_layers=1,
        dropout_rate=0.1,
        likelihood='zinb',
        flow_n_flows=6,
        flow_hidden_dim=128,
        flow_hidden_depth=2,
        flow_emb_dim=64,
        scvi_lr=1e-3,
        flow_lr=1e-4,
    ),
    'C_pn_z32_nb': dict(
        n_latent=32,
        n_hidden=256,
        n_layers=2,
        dropout_rate=0.1,
        likelihood='nb',
        flow_n_flows=8,
        flow_hidden_dim=256,
        flow_hidden_depth=2,
        flow_emb_dim=64,
        scvi_lr=1e-3,
        flow_lr=1e-4,
    ),
}


def _cond_subseed(protocol_seed, cond_id, tag):
    """Deterministic 63-bit per-condition seed independent of batching or manifest order."""
    msg = f'{int(protocol_seed)}:{int(cond_id)}:{int(tag)}'.encode('ascii')
    return int.from_bytes(hashlib.blake2b(msg, digest_size=8).digest(), 'little') & 0x7FFFFFFFFFFFFFFF


def load_upstream_perturbnet(root=DEFAULT_ROOT):
    """Import ConditionalFlatCouplingFlow, NLL, NegativeBinomial, ZeroInflatedNegativeBinomial."""
    pn_root = Path(root) / 'baselines' / 'upstream' / 'PerturbNet'
    if not (pn_root / 'perturbnet' / 'cinn' / 'flow.py').is_file():
        raise FileNotFoundError(f'Missing upstream PerturbNet repository under {pn_root}')
    pn_str = str(pn_root)
    if pn_str not in sys.path:
        sys.path.insert(0, pn_str)
    from perturbnet.net2net.modules.flow.flatflow import ConditionalFlatCouplingFlow
    from perturbnet.net2net.modules.flow.loss import NLL
    from perturbnet.pytorch_scvi.distributions import NegativeBinomial, ZeroInflatedNegativeBinomial
    return dict(
        ConditionalFlatCouplingFlow=ConditionalFlatCouplingFlow,
        NLL=NLL,
        NegativeBinomial=NegativeBinomial,
        ZeroInflatedNegativeBinomial=ZeroInflatedNegativeBinomial,
    )


class _SCVIFCLayers(nn.Module):
    """scvi.nn.FCLayers equivalent with `deeply_inject_covariates=True`, BN(0.01,1e-3), ReLU."""

    def __init__(self, n_in, n_out, n_cat, n_layers, n_hidden, dropout_rate):
        super().__init__()
        self.n_cat = int(n_cat)
        dims = [int(n_in)] + (int(n_layers) - 1) * [int(n_hidden)] + [int(n_out)]
        blocks = []
        for din, dout in zip(dims[:-1], dims[1:]):
            seq = [
                nn.Linear(din + self.n_cat, dout),
                nn.BatchNorm1d(dout, momentum=0.01, eps=1e-3),
                nn.ReLU(),
            ]
            if float(dropout_rate) > 0.0:
                seq.append(nn.Dropout(float(dropout_rate)))
            blocks.append(nn.Sequential(*seq))
        self.fc_layers = nn.ModuleList(blocks)

    def forward(self, x, cat_onehot):
        h = x
        for block in self.fc_layers:
            h = block(torch.cat([h, cat_onehot], dim=-1))
        return h


class LineConditionedSCVI(nn.Module):
    """Cell-line-conditioned scVI VAE aligned with `scvi.module.VAE` over 14k integer UMI counts."""

    def __init__(self, x_dim=14000, n_lines=36, n_latent=10, n_hidden=128, n_layers=1,
                 dropout_rate=0.1, likelihood='nb', root=DEFAULT_ROOT):
        super().__init__()
        if likelihood not in ('nb', 'zinb'):
            raise ValueError(f'Unsupported likelihood {likelihood!r}')
        self.x_dim = int(x_dim)
        self.n_lines = int(n_lines)
        self.n_latent = int(n_latent)
        self.likelihood = likelihood
        self.var_eps = 1e-4
        self._dists = load_upstream_perturbnet(root)

        self.z_encoder_net = _SCVIFCLayers(
            self.x_dim, int(n_hidden), self.n_lines, int(n_layers), int(n_hidden), float(dropout_rate)
        )
        self.z_mean = nn.Linear(int(n_hidden), self.n_latent)
        self.z_logvar = nn.Linear(int(n_hidden), self.n_latent)

        self.px_decoder = _SCVIFCLayers(
            self.n_latent, int(n_hidden), self.n_lines, int(n_layers), int(n_hidden), 0.0
        )
        self.px_scale_head = nn.Linear(int(n_hidden), self.x_dim)
        self.px_r = nn.Parameter(torch.zeros(self.x_dim))
        self.px_dropout_head = nn.Linear(int(n_hidden), self.x_dim) if likelihood == 'zinb' else None

    def encode(self, x_counts, line_idx):
        line_oh = F.one_hot(line_idx, num_classes=self.n_lines).to(x_counts.dtype)
        h = self.z_encoder_net(torch.log1p(x_counts.clamp_min(0.0)), line_oh)
        qz_m = self.z_mean(h)
        qz_v = torch.exp(self.z_logvar(h).clamp(-15.0, 15.0)) + self.var_eps
        dist_z = torch.distributions.Normal(qz_m, qz_v.sqrt())
        z = dist_z.rsample()
        return qz_m, qz_v, z

    def decode(self, z, line_idx, library):
        line_oh = F.one_hot(line_idx, num_classes=self.n_lines).to(z.dtype)
        h = self.px_decoder(z, line_oh)
        px_scale = F.softmax(self.px_scale_head(h), dim=-1)
        lib = library.reshape(-1, 1).to(dtype=px_scale.dtype, device=px_scale.device).clamp_min(1.0)
        px_rate = (px_scale * lib).clamp(1e-8, 1e6)
        px_theta = torch.exp(self.px_r.clamp(-10.0, 10.0))
        px_dropout = self.px_dropout_head(h) if self.px_dropout_head is not None else None
        return px_scale, px_rate, px_theta, px_dropout

    def elbo_loss(self, x_counts, line_idx, library, kl_weight=1.0):
        qz_m, qz_v, z = self.encode(x_counts, line_idx)
        px_scale, px_rate, px_theta, px_dropout = self.decode(z, line_idx, library)
        if self.likelihood == 'nb':
            dist = self._dists['NegativeBinomial'](mu=px_rate, theta=px_theta)
        else:
            dist = self._dists['ZeroInflatedNegativeBinomial'](mu=px_rate, theta=px_theta, zi_logits=px_dropout)
        recon_loss = -dist.log_prob(x_counts).sum(dim=-1)
        dist_z = torch.distributions.Normal(qz_m, qz_v.sqrt())
        prior = torch.distributions.Normal(torch.zeros_like(qz_m), torch.ones_like(qz_v))
        kl = torch.distributions.kl_divergence(dist_z, prior).sum(dim=-1)
        total = recon_loss + float(kl_weight) * kl
        return total.mean(), recon_loss.mean(), kl.mean()

    def _expected_scale(self, px_scale, px_dropout):
        """Log-space zero-inflation adjustment stable even for large positive dropout logits."""
        if self.likelihood != 'zinb':
            return px_scale
        log_surv = F.logsigmoid(-px_dropout)
        log_w = torch.log(px_scale.clamp_min(1e-30)) + log_surv
        return torch.softmax(log_w, dim=-1)

    @torch.no_grad()
    def expected_cp10k(self, z, line_idx, library):
        """Return log-space-stabilized zero-inflation-adjusted expected CP10K composition."""
        px_scale, _, _, px_dropout = self.decode(z, line_idx, library)
        return self._expected_scale(px_scale, px_dropout) * 10000.0

    @torch.no_grad()
    def sample_from_z(self, z, line_idx, library, *, pre_sample_only=False, track_zero_fallbacks=False):
        px_scale, px_rate, px_theta, px_dropout = self.decode(z, line_idx, library)
        expected_cp = self._expected_scale(px_scale, px_dropout) * 10000.0

        if pre_sample_only:
            return (expected_cp, 0) if track_zero_fallbacks else expected_cp

        if self.likelihood == 'nb':
            dist = self._dists['NegativeBinomial'](mu=px_rate, theta=px_theta)
        else:
            dist = self._dists['ZeroInflatedNegativeBinomial'](mu=px_rate, theta=px_theta, zi_logits=px_dropout)
        counts = dist.sample()
        csum = counts.sum(dim=-1, keepdim=True)
        zero_mask = csum <= 0
        normed = torch.where(zero_mask, expected_cp, counts / csum.clamp_min(1e-12) * 10000.0)
        if track_zero_fallbacks:
            return normed, int(zero_mask.sum().item())
        return normed


class PerturbNetMorganWrapper(nn.Module):
    """Two-stage PerturbNet-Morgan: LineConditionedSCVI + upstream ConditionalFlatCouplingFlow."""

    def __init__(self, fcfp4_matrix, *, n_lines=36, x_dim=14000, preset_cfg=None, root=DEFAULT_ROOT):
        super().__init__()
        cfg = dict(PERTURBNET_PRESETS['A_pn_z10_nb'])
        if preset_cfg:
            cfg.update(preset_cfg)
        if int(cfg['n_latent']) % 2 != 0:
            raise ValueError('PerturbNet ConditionalFlatCouplingFlow requires even n_latent')

        pn = load_upstream_perturbnet(root)
        self.n_lines = int(n_lines)
        self.n_latent = int(cfg['n_latent'])
        self.cond_dim = int(fcfp4_matrix.shape[1]) + 1 + self.n_lines
        self.config = dict(
            x_dim=int(x_dim),
            n_lines=self.n_lines,
            n_latent=self.n_latent,
            n_hidden=int(cfg['n_hidden']),
            n_layers=int(cfg['n_layers']),
            dropout_rate=float(cfg['dropout_rate']),
            likelihood=str(cfg['likelihood']),
            flow_n_flows=int(cfg['flow_n_flows']),
            flow_hidden_dim=int(cfg['flow_hidden_dim']),
            flow_hidden_depth=int(cfg['flow_hidden_depth']),
            flow_emb_dim=int(cfg['flow_emb_dim']),
            scvi_lr=float(cfg['scvi_lr']),
            flow_lr=float(cfg['flow_lr']),
            scvi_equiv_spec='scvi.module.VAE(encode_covariates=True,deeply_inject_covariates=True,use_observed_lib_size=True,use_batch_norm=both,dispersion=gene,decoder_dropout=0.0)',
        )

        self.scvi = LineConditionedSCVI(
            x_dim=int(x_dim),
            n_lines=self.n_lines,
            n_latent=self.n_latent,
            n_hidden=int(cfg['n_hidden']),
            n_layers=int(cfg['n_layers']),
            dropout_rate=float(cfg['dropout_rate']),
            likelihood=str(cfg['likelihood']),
            root=root,
        )
        self.flow = pn['ConditionalFlatCouplingFlow'](
            in_channels=self.n_latent,
            conditioning_dim=self.cond_dim,
            embedding_dim=int(cfg['flow_emb_dim']),
            hidden_dim=int(cfg['flow_hidden_dim']),
            hidden_depth=int(cfg['flow_hidden_depth']),
            n_flows=int(cfg['flow_n_flows']),
            conditioning_option='none',
            activation='lrelu',
        )
        self.nll_fn = pn['NLL']()
        self.register_buffer('fcfp4', torch.as_tensor(fcfp4_matrix, dtype=torch.float32))

    def build_condition(self, drug_idx, dose_uM, line_idx):
        dose_uM = dose_uM.float()
        dose_feat = torch.log10((dose_uM * 1000.0).clamp_min(0.0) + 1.0)
        is_pert = (dose_uM > 0).to(self.fcfp4.dtype)
        mol = self.fcfp4[drug_idx] * is_pert.unsqueeze(-1)
        dcol = (dose_feat * is_pert).unsqueeze(-1)
        line_oh = F.one_hot(line_idx, num_classes=self.n_lines).to(self.fcfp4.dtype)
        return torch.cat([mol, dcol, line_oh], dim=-1)

    def flow_nll_step(self, x_counts, drug_idx, dose_uM, line_idx, *, jitter_std=1e-3):
        with torch.no_grad():
            _, _, z = self.scvi.encode(x_counts, line_idx)
        if jitter_std > 0:
            z = z + jitter_std * torch.randn_like(z)
        cond = self.build_condition(drug_idx, dose_uM, line_idx)
        zz, logdet = self.flow(z[:, :, None, None], cond)
        loss, _ = self.nll_fn(zz, logdet, split='train')
        return loss

    @torch.no_grad()
    def sample_cells(self, library_sizes, drug_idx, dose_uM, line_idx, *, generator=None, pre_sample_only=False):
        n = len(library_sizes)
        eps = torch.randn((n, self.n_latent, 1, 1), device=line_idx.device, dtype=torch.float32, generator=generator)
        cond = self.build_condition(drug_idx, dose_uM, line_idx)
        z_gen = self.flow.reverse(eps, cond).squeeze(-1).squeeze(-1)
        if generator is not None and not pre_sample_only:
            sub_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator, device=generator.device).item())
            devs = [line_idx.device] if line_idx.is_cuda else []
            with torch.random.fork_rng(devices=devs):
                torch.manual_seed(sub_seed)
                return self.scvi.sample_from_z(z_gen, line_idx, library_sizes.reshape(-1, 1), pre_sample_only=False)
        return self.scvi.sample_from_z(z_gen, line_idx, library_sizes.reshape(-1, 1), pre_sample_only=pre_sample_only)


class RawTrainDMSOCountStore:
    """Lazy shard-streaming reader for strictly `role=='train'` raw integer UMI DMSO counts."""

    def __init__(self, vae_dir, line_to_idx, allowed_lines=None, n_genes=14000):
        self.vae_dir = Path(vae_dir)
        self.n_genes = int(n_genes)
        strata = pd.read_csv(self.vae_dir / 'strata.csv')
        strata = strata[strata.ls == 'train'].copy()
        if allowed_lines is None:
            allowed_set = set(line_to_idx.keys())
        else:
            allowed_set = set(allowed_lines) & set(line_to_idx.keys())
        if not allowed_set:
            raise ValueError('Empty allowed_lines for RawTrainDMSOCountStore')
        self.allowed_lines = allowed_set
        self.stratum_to_line = {
            int(row.stratum): int(line_to_idx[row.line])
            for row in strata.itertuples(index=False)
            if row.line in allowed_set
        }
        shards = pd.read_csv(self.vae_dir / 'shards.csv')
        self.train_shards = sorted(int(s) for s in shards[shards.role == 'train'].shard)
        if not self.train_shards:
            raise ValueError(f'No train DMSO shards found under {self.vae_dir}')

    def load_shard(self, shard_id):
        stem = self.vae_dir / 'train' / f'{int(shard_id):03d}'
        st_arr = pd.read_parquet(stem.with_suffix('.parquet'), columns=['stratum']).stratum.to_numpy()
        keep = np.fromiter((int(s) in self.stratum_to_line for s in st_arr), dtype=bool, count=len(st_arr))
        if not keep.any():
            return None
        with np.load(stem.with_suffix('.npz')) as npz:
            indptr = npz['indptr'].astype(np.int64, copy=False)
            indices = npz['indices'].astype(np.int32, copy=False)
            counts = npz['counts'].astype(np.float32, copy=False)
            libs = npz['library_size'].astype(np.float32, copy=False)
        csr = sparse.csr_matrix((counts, indices, indptr), shape=(len(st_arr), self.n_genes))[keep]
        line_idxs = np.fromiter((self.stratum_to_line[int(s)] for s in st_arr[keep]), dtype=np.int64, count=int(keep.sum()))
        return csr, libs[keep], line_idxs


class StreamingRawCountTahoeDataset(torch.utils.data.IterableDataset):
    """Stream raw integer UMI counts on the frozen 14k axis strictly inside role=='train'."""

    def __init__(self, cohort_dir, conditions_df, drug_to_idx, line_to_idx, *,
                 allowed_cond_ids=None, raw_dmso_store=None, dmso_fraction=0.0,
                 batch_size=1024, shuffle_buffer=16384, read_chunk=8192,
                 seed=42, epoch=0, max_cells=None):
        super().__init__()
        self.cohort_dir = Path(cohort_dir)
        self.raw_dmso_store = raw_dmso_store
        self.dmso_fraction = float(dmso_fraction)
        if self.dmso_fraction > 0.0 and self.raw_dmso_store is None:
            raise ValueError('raw_dmso_store is required when dmso_fraction > 0')
        self.batch_size = int(batch_size)
        self.shuffle_buffer = int(shuffle_buffer)
        self.read_chunk = int(read_chunk)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.max_cells = max_cells

        train_conds = conditions_df[conditions_df.role == 'train'].sort_values('start_row').reset_index(drop=True)
        self.row_min = int(train_conds.start_row.iloc[0])
        self.row_max = int(train_conds.stop_row.iloc[-1])
        self.stop_rows = train_conds.stop_row.to_numpy(dtype=np.int64)
        self.cond_ids = train_conds.cond_id.to_numpy(dtype=np.int64)
        self.cond_doses = train_conds.dose.to_numpy(dtype=np.float32)
        self.cond_drug_idx = np.fromiter((drug_to_idx[d] for d in train_conds.drug), dtype=np.int64)
        self.cond_line_idx = np.fromiter((line_to_idx[l] for l in train_conds.line), dtype=np.int64)

        if allowed_cond_ids is None:
            self.allowed_mask = np.ones(len(train_conds), dtype=bool)
        else:
            allowed_set = set(int(x) for x in allowed_cond_ids)
            if not allowed_set.issubset(set(int(c) for c in self.cond_ids)):
                raise ValueError('StreamingRawCountTahoeDataset forbids non-train cond_ids')
            self.allowed_mask = np.fromiter((int(c) in allowed_set for c in self.cond_ids), dtype=bool)
        if not self.allowed_mask.any():
            raise ValueError('Empty allowed_cond_ids for StreamingRawCountTahoeDataset')

    def _sample_dmso_rows(self, n_ctrl, dmso_state, rng):
        if dmso_state['data'] is None or dmso_state['uses'] >= 48:
            shard_list = dmso_state['shards']
            for _ in range(len(shard_list)):
                sid = shard_list[dmso_state['pos'] % len(shard_list)]
                dmso_state['pos'] += 1
                loaded = self.raw_dmso_store.load_shard(sid)
                if loaded is not None:
                    dmso_state['data'] = loaded
                    dmso_state['uses'] = 0
                    break
        if dmso_state['data'] is None:
            raise RuntimeError('RawTrainDMSOCountStore yielded no matching DMSO rows')
        csr, libs, lidxs = dmso_state['data']
        dmso_state['uses'] += 1
        pick = rng.integers(0, csr.shape[0], size=n_ctrl)
        return (
            torch.from_numpy(csr[pick].toarray().astype(np.float32, copy=False)),
            torch.from_numpy(libs[pick].astype(np.float32, copy=False)),
            torch.from_numpy(lidxs[pick]),
        )

    def _yield_batches(self, buf_csr, buf_lib, buf_meta, rng, dmso_state, *, drop_tail_below=None):
        min_tail = max(2, self.batch_size // 4) if drop_tail_below is None else int(drop_tail_below)
        n = len(buf_meta)
        perm = rng.permutation(n)
        for start in range(0, n, self.batch_size):
            idx = perm[start:start + self.batch_size]
            if len(idx) < min_tail:
                continue
            cpos = buf_meta[idx]
            x_pert = torch.from_numpy(buf_csr[idx].toarray().astype(np.float32, copy=False))
            lib_pert = torch.from_numpy(buf_lib[idx].astype(np.float32, copy=False))
            d_pert = torch.from_numpy(self.cond_drug_idx[cpos])
            l_pert = torch.from_numpy(self.cond_line_idx[cpos])
            z_pert = torch.from_numpy(self.cond_doses[cpos])
            cids = torch.from_numpy(self.cond_ids[cpos])

            if self.dmso_fraction > 0.0:
                n_ctrl = max(1, int(round(len(idx) * self.dmso_fraction)))
                xd, ld, lid = self._sample_dmso_rows(n_ctrl, dmso_state, rng)
                x_all = torch.cat([x_pert, xd], dim=0)
                lib_all = torch.cat([lib_pert, ld], dim=0)
                l_all = torch.cat([l_pert, lid], dim=0)
                d_all = torch.cat([d_pert, torch.zeros(n_ctrl, dtype=torch.long)], dim=0)
                z_all = torch.cat([z_pert, torch.zeros(n_ctrl, dtype=torch.float32)], dim=0)
                shuf = torch.as_tensor(rng.permutation(len(x_all)), dtype=torch.long)
                yield dict(
                    x_counts=x_all[shuf], library=lib_all[shuf], line_idx=l_all[shuf],
                    drug_idx=d_all[shuf], dose=z_all[shuf],
                    pert_cond_ids=cids, pert_count=len(idx), dmso_count=n_ctrl,
                )
            else:
                yield dict(
                    x_counts=x_pert, library=lib_pert, line_idx=l_pert,
                    drug_idx=d_pert, dose=z_pert,
                    pert_cond_ids=cids, pert_count=len(idx), dmso_count=0,
                )

    def __iter__(self):
        reader = RoleFileReader(self.cohort_dir, roles=('train',))
        info = torch.utils.data.get_worker_info()
        worker_id = info.id if info is not None else 0
        num_workers = info.num_workers if info is not None else 1

        worker_files = shard_file_ids(len(reader.paths), self.seed, self.epoch, worker_id, num_workers, salt=53)
        rng = np.random.default_rng([self.seed, self.epoch, worker_id, 53])
        max_per_worker = math.ceil(self.max_cells / num_workers) if self.max_cells is not None else None

        dmso_state = None
        if self.dmso_fraction > 0.0:
            w_shards = shard_file_ids(len(self.raw_dmso_store.train_shards), self.seed, self.epoch, worker_id, num_workers, salt=157)
            shard_ids = [self.raw_dmso_store.train_shards[i] for i in w_shards]
            if not shard_ids:
                shard_ids = list(self.raw_dmso_store.train_shards)
            dmso_state = dict(shards=shard_ids, pos=0, data=None, uses=0)

        yielded = 0
        buf_csrs, buf_libs, buf_metas, buf_len = [], [], [], 0
        for file_id in worker_files:
            if max_per_worker is not None and yielded >= max_per_worker:
                break
            rows, destinations = reader.selection(int(file_id))
            if not len(rows):
                continue
            valid = (destinations >= self.row_min) & (destinations < self.row_max)
            if not valid.any():
                continue
            rows, destinations = rows[valid], destinations[valid]
            cpos = np.searchsorted(self.stop_rows, destinations, side='right')
            keep = self.allowed_mask[cpos]
            if not keep.any():
                continue
            rows, cpos = rows[keep], cpos[keep]

            with pq.ParquetFile(reader.paths[int(file_id)]) as parquet:
                for begin, end, counts, library in _iter_sorted_rows(
                    parquet, rows, reader.token_map, reader.n_genes, self.read_chunk
                ):
                    csr = counts.tocsr().astype(np.float32)
                    buf_csrs.append(csr)
                    buf_libs.append(library.astype(np.float32, copy=False))
                    buf_metas.append(cpos[begin:end])
                    buf_len += csr.shape[0]
                    if buf_len >= self.shuffle_buffer:
                        merged = sparse.vstack(buf_csrs, format='csr')
                        libs = np.concatenate(buf_libs)
                        metas = np.concatenate(buf_metas)
                        buf_csrs.clear()
                        buf_libs.clear()
                        buf_metas.clear()
                        buf_len = 0
                        for batch in self._yield_batches(merged, libs, metas, rng, dmso_state):
                            yield batch
                            yielded += len(batch['dose'])
                            if max_per_worker is not None and yielded >= max_per_worker:
                                break
                if max_per_worker is not None and yielded >= max_per_worker:
                    break

        if buf_len > 0 and (max_per_worker is None or yielded < max_per_worker):
            merged = sparse.vstack(buf_csrs, format='csr')
            libs = np.concatenate(buf_libs)
            metas = np.concatenate(buf_metas)
            for batch in self._yield_batches(merged, libs, metas, rng, dmso_state):
                yield batch
                yielded += len(batch['dose'])
                if max_per_worker is not None and yielded >= max_per_worker:
                    break


def verify_perturbnet_implementation_gate(wrapper, batch, unseen_drug_idx=None, swap_drug_idx=None):
    """Verify NB/ZINB log-prob finiteness, cINN exact invertibility, grads, and shared-noise drug swap."""
    device = next(wrapper.parameters()).device
    clone = copy.deepcopy(wrapper).to(device)
    x_counts = batch['x_counts'].to(device)
    libs = batch['library'].to(device)
    d_idx = batch['drug_idx'].to(device)
    l_idx = batch['line_idx'].to(device)
    dose = batch['dose'].to(device)
    if len(x_counts) < 4:
        raise RuntimeError('PerturbNet gate requires >= 4 rows for BatchNorm & ActNorm init')

    clone.scvi.train()
    clone.scvi.zero_grad(set_to_none=True)
    elbo, recon, kl = clone.scvi.elbo_loss(x_counts, l_idx, libs)
    if not (torch.isfinite(elbo) and torch.isfinite(recon) and torch.isfinite(kl)):
        raise RuntimeError(f'Non-finite scVI ELBO: {(elbo, recon, kl)}')
    elbo.backward()
    scvi_gn = float(sum(float(p.grad.norm().item()) ** 2 for p in clone.scvi.parameters() if p.grad is not None) ** 0.5)
    if scvi_gn <= 0.0:
        raise RuntimeError('Zero gradient norm on Stage 1 LineConditionedSCVI')

    clone.scvi.eval()
    clone.flow.train()
    clone.flow.zero_grad(set_to_none=True)
    flow_loss = clone.flow_nll_step(x_counts, d_idx, dose, l_idx)
    if not torch.isfinite(flow_loss):
        raise RuntimeError(f'Non-finite cINN NLL loss: {flow_loss.item()}')
    flow_loss.backward()
    flow_gn = float(sum(float(p.grad.norm().item()) ** 2 for p in clone.flow.parameters() if p.grad is not None) ** 0.5)
    if flow_gn <= 0.0:
        raise RuntimeError('Zero gradient norm on Stage 2 cINN')

    clone.eval()
    with torch.no_grad():
        _, _, z = clone.scvi.encode(x_counts, l_idx)
        cond = clone.build_condition(d_idx, dose, l_idx)
        zz, _ = clone.flow(z[:, :, None, None], cond)
        z_rec = clone.flow.reverse(zz, cond).squeeze(-1).squeeze(-1)
        inv_err = float((z - z_rec).abs().max().item())
        if inv_err > 1e-4:
            raise RuntimeError(f'PerturbNet cINN invertibility violated: max_abs_err={inv_err}')

        swap_i = int(swap_drug_idx) if swap_drug_idx is not None else int((d_idx[0].item() + 1) % len(clone.fcfp4))
        da = d_idx[:1].expand(len(libs))
        db = torch.full_like(da, swap_i)
        ll = l_idx[:1].expand(len(libs))
        dz = dose[:1].clamp_min(0.5).expand(len(libs))
        eps = torch.randn((len(libs), clone.n_latent, 1, 1), device=device)
        za = clone.flow.reverse(eps, clone.build_condition(da, dz, ll)).squeeze(-1).squeeze(-1)
        zb = clone.flow.reverse(eps, clone.build_condition(db, dz, ll)).squeeze(-1).squeeze(-1)
        xa = clone.scvi.sample_from_z(za, ll, libs.reshape(-1, 1), pre_sample_only=True)
        xb = clone.scvi.sample_from_z(zb, ll, libs.reshape(-1, 1), pre_sample_only=True)
        swap_cp10k_diff = float((xa - xb).abs().mean().item())
        if swap_cp10k_diff <= 1e-5:
            raise RuntimeError(f'PerturbNet shared-noise drug swap produced degenerate shift: {swap_cp10k_diff}')

        if unseen_drug_idx is not None:
            du = torch.full_like(da, int(unseen_drug_idx))
            g = torch.Generator(device=device).manual_seed(11)
            xu = clone.sample_cells(libs, du, dz, ll, generator=g, pre_sample_only=False)
            if not torch.isfinite(xu).all() or float(xu.min().item()) < 0.0:
                raise RuntimeError('PerturbNet unseen-drug sampling returned non-finite or negative values')

    return dict(
        scvi_elbo=float(elbo.item()),
        scvi_grad_norm=scvi_gn,
        flow_nll=float(flow_loss.item()),
        flow_grad_norm=flow_gn,
        cinn_invert_max_err=inv_err,
        shared_noise_swap_diff=swap_cp10k_diff,
    )


@torch.no_grad()
def evaluate_stage1_vae_reconstruction(wrapper, train_batches, device):
    """Evaluate trained Stage-1 LineConditionedSCVI reconstruction & sampled count moments on training batches."""
    wrapper.scvi.eval()
    elbos, recons, kls, maes, pearsons = [], [], [], [], []
    obs_zeros, samp_zeros, obs_means, samp_means = [], [], [], []
    for bi, batch in enumerate(train_batches):
        x_c = batch['x_counts'].to(device)
        libs = batch['library'].to(device)
        l_idx = batch['line_idx'].to(device)
        elbo, recon, kl = wrapper.scvi.elbo_loss(x_c, l_idx, libs, kl_weight=1.0)
        qz_m, _, z = wrapper.scvi.encode(x_c, l_idx)
        rec_cp = wrapper.scvi.expected_cp10k(qz_m, l_idx, libs)
        samp_cp = wrapper.scvi.sample_from_z(z, l_idx, libs.reshape(-1, 1), pre_sample_only=False)
        obs_cp = x_c / libs.reshape(-1, 1).clamp_min(1.0) * 10000.0
        lp_rec = torch.log1p(rec_cp)
        lp_obs = torch.log1p(obs_cp)
        maes.append(float((lp_rec - lp_obs).abs().mean().item()))
        a = lp_rec - lp_rec.mean(dim=-1, keepdim=True)
        b = lp_obs - lp_obs.mean(dim=-1, keepdim=True)
        denom = (a.pow(2).sum(dim=-1).sqrt() * b.pow(2).sum(dim=-1).sqrt()).clamp_min(1e-8)
        pearsons.append(float(((a * b).sum(dim=-1) / denom).mean().item()))
        obs_zeros.append(float((x_c == 0).float().mean().item()))
        samp_zeros.append(float((samp_cp == 0).float().mean().item()))
        obs_means.append(float(obs_cp.mean().item()))
        samp_means.append(float(samp_cp.mean().item()))
        elbos.append(float(elbo.item()))
        recons.append(float(recon.item()))
        kls.append(float(kl.item()))
    return dict(
        evaluation_scope='training_batches_reconstruction_diagnostic',
        n_batches=len(train_batches),
        elbo=float(np.mean(elbos)),
        recon_nll=float(np.mean(recons)),
        kl=float(np.mean(kls)),
        log1p_cp10k_mae=float(np.mean(maes)),
        log1p_cp10k_cell_pearson_r=float(np.mean(pearsons)),
        obs_zero_frac=float(np.mean(obs_zeros)),
        sampled_zero_frac=float(np.mean(samp_zeros)),
        obs_mean_cp10k=float(np.mean(obs_means)),
        sampled_mean_cp10k=float(np.mean(samp_means)),
    )


def _predict_supported_cells(wrapper, manifest, dmso_libraries, drug_to_idx, line_to_idx, seed, device,
                             *, batch_conds=16, pre_sample_only=False, shared_dmso_libs=None,
                             use_global_dmso_lib_fallback=False, stats_out=None):
    out = np.full((len(manifest), N_PRED_CELLS, wrapper.config['x_dim']), 10000.0 / wrapper.config['x_dim'],
                  dtype=np.float32)
    supported_tasks = {'new_drug', 'combo', 'internal_new_drug', 'internal_combo'}
    task_col = 'internal_role' if 'internal_role' in manifest.columns else 'task'
    sup_indices = np.flatnonzero(manifest[task_col].isin(supported_tasks).to_numpy())
    if not len(sup_indices):
        if stats_out is not None:
            stats_out.update(zero_count_fallback_cells=0, total_predicted_cells=0, zero_count_fallback_rate=0.0)
        return out

    pools = manifest.dmso_pool_id.to_numpy()
    cids_all = manifest.cond_id.to_numpy(dtype=np.int64)
    doses = manifest.dose.to_numpy(dtype=np.float32)
    all_global_libs = np.concatenate(list(dmso_libraries.values())) if use_global_dmso_lib_fallback else None
    t_gen = torch.Generator(device=device)
    devs = [device] if torch.device(device).type == 'cuda' else []
    wrapper.eval()

    zero_fallbacks = 0
    total_cells = 0
    with torch.inference_mode():
        for start in range(0, len(sup_indices), batch_conds):
            sel = sup_indices[start:start + batch_conds]
            m = len(sel)
            libs = np.concatenate([
                np.random.default_rng([int(seed), int(cids_all[idx]), 41]).choice(
                    all_global_libs if use_global_dmso_lib_fallback else dmso_libraries[int(pools[idx])],
                    size=N_PRED_CELLS, replace=True,
                )
                for idx in sel
            ], axis=0).astype(np.float32)
            eps_list = []
            for idx in sel:
                t_gen.manual_seed(_cond_subseed(seed, int(cids_all[idx]), 71))
                eps_list.append(torch.randn((N_PRED_CELLS, wrapper.n_latent, 1, 1), device=device,
                                            dtype=torch.float32, generator=t_gen))
            eps = torch.cat(eps_list, dim=0)
            libs_t = torch.from_numpy(libs).to(device)
            d_idxs = np.array([drug_to_idx[manifest.drug.iloc[idx]] for idx in sel], dtype=np.int64)
            l_idxs = np.array([line_to_idx[manifest.line.iloc[idx]] for idx in sel], dtype=np.int64)
            d_t = torch.as_tensor(np.repeat(d_idxs, N_PRED_CELLS), dtype=torch.long, device=device)
            l_t = torch.as_tensor(np.repeat(l_idxs, N_PRED_CELLS), dtype=torch.long, device=device)
            z_t = torch.as_tensor(np.repeat(doses[sel], N_PRED_CELLS), dtype=torch.float32, device=device)
            cond = wrapper.build_condition(d_t, z_t, l_t)
            z_gen = wrapper.flow.reverse(eps, cond).squeeze(-1).squeeze(-1)

            if pre_sample_only:
                cp = wrapper.scvi.sample_from_z(z_gen, l_t, libs_t.reshape(-1, 1), pre_sample_only=True)
                out[sel] = cp.cpu().numpy().reshape(m, N_PRED_CELLS, -1)
            else:
                cp_chunks = []
                for bi, idx in enumerate(sel):
                    sl = slice(bi * N_PRED_CELLS, (bi + 1) * N_PRED_CELLS)
                    c_seed = int(_cond_subseed(seed, int(cids_all[idx]), 97) & 0x7FFFFFFF)
                    with torch.random.fork_rng(devices=devs):
                        torch.manual_seed(c_seed)
                        cp_i, n_zero = wrapper.scvi.sample_from_z(
                            z_gen[sl], l_t[sl], libs_t[sl].reshape(-1, 1),
                            pre_sample_only=False, track_zero_fallbacks=True,
                        )
                    zero_fallbacks += n_zero
                    total_cells += N_PRED_CELLS
                    cp_chunks.append(cp_i.cpu().numpy())
                out[sel] = np.stack(cp_chunks, axis=0)

    if pre_sample_only and shared_dmso_libs is not None:
        out[sup_indices] = shared_poisson_from_intensity(
            out[sup_indices], pools[sup_indices], shared_dmso_libs, seed,
            device=device, cond_ids=cids_all[sup_indices],
        )
    if stats_out is not None:
        stats_out.update(
            zero_count_fallback_cells=int(zero_fallbacks),
            total_predicted_cells=int(total_cells),
            zero_count_fallback_rate=float(zero_fallbacks / max(total_cells, 1)),
        )
    return out


class PerturbNetOfficialPredictor:
    """Official 3-seed predictor for native PerturbNet-Morgan on supported tasks (new_drug, combo)."""

    def __init__(self, wrapper, manifest, dmso_libraries, drug_to_idx, line_to_idx, device,
                 *, poisson_sensitivity=False, use_global_dmso_lib_fallback=False, cond_batch=16):
        self.wrapper = wrapper.eval()
        self.manifest = manifest.reset_index(drop=True)
        self.ids = pd.Index(self.manifest.cond_id)
        self.dmso_libraries = dmso_libraries
        self.drug_to_idx = drug_to_idx
        self.line_to_idx = line_to_idx
        self.device = device
        self.poisson_sensitivity = poisson_sensitivity
        self.use_global_dmso_lib_fallback = use_global_dmso_lib_fallback
        self.cond_batch = cond_batch
        self.zero_fallback_cells = 0
        self.total_predicted_cells = 0

    def __call__(self, seed, cond_ids):
        rows = self.ids.get_indexer(cond_ids)
        if np.any(rows < 0):
            raise ValueError('Requested cond_id missing from validation manifest')
        sub = self.manifest.iloc[rows]
        st = {}
        preds = _predict_supported_cells(
            self.wrapper, sub, self.dmso_libraries, self.drug_to_idx, self.line_to_idx,
            seed, self.device, batch_conds=self.cond_batch,
            pre_sample_only=self.poisson_sensitivity,
            shared_dmso_libs=self.dmso_libraries if self.poisson_sensitivity else None,
            use_global_dmso_lib_fallback=self.use_global_dmso_lib_fallback,
            stats_out=st,
        )
        self.zero_fallback_cells += st.get('zero_count_fallback_cells', 0)
        self.total_predicted_cells += st.get('total_predicted_cells', 0)
        return preds


def mask_perturbnet_na_tasks(report):
    """Set unsupported zero-shot unseen-line tasks, supplements, and outer mean4 to explicit None (N/A)."""
    for t in PERTURBNET_NA_TASKS:
        if t in report.get('tasks', {}):
            report['tasks'][t] = None
    for s in list(report.get('supplements', {})):
        report['supplements'][s] = None
    report['overall_score'] = None
    report['supported_tasks'] = list(PERTURBNET_SUPPORTED_TASKS)
    report['na_tasks'] = list(PERTURBNET_NA_TASKS)
    report['na_reason'] = 'Native PerturbNet-Morgan conditions both scVI and cINN on indexed known cell lines.'
    return report


def _save_perturbnet_checkpoint(path, wrapper, line_names, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as partial:
        torch.save(dict(
            config=wrapper.config,
            fcfp4=wrapper.fcfp4.cpu().numpy(),
            line_names=list(line_names),
            model=wrapper.state_dict(),
            meta=meta,
        ), partial)


def load_perturbnet_checkpoint(path, device='cuda', root=DEFAULT_ROOT):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ckpt['config']
    wrapper = PerturbNetMorganWrapper(
        ckpt['fcfp4'],
        n_lines=cfg['n_lines'],
        x_dim=cfg['x_dim'],
        preset_cfg=cfg,
        root=root,
    )
    wrapper.load_state_dict(ckpt['model'])
    return wrapper.to(device).eval().requires_grad_(False), list(ckpt['line_names']), ckpt.get('meta', {})


def train_perturbnet(
    root=DEFAULT_ROOT,
    out_dir=None,
    *,
    mode='full',
    preset='A_pn_z10_nb',
    scvi_steps=48000,
    flow_steps=64000,
    stage1_dmso_fraction=0.10,
    batch_size=1024,
    num_workers=4,
    eval_every=4000,
    seed=42,
    device='cuda',
):
    if preset not in PERTURBNET_PRESETS:
        raise ValueError(f'Unknown PerturbNet preset {preset!r}; expected {tuple(PERTURBNET_PRESETS)}')
    root = Path(root)
    gen = root / GEN_DIR
    out_dir = Path(out_dir) if out_dir is not None else root / 'Runs' / 'Baselines_v2' / f'perturbnet_{mode}_{preset}'
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)

    with np.load(gen / 'drug_features' / NATIVE_DRUG_FILE) as df:
        drug_labels = df['drug_labels']
        splits = df['splits']
        fcfp4 = df['prnet_fcfp4']
    drug_to_idx = {str(lbl): i for i, lbl in enumerate(drug_labels)}

    conditions = pd.read_parquet(gen / 'cohort' / 'conditions.parquet')
    dmso_pools = pd.read_parquet(gen / 'cohort' / 'dmso_pools.parquet')
    dmso_store = DMSOPoolStore(gen / 'summaries' / 'dmso_tv_csr', dmso_pools, allowed_roles=('train',))
    dmso_libs, _ = load_allowed_dmso_libraries(root, allowed=('train',))
    train_lines = sorted(conditions[conditions.role == 'train'].line.unique())
    line_to_idx = {l: i for i, l in enumerate(train_lines)}

    internal_cache_npz = None
    internal_manifest = None
    pca = None
    allowed_cond_ids = None
    allowed_lines = None
    if mode == 'internal':
        split_path = out_dir.parent / 'internal_splits.parquet'
        internal_df = pd.read_parquet(split_path) if split_path.is_file() else build_internal_splits(conditions, seed=42)
        if not split_path.is_file():
            internal_df.to_parquet(split_path, index=False)
        it_df = internal_df[internal_df.internal_role == 'internal_train']
        allowed_cond_ids = it_df.cond_id.to_numpy()
        allowed_lines = set(it_df.line.unique())
        cache_npz_path = out_dir.parent / 'internal_val_cache.npz'
        if not cache_npz_path.is_file():
            build_internal_val_cache(root, cache_npz_path, internal_df, dmso_store, seed=42)
        internal_cache_npz = np.load(cache_npz_path)
        internal_manifest = pd.read_parquet(cache_npz_path.with_suffix('.parquet')).sort_values('local_idx')
        with np.load(gen / 'eval_reference' / 'pca_64.npz') as arc:
            pca = {k: arc[k] for k in ('center', 'basis', 'scale', 'directions')}
        unseen_drugs = set(internal_df[internal_df.internal_role == 'internal_new_drug'].drug.unique())
        unseen_drug_idx = drug_to_idx[sorted(unseen_drugs)[0]]
    else:
        unseen_drug_idx = [i for i, s in enumerate(splits) if str(s) == 'validation'][0]

    raw_dmso_store = None
    if float(stage1_dmso_fraction) > 0.0:
        raw_dmso_store = RawTrainDMSOCountStore(
            root / 'ProcessedData' / 'tahoe_full_vae', line_to_idx, allowed_lines=allowed_lines
        )

    torch.manual_seed(seed)
    wrapper = PerturbNetMorganWrapper(
        fcfp4, n_lines=len(train_lines), preset_cfg=PERTURBNET_PRESETS[preset], root=root,
    ).to(device)
    n_params_scvi = sum(p.numel() for p in wrapper.scvi.parameters() if p.requires_grad)
    n_params_flow = sum(p.numel() for p in wrapper.flow.parameters() if p.requires_grad)

    t0 = time.time()
    gate_result = None
    devs = [device] if device.type == 'cuda' else []

    opt_scvi = torch.optim.AdamW(wrapper.scvi.parameters(), lr=wrapper.config['scvi_lr'], weight_decay=1e-6)
    s1_step, s1_epoch = 0, 0
    s1_pert_cells, s1_dmso_cells = 0, 0
    s1_seen_conds = set()
    elbo_acc = []
    train_recon_batches = []
    while s1_step < scvi_steps:
        ds = StreamingRawCountTahoeDataset(
            gen / 'cohort', conditions, drug_to_idx, line_to_idx,
            allowed_cond_ids=allowed_cond_ids,
            raw_dmso_store=raw_dmso_store, dmso_fraction=stage1_dmso_fraction,
            batch_size=batch_size, seed=seed, epoch=s1_epoch,
        )
        loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=num_workers,
                                             prefetch_factor=2 if num_workers else None)
        ep_batches = 0
        for batch in loader:
            ep_batches += 1
            if gate_result is None:
                with torch.random.fork_rng(devices=devs):
                    gate_result = verify_perturbnet_implementation_gate(
                        wrapper, batch, unseen_drug_idx=unseen_drug_idx, swap_drug_idx=unseen_drug_idx,
                    )
                print(f'[PerturbNet {mode} {preset}] impl_gate PASSED: invert_err={gate_result["cinn_invert_max_err"]:.2e} '
                      f'swap={gate_result["shared_noise_swap_diff"]:.4f}', flush=True)
            if len(train_recon_batches) < 8:
                train_recon_batches.append({k: batch[k] for k in ('x_counts', 'library', 'line_idx')})
            wrapper.scvi.train()
            x_c = batch['x_counts'].to(device, non_blocking=True)
            libs = batch['library'].to(device, non_blocking=True)
            l_idx = batch['line_idx'].to(device, non_blocking=True)

            kl_w = min(1.0, (s1_step + 1) / max(1, int(0.3 * scvi_steps)))
            opt_scvi.zero_grad(set_to_none=True)
            elbo, recon, kl = wrapper.scvi.elbo_loss(x_c, l_idx, libs, kl_weight=kl_w)
            if not torch.isfinite(elbo):
                raise RuntimeError(f'Non-finite scVI ELBO at step {s1_step}: {elbo.item()}')
            elbo.backward()
            torch.nn.utils.clip_grad_norm_(wrapper.scvi.parameters(), 10.0)
            opt_scvi.step()

            s1_step += 1
            s1_pert_cells += int(batch.get('pert_count', len(x_c)))
            s1_dmso_cells += int(batch.get('dmso_count', 0))
            if 'pert_cond_ids' in batch:
                s1_seen_conds.update(batch['pert_cond_ids'].tolist())
            elbo_acc.append(float(elbo.item()))
            if s1_step % 500 == 0 or s1_step == scvi_steps:
                print(f'[PerturbNet-Stage1 {mode} {preset}] step={s1_step}/{scvi_steps} '
                      f'elbo={np.mean(elbo_acc):.3f} pert={s1_pert_cells:,} dmso={s1_dmso_cells:,}', flush=True)
                elbo_acc.clear()
            if s1_step >= scvi_steps:
                break
        if ep_batches == 0:
            raise RuntimeError(f'StreamingRawCountTahoeDataset yielded 0 batches on Stage 1 epoch {s1_epoch}')
        s1_epoch += 1

    stage1_train_recon = evaluate_stage1_vae_reconstruction(wrapper, train_recon_batches, device)
    print(f'[PerturbNet-Stage1 {mode} {preset}] train_batch_recon: '
          f'r={stage1_train_recon["log1p_cp10k_cell_pearson_r"]:.4f} '
          f'zero_obs={stage1_train_recon["obs_zero_frac"]:.3f} zero_samp={stage1_train_recon["sampled_zero_frac"]:.3f}',
          flush=True)
    wrapper.scvi.eval().requires_grad_(False)

    opt_flow = torch.optim.Adam(wrapper.flow.parameters(), lr=wrapper.config['flow_lr'], betas=(0.5, 0.9), amsgrad=True)
    sched_flow = torch.optim.lr_scheduler.CosineAnnealingLR(opt_flow, T_max=flow_steps, eta_min=wrapper.config['flow_lr'] * 0.05)
    s2_step, s2_epoch, s2_pert_cells = 0, 100, 0
    s2_seen_conds = set()
    best_sel = -1e9
    saved_best_this_run = False
    if mode == 'internal':
        (out_dir / 'best.pt').unlink(missing_ok=True)
    history = []
    nll_acc = []

    while s2_step < flow_steps:
        ds = StreamingRawCountTahoeDataset(
            gen / 'cohort', conditions, drug_to_idx, line_to_idx,
            allowed_cond_ids=allowed_cond_ids, dmso_fraction=0.0,
            batch_size=batch_size, seed=seed, epoch=s2_epoch,
        )
        loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=num_workers,
                                             prefetch_factor=2 if num_workers else None)
        ep_batches = 0
        for batch in loader:
            ep_batches += 1
            wrapper.flow.train()
            x_c = batch['x_counts'].to(device, non_blocking=True)
            d_idx = batch['drug_idx'].to(device, non_blocking=True)
            l_idx = batch['line_idx'].to(device, non_blocking=True)
            dose = batch['dose'].to(device, non_blocking=True)

            opt_flow.zero_grad(set_to_none=True)
            nll = wrapper.flow_nll_step(x_c, d_idx, dose, l_idx)
            if not torch.isfinite(nll):
                raise RuntimeError(f'Non-finite cINN NLL at step {s2_step}: {nll.item()}')
            nll.backward()
            torch.nn.utils.clip_grad_norm_(wrapper.flow.parameters(), 5.0)
            opt_flow.step()
            sched_flow.step()

            s2_step += 1
            s2_pert_cells += len(x_c)
            if 'pert_cond_ids' in batch:
                s2_seen_conds.update(batch['pert_cond_ids'].tolist())
            nll_acc.append(float(nll.item()))
            if s2_step % 500 == 0 or s2_step == flow_steps:
                elapsed = time.time() - t0
                print(f'[PerturbNet-Stage2 {mode} {preset}] step={s2_step}/{flow_steps} '
                      f'nll={np.mean(nll_acc):.4f} elapsed={elapsed/60:.1f}m', flush=True)
                nll_acc.clear()

            if mode == 'internal' and (s2_step % eval_every == 0 or s2_step == flow_steps):
                pred_cp = _predict_supported_cells(
                    wrapper, internal_manifest, dmso_libs, drug_to_idx, line_to_idx, 71042, device
                )
                ev = score_internal_cache(internal_cache_npz, internal_manifest, pred_cp, pca,
                                          tasks=('internal_new_drug', 'internal_combo'))
                sel = ev['mean_selection_index']
                history.append(dict(step=s2_step, mean_selection_index=sel, tasks=ev['tasks']))
                print(f'[PerturbNet {mode} {preset}] internal_eval step={s2_step} sel_2task={sel:.3f} '
                      + ' '.join(f'{k}={v["selection_index"]:.2f}' for k, v in ev['tasks'].items()), flush=True)
                if sel is not None and math.isfinite(float(sel)) and float(sel) > best_sel:
                    best_sel = float(sel)
                    saved_best_this_run = True
                    _save_perturbnet_checkpoint(out_dir / 'best.pt', wrapper, train_lines,
                                                dict(s1_step=s1_step, s2_step=s2_step, best_sel=best_sel, preset=preset))

            if s2_step >= flow_steps:
                break
        if ep_batches == 0:
            raise RuntimeError(f'StreamingRawCountTahoeDataset yielded 0 batches on Stage 2 epoch {s2_epoch}')
        s2_epoch += 1

    elapsed = time.time() - t0
    meta = dict(
        model='PerturbNet-Morgan', mode=mode, preset=preset, seed=int(seed),
        surrogate_objective_name='wave1_internal_fast_surrogate_index' if mode == 'internal' else None,
        scvi_steps=s1_step, flow_steps=s2_step,
        stage1_dmso_fraction=float(stage1_dmso_fraction), stage2_dmso_fraction=0.0,
        stage1_pert_cells=int(s1_pert_cells), stage1_dmso_cells=int(s1_dmso_cells),
        stage2_pert_cells=int(s2_pert_cells),
        cells_drawn=int(s1_pert_cells + s1_dmso_cells + s2_pert_cells),
        distinct_conditions_seen_stage1=int(len(s1_seen_conds)),
        distinct_conditions_seen_stage2=int(len(s2_seen_conds)),
        stage1_train_batch_reconstruction=stage1_train_recon,
        wall_seconds=float(elapsed), gpu_hours=float(elapsed / 3600.0),
        n_params_scvi=int(n_params_scvi), n_params_flow=int(n_params_flow),
        n_trainable_params=int(n_params_scvi + n_params_flow),
        best_internal_sel=float(best_sel) if mode == 'internal' else None,
        saved_best_this_run=bool(saved_best_this_run) if mode == 'internal' else True,
        impl_gate=gate_result, history=history,
    )
    if mode == 'internal' and (not saved_best_this_run or not math.isfinite(best_sel) or not (out_dir / 'best.pt').is_file()):
        raise RuntimeError(f'PerturbNet Stage A ({preset}) produced no valid finite best.pt')
    _save_perturbnet_checkpoint(out_dir / 'last.pt', wrapper, train_lines, meta)
    if mode == 'full':
        _save_perturbnet_checkpoint(out_dir / 'best.pt', wrapper, train_lines, meta)
    write_json(out_dir / 'train_summary.json', meta)
    return out_dir / 'best.pt'


def eval_official_perturbnet(root=DEFAULT_ROOT, *, ckpt, out_native, out_poisson=None,
                             out_global_dmso_lib=None, raw_out=None, split='validation', device='cuda', cond_batch=16):
    spec = resolve_eval_split(split)
    root = Path(root)
    gen = root / GEN_DIR
    ref = gen / 'eval_reference' / spec['ref_name']
    manifest = pd.read_parquet(ref / 'public_manifest.parquet').sort_values('local_idx')
    dmso_libs, _ = load_allowed_dmso_libraries(root, allowed=spec['allowed_roles'])

    with np.load(gen / 'drug_features' / NATIVE_DRUG_FILE) as df:
        drug_to_idx = {str(lbl): i for i, lbl in enumerate(df['drug_labels'])}

    wrapper, train_lines, meta = load_perturbnet_checkpoint(ckpt, device=device, root=root)
    line_to_idx = {l: i for i, l in enumerate(train_lines)}

    predictor = PerturbNetOfficialPredictor(wrapper, manifest, dmso_libs, drug_to_idx, line_to_idx,
                                            torch.device(device), poisson_sensitivity=False, cond_batch=cond_batch)
    report_native = mask_perturbnet_na_tasks(evaluate_predictions(ref, predictor, scale='cp10k', batch_size=32, raw_out=raw_out))
    report_native['model_meta'] = dict(
        model='PerturbNet-Morgan', split=spec['ref_name'], preset=meta.get('preset'),
        readout='native_scvi_nb_zinb_matched_dmso_lib',
        n_params=meta.get('n_trainable_params'), gpu_hours=meta.get('gpu_hours'), cells_drawn=meta.get('cells_drawn'),
        zero_count_fallback_policy='substitute_expected_cp10k_profile_if_sampled_row_sum_is_zero',
        zero_count_fallback_cells=int(predictor.zero_fallback_cells),
        total_predicted_cells=int(predictor.total_predicted_cells),
        zero_count_fallback_rate=float(predictor.zero_fallback_cells / max(predictor.total_predicted_cells, 1)),
    )
    Path(out_native).parent.mkdir(parents=True, exist_ok=True)
    write_json(Path(out_native), report_native)

    if out_poisson is not None:
        sens_pred = PerturbNetOfficialPredictor(wrapper, manifest, dmso_libs, drug_to_idx, line_to_idx,
                                                torch.device(device), poisson_sensitivity=True, cond_batch=cond_batch)
        report_pois = mask_perturbnet_na_tasks(evaluate_predictions(ref, sens_pred, scale='cp10k', batch_size=32))
        report_pois['model_meta'] = dict(
            model='PerturbNet-Morgan', split=spec['ref_name'], preset=meta.get('preset'),
            readout='shared_poisson_from_mean_intensity',
        )
        write_json(Path(out_poisson), report_pois)

    if out_global_dmso_lib is not None:
        train_libs_only, _ = load_allowed_dmso_libraries(root, allowed=('train',))
        glob_pred = PerturbNetOfficialPredictor(wrapper, manifest, train_libs_only, drug_to_idx, line_to_idx,
                                                torch.device(device), poisson_sensitivity=False,
                                                use_global_dmso_lib_fallback=True, cond_batch=cond_batch)
        report_glob = mask_perturbnet_na_tasks(evaluate_predictions(ref, glob_pred, scale='cp10k', batch_size=32))
        report_glob['model_meta'] = dict(
            model='PerturbNet-Morgan',
            split=spec['ref_name'],
            preset=meta.get('preset'),
            readout='train_global_dmso_library_sensitivity',
            zero_count_fallback_cells=int(glob_pred.zero_fallback_cells),
            zero_count_fallback_rate=float(glob_pred.zero_fallback_cells / max(glob_pred.total_predicted_cells, 1)),
        )
        write_json(Path(out_global_dmso_lib), report_glob)
    return report_native


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    tr = sub.add_parser('train')
    tr.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    tr.add_argument('--out-dir', type=Path)
    tr.add_argument('--mode', choices=('internal', 'full'), required=True)
    tr.add_argument('--preset', default='A_pn_z10_nb', choices=tuple(PERTURBNET_PRESETS))
    tr.add_argument('--scvi-steps', type=int, default=48000)
    tr.add_argument('--flow-steps', type=int, default=64000)
    tr.add_argument('--stage1-dmso-fraction', type=float, default=0.10)
    tr.add_argument('--batch-size', type=int, default=1024)
    tr.add_argument('--num-workers', type=int, default=4)
    tr.add_argument('--eval-every', type=int, default=4000)
    tr.add_argument('--seed', type=int, default=42)
    tr.add_argument('--device', default='cuda')

    ev = sub.add_parser('eval')
    ev.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    ev.add_argument('--ckpt', type=Path, required=True)
    ev.add_argument('--out-native', type=Path, required=True)
    ev.add_argument('--out-poisson', type=Path)
    ev.add_argument('--out-global-dmso-lib', type=Path)
    ev.add_argument('--raw-out', type=Path)
    ev.add_argument('--split', choices=('validation', 'test_locked'), default='validation')
    ev.add_argument('--device', default='cuda')
    ev.add_argument('--cond-batch', type=int, default=16)

    args = parser.parse_args(argv)
    if args.cmd == 'train':
        train_perturbnet(
            root=args.root, out_dir=args.out_dir, mode=args.mode, preset=args.preset,
            scvi_steps=args.scvi_steps, flow_steps=args.flow_steps,
            stage1_dmso_fraction=args.stage1_dmso_fraction,
            batch_size=args.batch_size, num_workers=args.num_workers,
            eval_every=args.eval_every, seed=args.seed, device=args.device,
        )
    else:
        eval_official_perturbnet(
            root=args.root, ckpt=args.ckpt, out_native=args.out_native,
            out_poisson=args.out_poisson, out_global_dmso_lib=args.out_global_dmso_lib,
            raw_out=args.raw_out, split=args.split, device=args.device, cond_batch=args.cond_batch,
        )


if __name__ == '__main__':
    main()
