"""Upstream PRnet trainer & official protocol v2-2a predictor on Full Tahoe-100M."""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import DEFAULT_ROOT, GEN_DIR, atomic_path, write_json
from ..evaluation.evaluate import evaluate_predictions
from ..evaluation.metrics import normalize_predictions
from ..evaluation.protocol import N_PRED_CELLS
from .data_stream import (DMSOPoolStore, StreamingTahoePertDataset, build_internal_splits,
                          build_internal_val_cache, load_allowed_dmso_libraries,
                          log1p_samples_to_cp10k, open_eval_dmso_store,
                          resolve_eval_split, score_internal_cache,
                          shared_poisson_from_intensity)
from .drug_native import NATIVE_DRUG_FILE, scale_prnet_fcfp4_by_dose


def load_upstream_pgm(root=DEFAULT_ROOT):
    """Import PGM directly from upstream PRnet repository."""
    prnet_path = Path(root) / 'baselines' / 'upstream' / 'PRnet' / 'models' / 'PRnet.py'
    spec = importlib.util.spec_from_file_location('upstream_prnet_models', prnet_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PGM


class NativePRnetWrapper(nn.Module):
    """Thin wrapper around upstream PRnet PGM with FCFP4*log10(dose_nM+1) conditioning."""

    def __init__(self, fcfp4_matrix, *, x_dim=14000, hidden_layer_sizes=(128,), z_dimension=64,
                 adaptor_layer_sizes=(128,), comb_dimension=64, n_dim=10, dr_rate=0.05, root=DEFAULT_ROOT):
        super().__init__()
        PGM = load_upstream_pgm(root)
        self.config = dict(
            x_dim=int(x_dim),
            c_dim=int(comb_dimension),
            n_dim=int(n_dim),
            hidden_layer_sizes=list(hidden_layer_sizes),
            z_dimension=int(z_dimension),
            adaptor_layer_sizes=list(adaptor_layer_sizes),
            comb_adapt_dim=int(fcfp4_matrix.shape[1]),
            dr_rate=float(dr_rate),
        )
        self.pgm = PGM(**self.config)
        self.register_buffer('fcfp4', torch.as_tensor(fcfp4_matrix, dtype=torch.float32))

    def encode_drug_dose(self, drug_idx, dose_uM):
        dose_nm = dose_uM.float() * 1000.0
        scale = torch.log10(dose_nm.clamp_min(0.0) + 1.0).unsqueeze(-1)
        return self.fcfp4[drug_idx] * scale

    def forward(self, x_ctrl, drug_idx, dose_uM, noise=None):
        if noise is None:
            noise = torch.randn((len(x_ctrl), self.config['n_dim']), device=x_ctrl.device, dtype=torch.float32)
        c = self.encode_drug_dose(drug_idx, dose_uM)
        raw = self.pgm(x_ctrl, c, noise)
        dim = raw.size(1) // 2
        mean = raw[:, :dim]
        var = F.softplus(raw[:, dim:]) + 1e-4
        return mean, var

    @torch.no_grad()
    def sample_cells(self, x_ctrl, drug_idx, dose_uM, rng=None, generator=None, *, pre_sample_only=False):
        noise = torch.randn((len(x_ctrl), self.config['n_dim']), device=x_ctrl.device, dtype=torch.float32,
                            generator=generator)
        mean, var = self.forward(x_ctrl, drug_idx, dose_uM, noise=noise)
        if pre_sample_only:
            return log1p_samples_to_cp10k(mean)
        eps = torch.randn(mean.shape, device=mean.device, dtype=torch.float32, generator=generator)
        sample_log1p = mean + torch.sqrt(var) * eps
        return log1p_samples_to_cp10k(sample_log1p)


def _save_prnet_checkpoint(path, wrapper, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as partial:
        torch.save(dict(
            config=wrapper.config,
            fcfp4=wrapper.fcfp4.cpu().numpy(),
            model=wrapper.state_dict(),
            meta=meta,
        ), partial)


def load_prnet_checkpoint(path, device='cuda', root=DEFAULT_ROOT):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    wrapper = NativePRnetWrapper(
        ckpt['fcfp4'],
        x_dim=ckpt['config']['x_dim'],
        hidden_layer_sizes=ckpt['config']['hidden_layer_sizes'],
        z_dimension=ckpt['config']['z_dimension'],
        adaptor_layer_sizes=ckpt['config']['adaptor_layer_sizes'],
        comb_dimension=ckpt['config']['c_dim'],
        n_dim=ckpt['config']['n_dim'],
        dr_rate=ckpt['config']['dr_rate'],
        root=root,
    )
    wrapper.load_state_dict(ckpt['model'])
    return wrapper.to(device).eval().requires_grad_(False), ckpt.get('meta', {})


def _predict_manifest_cells(wrapper, manifest, dmso_store, drug_to_idx, seed, device, batch_conds=16,
                            pre_sample_only=False, dmso_libraries=None):
    out = np.empty((len(manifest), N_PRED_CELLS, wrapper.config['x_dim']), dtype=np.float32)
    pools = manifest.dmso_pool_id.to_numpy()
    drug_idxs = np.fromiter((drug_to_idx[d] for d in manifest.drug), dtype=np.int64, count=len(manifest))
    doses = manifest.dose.to_numpy(dtype=np.float32)

    t_gen = torch.Generator(device=device)
    with torch.inference_mode():
        for start in range(0, len(manifest), batch_conds):
            end = min(start + batch_conds, len(manifest))
            m = end - start
            ctrls = np.stack([
                dmso_store.sample_pool_dense(int(pools[i]), N_PRED_CELLS,
                                             np.random.default_rng([int(seed), int(manifest.cond_id.iloc[i]), 11]),
                                             n_genes=wrapper.config['x_dim'])
                for i in range(start, end)
            ], axis=0)
            ctrl_t = torch.from_numpy(ctrls.reshape(m * N_PRED_CELLS, -1)).to(device)
            d_t = torch.as_tensor(np.repeat(drug_idxs[start:end], N_PRED_CELLS), dtype=torch.long, device=device)
            z_t = torch.as_tensor(np.repeat(doses[start:end], N_PRED_CELLS), dtype=torch.float32, device=device)
            t_gen.manual_seed((int(seed) * 1000003 + start) & 0x7FFFFFFFFFFFFFFF)
            cp = wrapper.sample_cells(ctrl_t, d_t, z_t, generator=t_gen, pre_sample_only=pre_sample_only)
            out[start:end] = cp.cpu().numpy().reshape(m, N_PRED_CELLS, -1)
    if pre_sample_only and dmso_libraries is not None:
        return shared_poisson_from_intensity(out, pools, dmso_libraries, seed, device=device)
    return out


class PRnetOfficialPredictor:
    """Stream official 3-seed predictions directly to evaluate_predictions."""

    def __init__(self, wrapper, manifest, dmso_store, drug_to_idx, device, *, poisson_sensitivity=False,
                 dmso_libraries=None, cond_batch=16):
        self.wrapper = wrapper.eval()
        self.manifest = manifest.reset_index(drop=True)
        self.ids = pd.Index(self.manifest.cond_id)
        self.dmso_store = dmso_store
        self.drug_to_idx = drug_to_idx
        self.device = device
        self.poisson_sensitivity = poisson_sensitivity
        self.dmso_libraries = dmso_libraries
        self.cond_batch = cond_batch

    def __call__(self, seed, cond_ids):
        rows = self.ids.get_indexer(cond_ids)
        if np.any(rows < 0):
            raise ValueError('Requested cond_id missing from validation manifest')
        sub = self.manifest.iloc[rows]
        return _predict_manifest_cells(
            self.wrapper, sub, self.dmso_store, self.drug_to_idx, seed, self.device,
            batch_conds=self.cond_batch,
            pre_sample_only=self.poisson_sensitivity,
            dmso_libraries=self.dmso_libraries if self.poisson_sensitivity else None,
        )


def train_prnet(
    root=DEFAULT_ROOT,
    out_dir=None,
    *,
    mode='full',
    hidden_dim=128,
    max_steps=40000,
    batch_size=1024,
    num_workers=4,
    lr=1e-3,
    weight_decay=1e-8,
    eval_every=5000,
    seed=42,
    device='cuda',
):
    root = Path(root)
    gen = root / GEN_DIR
    out_dir = Path(out_dir) if out_dir is not None else root / 'Runs' / 'Baselines_v2' / f'prnet_{mode}_h{hidden_dim}'
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)

    with np.load(gen / 'drug_features' / NATIVE_DRUG_FILE) as df:
        drug_labels = df['drug_labels']
        fcfp4 = df['prnet_fcfp4']
    drug_to_idx = {str(lbl): i for i, lbl in enumerate(drug_labels)}

    conditions = pd.read_parquet(gen / 'cohort' / 'conditions.parquet')
    dmso_pools = pd.read_parquet(gen / 'cohort' / 'dmso_pools.parquet')
    dmso_cache_dir = root / GEN_DIR / 'summaries' / 'dmso_tv_csr'
    dmso_store = DMSOPoolStore(dmso_cache_dir, dmso_pools, allowed_roles=('train',))

    train_lines = sorted(conditions[conditions.role == 'train'].line.unique())
    line_to_idx = {l: i for i, l in enumerate(train_lines)}

    internal_cache_npz = None
    internal_manifest = None
    pca = None
    allowed_cond_ids = None
    if mode == 'internal':
        split_path = out_dir.parent / 'internal_splits.parquet'
        if split_path.is_file():
            internal_df = pd.read_parquet(split_path)
        else:
            internal_df = build_internal_splits(conditions, seed=42)
            internal_df.to_parquet(split_path, index=False)
        allowed_cond_ids = internal_df[internal_df.internal_role == 'internal_train'].cond_id.to_numpy()
        cache_npz_path = out_dir.parent / 'internal_val_cache.npz'
        if not cache_npz_path.is_file():
            build_internal_val_cache(root, cache_npz_path, internal_df, dmso_store, seed=42)
        internal_cache_npz = np.load(cache_npz_path)
        internal_manifest = pd.read_parquet(cache_npz_path.with_suffix('.parquet')).sort_values('local_idx')
        pca_path = gen / 'eval_reference' / 'validation' / 'pca_64.npz'
        if not pca_path.is_file():
            pca_path = gen / 'eval_reference' / 'pca_64.npz'
        with np.load(pca_path) as arc:
            pca = {k: arc[k] for k in ('center', 'basis', 'scale', 'directions')}

    wrapper = NativePRnetWrapper(fcfp4, hidden_layer_sizes=[hidden_dim], root=root).to(device)
    n_params = sum(p.numel() for p in wrapper.parameters())
    optimizer = torch.optim.Adam(wrapper.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps, eta_min=lr * 0.05)
    criterion = nn.GaussianNLLLoss()

    torch.manual_seed(seed)
    t0 = time.time()
    step = 0
    cells_drawn = 0
    epoch = 0
    best_sel = -1e9
    seen_conds = set()
    history = []
    running_loss = 0.0
    log_steps = 0

    while step < max_steps:
        ds = StreamingTahoePertDataset(
            gen / 'cohort',
            conditions,
            drug_to_idx,
            line_to_idx,
            allowed_cond_ids=allowed_cond_ids,
            dmso_store=dmso_store,
            dmso_fraction=0.0,
            batch_size=batch_size,
            shuffle_buffer=16384,
            seed=seed,
            epoch=epoch,
        )
        loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=num_workers, prefetch_factor=2 if num_workers else None)
        for batch in loader:
            wrapper.train()
            x_pert = batch['x_pert'].to(device, non_blocking=True)
            x_ctrl = batch['x_ctrl'].to(device, non_blocking=True)
            d_idx = batch['drug_idx'].to(device, non_blocking=True)
            dose = batch['dose'].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            mean, var = wrapper(x_ctrl, d_idx, dose)
            loss = criterion(mean, x_pert, var)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite PRnet loss at step {step}: {loss.item()}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            step += 1
            cells_drawn += len(x_pert)
            running_loss += float(loss.item())
            log_steps += 1

            if step % 500 == 0 or step == max_steps:
                elapsed = time.time() - t0
                avg_l = running_loss / max(log_steps, 1)
                print(f'[PRnet {mode} h={hidden_dim}] step={step}/{max_steps} epoch={epoch} '
                      f'cells={cells_drawn:,} cps={cells_drawn/elapsed:.0f} loss={avg_l:.4f}', flush=True)
                running_loss = 0.0
                log_steps = 0

            if mode == 'internal' and (step % eval_every == 0 or step == max_steps):
                wrapper.eval()
                pred_cp = _predict_manifest_cells(wrapper, internal_manifest, dmso_store, drug_to_idx, 71042, device)
                ev = score_internal_cache(internal_cache_npz, internal_manifest, pred_cp, pca)
                sel = ev['mean_selection_index']
                history.append(dict(step=step, mean_selection_index=sel, tasks=ev['tasks']))
                print(f'[PRnet {mode} h={hidden_dim}] internal_eval step={step} sel={sel:.3f} '
                      + ' '.join(f'{k}={v["selection_index"]:.2f}' for k, v in ev['tasks'].items()), flush=True)
                if sel > best_sel:
                    best_sel = sel
                    _save_prnet_checkpoint(out_dir / 'best.pt', wrapper, dict(step=step, cells_drawn=cells_drawn, best_sel=best_sel))

            if step >= max_steps:
                break
        epoch += 1

    elapsed = time.time() - t0
    meta = dict(
        mode=mode, hidden_dim=hidden_dim, steps=step, epochs_started=epoch,
        cells_drawn=int(cells_drawn), wall_seconds=float(elapsed), gpu_hours=float(elapsed / 3600.0),
        n_params=int(n_params), best_internal_sel=float(best_sel) if mode == 'internal' else None,
        history=history,
    )
    _save_prnet_checkpoint(out_dir / 'last.pt', wrapper, meta)
    if mode == 'full':
        _save_prnet_checkpoint(out_dir / 'best.pt', wrapper, meta)
    write_json(out_dir / 'train_summary.json', meta)
    return out_dir / 'best.pt'


def eval_official_prnet(root=DEFAULT_ROOT, *, ckpt, out_native, out_poisson=None,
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

    wrapper, meta = load_prnet_checkpoint(ckpt, device=device, root=root)
    predictor = PRnetOfficialPredictor(wrapper, manifest, dmso_store, drug_to_idx, torch.device(device),
                                       poisson_sensitivity=False, cond_batch=cond_batch)
    report_native = evaluate_predictions(ref, predictor, scale='cp10k', batch_size=32, raw_out=raw_out)
    report_native['model_meta'] = dict(model='PRnet', split=spec['ref_name'], readout='native_gaussian',
                                       n_params=meta.get('n_params'),
                                       gpu_hours=meta.get('gpu_hours'), cells_drawn=meta.get('cells_drawn'))
    Path(out_native).parent.mkdir(parents=True, exist_ok=True)
    write_json(Path(out_native), report_native)

    if out_poisson is not None:
        dmso_libs, _ = load_allowed_dmso_libraries(root, allowed=spec['allowed_roles'])
        sens_pred = PRnetOfficialPredictor(wrapper, manifest, dmso_store, drug_to_idx, torch.device(device),
                                           poisson_sensitivity=True, dmso_libraries=dmso_libs, cond_batch=cond_batch)
        report_pois = evaluate_predictions(ref, sens_pred, scale='cp10k', batch_size=32)
        report_pois['model_meta'] = dict(model='PRnet', split=spec['ref_name'],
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
    tr.add_argument('--hidden-dim', type=int, default=128)
    tr.add_argument('--max-steps', type=int, default=40000)
    tr.add_argument('--batch-size', type=int, default=1024)
    tr.add_argument('--num-workers', type=int, default=4)
    tr.add_argument('--lr', type=float, default=1e-3)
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
        train_prnet(root=args.root, out_dir=args.out_dir, mode=args.mode, hidden_dim=args.hidden_dim,
                    max_steps=args.max_steps, batch_size=args.batch_size, num_workers=args.num_workers,
                    lr=args.lr, eval_every=args.eval_every, seed=args.seed, device=args.device)
    else:
        eval_official_prnet(root=args.root, ckpt=args.ckpt, out_native=args.out_native,
                            out_poisson=args.out_poisson, raw_out=args.raw_out, split=args.split,
                            device=args.device, cond_batch=args.cond_batch)


if __name__ == '__main__':
    main()
