"""Wave 2 prespecified attribution companions:
1. PRnet + CellDrifting 7-view fixed-architecture molecular representation check (plus matched-sampler FCFP4 option).
2. Gaussian compound-conversion (`expm1(clamp(N(mu, var))) -> CP10K`) reproducible single-cell & model audit.
"""

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .. import DEFAULT_ROOT, GEN_DIR, write_json
from ..data.drug_features import MODELS, RDKIT_VIEWS, load_drug_feature_views
from ..data.raw_reader import IndexedRawDataset
from ..evaluation.evaluate import evaluate_predictions
from ..evaluation.metrics import normalize_predictions, pca_project, swd
from ..evaluation.protocol import N_PRED_CELLS
from .chemcpa_runner import load_chemcpa_checkpoint
from .data_stream import (DMSOPoolStore, StreamingTahoePertDataset, log1p_samples_to_cp10k,
                          score_internal_cache)
from .drug_native import NATIVE_DRUG_FILE
from .prnet_runner import (NativePRnetWrapper, PRnetOfficialPredictor, _save_prnet_checkpoint,
                           load_prnet_checkpoint)

SEVEN_VIEWS = RDKIT_VIEWS + tuple(MODELS)


def load_7view_drug_matrix(root=DEFAULT_ROOT, *, normalize_per_view=True):
    """Build frozen-axis (376, 5986) 7-view feature matrix with optional per-view L2 norm."""
    root = Path(root)
    feat_dir = root / GEN_DIR / 'drug_features'
    with np.load(feat_dir / NATIVE_DRUG_FILE) as native_arc:
        native_labels = native_arc['drug_labels']
    views, meta, _ = load_drug_feature_views(feat_dir, SEVEN_VIEWS)
    if not np.array_equal(meta['drug_label'].to_numpy(dtype=str), native_labels.astype(str)):
        raise ValueError('7-view drug_label axis mismatch vs baseline_native_drugs.npz')

    blocks = []
    for name in SEVEN_VIEWS:
        mat = views[name].astype(np.float32, copy=True)
        if normalize_per_view:
            norms = np.linalg.norm(mat, axis=-1, keepdims=True)
            mat = mat / np.maximum(norms, 1e-6)
        blocks.append(mat)
    merged = np.concatenate(blocks, axis=1).astype(np.float32)
    if not np.isfinite(merged).all():
        raise ValueError('Non-finite entries in 7-view drug matrix')
    return merged, native_labels


def train_and_eval_prnet_attribution(
    root=DEFAULT_ROOT,
    out_dir=None,
    *,
    feature_set='7view',
    hidden_dim=256,
    max_steps=96000,
    batch_size=1024,
    num_workers=4,
    lr=1e-3,
    weight_decay=1e-8,
    seed=42,
    device='cuda',
):
    """Train & evaluate PRnet (`7view` or matched-sampler `fcfp4` companion) under locked budget."""
    root = Path(root)
    gen = root / GEN_DIR
    default_name = 'prnet_7view_attr' if feature_set == '7view' else 'prnet_fcfp4_matched_sampler_attr'
    out_dir = Path(out_dir) if out_dir is not None else root / 'Runs' / 'Baselines_v2' / default_name
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)

    if feature_set == '7view':
        mol_mat, drug_labels = load_7view_drug_matrix(root, normalize_per_view=True)
    elif feature_set == 'fcfp4':
        with np.load(gen / 'drug_features' / NATIVE_DRUG_FILE) as df:
            mol_mat, drug_labels = df['prnet_fcfp4'], df['drug_labels']
    else:
        raise ValueError(f'Unsupported feature_set={feature_set!r}')
    drug_to_idx = {str(lbl): i for i, lbl in enumerate(drug_labels)}

    conditions = pd.read_parquet(gen / 'cohort' / 'conditions.parquet')
    dmso_pools = pd.read_parquet(gen / 'cohort' / 'dmso_pools.parquet')
    dmso_store_train = DMSOPoolStore(gen / 'summaries' / 'dmso_tv_csr', dmso_pools, allowed_roles=('train',))
    train_lines = sorted(conditions[conditions.role == 'train'].line.unique())
    line_to_idx = {l: i for i, l in enumerate(train_lines)}

    torch.manual_seed(seed)
    wrapper = NativePRnetWrapper(mol_mat, hidden_layer_sizes=[hidden_dim], root=root).to(device)
    n_params = sum(p.numel() for p in wrapper.parameters())
    optimizer = torch.optim.Adam(wrapper.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps, eta_min=lr * 0.05)
    criterion = nn.GaussianNLLLoss()

    t0 = time.time()
    step, epoch, cells_drawn = 0, 0, 0
    seen_conds = set()
    running_loss, log_steps = 0.0, 0

    while step < max_steps:
        ds = StreamingTahoePertDataset(
            gen / 'cohort', conditions, drug_to_idx, line_to_idx,
            dmso_store=dmso_store_train, dmso_fraction=0.0,
            batch_size=batch_size, shuffle_buffer=16384, seed=seed, epoch=epoch,
        )
        loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=num_workers,
                                             prefetch_factor=2 if num_workers else None)
        batches_this_epoch = 0
        for batch in loader:
            batches_this_epoch += 1
            wrapper.train()
            x_pert = batch['x_pert'].to(device, non_blocking=True)
            x_ctrl = batch['x_ctrl'].to(device, non_blocking=True)
            d_idx = batch['drug_idx'].to(device, non_blocking=True)
            dose = batch['dose'].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            mean, var = wrapper(x_ctrl, d_idx, dose)
            loss = criterion(mean, x_pert, var)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite PRnet-attr loss at step {step}: {loss.item()}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            step += 1
            cells_drawn += len(x_pert)
            if 'cond_id' in batch:
                seen_conds.update(batch['cond_id'].tolist())
            running_loss += float(loss.item())
            log_steps += 1
            if step % 2000 == 0 or step == max_steps:
                elapsed = time.time() - t0
                print(f'[PRnet+{feature_set} h={hidden_dim}] step={step}/{max_steps} cells={cells_drawn:,} '
                      f'cps={cells_drawn/elapsed:.0f} loss={running_loss/max(log_steps,1):.4f}', flush=True)
                running_loss, log_steps = 0.0, 0
            if step >= max_steps:
                break
        if batches_this_epoch == 0:
            raise RuntimeError(f'StreamingTahoePertDataset yielded 0 batches on epoch {epoch}')
        epoch += 1

    elapsed = time.time() - t0
    meta = dict(
        model=f'PRnet+{feature_set}', feature_set=feature_set, seed=int(seed), hidden_dim=hidden_dim,
        steps=step, epochs_started=epoch, cells_drawn=int(cells_drawn),
        distinct_conditions_seen=int(len(seen_conds)),
        per_view_l2_normalized=bool(feature_set == '7view'), feature_dim=int(mol_mat.shape[1]),
        lr=float(lr), weight_decay=float(weight_decay), sampler='shared_worker_sharding',
        wall_seconds=float(elapsed), gpu_hours=float(elapsed / 3600.0), n_params=int(n_params),
    )
    ckpt_path = out_dir / 'best.pt'
    _save_prnet_checkpoint(ckpt_path, wrapper, meta)
    write_json(out_dir / 'train_summary.json', meta)

    ref = gen / 'eval_reference' / 'validation'
    manifest = pd.read_parquet(ref / 'public_manifest.parquet').sort_values('local_idx')
    dmso_store_tv = DMSOPoolStore(gen / 'summaries' / 'dmso_tv_csr', dmso_pools, allowed_roles=('train', 'validation'))
    wrapper.eval()
    predictor = PRnetOfficialPredictor(wrapper, manifest, dmso_store_tv, drug_to_idx, device, poisson_sensitivity=False)
    report = evaluate_predictions(ref, predictor, scale='cp10k', batch_size=32)
    report['model_meta'] = dict(model=meta['model'], readout='native_gaussian', n_params=int(n_params), gpu_hours=meta['gpu_hours'])
    write_json(out_dir / 'official_val_v2_native.json', report)
    return report


def train_and_eval_prnet_7view(root=DEFAULT_ROOT, out_dir=None, **kwargs):
    return train_and_eval_prnet_attribution(root=root, out_dir=out_dir, feature_set='7view', **kwargs)


def compute_gaussian_conversion_stats(means_log1p, vars_log1p, seed=42):
    """Measure negative clipping, upper clamping, pre/post totals, and sparsity for Normal(mu, var)."""
    rng = np.random.default_rng(seed)
    means_f = np.asarray(means_log1p, dtype=np.float32)
    vars_f = np.asarray(vars_log1p, dtype=np.float32)
    eps = rng.standard_normal(size=means_f.shape, dtype=np.float32)
    raw_samp = means_f + np.sqrt(np.maximum(vars_f, 1e-8)) * eps
    frac_neg_mu = float(np.mean(means_f < 0.0))
    frac_neg_samp = float(np.mean(raw_samp < 0.0))
    frac_hi_samp = float(np.mean(raw_samp > 11.5))

    cp_mu = log1p_samples_to_cp10k(means_f)
    cp_samp = log1p_samples_to_cp10k(raw_samp)
    eval_mu_norm = cp_mu / np.maximum(cp_mu.sum(axis=-1, keepdims=True), 1e-12) * 10000.0
    eval_samp_norm = cp_samp / np.maximum(cp_samp.sum(axis=-1, keepdims=True), 1e-12) * 10000.0
    return dict(
        frac_neg_mu=frac_neg_mu,
        frac_neg_samp=frac_neg_samp,
        frac_above_11_5_samp=frac_hi_samp,
        zero_frac_after_clamp_mu=float(np.mean(np.clip(means_f, 0.0, 11.5) == 0.0)),
        zero_frac_after_clamp_samp=float(np.mean(np.clip(raw_samp, 0.0, 11.5) == 0.0)),
        pre_norm_cp10k_row_sum_mu_mean=float(cp_mu.sum(axis=-1).mean()),
        pre_norm_cp10k_row_sum_samp_mean=float(cp_samp.sum(axis=-1).mean()),
        post_eval_norm_row_sum_mu_mean=float(eval_mu_norm.sum(axis=-1).mean()),
        post_eval_norm_row_sum_samp_mean=float(eval_samp_norm.sum(axis=-1).mean()),
        cp10k_row_sum_mu_mean=float(cp_mu.sum(axis=-1).mean()),
        cp10k_row_sum_samp_mean=float(cp_samp.sum(axis=-1).mean()),
        cp_mu=cp_mu,
        cp_samp=cp_samp,
        eval_mu_norm=eval_mu_norm,
        eval_samp_norm=eval_samp_norm,
    )


def _sample_single_cell_observed_cp10k(root, manifest, seed=42):
    """Load `N_PRED_CELLS` observed single cells per internal-val condition strictly inside role=='train'."""
    gen = Path(root) / GEN_DIR
    rng = np.random.default_rng(seed)
    out = np.empty((len(manifest), N_PRED_CELLS, 14000), dtype=np.float32)
    with IndexedRawDataset(gen / 'cohort', None, roles=('train',)) as raw_ds:
        for i, row in enumerate(manifest.itertuples(index=False)):
            counts, libs = raw_ds.get_condition_csr(int(row.cond_id))
            pick = rng.choice(counts.shape[0], size=N_PRED_CELLS, replace=counts.shape[0] < N_PRED_CELLS)
            sub_c = counts[pick].toarray().astype(np.float32)
            sub_l = libs[pick].astype(np.float32)[:, None]
            out[i] = sub_c / np.maximum(sub_l, 1.0) * 10000.0
    return out


def audit_gaussian_compound_conversion(root=DEFAULT_ROOT, *, out_json=None, device='cuda'):
    """Quantify Gaussian compound-conversion reproducibly using identical scored & diagnosed draws."""
    root = Path(root)
    gen = root / GEN_DIR
    v2 = root / 'Runs' / 'Baselines_v2'
    cache_npz = np.load(v2 / 'internal_val_cache.npz')
    manifest = pd.read_parquet(v2 / 'internal_val_cache.parquet').sort_values('local_idx')
    with np.load(gen / 'eval_reference' / 'pca_64.npz') as arc:
        pca = {k: arc[k] for k in ('center', 'basis', 'scale', 'directions')}
    dmso_pools = pd.read_parquet(gen / 'cohort' / 'dmso_pools.parquet')
    dmso_store = DMSOPoolStore(gen / 'summaries' / 'dmso_tv_csr', dmso_pools, allowed_roles=('train',))
    with np.load(gen / 'drug_features' / NATIVE_DRUG_FILE) as df:
        drug_to_idx = {str(lbl): i for i, lbl in enumerate(df['drug_labels'])}

    dev = torch.device(device)
    obs_cells_cp = _sample_single_cell_observed_cp10k(root, manifest, seed=71042)
    obs_rt_cp = log1p_samples_to_cp10k(np.log1p(obs_cells_cp))
    obs_rt_norm = normalize_predictions(obs_rt_cp, 'cp10k', len(manifest), 14000)
    obs_swds = [swd(pca_project(obs_cells_cp[i], pca), pca_project(obs_rt_norm[i], pca), pca['directions'])
                for i in range(len(manifest))]
    results = dict(
        scope_note='Internal-val subset overlaps outer role==train; locked full-model rows below are training-data conversion diagnostics.',
        observed_single_cell_roundtrip=dict(
            n_conds=int(len(manifest)),
            n_cells_per_cond=int(N_PRED_CELLS),
            zero_frac_obs=float(np.mean(obs_cells_cp == 0.0)),
            zero_frac_roundtrip=float(np.mean(obs_rt_norm == 0.0)),
            pre_norm_row_sum=float(obs_rt_cp.sum(axis=-1).mean()),
            post_eval_norm_row_sum=float(obs_rt_norm.sum(axis=-1).mean()),
            cell_rel_l1=float(np.mean(np.abs(obs_rt_norm - obs_cells_cp)) / np.maximum(obs_cells_cp.mean(), 1e-8)),
            mean_cell_swd=float(np.mean(obs_swds)),
        ),
        training_data_conversion_diagnostic={},
    )
    del obs_cells_cp, obs_rt_cp, obs_rt_norm
    gc.collect()

    pr_ckpt = v2 / 'prnet_full' / 'best.pt'
    if pr_ckpt.is_file():
        pr_w, _ = load_prnet_checkpoint(pr_ckpt, device=dev, root=root)
        pools = manifest.dmso_pool_id.to_numpy()
        d_idxs = np.fromiter((drug_to_idx[d] for d in manifest.drug), dtype=np.int64, count=len(manifest))
        doses = manifest.dose.to_numpy(dtype=np.float32)
        cids = manifest.cond_id.to_numpy(dtype=np.int64)
        mu_chunks, var_chunks = [], []
        t_gen = torch.Generator(device=dev)
        with torch.inference_mode():
            for i in range(len(manifest)):
                ctrl = dmso_store.sample_pool_dense(
                    int(pools[i]), N_PRED_CELLS,
                    np.random.default_rng([71042, int(cids[i]), 11]), n_genes=pr_w.config['x_dim']
                )
                c_t = torch.from_numpy(ctrl).to(dev)
                d_t = torch.full((N_PRED_CELLS,), int(d_idxs[i]), dtype=torch.long, device=dev)
                z_t = torch.full((N_PRED_CELLS,), float(doses[i]), dtype=torch.float32, device=dev)
                t_gen.manual_seed((71042 * 1000003 + int(cids[i])) & 0x7FFFFFFFFFFFFFFF)
                noise = torch.randn((N_PRED_CELLS, pr_w.config['n_dim']), device=dev, dtype=torch.float32, generator=t_gen)
                m, v = pr_w(c_t, d_t, z_t, noise=noise)
                mu_chunks.append(m.cpu().numpy())
                var_chunks.append(v.cpu().numpy())
        mus = np.concatenate(mu_chunks, axis=0)
        vars_ = np.concatenate(var_chunks, axis=0)
        del mu_chunks, var_chunks
        conv = compute_gaussian_conversion_stats(mus, vars_, seed=71042)
        cp_samp_norm = conv.pop('eval_samp_norm').reshape(len(manifest), N_PRED_CELLS, -1)
        cp_mean_norm = conv.pop('eval_mu_norm').reshape(len(manifest), N_PRED_CELLS, -1)
        conv.pop('cp_samp'); conv.pop('cp_mu')
        ev_s = score_internal_cache(cache_npz, manifest, cp_samp_norm, pca)
        ev_m = score_internal_cache(cache_npz, manifest, cp_mean_norm, pca)
        results['training_data_conversion_diagnostic']['PRnet'] = dict(
            diagnostic_note='Locked prnet_full (trained on outer train); stats and internal scores come from identical seeded draws and post-10k normalization.',
            conversion_stats=conv,
            sample_4task_sel=ev_s['mean_selection_index'],
            mean_only_4task_sel=ev_m['mean_selection_index'],
            sample_tasks=ev_s['tasks'],
            mean_only_tasks=ev_m['tasks'],
        )
        del mus, vars_, conv, cp_samp_norm, cp_mean_norm
        gc.collect()

    cpa_ckpt = v2 / 'chemcpa_v2_full' / 'best.pt'
    if cpa_ckpt.is_file():
        cpa_w, lines, _ = load_chemcpa_checkpoint(cpa_ckpt, device=dev, root=root)
        line_to_idx = {l: i for i, l in enumerate(lines)}
        sub_m = manifest[manifest.internal_role.isin(('internal_new_drug', 'internal_combo'))].copy()
        pools = sub_m.dmso_pool_id.to_numpy()
        d_idxs = np.fromiter((drug_to_idx[d] for d in sub_m.drug), dtype=np.int64, count=len(sub_m))
        l_idxs = np.fromiter((line_to_idx[l] for l in sub_m.line), dtype=np.int64, count=len(sub_m))
        doses = sub_m.dose.to_numpy(dtype=np.float32)
        cids = sub_m.cond_id.to_numpy(dtype=np.int64)
        mu_chunks, var_chunks = [], []
        with torch.inference_mode():
            for i in range(len(sub_m)):
                ctrl = dmso_store.sample_pool_dense(
                    int(pools[i]), N_PRED_CELLS,
                    np.random.default_rng([71042, int(cids[i]), 37]), n_genes=cpa_w.config['x_dim']
                )
                c_t = torch.from_numpy(ctrl).to(dev)
                d_t = torch.full((N_PRED_CELLS,), int(d_idxs[i]), dtype=torch.long, device=dev)
                l_t = torch.full((N_PRED_CELLS,), int(l_idxs[i]), dtype=torch.long, device=dev)
                z_t = torch.full((N_PRED_CELLS,), float(doses[i]), dtype=torch.float32, device=dev)
                m, v, _ = cpa_w(c_t, d_t, z_t, l_t)
                mu_chunks.append(m.cpu().numpy())
                var_chunks.append(v.cpu().numpy())
        mus_cpa = np.concatenate(mu_chunks, axis=0)
        vars_cpa = np.concatenate(var_chunks, axis=0)
        del mu_chunks, var_chunks
        conv_cpa = compute_gaussian_conversion_stats(mus_cpa, vars_cpa, seed=71042)
        del mus_cpa, vars_cpa
        sub_samp = conv_cpa.pop('eval_samp_norm').reshape(len(sub_m), N_PRED_CELLS, -1)
        sub_mean = conv_cpa.pop('eval_mu_norm').reshape(len(sub_m), N_PRED_CELLS, -1)
        conv_cpa.pop('cp_mu'); conv_cpa.pop('cp_samp')
        full_samp = np.full((len(manifest), N_PRED_CELLS, 14000), 10000.0 / 14000.0, dtype=np.float32)
        full_mean = np.full((len(manifest), N_PRED_CELLS, 14000), 10000.0 / 14000.0, dtype=np.float32)
        sub_rows = sub_m.local_idx.to_numpy()
        full_samp[sub_rows] = sub_samp
        full_mean[sub_rows] = sub_mean
        ev_s = score_internal_cache(cache_npz, manifest, full_samp, pca, tasks=('internal_new_drug', 'internal_combo'))
        ev_m = score_internal_cache(cache_npz, manifest, full_mean, pca, tasks=('internal_new_drug', 'internal_combo'))
        results['training_data_conversion_diagnostic']['chemCPA_v2'] = dict(
            diagnostic_note='Locked chemcpa_v2_full (trained on outer train); stats and internal scores come from identical parameters/draws and post-10k normalization.',
            conversion_stats=conv_cpa,
            sample_2task_sel=ev_s['mean_selection_index'],
            mean_only_2task_sel=ev_m['mean_selection_index'],
            sample_tasks=ev_s['tasks'],
            mean_only_tasks=ev_m['tasks'],
        )
        del conv_cpa, sub_samp, sub_mean, full_samp, full_mean
        gc.collect()

    out_path = Path(out_json) if out_json is not None else v2 / 'gaussian_conversion_audit.json'
    write_json(out_path, results)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    p7 = sub.add_parser('prnet-7view')
    p7.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p7.add_argument('--out-dir', type=Path)
    p7.add_argument('--feature-set', choices=('7view', 'fcfp4'), default='7view')
    p7.add_argument('--max-steps', type=int, default=96000)
    p7.add_argument('--hidden-dim', type=int, default=256)
    p7.add_argument('--num-workers', type=int, default=4)
    p7.add_argument('--seed', type=int, default=42)
    p7.add_argument('--device', default='cuda')

    ga = sub.add_parser('gaussian-audit')
    ga.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    ga.add_argument('--out-json', type=Path)
    ga.add_argument('--device', default='cuda')

    args = parser.parse_args(argv)
    if args.cmd == 'prnet-7view':
        train_and_eval_prnet_attribution(
            root=args.root, out_dir=args.out_dir, feature_set=args.feature_set,
            hidden_dim=args.hidden_dim, max_steps=args.max_steps,
            num_workers=args.num_workers, seed=args.seed, device=args.device,
        )
    else:
        audit_gaussian_compound_conversion(root=args.root, out_json=args.out_json, device=args.device)


if __name__ == '__main__':
    main()
