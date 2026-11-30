"""Build split-isolated Full Tahoe references from the audited cohort."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from .. import DEFAULT_ROOT, GEN_DIR, atomic_path, mapped_output, write_json, write_parquet
from ..data.cohort import find_gene_axis
from ..data.encode import TEST_VAE_DIR, VAE_DIR, _dmso_shards, _prefetch_files
from ..data.raw_reader import RoleFileReader, load_gene_axis
from .metrics import pca_project, select_top_k_degs, sparse_cp10k
from .protocol import (N_PCA, N_PRED_CELLS, PUBLIC_COLUMNS, REFERENCE_COMPLETE, ROLE_TO_TASK,
                       SPLIT_ROLES, SUPPLEMENT_ROLES, SWD_SEEDS, TOP_K_DEG)


def _save(path, values):
    with atomic_path(path) as partial, partial.open('wb') as file:
        if isinstance(values, dict):
            np.savez(file, **values)
        else:
            np.save(file, values, allow_pickle=False)


def _axis_path(cohort_dir):
    metadata = json.loads((cohort_dir / 'cohort.complete.json').read_text(encoding='utf-8'))
    if 'gene_axis' in metadata:
        return cohort_dir / metadata['gene_axis']
    return find_gene_axis((cohort_dir / metadata['root']).resolve())


def _check_dmso_axis(directory, axis):
    path = directory / 'genes.csv'
    if path.is_file():
        columns = ['gene_index', 'token_id', 'ensembl_id']
        if not load_gene_axis(path)[columns].equals(axis[columns]):
            raise ValueError(f'DMSO gene axis differs from the cohort in {directory}')


def _sum_genes(matrix):
    return np.asarray(matrix.sum(axis=0)).ravel()


def _pool_files(scratch, pool_id):
    return tuple(scratch / f'dmso-{pool_id}.{name}' for name in ('sizes', 'indices', 'counts'))


def _append_pool(scratch, pool_id, counts):
    arrays = (np.diff(counts.indptr), counts.indices, counts.data)
    for path, values in zip(_pool_files(scratch, pool_id), arrays):
        with path.open('ab') as file:
            values.astype(np.int32, copy=False).tofile(file)


def _read_pool(scratch, pool_id, n_genes):
    sizes, indices, counts = (np.fromfile(path, dtype=np.int32) for path in _pool_files(scratch, pool_id))
    indptr = np.concatenate(([0], sizes.cumsum(dtype=np.int64)))
    return sparse_cp10k(sparse.csr_matrix((counts, indices, indptr), shape=(len(sizes), n_genes)))


def _dmso_reference(conditions, pools, axis, directories, scratch):
    """Stream all allowed pools and spool only target pools in shard order."""
    target_ids = set(conditions.dmso_pool_id)
    width = len(axis)
    means = np.full((int(pools.dmso_pool_id.max()) + 1, width), np.nan)
    observed = np.zeros(len(means), dtype=np.int64)
    for split, directory in directories.items():
        split_pools = pools.loc[pools.ls == split]
        if split_pools.empty:
            continue
        _check_dmso_axis(directory, axis)
        keys = split_pools.set_index(['line', 'plate']).dmso_pool_id
        strata = pd.read_csv(directory / 'strata.csv').query('ls == @split').set_index('stratum')
        pool_ids = keys.reindex(pd.MultiIndex.from_frame(strata[['line', 'plate']]))
        if pool_ids.isna().any():
            raise ValueError(f'Unknown DMSO pool in {split} strata')
        by_stratum = pd.Series(pool_ids.to_numpy(dtype=np.int64), index=strata.index)
        ids = split_pools.dmso_pool_id.to_numpy()
        means[ids] = 0.0
        for counts, strata_ids in _dmso_shards(directory, split, width):
            labels = by_stratum.reindex(strata_ids)
            if labels.isna().any():
                raise ValueError(f'Unknown stratum in {split} DMSO shard')
            labels = labels.to_numpy(dtype=np.int64)
            for pool_id in np.unique(labels):
                group = counts[labels == pool_id]
                means[pool_id] += _sum_genes(sparse_cp10k(group))
                observed[pool_id] += group.shape[0]
                if pool_id in target_ids:
                    _append_pool(scratch, pool_id, group)
        if not np.array_equal(observed[ids], split_pools.dmso_n.to_numpy()):
            raise ValueError(f'DMSO {split} pool counts differ from dmso_pools.parquet')
        means[ids] /= observed[ids, None]
    if not np.all(observed[conditions.dmso_pool_id.to_numpy()] == conditions.dmso_n.to_numpy()):
        raise ValueError('Target DMSO pool counts differ from conditions.parquet')
    return means


def _train_effects(cohort_dir, dmso, scratch, workers):
    reader = RoleFileReader(cohort_dir, ('train',))
    train = reader.conditions.loc[reader.conditions.role == 'train'].sort_values('start_row')
    if train.empty:
        raise ValueError('Mean-effect baseline requires training conditions')
    starts = train.start_row.to_numpy()
    observed = np.zeros(len(train), dtype=np.int64)
    line_dose = ['line', 'dose']
    parent = [*line_dose, 'parent_group']
    plates = train.groupby([*parent, 'drug'], sort=False, observed=True).plate.transform('size')
    forms = train.groupby(parent, sort=False, observed=True).drug.transform('nunique')
    parents = train.groupby(line_dose, sort=False, observed=True).parent_group.transform('nunique')
    weights = 1.0 / (plates * forms * parents).to_numpy(dtype=np.float64)
    known = {}
    with mapped_output(scratch / 'train_sums.npy', np.float64, (len(train), reader.n_genes)) as sums:
        for _, chunk in _prefetch_files(reader, range(len(reader.paths)), 2048, workers):
            if chunk is None:
                continue
            _, dest, counts, library = chunk
            groups = starts.searchsorted(dest, side='right') - 1
            x = sparse_cp10k(counts, library)
            for group in np.unique(groups):
                subset = x[groups == group]
                sums[group] += _sum_genes(subset)
                observed[group] += subset.shape[0]
        if not np.array_equal(observed, train.n_cells.to_numpy()):
            raise ValueError('Training condition counts differ from the cohort')
        for i, row in enumerate(train.itertuples(index=False)):
            key = (row.line, row.dose)
            if key not in known:
                known[key] = np.zeros(reader.n_genes)
            known[key] += weights[i] * (sums[i] / observed[i] - dmso[row.dmso_pool_id])
    (scratch / 'train_sums.npy').unlink()
    unseen = {dose: np.mean([effect for (_, d), effect in known.items() if d == dose], axis=0)
              for dose in set(train.dose)}
    return known, unseen, set(train.line)


def _mean_baseline(path, conditions, dmso, train_effects):
    known, unseen, training_lines = train_effects
    with mapped_output(path, np.float64, (len(conditions), dmso.shape[1])) as baseline:
        for row in conditions.itertuples(index=False):
            effect = known[row.line, row.dose] if row.line in training_lines else unseen[row.dose]
            mean = np.maximum(dmso[row.dmso_pool_id] + effect, 0.0)
            library = mean.sum()
            if not np.isfinite(library) or library <= 0:
                raise ValueError(f'Invalid clipped mean-effect baseline for condition {row.cond_id}')
            baseline[row.local_idx] = mean * (10000.0 / library)


def _spool_target_rows(reader, conditions, buckets_by_local, paths, workers):
    by_start = conditions.sort_values('start_row')
    starts = by_start.start_row.to_numpy()
    stops = by_start.stop_row.to_numpy()
    local_indices = by_start.local_idx.to_numpy()
    with ExitStack() as stack:
        outputs = [tuple(stack.enter_context(path.open('wb')) for path in bucket) for bucket in paths]
        for _, chunk in _prefetch_files(reader, range(len(reader.paths)), 2048, workers):
            if chunk is None:
                continue
            _, dest, counts, _ = chunk
            positions = starts.searchsorted(dest, side='right') - 1
            if np.any(positions < 0) or np.any(dest >= stops[positions]):
                raise ValueError('Streamed destination falls outside the target conditions')
            bucket_ids = buckets_by_local[local_indices[positions]]
            for bucket in np.unique(bucket_ids):
                keep = bucket_ids == bucket
                rows = counts[keep]
                arrays = (dest[keep], np.diff(rows.indptr), rows.indices, rows.data)
                for file, values, dtype in zip(outputs[bucket], arrays, (np.int64, np.int32, np.int32, np.int32)):
                    values.astype(dtype, copy=False).tofile(file)


def _read_target_bucket(paths, n_genes):
    dest, sizes, indices, counts = (np.fromfile(path, dtype=dtype)
                                    for path, dtype in zip(paths, (np.int64, np.int32, np.int32, np.int32)))
    for path in paths:
        path.unlink()
    indptr = np.concatenate(([0], sizes.cumsum(dtype=np.int64)))
    matrix = sparse.csr_matrix((counts, indices, indptr), shape=(len(dest), n_genes))
    return dest, matrix


def _target_reference(stage, scratch, cohort_dir, axis, conditions, roles, pca, workers):
    sizes = conditions.m_swd.to_numpy(dtype=np.int64)
    indptr = np.concatenate(([0], sizes.cumsum()))
    n_targets, n_genes = len(conditions), len(axis)
    deg_genes = np.empty((n_targets, TOP_K_DEG), dtype=np.int32)
    deg_counts = np.empty(n_targets, dtype=np.uint8)
    ensembl = axis.ensembl_id.to_numpy(dtype=str)
    pools = list(conditions.groupby('dmso_pool_id', observed=True, sort=False))
    n_buckets = min(16, len(pools))
    buckets = [[] for _ in range(n_buckets)]
    bucket_sizes = np.zeros(n_buckets, dtype=np.int64)
    buckets_by_local = np.empty(n_targets, dtype=np.intp)
    pool_sizes = sorted(((int(rows.n_cells.sum()), pool_id, rows) for pool_id, rows in pools), reverse=True)
    for size, pool_id, rows in pool_sizes:
        bucket = bucket_sizes.argmin()
        bucket_sizes[bucket] += size
        buckets[bucket].append((pool_id, rows))
        buckets_by_local[rows.local_idx.to_numpy()] = bucket
    paths = [tuple(scratch / f'target-{bucket}.{name}' for name in ('dest', 'sizes', 'indices', 'counts'))
             for bucket in range(n_buckets)]
    reader = RoleFileReader(cohort_dir, roles)
    _spool_target_rows(reader, conditions, buckets_by_local, paths, workers)

    with ExitStack() as stack:
        means = stack.enter_context(mapped_output(stage / 'pert_means.npy', np.float64, (n_targets, n_genes)))
        panels = {}
        for seed in SWD_SEEDS:
            panels[seed] = dict(indptr=indptr, cond_ids=conditions.cond_id.to_numpy(),
                                m_counts=sizes, pert_local_offsets=np.empty(indptr[-1], dtype=np.int32),
                                dmso_local_offsets=np.empty(indptr[-1], dtype=np.int32))
            for name in ('real_pc', 'dmso_pc'):
                path = scratch / f'{name}-{seed}.npy'
                panels[seed][name] = stack.enter_context(mapped_output(path, np.float32, (indptr[-1], N_PCA)))

        def process_bucket(bucket_paths, groups, executor):
            dest, counts = _read_target_bucket(bucket_paths, n_genes)
            # Apply the sorted order per condition to avoid copying the whole bucket's CSR.
            order = np.argsort(dest)
            sorted_dest = dest[order]
            controls = {}
            for pool_id, _ in groups:
                control = _read_pool(scratch, pool_id, n_genes)
                controls[pool_id] = control, control.tocsc()

            def process_condition(row):
                start, stop = sorted_dest.searchsorted([row.start_row, row.stop_row])
                if stop - start != row.n_cells or not np.array_equal(
                        sorted_dest[start:stop], np.arange(row.start_row, row.stop_row, dtype=np.int64)):
                    raise ValueError(f'Target condition {row.cond_id} rows differ from the cohort')
                idx = row.local_idx
                pert = sparse_cp10k(counts[order[start:stop]])
                control, control_csc = controls[row.dmso_pool_id]
                means[idx] = _sum_genes(pert) / row.n_cells
                deg_genes[idx], deg_counts[idx] = select_top_k_degs(pert.tocsc(), control_csc, ensembl)
                span = slice(indptr[idx], indptr[idx + 1])
                for seed, panel in panels.items():
                    rng = np.random.default_rng(seed + int(row.cond_id))
                    real_ids = rng.choice(row.n_cells, row.m_swd, replace=False)
                    dmso_ids = rng.choice(row.dmso_n, row.m_swd, replace=False)
                    panel['pert_local_offsets'][span] = real_ids
                    panel['dmso_local_offsets'][span] = dmso_ids
                    panel['real_pc'][span] = pca_project(pert[real_ids], pca)
                    panel['dmso_pc'][span] = pca_project(control[dmso_ids], pca)

            rows = (row for _, group in groups for row in group.itertuples(index=False))
            for _ in executor.map(process_condition, rows):
                pass

        with threadpool_limits(limits=1, user_api='blas'), ThreadPoolExecutor(workers) as executor:
            for bucket_paths, groups in zip(paths, buckets):
                process_bucket(bucket_paths, groups, executor)
        for seed, panel in panels.items():
            _save(stage / f'swd_ref_{seed}.npz', panel)
    _save(stage / 'deg_genes.npz', dict(deg_genes=deg_genes, deg_counts=deg_counts))


def _publish(stage, out, split):
    lock = out / '.publishing'
    lock.mkdir()
    try:
        marker = out / REFERENCE_COMPLETE
        if marker.is_file() and json.loads(marker.read_text(encoding='utf-8'))['split'] != split:
            raise ValueError(f'Reference output already contains a different split: {out}')
        marker.unlink(missing_ok=True)
        for path in stage.iterdir():
            if path.name != REFERENCE_COMPLETE:
                os.replace(path, out / path.name)
        os.replace(stage / REFERENCE_COMPLETE, marker)
    finally:
        lock.rmdir()


def build_reference(cohort_dir, vae_dir, test_vae_dir, pca_path=None, *,
                    split='validation', out=None, workers=8):
    """Publish full means, DEG masks, SWD draws, and the public manifest."""
    if split not in SPLIT_ROLES or workers < 1:
        raise ValueError('Provide a valid split and positive workers')
    cohort_dir = Path(cohort_dir)
    reference_root = cohort_dir.parent / 'eval_reference'
    out = Path(out) if out is not None else reference_root / split
    marker = out / REFERENCE_COMPLETE
    if marker.is_file() and json.loads(marker.read_text(encoding='utf-8'))['split'] != split:
        raise ValueError(f'Reference output already contains a different split: {out}')
    pca_path = Path(pca_path) if pca_path is not None else reference_root / 'pca_64.npz'
    axis = load_gene_axis(_axis_path(cohort_dir))
    with np.load(pca_path) as archive:
        pca = {key: archive[key] for key in ('center', 'basis', 'scale', 'directions')}
    if pca['basis'].shape != (len(axis), N_PCA):
        raise ValueError('PCA basis differs from the cohort gene axis or protocol dimension')
    roles = SPLIT_ROLES[split]
    conditions = pd.read_parquet(cohort_dir / 'conditions.parquet')
    conditions = conditions.loc[conditions.role.isin(roles)].sort_values('cond_id', ignore_index=True)
    if conditions.empty:
        raise ValueError(f'No target conditions for {split}')
    conditions = conditions.assign(local_idx=np.arange(len(conditions), dtype=np.int64),
                                   task=conditions.role.map(lambda role: ROLE_TO_TASK.get(role, role)),
                                   is_supplement=conditions.role.isin(SUPPLEMENT_ROLES),
                                   m_swd=np.minimum(N_PRED_CELLS, np.minimum(conditions.n_cells, conditions.dmso_n)))
    pools = pd.read_parquet(cohort_dir / 'dmso_pools.parquet')
    directories = {'train': Path(vae_dir), 'validation': Path(vae_dir)}
    if split == 'test_locked':
        directories['test'] = Path(test_vae_dir)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.reference-', dir=out) as directory:
        scratch = Path(directory)
        stage = scratch / 'pack'
        stage.mkdir()
        dmso = _dmso_reference(conditions, pools, axis, directories, scratch)
        _save(stage / 'dmso_means.npy', dmso)
        effects = _train_effects(cohort_dir, dmso, scratch, workers)
        _mean_baseline(stage / 'mean_effect_baseline.npy', conditions, dmso, effects)
        _target_reference(stage, scratch, cohort_dir, axis, conditions, roles, pca, workers)
        write_parquet(stage / 'public_manifest.parquet', conditions[list(PUBLIC_COLUMNS)])
        try:
            pca_location = os.path.relpath(pca_path.resolve(), out.resolve())
        except ValueError:
            pca_location = str(pca_path.resolve())
        write_json(stage / REFERENCE_COMPLETE, dict(split=split, n_conditions=len(conditions), n_genes=len(axis),
                                                    pca_path=pca_location, seeds=list(SWD_SEEDS)))
        _publish(stage, out, split)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--cohort-dir', type=Path)
    parser.add_argument('--vae-dir', type=Path)
    parser.add_argument('--test-vae-dir', type=Path)
    parser.add_argument('--pca-path', type=Path)
    parser.add_argument('--split', choices=SPLIT_ROLES, default='validation')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args(argv)
    root = args.root
    return build_reference(args.cohort_dir or root / GEN_DIR / 'cohort', args.vae_dir or root / VAE_DIR,
                           args.test_vae_dir or root / TEST_VAE_DIR, args.pca_path,
                           split=args.split, out=args.out, workers=args.workers)


if __name__ == '__main__':
    main()
