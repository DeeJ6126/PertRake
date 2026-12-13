"""Cache train perturbation and DMSO pool summaries on the frozen Tahoe axes."""

import argparse
import json
import os
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .. import DEFAULT_ROOT, GEN_DIR, mapped_output, write_json
from ..evaluation.build_reference import _axis_path, _check_dmso_axis, _save, _sum_genes
from ..evaluation.metrics import pca_project, sparse_cp10k
from ..evaluation.protocol import N_PCA
from .encode import TEST_VAE_DIR, VAE_DIR, _dmso_shards, _prefetch_files
from .latent_store import DMSO_SPLITS, LATENT_DIM, STORE_NAME, LatentStore, _require_pert_role
from .raw_reader import RoleFileReader, load_gene_axis


COMPLETE = 'summaries.complete.json'
MODES = ('latent', 'gene', 'dmso_libs', 'all')
DMSO_LIBRARY_FILE = 'dmso_library_sizes.npz'


def _train_conditions(cohort_dir):
    conditions = pd.read_parquet(cohort_dir / 'conditions.parquet')
    train = conditions.loc[conditions.role == 'train'].sort_values('cond_id', ignore_index=True)
    if train.empty or not train.cond_id.is_unique or (train.n_cells <= 0).any():
        raise ValueError('Expected unique, nonempty training conditions')
    return train


def _dmso_pools(cohort_dir):
    """Load DMSO pools; expects consecutive 0..N-1 dmso_pool_id indexing across splits."""
    pools = pd.read_parquet(cohort_dir / 'dmso_pools.parquet').sort_values('dmso_pool_id', ignore_index=True)
    if (pools.empty or not np.array_equal(pools.dmso_pool_id, np.arange(len(pools)))
            or not pools.ls.isin(DMSO_SPLITS).all() or (pools.dmso_n <= 0).any()):
        raise ValueError('Expected consecutive DMSO pool IDs with valid splits and positive counts')
    return pools


def _train_latent_summary(store, train, center, scale, *, role='train'):
    if role != 'train' or not train.role.eq('train').all():
        raise ValueError('Perturbation summaries require the train role')
    _require_pert_role('train')
    index = store._index('latent_index', 'cond_id').reindex(train.cond_id)
    if not index.role.eq('train').all() or not np.array_equal(index.n_cells, train.n_cells):
        raise ValueError('Latent index does not match the training conditions')
    starts = index.role_start_row.to_numpy()
    stops = index.role_stop_row.to_numpy()
    latent = store.open_role_memmap('train')
    order = np.argsort(starts)
    if (latent.shape != (int(train.n_cells.sum()), LATENT_DIM) or starts[order[0]] != 0
            or stops[order[-1]] != len(latent) or not np.array_equal(starts[order][1:], stops[order][:-1])
            or not np.array_equal(stops - starts, train.n_cells)):
        raise ValueError('Latent slices do not match the training condition counts')

    means = np.empty((len(train), LATENT_DIM), dtype=np.float32)
    stds = np.empty_like(means)
    for pos, (start, stop) in enumerate(zip(starts, stops)):
        raw = latent[start:stop].astype(np.float64)
        means[pos] = (raw.mean(axis=0) - center) / scale
        stds[pos] = raw.std(axis=0, ddof=0) / scale
    return means, stds


def _latent_summaries(latent_dir, train, pools):
    store = LatentStore(latent_dir)
    with np.load(store.directory / 'train_latent_stats.npz') as archive:
        pert_mean, pert_std, dmso_mean, dmso_std = (
            np.asarray(archive[name], dtype=np.float64)
            for name in ('pert_mean', 'pert_std', 'dmso_mean', 'dmso_std'))
    if (any(value.shape != (LATENT_DIM,) or not np.isfinite(value).all()
            for value in (pert_mean, pert_std, dmso_mean, dmso_std))
            or np.any(pert_std <= 0) or np.any(dmso_std <= 0)):
        raise ValueError('Invalid training latent centers or scales')

    train_mean, train_std = _train_latent_summary(store, train, pert_mean, pert_std)
    index = store._index('dmso_index', 'dmso_pool_id').reindex(pools.dmso_pool_id)
    if not np.array_equal(index.ls, pools.ls) or not np.array_equal(index.dmso_n, pools.dmso_n):
        raise ValueError('Latent index does not match the DMSO pools')
    dmso = {name: np.empty((len(pools), LATENT_DIM), dtype=np.float32) for name in
            ('dmso_z_mean', 'dmso_z_std', 'dmso_z_q25', 'dmso_z_q75', 'dmso_in_pert_z_mean')}
    for pos, (pool_id, n_cells) in enumerate(pools[['dmso_pool_id', 'dmso_n']].itertuples(index=False, name=None)):
        raw = store.read_dmso_pool(pool_id).astype(np.float64)
        if raw.shape != (n_cells, LATENT_DIM):
            raise ValueError(f'Latent cell count differs for DMSO pool {pool_id}')
        mean = raw.mean(axis=0)
        q25, q75 = np.quantile(raw, (0.25, 0.75), axis=0)
        dmso['dmso_z_mean'][pos] = (mean - dmso_mean) / dmso_std
        dmso['dmso_z_std'][pos] = raw.std(axis=0, ddof=0) / dmso_std
        dmso['dmso_z_q25'][pos] = (q25 - dmso_mean) / dmso_std
        dmso['dmso_z_q75'][pos] = (q75 - dmso_mean) / dmso_std
        dmso['dmso_in_pert_z_mean'][pos] = (mean - pert_mean) / pert_std
    arrays = dict(**dmso, train_z_mean=train_mean, train_z_std=train_std)
    if any(not np.isfinite(values).all() for values in arrays.values()):
        raise ValueError('Non-finite latent summary values')
    return dict(train_cond_ids=train.cond_id.to_numpy(), dmso_pool_ids=pools.dmso_pool_id.to_numpy(), **arrays)


def _require_counts(kind, ids, observed, expected):
    mismatch = np.flatnonzero(observed != expected)
    if len(mismatch):
        i = mismatch[0]
        raise ValueError(f'{kind} count mismatch for ID {ids[i]}: observed {observed[i]}, expected {expected[i]}')


def _train_gene_means(cohort_dir, train, stage, scratch, batch_size, workers):
    order = np.argsort(train.start_row.to_numpy())
    starts = train.start_row.to_numpy()[order]
    stops = train.stop_row.to_numpy()[order]
    if not np.array_equal(starts[1:], stops[:-1]) or not np.array_equal(stops - starts, train.n_cells.to_numpy()[order]):
        raise ValueError('Training condition ranges must be contiguous and match their cell counts')
    reader = RoleFileReader(cohort_dir, ('train',))
    shape = len(train), reader.n_genes
    observed = np.zeros(len(train), dtype=np.int64)
    with ExitStack() as stack:
        for array in (reader.offsets, reader.rows, reader.dest):
            stack.callback(array._mmap.close)
        sums = stack.enter_context(mapped_output(scratch / 'train_sums.npy', np.float64, shape))
        chunks = stack.enter_context(closing(_prefetch_files(reader, range(len(reader.paths)), batch_size, workers)))
        for _, chunk in chunks:
            if chunk is None:
                continue
            _, dest, counts, library = chunk
            positions = starts.searchsorted(dest, side='right') - 1
            if np.any(positions < 0) or np.any(dest >= stops[positions]):
                raise ValueError('Streamed destination is outside the training conditions')
            groups = order[positions]
            x = sparse_cp10k(counts, library)
            for idx in np.unique(groups):
                subset = x[groups == idx]
                sums[idx] += _sum_genes(subset)
                observed[idx] += subset.shape[0]
        _require_counts('Training condition', train.cond_id.to_numpy(), observed, train.n_cells.to_numpy())
        with mapped_output(stage / 'train_pert_means.npy', np.float32, shape) as means:
            for start in range(0, len(train), 128):
                span = slice(start, start + 128)
                means[span] = sums[span] / observed[span, None]
    (scratch / 'train_sums.npy').unlink()
    _save(stage / 'train_cond_ids.npy', train.cond_id.to_numpy())


def _dmso_directories(paths):
    directories = {}
    for path in paths:
        path = Path(path)
        manifest = path / 'shards.csv'
        if not manifest.is_file():
            continue
        roles = pd.read_csv(manifest, usecols=['role']).role.unique()
        for split in roles:
            if split in DMSO_SPLITS:
                directories.setdefault(split, path)
    return directories


def _dmso_shard_libraries(directory, split, n_genes, use_libraries):
    """Read each count shard once and use its stored library sizes when present."""
    paths = []
    if use_libraries:
        manifest = pd.read_csv(directory / 'shards.csv', usecols=['role', 'shard'])
        paths = [directory / split / f'{shard:03d}.npz'
                 for shard in manifest.loc[manifest.role == split, 'shard'].sort_values()]
    for i, (counts, strata_ids) in enumerate(_dmso_shards(directory, split, n_genes)):
        libraries = None
        if use_libraries:
            path = paths[i]
            with np.load(path) as shard:
                raw = shard['library_size'] if 'library_size' in shard else np.asarray(counts.sum(axis=1)).ravel()
            if raw.shape != (counts.shape[0],) or raw.dtype.kind not in 'iuf':
                raise ValueError(f'Invalid DMSO library sizes in {path}')
            with np.errstate(over='ignore', under='ignore'):
                libraries = raw.astype(np.float32, copy=False)
            if not np.isfinite(libraries).all() or np.any(libraries <= 0):
                raise ValueError(f'Invalid DMSO library sizes in {path}')
        yield counts, strata_ids, libraries


def _dmso_summaries(pools, axis, source, directories, *, use_means, use_libraries):
    shape = len(pools), len(axis)
    means = None
    missing = np.zeros(len(pools), dtype=bool)
    if use_means:
        means = np.full(shape, np.nan) if source is None else np.load(source).astype(np.float64)
        if means.shape != shape:
            raise ValueError(f'Expected DMSO means of shape {shape}, got {means.shape}')
        if np.isinf(means).any() or np.any(means < 0):
            raise ValueError('DMSO gene means contain infinite or negative values')
        missing = np.isnan(means).any(axis=1)

    expected = pools.dmso_n.to_numpy(dtype=np.int64)
    libraries = None
    if use_libraries:
        indptr = np.r_[0, expected.cumsum()]
        libraries = dict(dmso_pool_ids=pools.dmso_pool_id.to_numpy(dtype=np.int64),
                         pool_splits=pools.ls.to_numpy(dtype=str), indptr=indptr,
                         library_sizes=np.empty(indptr[-1], dtype=np.float32))
    if use_libraries or missing.any():
        by_split = _dmso_directories(directories)
        for split, split_pools in pools.groupby('ls', sort=False):
            ids = split_pools.dmso_pool_id.to_numpy()
            mean_ids = ids[missing[ids]]
            needed = ids if use_libraries else mean_ids
            if not len(needed):
                continue
            if split not in by_split:
                raise FileNotFoundError(f'Missing shards for {len(needed)} {split} DMSO pools; provide --dmso-dirs')
            directory = by_split[split]
            _check_dmso_axis(directory, axis)
            strata = pd.read_csv(directory / 'strata.csv').query('ls == @split').set_index('stratum')
            keys = split_pools.set_index(['line', 'plate']).dmso_pool_id
            mapped = keys.reindex(pd.MultiIndex.from_frame(strata[['line', 'plate']]))
            if mapped.isna().any():
                raise ValueError(f'Unknown DMSO pool in {split} strata')
            by_stratum = pd.Series(mapped.to_numpy(dtype=np.int64), index=strata.index)
            sums = np.zeros((len(mean_ids), len(axis)), dtype=np.float64)
            observed = np.zeros(len(pools), dtype=np.int64)
            for counts, strata_ids, shard_libraries in _dmso_shard_libraries(
                    directory, split, len(axis), use_libraries):
                labels = by_stratum.reindex(strata_ids)
                if labels.isna().any():
                    raise ValueError(f'Unknown stratum in {split} DMSO shard')
                groups = labels.to_numpy(dtype=np.int64)
                for pool_id in np.unique(groups if use_libraries else groups[missing[groups]]):
                    mask = groups == pool_id
                    previous = observed[pool_id]
                    observed[pool_id] += np.count_nonzero(mask)
                    if use_libraries:
                        if observed[pool_id] > expected[pool_id]:
                            span = slice(pool_id, pool_id + 1)
                            _require_counts('DMSO pool', libraries['dmso_pool_ids'][span],
                                            observed[span], expected[span])
                        start, stop = indptr[pool_id] + previous, indptr[pool_id] + observed[pool_id]
                        libraries['library_sizes'][start:stop] = shard_libraries[mask]
                    if missing[pool_id]:
                        sums[mean_ids.searchsorted(pool_id)] += _sum_genes(sparse_cp10k(counts[mask]))
            _require_counts('DMSO pool', needed, observed[needed], expected[needed])
            if len(mean_ids):
                means[mean_ids] = sums / observed[mean_ids, None]

    if means is not None:
        valid = np.isfinite(means).all(axis=1) & np.isclose(means.sum(axis=1), 10_000, rtol=0, atol=1e-2)
        if not valid.all():
            raise ValueError(f'DMSO means for pool {np.flatnonzero(~valid)[0]} do not sum to 10000 CP10k')
        means = means.astype(np.float32)
    return means, libraries


def _dmso_pca64(means, pca_path):
    with np.load(pca_path) as archive:
        pca = {key: archive[key] for key in ('center', 'basis', 'scale')}
    if (pca['center'].shape != (means.shape[1],) or pca['basis'].shape != (means.shape[1], N_PCA)
            or pca['scale'].shape != (N_PCA,) or np.any(pca['scale'] <= 0)):
        raise ValueError('PCA dimensions or scales differ from the frozen gene axis')
    # pca_project applies log1p internally.
    result = pca_project(means.astype(np.float64), pca).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Non-finite DMSO PCA scores')
    return result


def _publish(stage, out, metadata):
    files = sorted(path.name for path in stage.iterdir())
    lock = out / '.publishing'
    lock.mkdir()
    try:
        marker = out / COMPLETE
        previous = json.loads(marker.read_text(encoding='utf-8')) if marker.is_file() else {}
        existing = {name for name in previous.get('files', []) if (out / name).is_file()}
        write_json(stage / COMPLETE, dict(previous | metadata, files=sorted(existing.union(files))))
        marker.unlink(missing_ok=True)
        for name in files:
            os.replace(stage / name, out / name)
        os.replace(stage / COMPLETE, marker)
    finally:
        lock.rmdir()


def build_train_summaries(root=DEFAULT_ROOT, *, mode='all', cohort_dir=None, latent_dir=None, out_dir=None,
                          pca_path=None, dmso_means_path=None, dmso_dirs=None, workers=8, batch_size=2048):
    """Publish per-condition and per-pool caches, then mark the completed build."""
    if mode not in MODES or min(workers, batch_size) < 1:
        raise ValueError('Provide a valid summary mode and positive workers and batch size')
    root = Path(root).resolve()
    cohort = Path(cohort_dir) if cohort_dir is not None else root / GEN_DIR / 'cohort'
    latent = Path(latent_dir) if latent_dir is not None else root / GEN_DIR / STORE_NAME
    out = Path(out_dir) if out_dir is not None else root / GEN_DIR / 'summaries'
    pools = _dmso_pools(cohort)
    use_latent, use_gene = mode in ('latent', 'all'), mode in ('gene', 'all')
    use_libraries = mode in ('dmso_libs', 'all')
    use_means = use_gene or pca_path is not None
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(mode=mode, dmso_pools=len(pools))
    if use_latent or use_gene:
        train = _train_conditions(cohort)
        metadata.update(perturbation_role='train', train_conditions=len(train), train_cells=int(train.n_cells.sum()))
    with TemporaryDirectory(prefix='.summaries-', dir=out) as directory:
        scratch = Path(directory)
        stage = scratch / 'pack'
        stage.mkdir()
        if use_latent:
            arrays = _latent_summaries(latent, train, pools)
            metadata['latent_standardization'] = dict(train_z='pert', dmso_z='dmso',
                                                       dmso_in_pert_z='pert', ddof=0)
        if use_means or use_libraries:
            axis = load_gene_axis(_axis_path(cohort))
            if use_means and dmso_means_path is None:
                reference = cohort.parent / 'eval_reference'
                candidates = [out / 'dmso_gene_means.npy'] if not use_gene else []
                candidates += [reference / split / 'dmso_means.npy' for split in ('test_locked', 'validation')]
                dmso_means_path = next((path for path in candidates if path.is_file()), None)
            directories = (root / VAE_DIR, root / TEST_VAE_DIR) if dmso_dirs is None else dmso_dirs
            dmso_means, libraries = _dmso_summaries(pools, axis, dmso_means_path, directories,
                                                   use_means=use_means, use_libraries=use_libraries)
            if use_libraries:
                _save(stage / DMSO_LIBRARY_FILE, libraries)
            if pca_path is not None:
                pcs = _dmso_pca64(dmso_means, pca_path)
                _save(stage / 'dmso_pca64.npy', pcs)
                if use_latent:
                    arrays['dmso_pca64'] = pcs
            if use_gene:
                _save(stage / 'dmso_gene_means.npy', dmso_means)
                _train_gene_means(cohort, train, stage, scratch, batch_size, workers)
                metadata['n_genes'] = len(axis)
        if use_latent:
            _save(stage / 'latent_summaries.npz', arrays)
        _publish(stage, out, metadata)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--mode', choices=MODES, default='all')
    parser.add_argument('--cohort-dir', type=Path)
    parser.add_argument('--latent-dir', type=Path)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--pca-path', type=Path)
    parser.add_argument('--dmso-means-path', type=Path)
    parser.add_argument('--dmso-dirs', '--vae-dmso-dirs', nargs='+', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=2048)
    args = parser.parse_args(argv)
    if min(args.workers, args.batch_size) < 1:
        parser.error('--workers and --batch-size must be positive')
    return build_train_summaries(**vars(args))


if __name__ == '__main__':
    main()
