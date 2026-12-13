"""Encode the frozen Option-C perturbation cohort and three DMSO splits."""

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from threading import Lock
from types import ModuleType

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from .. import DEFAULT_ROOT, GEN_DIR, mapped_output, write_json, write_parquet
from .latent_store import (DMSO_SPLITS, LATENT_DIM, OPTION_C_PERT_ROLES, PATHWAY_DIM, RESIDUAL_DIM,
                           STORE_NAME, LatentStore, _dmso_path, _perturbation_index, dmso_index, initialize_perturbations,
                           write_train_stats)
from .raw_reader import RoleFileReader, build_token_map, load_gene_axis, rows_in_ranges


VAE_DIR = Path('ProcessedData/tahoe_full_vae')
TEST_VAE_DIR = Path('ProcessedData/tahoe_full_vae_test')
CHECKPOINT = Path(os.environ.get('CELLDRIFTING_VAE_CKPT', 'Runs/pertrake_vae/seed42/best.pt'))
_MODEL_LOCK = Lock()


def _training_module():
    # train_vae imports fcntl for its Linux training lock.
    if os.name == 'nt' and 'fcntl' not in sys.modules:
        sys.modules['fcntl'] = ModuleType('fcntl')
        try:
            return import_module('celldrifting.vae.train_vae')
        finally:
            del sys.modules['fcntl']
    return import_module('celldrifting.vae.train_vae')


def _file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _vae_provenance(checkpoint, model, state):
    cfg = state.get('config', {})
    return dict(
        checkpoint_name=Path(checkpoint).name,
        checkpoint_sha256=_file_sha256(checkpoint),
        seed=cfg.get('seed'),
        arch=type(model).__name__,
        n_params=int(sum(p.numel() for p in model.parameters())),
        genes=int(model.genes),
        pathways=int(model.pathways),
        residual_dim=int(model.residual_dim),
        encoder_first_rank=cfg.get('encoder_first_rank'),
        encoder_hidden=list(cfg.get('encoder_hidden', [])),
        residual_hidden=list(cfg.get('residual_hidden', [])),
        mask_dir=cfg.get('mask_dir'),
        mask_sha256=cfg.get('mask_sha256'),
    )


def _provenance_signature(prov):
    keys = ('checkpoint_sha256', 'arch', 'n_params', 'genes', 'pathways', 'residual_dim',
            'encoder_first_rank', 'encoder_hidden', 'residual_hidden', 'mask_sha256')
    return {k: prov.get(k) for k in keys}


def _verify_store_provenance(store_dir, provenance):
    if provenance is None:
        return
    path = store_dir / 'vae_provenance.json'
    if path.is_file():
        existing = json.loads(path.read_text(encoding='utf-8'))
        if _provenance_signature(existing) != _provenance_signature(provenance):
            raise ValueError(
                'Existing latent store was encoded by a different VAE configuration or mask; '
                'use a fresh --store-dir'
            )


def load_vae(checkpoint, vae_dir, device):
    """Load the audited model factory and strictly restore its checkpoint."""
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    with _MODEL_LOCK:
        train_vae = _training_module()
        saved_data = train_vae.DATA
        try:
            train_vae.DATA = Path(vae_dir)
            model = train_vae.build_model(state['config'])
        finally:
            train_vae.DATA = saved_data
    if (model.pathways, model.residual_dim) != (PATHWAY_DIM, RESIDUAL_DIM):
        raise ValueError('Checkpoint does not have the Option-C latent dimensions')
    model.load_state_dict(state['model'], strict=True)
    model._vae_provenance = _vae_provenance(checkpoint, model, state)
    return model.to(device).eval().requires_grad_(False)


def _dense_counts(counts, device):
    counts = counts.toarray() if sparse.issparse(counts) else counts
    return torch.as_tensor(counts, dtype=torch.float32, device=device)


@torch.inference_mode()
def _encode_batch(model, counts, device):
    tensor = _dense_counts(counts, device)
    with torch.autocast(device.type, enabled=False):
        mu, _ = model.encode(tensor)
    return mu.to(dtype=torch.float16).cpu().numpy()


def _dmso_shards(directory, split, n_genes):
    manifest = pd.read_csv(directory / 'shards.csv')
    for row in manifest[manifest.role == split].sort_values('shard').itertuples(index=False):
        stem = directory / split / f'{row.shard:03d}'
        stratum = pd.read_parquet(stem.with_suffix('.parquet'), columns=['stratum']).stratum.to_numpy()
        with np.load(stem.with_suffix('.npz')) as shard:
            counts = sparse.csr_matrix((shard['counts'], shard['indices'], shard['indptr']),
                                       shape=(len(stratum), n_genes))
        if len(stratum) != row.rows:
            raise ValueError(f'DMSO shard row count mismatch for {stem}')
        yield counts, stratum


def _validation_sample(vae_dir, n_genes):
    pieces = []
    remaining = 2048
    for counts, _ in _dmso_shards(vae_dir, 'validation', n_genes):
        take = min(remaining, counts.shape[0])
        pieces.append(counts[:take])
        remaining -= take
        if not remaining:
            break
    if not pieces:
        raise ValueError('No validation DMSO cells for the precision check')
    return sparse.vstack(pieces, format='csr')


@torch.inference_mode()
def check_precision(model, vae_dir, store_dir, device, sample=None):
    """Measure FP32-encode to FP16-storage rounding error."""
    counts = _validation_sample(vae_dir, model.genes) if sample is None else sample[:2048]
    if not counts.shape[0]:
        raise ValueError('The precision sample must have at least one row')
    tensor = _dense_counts(counts, device)
    with torch.autocast(device.type, enabled=False):
        mu, _ = model.encode(tensor)
        mu_fp16 = mu.half().float()
        decoded = 10000 * model.decode(mu)[0]
        decoded_fp16 = 10000 * model.decode(mu_fp16)[0]
    error = mu_fp16 - mu
    decoded_rms = decoded.square().mean().sqrt().clamp_min(1e-12)
    decoded_rmse = (decoded_fp16 - decoded).square().mean().sqrt()
    metrics = dict(cells=tensor.shape[0], device=device.type, encode_dtype='float32', store_dtype='float16',
                   mu_rmse=error.square().mean().sqrt().item(), mu_max_abs=error.abs().max().item(),
                   decoded_cp10k_rmse=decoded_rmse.item(),
                   decoded_rel_rmse=(decoded_rmse / decoded_rms).item())
    store_dir.mkdir(parents=True, exist_ok=True)
    write_json(store_dir / 'precision_check.json', metrics)
    print(json.dumps(metrics), flush=True)
    return metrics


def encode_dmso(model, cohort_dir, vae_dir, test_dir, store_dir, device, batch_size, splits=DMSO_SPLITS):
    """Write split-local DMSO pools in pool ID, shard, and source row order."""
    provenance = getattr(model, '_vae_provenance', None)
    _verify_store_provenance(store_dir, provenance)
    pools = dmso_index(pd.read_parquet(cohort_dir / 'dmso_pools.parquet'))
    starts = pools.split_start_row.to_numpy()
    stops = pools.split_stop_row.to_numpy()
    cursor = starts.copy()
    by_key = pools.set_index(['ls', 'line', 'plate']).dmso_pool_id
    store_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for split in splits:
            directory = test_dir if split == 'test' else vae_dir
            strata = pd.read_csv(directory / 'strata.csv').query('ls == @split').set_index('stratum')
            keys = pd.MultiIndex.from_frame(strata[['ls', 'line', 'plate']])
            ids = by_key.reindex(keys)
            if ids.isna().any():
                raise ValueError(f'DMSO {split} strata contain an unknown line/plate pool')
            stratum_to_pool = pd.Series(ids.to_numpy(dtype=np.int64), index=strata.index)
            size = int(pools.loc[pools.ls == split, 'dmso_n'].sum())
            output = stack.enter_context(mapped_output(_dmso_path(store_dir, split), np.float16, (size, LATENT_DIM)))
            for counts, stratum in _dmso_shards(directory, split, model.genes):
                pool_ids = stratum_to_pool.reindex(stratum)
                if pool_ids.isna().any():
                    raise ValueError(f'DMSO {split} shard contains an unknown stratum')
                pool_ids = pool_ids.to_numpy(dtype=np.int64)
                for begin in range(0, len(pool_ids), batch_size):
                    end = begin + batch_size
                    ids = pool_ids[begin:end]
                    mu = _encode_batch(model, counts[begin:end], device)
                    for pool_id in np.unique(ids):
                        selected = mu[ids == pool_id]
                        start = cursor[pool_id]
                        stop = start + len(selected)
                        if stop > stops[pool_id]:
                            raise ValueError(f'DMSO count exceeds dmso_pools for pool {pool_id}')
                        output[start:stop] = selected
                        cursor[pool_id] = stop
        mismatch = np.flatnonzero((cursor != stops) & pools.ls.isin(splits).to_numpy())
        if len(mismatch):
            raise ValueError(f'DMSO count differs from dmso_pools for pool {pools.dmso_pool_id.iloc[mismatch[0]]}')
        (store_dir / 'encode.complete.json').unlink(missing_ok=True)
        (store_dir / 'train_latent_stats.npz').unlink(missing_ok=True)
    write_parquet(store_dir / 'dmso_index.parquet', pools)
    write_json(store_dir / 'dmso_splits.json', dict(encoded_splits=list(splits)))
    if provenance is not None:
        write_json(store_dir / 'vae_provenance.json', provenance)


def _done_path(store_dir, file_id):
    return store_dir / 'chunks_done' / f'{file_id:05d}.done'


def _checked_index(cohort_dir, store_dir, roles=OPTION_C_PERT_ROLES):
    index = pd.read_parquet(store_dir / 'latent_index.parquet')
    expected = _perturbation_index(pd.read_parquet(cohort_dir / 'conditions.parquet'), roles)
    if not index.equals(expected):
        raise ValueError('latent_index does not match the Option-C cohort')
    return index


def _prefetch_files(reader, file_ids, batch_size, workers):
    """Overlap CSR conversion and encoding with one queued batch per stream."""
    active = deque()
    file_ids = iter(file_ids)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            def schedule(file_id):
                stream = reader.iter_file(file_id, batch_size)
                active.append((file_id, stream, pool.submit(next, stream, None)))

            for _ in range(workers):
                file_id = next(file_ids, None)
                if file_id is None:
                    break
                schedule(file_id)
            while active:
                file_id, stream, future = active[0]
                chunk = future.result()
                active.popleft()
                if chunk is None:
                    replacement = next(file_ids, None)
                    if replacement is not None:
                        schedule(replacement)
                else:
                    active.append((file_id, stream, pool.submit(next, stream, None)))
                yield file_id, chunk
    finally:
        for _, stream, _ in active:
            stream.close()


def encode_perturbations(model, cohort_dir, vae_dir, store_dir, device, batch_size, workers, shard_id, num_shards,
                         roles=OPTION_C_PERT_ROLES):
    """Encode assigned files and publish a marker after each file has flushed."""
    provenance = getattr(model, '_vae_provenance', None)
    _verify_store_provenance(store_dir, provenance)
    if provenance is not None and not (store_dir / 'vae_provenance.json').is_file():
        write_json(store_dir / 'vae_provenance.json', provenance)
    index = _checked_index(cohort_dir, store_dir, roles)
    store = LatentStore(store_dir)
    outputs = {role: store.open_role_memmap(role, mode='r+') for role in index.role.unique()}
    reader = RoleFileReader(cohort_dir, tuple(outputs))
    vae_axis = vae_dir / 'genes.csv'
    if (reader.n_genes != model.genes or (vae_axis.is_file()
            and not np.array_equal(reader.token_map, build_token_map(load_gene_axis(vae_axis))))):
        raise ValueError('Cohort gene axis differs from the VAE input axis')
    counts = defaultdict(int)
    touched = defaultdict(set)
    ranges = list(reader.ranges.itertuples(name=None))
    file_ids = (i for i in range(shard_id, len(reader.paths), num_shards) if not _done_path(store_dir, i).exists())
    for file_id, chunk in _prefetch_files(reader, file_ids, batch_size, workers):
        if chunk is None:
            for role in touched.pop(file_id, ()):
                outputs[role].flush()
            cells = counts.pop(file_id, 0)
            if cells:
                write_json(_done_path(store_dir, file_id), dict(file_id=file_id, cells=cells))
            continue
        _, dest, csr, _ = chunk
        mu = _encode_batch(model, csr, device)
        for role, start, stop in ranges:
            keep = (dest >= start) & (dest < stop)
            if keep.any():
                outputs[role][dest[keep] - start] = mu[keep]
                touched[file_id].add(role)
        counts[file_id] += len(dest)


def finalize(cohort_dir, store_dir, roles=OPTION_C_PERT_ROLES, dmso_splits=DMSO_SPLITS):
    """Require every Option-C file marker, then publish training moments."""
    index = _checked_index(cohort_dir, store_dir, roles)
    ranges = list(index.groupby('role').agg(start=('start_row', 'min'), stop=('stop_row', 'max'))
                  .itertuples(index=False, name=None))
    offsets = np.load(cohort_dir / 'file_offsets.npy', mmap_mode='r')
    destinations = np.load(cohort_dir / 'file_sorted_dest.npy', mmap_mode='r')
    files_done = 0
    for file_id, (begin, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        expected = int(np.count_nonzero(rows_in_ranges(destinations[begin:end], ranges)))
        if expected:
            marker = _done_path(store_dir, file_id)
            if not marker.is_file():
                raise ValueError(f'Missing completion marker for file {file_id}')
            if json.loads(marker.read_text(encoding='utf-8')) != dict(file_id=file_id, cells=expected):
                raise ValueError(f'Completion marker count differs for file {file_id}')
            files_done += 1
    pools = pd.read_parquet(store_dir / 'dmso_index.parquet')
    stats = write_train_stats(store_dir)
    result = dict(perturbation_cells=int(index.n_cells.sum()), dmso_cells=int(pools.loc[pools.ls.isin(dmso_splits), 'dmso_n'].sum()),
                  files_done=files_done, pert_train_cells=stats['pert_count'], dmso_train_cells=stats['dmso_count'])
    write_json(store_dir / 'encode.complete.json', result)
    print(json.dumps(result), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--cohort-dir', type=Path)
    parser.add_argument('--vae-dir', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--store-dir', type=Path)
    parser.add_argument('--gpu', default='0', help='CUDA device index or cpu')
    parser.add_argument('--batch-size', type=int, default=2048)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--check-precision', action='store_true')
    parser.add_argument('--precision-sample', type=Path, help='Optional .npy array of validation counts')
    parser.add_argument('--encode-dmso', action='store_true')
    parser.add_argument('--init-pert', action='store_true')
    parser.add_argument('--shard-id', type=int)
    parser.add_argument('--num-shards', type=int)
    parser.add_argument('--dmso-splits', nargs='+', choices=DMSO_SPLITS, default=list(DMSO_SPLITS))
    parser.add_argument('--roles', nargs='+', choices=OPTION_C_PERT_ROLES, default=list(OPTION_C_PERT_ROLES))
    parser.add_argument('--finalize', action='store_true')
    parser.add_argument('--all', action='store_true', help='Run every stage as a single shard')
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.workers < 1:
        parser.error('--batch-size and --workers must be positive')
    if args.all:
        if args.shard_id not in (None, 0) or args.num_shards not in (None, 1):
            parser.error('--all uses shard 0 of 1')
        args.check_precision = args.encode_dmso = args.init_pert = args.finalize = True
        args.shard_id, args.num_shards = 0, 1
    if args.shard_id is not None:
        if args.num_shards is None or not 0 <= args.shard_id < args.num_shards:
            parser.error('--shard-id requires --num-shards and 0 <= shard_id < num_shards')
    elif args.num_shards is not None:
        parser.error('--num-shards requires --shard-id')
    if not (args.check_precision or args.encode_dmso or args.init_pert or args.shard_id is not None or args.finalize):
        parser.error('Select an encoding stage or --all')
    root = args.root.resolve()
    cohort_dir = args.cohort_dir or root / GEN_DIR / 'cohort'
    vae_dir = args.vae_dir or root / VAE_DIR
    store_dir = args.store_dir or root / GEN_DIR / STORE_NAME
    dmso_splits = tuple(args.dmso_splits)
    roles = tuple(args.roles)
    if args.check_precision or args.encode_dmso or args.shard_id is not None:
        device = torch.device('cpu' if args.gpu == 'cpu' else f'cuda:{int(args.gpu)}')
        model = load_vae(args.checkpoint or root / CHECKPOINT, vae_dir, device)
    if args.check_precision:
        sample = np.load(args.precision_sample) if args.precision_sample else None
        check_precision(model, vae_dir, store_dir, device, sample)
    if args.encode_dmso:
        encode_dmso(model, cohort_dir, vae_dir, root / TEST_VAE_DIR, store_dir, device, args.batch_size, splits=dmso_splits)
    if args.init_pert:
        initialize_perturbations(store_dir, pd.read_parquet(cohort_dir / 'conditions.parquet'), roles)
    if args.shard_id is not None:
        encode_perturbations(model, cohort_dir, vae_dir, store_dir, device, args.batch_size,
                             args.workers, args.shard_id, args.num_shards, roles=roles)
    if args.finalize:
        finalize(cohort_dir, store_dir, roles=roles, dmso_splits=dmso_splits)


if __name__ == '__main__':
    main()
