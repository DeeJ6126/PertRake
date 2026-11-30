"""Shared data streaming, DMSO CSR cache, internal-train holdout folds, and readout helpers."""

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from scipy import sparse, stats

from .. import DEFAULT_ROOT, GEN_DIR, atomic_path, write_json, write_parquet
from ..data.raw_reader import RoleFileReader, _iter_sorted_rows
from ..evaluation.metrics import VARIANCE_FLOOR, normalize_predictions, pca_project, swd
from ..evaluation.protocol import DOSES, N_PRED_CELLS, TOP_K_DEG

INTERNAL_TASKS = ('internal_new_drug', 'internal_new_line', 'internal_combo', 'internal_double_new')
LOG1P_CLAMP_MAX = 11.5  # expm1(11.5) ~ 98715 > 10000 CP10K max, prevents float32 overflow


def shard_file_ids(n_files, seed, epoch, worker_id, num_workers, *, salt=0):
    """Return disjoint per-worker file IDs from one shared (seed, epoch) permutation."""
    shared_rng = np.random.default_rng([int(seed), int(epoch), int(salt)])
    all_files = np.arange(int(n_files), dtype=np.int64)
    shared_rng.shuffle(all_files)
    return all_files[int(worker_id)::int(num_workers)]


def log1p_samples_to_cp10k(values, *, max_log1p=LOG1P_CLAMP_MAX):
    """Convert generated log1p(CP10K) samples to finite positive-library CP10K."""
    cap = float(LOG1P_CLAMP_MAX if max_log1p is None else max_log1p)
    if not (math.isfinite(cap) and cap > 0.0):
        raise ValueError(f'max_log1p must be finite and > 0, got {max_log1p!r}')
    if isinstance(values, torch.Tensor):
        if not torch.isfinite(values).all():
            raise ValueError('Non-finite values in log1p_samples_to_cp10k')
        clamped = values.float().clamp(min=0.0, max=cap)
        cp10k = torch.expm1(clamped)
        row_sum = cp10k.sum(dim=-1, keepdim=True)
        fallback = cp10k.new_full((1, cp10k.shape[-1]), 10000.0 / cp10k.shape[-1])
        return torch.where(row_sum > 0, cp10k, fallback)
    arr = np.asarray(values, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError('Non-finite values in log1p_samples_to_cp10k')
    cp10k = np.expm1(np.clip(arr, 0.0, cap))
    row_sum = cp10k.sum(axis=-1, keepdims=True)
    bad = row_sum[..., 0] <= 0
    if np.any(bad):
        cp10k[bad] = 10000.0 / cp10k.shape[-1]
    return cp10k


def shared_poisson_from_intensity(intensity_cp10k, pool_ids, dmso_libraries, seed, device='cpu', cond_ids=None):
    """Sample discrete Poisson counts from pre-sampling intensity keyed by cond_id when provided."""
    intensity = torch.as_tensor(intensity_cp10k, dtype=torch.float32, device=device)
    row_sum = intensity.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    q = intensity / row_sum
    out = torch.empty_like(intensity)
    for i, pool_id in enumerate(pool_ids):
        if cond_ids is not None:
            cid = int(cond_ids[i])
            rng = np.random.default_rng([int(seed), int(pool_id), cid, 17])
            msg = f'{int(seed)}:{int(pool_id)}:{cid}:173'.encode('ascii')
            t_seed = int.from_bytes(hashlib.blake2b(msg, digest_size=8).digest(), 'little') & 0x7FFFFFFFFFFFFFFF
        else:
            rng = np.random.default_rng([int(seed), int(pool_id), i, 17])
            t_seed = (int(seed) * 1000003 + i * 97 + int(pool_id)) & 0x7FFFFFFFFFFFFFFF
        sizes = rng.choice(dmso_libraries[int(pool_id)], intensity.shape[1], replace=True)
        mu = (q[i] * torch.as_tensor(sizes, dtype=torch.float32, device=device)[:, None]).clamp_min(0.0)
        gen = torch.Generator(device=device).manual_seed(t_seed)
        counts = torch.poisson(mu, generator=gen)
        csum = counts.sum(dim=-1, keepdim=True)
        qi = torch.where(csum > 0, counts / csum.clamp_min(1e-12), q[i])
        out[i] = qi * 10000.0
    return out.cpu().numpy()


def load_allowed_dmso_libraries(root=DEFAULT_ROOT, allowed=('train', 'validation')):
    """Load DMSO empirical library sizes strictly limited to permitted splits."""
    root = Path(root)
    gen = root / GEN_DIR
    dmso_index = pd.read_parquet(gen / 'cohort' / 'dmso_pools.parquet').set_index('dmso_pool_id').sort_index()
    path = gen / 'summaries' / 'dmso_library_sizes.npz'
    with np.load(path) as archive:
        ids = archive['dmso_pool_ids']
        splits = archive['pool_splits']
        indptr = archive['indptr']
        sizes = archive['library_sizes']
    libraries = {}
    for i, pool_id in enumerate(ids):
        if str(splits[i]) in allowed:
            vals = sizes[indptr[i]:indptr[i + 1]]
            if not len(vals) or not np.isfinite(vals).all() or np.any(vals <= 0):
                raise ValueError(f'Invalid library sizes for DMSO pool {pool_id}')
            libraries[int(pool_id)] = vals
    return libraries, dmso_index


def resolve_eval_split(split='validation'):
    """Resolve an evaluation split switch to reference directory name and permitted DMSO roles."""
    norm = 'test_locked' if split in ('test', 'test_locked') else split
    if norm == 'validation':
        return dict(ref_name='validation', allowed_roles=('train', 'validation'), allow_test=False)
    if norm == 'test_locked':
        return dict(ref_name='test_locked', allowed_roles=('train', 'validation', 'test'), allow_test=True)
    raise ValueError(f'Unknown evaluation split {split!r}; expected validation or test_locked')


def _build_dmso_csr_cache(vae_dir, dmso_pools_path, out_dir, roles, n_genes=14000):
    """Build an idempotent mmap-friendly CSR cache of DMSO log1p_cp10k cells for `roles`."""
    marker = out_dir / 'complete.json'
    if marker.is_file():
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    dmso_pools = pd.read_parquet(dmso_pools_path)
    dmso_pools = dmso_pools[dmso_pools.ls.isin(roles)].sort_values('dmso_pool_id')
    if dmso_pools.empty:
        raise ValueError(f'No DMSO pools found for roles {roles}')
    pool_map = {(row.line, row.plate): int(row.dmso_pool_id) for row in dmso_pools.itertuples(index=False)}

    strata = pd.read_csv(vae_dir / 'strata.csv')
    stratum_to_pool = {}
    for row in strata.itertuples(index=False):
        if row.ls in roles:
            key = (row.line, row.plate)
            if key not in pool_map:
                raise ValueError(f'Stratum {key} missing from {roles} dmso_pools.parquet')
            stratum_to_pool[int(row.stratum)] = pool_map[key]

    shards = pd.read_csv(vae_dir / 'shards.csv')
    shards = shards[shards.role.isin(roles)].sort_values(['role', 'shard'])
    if shards.empty:
        raise ValueError(f'No DMSO shards found in {vae_dir} for roles {roles}')

    per_pool_blocks = defaultdict(list)
    total_rows = 0
    total_nnz = 0
    for row in shards.itertuples(index=False):
        stem = vae_dir / row.role / f'{int(row.shard):03d}'
        pq_strata = pd.read_parquet(stem.with_suffix('.parquet'), columns=['stratum']).stratum.to_numpy()
        with np.load(stem.with_suffix('.npz')) as npz:
            indptr = npz['indptr'].astype(np.int64, copy=False)
            indices = npz['indices'].astype(np.int32, copy=False)
            values = npz['log1p_cp10k'].astype(np.float32, copy=False)
        if len(pq_strata) != len(indptr) - 1:
            raise ValueError(f'Row mismatch in DMSO shard {stem}')
        mapped_pools = np.fromiter((stratum_to_pool[int(s)] for s in pq_strata), dtype=np.int64, count=len(pq_strata))
        csr = sparse.csr_matrix((values, indices, indptr), shape=(len(pq_strata), n_genes))
        order = np.argsort(mapped_pools, kind='stable')
        sorted_pools = mapped_pools[order]
        splits = np.flatnonzero(np.diff(sorted_pools)) + 1
        for grp in np.split(order, splits):
            pid = int(mapped_pools[grp[0]])
            per_pool_blocks[pid].append(csr[grp])
        total_rows += len(pq_strata)
        total_nnz += len(values)

    pool_ids = np.array(sorted(dmso_pools.dmso_pool_id.astype(np.int64)), dtype=np.int64)
    pool_ranges = np.zeros((len(pool_ids), 2), dtype=np.int64)
    expected_counts = dmso_pools.set_index('dmso_pool_id').dmso_n.to_dict()

    stacked_pools = []
    cur_row = 0
    for idx, pid in enumerate(pool_ids):
        blocks = per_pool_blocks[int(pid)]
        pool_csr = sparse.vstack(blocks, format='csr') if len(blocks) > 1 else blocks[0]
        if pool_csr.shape[0] != int(expected_counts[int(pid)]):
            raise ValueError(f'DMSO pool {pid} count mismatch: {pool_csr.shape[0]} vs {expected_counts[int(pid)]}')
        pool_ranges[idx] = (cur_row, cur_row + pool_csr.shape[0])
        cur_row += pool_csr.shape[0]
        stacked_pools.append(pool_csr)

    all_csr = sparse.vstack(stacked_pools, format='csr')
    if all_csr.shape[0] != total_rows or all_csr.nnz != total_nnz:
        raise ValueError('Total DMSO CSR row or nnz mismatch after packing')

    np.save(out_dir / 'pool_ids.npy', pool_ids)
    np.save(out_dir / 'pool_ranges.npy', pool_ranges)
    np.save(out_dir / 'indptr.npy', all_csr.indptr.astype(np.int64, copy=False))
    np.save(out_dir / 'indices.npy', all_csr.indices.astype(np.int32, copy=False))
    np.save(out_dir / 'data.npy', all_csr.data.astype(np.float32, copy=False))
    write_json(marker, dict(
        roles=list(roles),
        n_pools=int(len(pool_ids)),
        n_rows=int(total_rows),
        n_nnz=int(total_nnz),
    ))
    return out_dir


def ensure_dmso_csr_cache(root=DEFAULT_ROOT, out_dir=None):
    """Build or validate a mmap-friendly CSR cache of train+validation DMSO log1p_cp10k cells.

    Strictly refuses test DMSO data (`tahoe_full_vae_test` is never touched).
    """
    root = Path(root)
    gen = root / GEN_DIR
    return _build_dmso_csr_cache(
        root / 'ProcessedData' / 'tahoe_full_vae',
        gen / 'cohort' / 'dmso_pools.parquet',
        Path(out_dir) if out_dir is not None else gen / 'summaries' / 'dmso_tv_csr',
        ('train', 'validation'),
    )


def ensure_dmso_test_csr_cache(root=DEFAULT_ROOT, out_dir=None):
    """Build or validate a separate CSR cache strictly for locked test DMSO pools."""
    root = Path(root)
    gen = root / GEN_DIR
    return _build_dmso_csr_cache(
        root / 'ProcessedData' / 'tahoe_full_vae_test',
        gen / 'cohort' / 'dmso_pools.parquet',
        Path(out_dir) if out_dir is not None else gen / 'summaries' / 'dmso_test_csr',
        ('test',),
    )


class DMSOPoolStore:
    """Memory-mapped reader for DMSO cells (log1p_cp10k CSR) with locked test isolation."""

    @staticmethod
    def _load_store(cache_dir, role_map, valid_roles):
        cache_dir = Path(cache_dir)
        pool_ids = np.load(cache_dir / 'pool_ids.npy')
        for pid in pool_ids:
            if role_map[int(pid)] not in valid_roles:
                raise ValueError(f'Unexpected DMSO split {role_map[int(pid)]} for store {cache_dir}')
        return dict(
            pool_ids=pool_ids,
            pool_ranges=np.load(cache_dir / 'pool_ranges.npy'),
            indptr=np.load(cache_dir / 'indptr.npy', mmap_mode='r'),
            indices=np.load(cache_dir / 'indices.npy', mmap_mode='r'),
            data=np.load(cache_dir / 'data.npy', mmap_mode='r'),
        )

    def __init__(self, cache_dir, dmso_pools_df, allowed_roles=('train', 'validation'), *,
                 test_cache_dir=None, allow_test=False):
        permitted = ('train', 'validation', 'test') if allow_test else ('train', 'validation')
        if any(r not in permitted for r in allowed_roles):
            raise ValueError(f'DMSOPoolStore forbids roles {allowed_roles} (allow_test={allow_test})')
        self.cache_dir = Path(cache_dir)
        self.allow_test = bool(allow_test)
        role_map = dmso_pools_df.set_index('dmso_pool_id').ls.to_dict()
        self.allowed_pool_ids = {int(pid) for pid, r in role_map.items() if r in allowed_roles}

        tv_store = self._load_store(self.cache_dir, role_map, ('train', 'validation'))
        self.pool_ids = tv_store['pool_ids']
        self.pool_ranges = tv_store['pool_ranges']
        self.indptr = tv_store['indptr']
        self.indices = tv_store['indices']
        self.data = tv_store['data']
        self._stores = [tv_store]
        self._id_to_pos = {int(pid): i for i, pid in enumerate(self.pool_ids)}
        self._id_to_loc = {int(pid): (0, i) for i, pid in enumerate(self.pool_ids)}

        if self.allow_test and ('test' in allowed_roles):
            t_dir = Path(test_cache_dir) if test_cache_dir is not None else self.cache_dir.parent / 'dmso_test_csr'
            if not (t_dir / 'pool_ids.npy').is_file():
                raise FileNotFoundError(f'Missing test DMSO CSR cache at {t_dir}')
            t_store = self._load_store(t_dir, role_map, ('test',))
            self._stores.append(t_store)
            for i, pid in enumerate(t_store['pool_ids']):
                pid_i = int(pid)
                if pid_i in self._id_to_loc:
                    raise ValueError(f'Duplicate pool_id {pid_i} across tv and test DMSO caches')
                self._id_to_loc[pid_i] = (1, i)

    def sample_rows_dense(self, pool_ids, rng, n_genes=14000):
        """Sample one DMSO cell (log1p_cp10k) per entry in `pool_ids`."""
        locs = []
        for pid in pool_ids:
            pid_i = int(pid)
            if pid_i not in self.allowed_pool_ids:
                raise ValueError(f'DMSO pool {pid_i} outside allowed roles')
            s_idx, pos = self._id_to_loc[pid_i]
            start, stop = self._stores[s_idx]['pool_ranges'][pos]
            locs.append((s_idx, int(rng.integers(start, stop))))
        out = np.zeros((len(locs), n_genes), dtype=np.float32)
        for i, (s_idx, r) in enumerate(locs):
            st = self._stores[s_idx]
            a, b = int(st['indptr'][r]), int(st['indptr'][r + 1])
            if b > a:
                out[i, st['indices'][a:b]] = st['data'][a:b]
        return out

    def sample_pool_dense(self, pool_id, n_cells, rng, n_genes=14000):
        """Sample `n_cells` DMSO cells from one `pool_id` as dense float32 log1p_cp10k."""
        pid_i = int(pool_id)
        if pid_i not in self.allowed_pool_ids:
            raise ValueError(f'DMSO pool {pid_i} outside allowed roles')
        s_idx, pos = self._id_to_loc[pid_i]
        start, stop = self._stores[s_idx]['pool_ranges'][pos]
        count = stop - start
        replace = count < n_cells
        row_ids = start + rng.choice(count, size=n_cells, replace=replace)
        return self.gather_dense(row_ids, n_genes=n_genes, store_idx=s_idx)

    def gather_dense(self, row_ids, n_genes=14000, store_idx=0):
        st = self._stores[int(store_idx)]
        out = np.zeros((len(row_ids), n_genes), dtype=np.float32)
        for i, r in enumerate(row_ids):
            a, b = int(st['indptr'][r]), int(st['indptr'][r + 1])
            if b > a:
                out[i, st['indices'][a:b]] = st['data'][a:b]
        return out


def open_eval_dmso_store(root=DEFAULT_ROOT, split='validation', dmso_pools_df=None):
    """Open DMSOPoolStore for an evaluation split (`validation` or `test_locked`)."""
    spec = resolve_eval_split(split)
    gen = Path(root) / GEN_DIR
    pools = pd.read_parquet(gen / 'cohort' / 'dmso_pools.parquet') if dmso_pools_df is None else dmso_pools_df
    return DMSOPoolStore(
        gen / 'summaries' / 'dmso_tv_csr',
        pools,
        allowed_roles=spec['allowed_roles'],
        test_cache_dir=(gen / 'summaries' / 'dmso_test_csr') if spec['allow_test'] else None,
        allow_test=spec['allow_test'],
    )


def build_internal_splits(conditions_df, seed=42, n_val_lines=4, drug_frac=0.10, combo_frac=0.05):
    """Create strict disjoint internal train + 4 internal val folds inside role=='train' ONLY."""
    train_df = conditions_df[conditions_df.role == 'train'].copy()
    if train_df.empty:
        raise ValueError('No train rows in conditions table')

    rng = np.random.default_rng(seed)
    all_lines = sorted(train_df.line.unique())
    all_parents = sorted(train_df.parent_group.unique())
    if len(all_lines) <= n_val_lines + 4 or len(all_parents) < 20:
        raise ValueError('Insufficient train lines or parents for internal split')

    val_lines = set(rng.choice(all_lines, size=n_val_lines, replace=False).tolist())
    n_val_drugs = max(2, int(round(len(all_parents) * drug_frac)))
    val_parents = set(rng.choice(all_parents, size=n_val_drugs, replace=False).tolist())

    in_val_line = train_df.line.isin(val_lines)
    in_val_parent = train_df.parent_group.isin(val_parents)

    # Candidate pairs for internal_combo must use known lines and known parents.
    known_df = train_df[~in_val_line & ~in_val_parent]
    unique_pairs = sorted(set(zip(known_df.parent_group, known_df.line)))
    n_val_pairs = max(1, int(round(len(unique_pairs) * combo_frac)))
    chosen_idx = rng.choice(len(unique_pairs), size=n_val_pairs, replace=False)
    val_pairs = {unique_pairs[i] for i in chosen_idx}

    labels = np.full(len(train_df), 'internal_train', dtype=object)
    pair_series = list(zip(train_df.parent_group, train_df.line))
    in_val_pair = np.array([p in val_pairs for p in pair_series], dtype=bool)

    labels[in_val_parent & ~in_val_line] = 'internal_new_drug'
    labels[in_val_line & ~in_val_parent] = 'internal_new_line'
    labels[in_val_parent & in_val_line] = 'internal_double_new'
    labels[~in_val_parent & ~in_val_line & in_val_pair] = 'internal_combo'

    train_df['internal_role'] = labels

    # Strict anti-leakage assertions across parents, lines, and pairs.
    it = train_df[train_df.internal_role == 'internal_train']
    ind = train_df[train_df.internal_role == 'internal_new_drug']
    inl = train_df[train_df.internal_role == 'internal_new_line']
    idn = train_df[train_df.internal_role == 'internal_double_new']
    ico = train_df[train_df.internal_role == 'internal_combo']

    assert not (set(it.parent_group) & set(ind.parent_group))
    assert not (set(it.parent_group) & set(idn.parent_group))
    assert not (set(it.line) & set(inl.line))
    assert not (set(it.line) & set(idn.line))
    it_pairs = set(zip(it.parent_group, it.line))
    assert not (it_pairs & set(zip(ico.parent_group, ico.line)))
    assert not (set(train_df.cond_id) & set(conditions_df[conditions_df.role != 'train'].cond_id))

    return train_df


class StreamingTahoePertDataset(torch.utils.data.IterableDataset):
    """Stream raw Parquet train perturbation cells -> shuffled dense log1p_cp10k batches."""

    def __init__(
        self,
        cohort_dir,
        conditions_df,
        drug_to_idx,
        line_to_idx,
        *,
        allowed_cond_ids=None,
        dmso_store=None,
        dmso_fraction=0.0,
        batch_size=1024,
        shuffle_buffer=16384,
        seed=42,
        epoch=0,
        max_cells=None,
        read_chunk=4096,
    ):
        super().__init__()
        self.cohort_dir = Path(cohort_dir)
        self.batch_size = int(batch_size)
        self.shuffle_buffer = max(int(shuffle_buffer), self.batch_size)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.max_cells = max_cells
        self.read_chunk = int(read_chunk)
        self.dmso_store = dmso_store
        self.dmso_fraction = float(dmso_fraction)

        train_conds = conditions_df[conditions_df.role == 'train'].sort_values('start_row').reset_index(drop=True)
        if not train_conds.start_row.is_monotonic_increasing:
            raise ValueError('Train conditions must be sorted by start_row')
        self.row_min = int(train_conds.start_row.iloc[0])
        self.row_max = int(train_conds.stop_row.iloc[-1])
        self.stop_rows = train_conds.stop_row.to_numpy(dtype=np.int64)
        self.start_rows = train_conds.start_row.to_numpy(dtype=np.int64)
        self.cond_ids = train_conds.cond_id.to_numpy(dtype=np.int64)
        self.cond_doses = train_conds.dose.to_numpy(dtype=np.float32)
        self.cond_pools = train_conds.dmso_pool_id.to_numpy(dtype=np.int64)
        self.cond_drug_idx = np.fromiter((drug_to_idx[d] for d in train_conds.drug), dtype=np.int64)
        self.cond_line_idx = np.fromiter((line_to_idx[l] for l in train_conds.line), dtype=np.int64)

        if allowed_cond_ids is None:
            self.allowed_mask = np.ones(len(train_conds), dtype=bool)
        else:
            allowed_set = set(int(x) for x in allowed_cond_ids)
            self.allowed_mask = np.fromiter((int(c) in allowed_set for c in self.cond_ids), dtype=bool)
        if not self.allowed_mask.any():
            raise ValueError('Empty allowed_cond_ids for StreamingTahoePertDataset')

        # Restrict chemCPA-style DMSO interleaving strictly to allowed lines/pools.
        allowed_rows = train_conds[self.allowed_mask]
        self.allowed_pool_to_line = {
            int(row.dmso_pool_id): int(line_to_idx[row.line])
            for row in allowed_rows[['dmso_pool_id', 'line']].drop_duplicates().itertuples(index=False)
        }
        self.allowed_dmso_pools = np.array(sorted(self.allowed_pool_to_line), dtype=np.int64)

    def _yield_dense_batches(self, buf_csr, buf_meta, rng):
        n = len(buf_meta)
        perm = rng.permutation(n)
        n_genes = buf_csr.shape[1]
        for start in range(0, n, self.batch_size):
            idx = perm[start:start + self.batch_size]
            if len(idx) < self.batch_size // 4:
                continue
            sub_csr = buf_csr[idx]
            x = torch.from_numpy(sub_csr.toarray().astype(np.float32, copy=False))
            cpos = buf_meta[idx]
            drug_idx = torch.as_tensor(self.cond_drug_idx[cpos], dtype=torch.long)
            line_idx = torch.as_tensor(self.cond_line_idx[cpos], dtype=torch.long)
            dose = torch.as_tensor(self.cond_doses[cpos], dtype=torch.float32)
            pool_ids = self.cond_pools[cpos]
            cond_id = torch.as_tensor(self.cond_ids[cpos], dtype=torch.long)

            if self.dmso_store is not None and self.dmso_fraction == 0.0:
                # PRnet mode: pair every perturbed cell with a matched DMSO cell.
                ctrl = torch.from_numpy(self.dmso_store.sample_rows_dense(pool_ids, rng, n_genes=n_genes))
                yield dict(x_pert=x, x_ctrl=ctrl, drug_idx=drug_idx, line_idx=line_idx, dose=dose, cond_id=cond_id)
            elif self.dmso_store is not None and self.dmso_fraction > 0.0:
                # chemCPA mode: append a fraction of matched DMSO control rows (`is_ctrl=True`).
                n_ctrl = max(1, int(round(len(idx) * self.dmso_fraction)))
                c_pools = rng.choice(self.allowed_dmso_pools, size=n_ctrl, replace=True)
                c_lines = np.fromiter((self.allowed_pool_to_line[int(p)] for p in c_pools), dtype=np.int64, count=n_ctrl)
                ctrl_x = torch.from_numpy(self.dmso_store.sample_rows_dense(c_pools, rng, n_genes=n_genes))
                x_all = torch.cat([x, ctrl_x], dim=0)
                drug_all = torch.cat([drug_idx, torch.zeros(n_ctrl, dtype=torch.long)], dim=0)
                line_all = torch.cat([line_idx, torch.as_tensor(c_lines, dtype=torch.long)], dim=0)
                dose_all = torch.cat([dose, torch.zeros(n_ctrl, dtype=torch.float32)], dim=0)
                cond_all = torch.cat([cond_id, torch.full((n_ctrl,), -1, dtype=torch.long)], dim=0)
                is_ctrl = torch.cat([torch.zeros(len(idx), dtype=torch.bool), torch.ones(n_ctrl, dtype=torch.bool)], dim=0)
                shuf = torch.as_tensor(rng.permutation(len(x_all)), dtype=torch.long)
                yield dict(
                    x=x_all[shuf],
                    drug_idx=drug_all[shuf],
                    line_idx=line_all[shuf],
                    dose=dose_all[shuf],
                    cond_id=cond_all[shuf],
                    is_ctrl=is_ctrl[shuf],
                )
            else:
                yield dict(x_pert=x, drug_idx=drug_idx, line_idx=line_idx, dose=dose, cond_id=cond_id)

    def __iter__(self):
        reader = RoleFileReader(self.cohort_dir, roles=('train',))
        info = torch.utils.data.get_worker_info()
        worker_id = info.id if info is not None else 0
        num_workers = info.num_workers if info is not None else 1

        rng = np.random.default_rng([self.seed, self.epoch, worker_id, 19])
        worker_files = shard_file_ids(len(reader.paths), self.seed, self.epoch, worker_id, num_workers, salt=17)
        max_per_worker = math.ceil(self.max_cells / num_workers) if self.max_cells is not None else None

        yielded = 0
        buf_csrs = []
        buf_metas = []
        buf_len = 0

        for file_id in worker_files:
            if max_per_worker is not None and yielded >= max_per_worker:
                break
            rows, destinations = reader.selection(int(file_id))
            if not len(rows):
                continue
            valid_range = (destinations >= self.row_min) & (destinations < self.row_max)
            if not valid_range.any():
                continue
            rows = rows[valid_range]
            destinations = destinations[valid_range]
            cpos = np.searchsorted(self.stop_rows, destinations, side='right')
            keep = self.allowed_mask[cpos]
            if not keep.any():
                continue
            rows = rows[keep]
            cpos = cpos[keep]

            with pq.ParquetFile(reader.paths[int(file_id)]) as parquet:
                for begin, end, counts, library in _iter_sorted_rows(
                    parquet, rows, reader.token_map, reader.n_genes, self.read_chunk
                ):
                    csr = counts.tocsr().astype(np.float32)
                    scale = 10000.0 / library.astype(np.float32)
                    csr.data = np.log1p(csr.data * np.repeat(scale, np.diff(csr.indptr)))
                    buf_csrs.append(csr)
                    buf_metas.append(cpos[begin:end])
                    buf_len += csr.shape[0]
                    if buf_len >= self.shuffle_buffer:
                        merged = sparse.vstack(buf_csrs, format='csr')
                        metas = np.concatenate(buf_metas)
                        buf_csrs.clear()
                        buf_metas.clear()
                        buf_len = 0
                        for batch in self._yield_dense_batches(merged, metas, rng):
                            bsz = len(batch['dose'])
                            yield batch
                            yielded += bsz
                            if max_per_worker is not None and yielded >= max_per_worker:
                                break
                if max_per_worker is not None and yielded >= max_per_worker:
                    break

        if buf_len > 0 and (max_per_worker is None or yielded < max_per_worker):
            merged = sparse.vstack(buf_csrs, format='csr')
            metas = np.concatenate(buf_metas)
            for batch in self._yield_dense_batches(merged, metas, rng):
                yield batch
                yielded += len(batch['dose'])
                if max_per_worker is not None and yielded >= max_per_worker:
                    break


def build_internal_val_cache(root, out_path, internal_df, dmso_store, seed=42, max_groups_per_task=30):
    """Build a compact internal-validation reference cache (Strictly inside train split!)."""
    from ..data.raw_reader import IndexedRawDataset

    out_path = Path(out_path)
    if out_path.is_file():
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root = Path(root)
    gen = root / GEN_DIR
    rng = np.random.default_rng(seed)

    if not (internal_df.role == 'train').all():
        raise ValueError('Internal validation cache must use only role==train rows!')

    chosen_frames = []
    for task in INTERNAL_TASKS:
        sub = internal_df[internal_df.internal_role == task].copy()
        if sub.empty:
            continue
        # Select complete (line, parent_group, drug) groups so dose_delta works too.
        groups = sub.groupby(['line', 'parent_group', 'drug', 'plate'], sort=True)
        full_keys = [k for k, g in groups if set(DOSES).issubset(set(g.dose))]
        keys = full_keys if full_keys else list(groups.groups.keys())
        if len(keys) > max_groups_per_task:
            idx = sorted(rng.choice(len(keys), size=max_groups_per_task, replace=False))
            keys = [keys[i] for i in idx]
        key_set = set(keys)
        mask = [k in key_set for k in zip(sub.line, sub.parent_group, sub.drug, sub.plate)]
        chosen_frames.append(sub[mask])

    manifest = pd.concat(chosen_frames, ignore_index=True).sort_values('cond_id').reset_index(drop=True)
    manifest['local_idx'] = np.arange(len(manifest))
    with np.load(gen / 'eval_reference' / 'pca_64.npz') as arc:
        pca = {k: arc[k] for k in ('center', 'basis', 'scale', 'directions')}
    dmso_means = np.load(gen / 'summaries' / 'dmso_gene_means.npy')
    ensembl_ids = np.arange(14000).astype(str)

    real_means = np.empty((len(manifest), 14000), dtype=np.float32)
    real_pca = np.empty((len(manifest), N_PRED_CELLS, pca['basis'].shape[1]), dtype=np.float32)
    deg_genes = np.full((len(manifest), TOP_K_DEG), -1, dtype=np.int32)
    deg_counts = np.zeros(len(manifest), dtype=np.uint8)

    with IndexedRawDataset(gen / 'cohort', None, roles=('train',)) as raw_ds:
        slices = []
        all_rows = []
        offset = 0
        for row in manifest.itertuples(index=False):
            crow = raw_ds.conditions.loc[int(row.cond_id)]
            n_r = int(crow.stop_row - crow.start_row)
            all_rows.append(np.arange(int(crow.start_row), int(crow.stop_row), dtype=np.int64))
            slices.append((offset, offset + n_r))
            offset += n_r
        flat_counts, flat_libs = raw_ds.get_rows_csr(np.concatenate(all_rows))
        scale_all = (10000.0 / flat_libs.astype(np.float64))
        cp10k_all = flat_counts.astype(np.float64).multiply(scale_all[:, None]).tocsr()

        for i, row in enumerate(manifest.itertuples(index=False)):
            a, b = slices[i]
            cp10k = cp10k_all[a:b]
            real_means[i] = np.asarray(cp10k.mean(axis=0)).ravel().astype(np.float32)

            pick = rng.choice(cp10k.shape[0], size=N_PRED_CELLS, replace=cp10k.shape[0] < N_PRED_CELLS)
            real_pca[i] = pca_project(cp10k[pick], pca).astype(np.float32)

            p_sub = cp10k[pick]
            p_mean = np.asarray(p_sub.mean(axis=0)).ravel()
            d_mean = dmso_means[int(row.dmso_pool_id)]
            effect = np.abs(np.log2((p_mean + 1.0) / (d_mean + 1.0)))
            order = np.lexsort((ensembl_ids, -effect))[:TOP_K_DEG]
            deg_genes[i, :len(order)] = order.astype(np.int32)
            deg_counts[i] = len(order)

    write_parquet(out_path.with_suffix('.parquet'), manifest)
    with atomic_path(out_path) as partial, partial.open('wb') as f:
        np.savez(f, real_means=real_means, dmso_means=dmso_means, real_pca=real_pca,
                 deg_genes=deg_genes, deg_counts=deg_counts)
    return out_path


def score_internal_cache(cache_npz, manifest, pred_cells_cp10k, pca, tasks=INTERNAL_TASKS):
    """Score (N_cond, 256, 14000) predicted cells on internal-val cache (pure diagnostics)."""
    real_means = cache_npz['real_means']
    dmso_means = cache_npz['dmso_means']
    real_pca = cache_npz['real_pca']
    deg_genes = cache_npz['deg_genes']
    deg_counts = cache_npz['deg_counts']
    dirs = pca['directions']

    pred_cells_cp10k = normalize_predictions(pred_cells_cp10k, 'cp10k', len(manifest), pred_cells_cp10k.shape[-1])
    pred_means = pred_cells_cp10k.mean(axis=1)
    log_pred = np.log1p(pred_means)
    log_real = np.log1p(real_means)
    pools = manifest.dmso_pool_id.to_numpy()
    log_dmso = np.log1p(dmso_means[pools])

    pop_mae = np.mean(np.abs(log_pred - log_real), axis=1)
    swd_vals = np.empty(len(manifest), dtype=np.float64)
    deg_rmse = np.empty(len(manifest), dtype=np.float64)
    sign_acc = np.empty(len(manifest), dtype=np.float64)
    for i in range(len(manifest)):
        pc = pca_project(pred_cells_cp10k[i], pca).astype(np.float32)
        swd_vals[i] = swd(real_pca[i], pc, dirs)
        k = int(deg_counts[i])
        g = deg_genes[i, :k]
        pe = log_pred[i, g] - log_dmso[i, g]
        re = log_real[i, g] - log_dmso[i, g]
        deg_rmse[i] = float(np.sqrt(np.mean((pe - re) ** 2)))
        elig = np.abs(re) > VARIANCE_FLOOR
        if np.any(elig):
            sign_acc[i] = float(np.mean(np.where(np.abs(pe[elig]) <= VARIANCE_FLOOR, 0.5, (pe[elig] * re[elig] > 0).astype(float))))
        else:
            sign_acc[i] = np.nan

    results = {}
    for task in tasks:
        mask = (manifest.internal_role == task).to_numpy()
        if not mask.any():
            continue
        sub = manifest[mask]
        # Drug specificity r
        drug_rs = []
        for (_, _l, _d, _p), grp in sub.groupby(['internal_role', 'line', 'dose', 'plate'], sort=False):
            p_vecs = []
            r_vecs = []
            for _, f in grp.groupby('parent_group', sort=False):
                idx = f.local_idx.to_numpy()
                p_vecs.append(log_pred[idx].mean(axis=0))
                r_vecs.append(log_real[idx].mean(axis=0))
            if len(p_vecs) >= 2:
                pv = np.asarray(p_vecs) - np.mean(p_vecs, axis=0)
                rv = np.asarray(r_vecs) - np.mean(r_vecs, axis=0)
                for p, r in zip(pv, rv):
                    ps, rs = np.sqrt(np.mean(p * p)), np.sqrt(np.mean(r * r))
                    if rs > VARIANCE_FLOOR:
                        drug_rs.append(0.0 if ps <= VARIANCE_FLOOR else float(np.clip(np.mean(p * r) / (ps * rs), -1, 1)))
        # Line specificity r
        line_rs = []
        for (_, _pg, _d), grp in sub.groupby(['internal_role', 'parent_group', 'dose'], sort=False):
            p_vecs, r_vecs = [], []
            for _, lgrp in grp.groupby('line', sort=False):
                idx = lgrp.local_idx.to_numpy()
                p_vecs.append((log_pred[idx] - log_dmso[idx]).mean(axis=0))
                r_vecs.append((log_real[idx] - log_dmso[idx]).mean(axis=0))
            if len(p_vecs) >= 2:
                pv = np.asarray(p_vecs) - np.mean(p_vecs, axis=0)
                rv = np.asarray(r_vecs) - np.mean(r_vecs, axis=0)
                for p, r in zip(pv, rv):
                    ps, rs = np.sqrt(np.mean(p * p)), np.sqrt(np.mean(r * r))
                    if rs > VARIANCE_FLOOR:
                        line_rs.append(0.0 if ps <= VARIANCE_FLOOR else float(np.clip(np.mean(p * r) / (ps * rs), -1, 1)))

        # Frozen Wave-1 Stage-A surrogate selection objective (higher is better):
        # 50*(1+drug_r) + 50*(1+line_r) + 100*sign_acc - 40*pop_mae - 20*deg_rmse - 60*swd
        dr = float(np.nanmean(drug_rs)) if drug_rs else 0.0
        lr = float(np.nanmean(line_rs)) if line_rs else 0.0
        pm = float(np.mean(pop_mae[mask]))
        dg = float(np.mean(deg_rmse[mask]))
        sw = float(np.mean(swd_vals[mask]))
        sa = float(np.nanmean(sign_acc[mask]))
        sel = 50.0 * (1.0 + dr) + 50.0 * (1.0 + lr) + 100.0 * sa - 40.0 * pm - 20.0 * dg - 60.0 * sw
        results[task] = dict(
            pop_log1p_mae=pm, swd=sw, deg_log1p_rmse=dg, deg_sign_acc=sa,
            drug_spec_r=dr, line_spec_r=lr, selection_index=float(sel),
        )
    mean_sel = float(np.mean([v['selection_index'] for v in results.values()])) if results else -1e9
    return dict(surrogate_objective_name='wave1_internal_fast_surrogate_index', tasks=results, mean_selection_index=mean_sel)
