"""Option-C FP16 latent layout, access policy, and training statistics."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .. import atomic_path, mapped_output, write_parquet


OPTION_C_PERT_ROLES = ('train', 'validation_new_drug', 'validation_new_line',
                      'validation_combo', 'validation_double_new')
LATENT_DIM = 1024
PATHWAY_DIM = 768
RESIDUAL_DIM = 256
DMSO_SPLITS = ('train', 'validation', 'test')
STORE_NAME = os.environ.get('CELLDRIFTING_LATENT_STORE', 'latents_pertrake_vae')
MIN_STD = 1e-6


def _require_pert_role(role):
    if role not in OPTION_C_PERT_ROLES:
        raise ValueError(f'Perturbation role {role!r} is outside Option C')


def _role_path(directory, role):
    _require_pert_role(role)
    return Path(directory) / f'{role}.fp16.npy'


def _dmso_path(directory, split):
    if split not in DMSO_SPLITS:
        raise ValueError(f'Unknown DMSO split {split!r}')
    return Path(directory) / f'dmso_{split}.fp16.npy'


def _open_role(directory, role, mode='r'):
    path = _role_path(directory, role)
    if mode not in ('r', 'r+', 'c'):
        raise ValueError('Expected memmap mode r, r+, or c')
    return np.load(path, mmap_mode=mode)


def _split_offsets(frame, split, count, prefix):
    stop = frame.groupby(split, sort=False)[count].cumsum().astype(np.int64)
    return frame.assign(**{f'{prefix}_start_row': stop - frame[count], f'{prefix}_stop_row': stop})


def _perturbation_index(conditions, roles=OPTION_C_PERT_ROLES):
    for role in roles:
        _require_pert_role(role)
    index = conditions.loc[conditions.role.isin(roles)].sort_values('start_row', ignore_index=True)
    return _split_offsets(index, 'role', 'n_cells', 'role')


def initialize_perturbations(store_dir, conditions, roles=OPTION_C_PERT_ROLES):
    """Register the selected Option-C conditions and preallocate their maps."""
    if isinstance(roles, str):
        roles = (roles,)
    roles = tuple(roles)
    index = _perturbation_index(conditions, roles)
    directory = Path(store_dir)
    directory.mkdir(parents=True, exist_ok=True)
    marker_dir = directory / 'chunks_done'
    marker_dir.mkdir(exist_ok=True)
    index_path = directory / 'latent_index.parquet'
    sizes = index.groupby('role').n_cells.sum()
    if index_path.exists():
        if not index.equals(pd.read_parquet(index_path)):
            raise ValueError('Existing latent_index does not match the requested cohort')
        for role in roles:
            array = _open_role(directory, role)
            if array.shape != (int(sizes.get(role, 0)), LATENT_DIM) or array.dtype != np.float16:
                raise ValueError(f'Invalid existing perturbation memmap for {role}')
    else:
        if any(marker_dir.glob('*.done')):
            raise ValueError('Found perturbation completion markers without latent_index')
        for role in roles:
            with mapped_output(_role_path(directory, role), np.float16, (int(sizes.get(role, 0)), LATENT_DIM)):
                pass
        write_parquet(index_path, index)
    return index


def dmso_index(pools):
    """Assign contiguous pool slices within each DMSO split."""
    if not pools.ls.isin(DMSO_SPLITS).all():
        raise ValueError('DMSO pool has an unknown split')
    return _split_offsets(pools.sort_values('dmso_pool_id', ignore_index=True), 'ls', 'dmso_n', 'split')


def _latent_moments(array, batch_size):
    if not len(array):
        raise ValueError('Cannot compute training statistics over an empty latent array')
    count = 0
    mean = np.zeros(LATENT_DIM, dtype=np.float64)
    m2 = np.zeros_like(mean)
    for start in range(0, len(array), batch_size):
        batch = array[start:start + batch_size].astype(np.float64)
        if not np.isfinite(batch).all():
            raise ValueError('Non-finite training latents')
        n = len(batch)
        batch_mean = batch.mean(axis=0)
        delta = batch_mean - mean
        batch -= batch_mean
        m2 += np.einsum('ij,ij->j', batch, batch) + delta**2 * (count * n / (count + n))
        count += n
        mean += delta * (n / count)
    return mean, np.maximum(np.sqrt(m2 / count), MIN_STD), count


def write_train_stats(store_dir, batch_size=8192):
    """Fit population moments over the stored perturbation and DMSO training means."""
    directory = Path(store_dir)
    stats = dict(ddof=0, min_std=MIN_STD)
    for kind, path in [('pert', _role_path(directory, 'train')), ('dmso', _dmso_path(directory, 'train'))]:
        mean, std, count = _latent_moments(np.load(path, mmap_mode='r'), batch_size)
        stats.update({f'{kind}_mean': mean, f'{kind}_std': std, f'{kind}_count': count})
    with atomic_path(directory / 'train_latent_stats.npz') as partial, partial.open('wb') as file:
        np.savez(file, **stats)
    return stats


class LatentStore:
    """Read condition and control slices from the on-disk FP16 maps."""

    def __init__(self, store_dir):
        self.directory = Path(store_dir)
        self._indices = {}
        self._arrays = {}
        self._stats = None

    def _index(self, name, key):
        if name not in self._indices:
            frame = pd.read_parquet(self.directory / f'{name}.parquet')
            if name == 'latent_index':
                for role in frame.role.unique():
                    _require_pert_role(role)
            self._indices[name] = frame.set_index(key, verify_integrity=True)
        return self._indices[name]

    def open_role_memmap(self, role, mode='r'):
        return _open_role(self.directory, role, mode)

    def standardize(self, x, kind='pert'):
        if kind not in ('pert', 'dmso'):
            raise ValueError(f'Unknown latent kind {kind!r}')
        if self._stats is None:
            with np.load(self.directory / 'train_latent_stats.npz') as stats:
                self._stats = {key: stats[key] for key in ('pert_mean', 'pert_std', 'dmso_mean', 'dmso_std')}
        return ((x - self._stats[f'{kind}_mean']) / self._stats[f'{kind}_std']).astype(np.float32)

    def _read_slice(self, path, start, stop, standardized, kind):
        if path not in self._arrays:
            self._arrays[path] = np.load(path, mmap_mode='r')
        values = self._arrays[path][start:stop]
        return self.standardize(values, kind) if standardized else values

    def read_condition(self, cond_id, standardized=False):
        row = self._index('latent_index', 'cond_id').loc[cond_id]
        return self._read_slice(_role_path(self.directory, row.role), row.role_start_row, row.role_stop_row,
                                standardized, 'pert')

    def read_dmso_pool(self, dmso_pool_id, standardized=False):
        row = self._index('dmso_index', 'dmso_pool_id').loc[dmso_pool_id]
        return self._read_slice(_dmso_path(self.directory, row.ls), row.split_start_row, row.split_stop_row,
                                standardized, 'dmso')
