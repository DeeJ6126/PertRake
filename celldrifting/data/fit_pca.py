"""Fit exact FP64 expression PCA over every training perturbation cell."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg.blas import dsyrk
from threadpoolctl import threadpool_limits

from .. import DEFAULT_ROOT, GEN_DIR, atomic_path
from ..evaluation.metrics import sparse_cp10k
from ..evaluation.protocol import N_DIRS, N_PCA, PCA_DIR_SEED
from .raw_reader import RoleFileReader


def _moments(reader, file_ids, batch_size):
    n, width = 0, reader.n_genes
    total = np.zeros(width, dtype=np.float64)
    gram = np.zeros((width, width), dtype=np.float64, order='F')
    for file_id in file_ids:
        for _, dest, counts, library in reader.iter_file(file_id, batch_size):
            x = sparse_cp10k(counts, library)
            np.log1p(x.data, out=x.data)
            total += np.asarray(x.sum(axis=0)).ravel()
            dense = x.toarray(order='F')
            del x
            # SYRK adds X.T @ X to the lower triangle in place.
            gram = dsyrk(1.0, dense, beta=1.0, c=gram, trans=1, lower=1, overwrite_c=1)
            del dense
            n += len(dest)
    return n, total, gram


def _train_moments(reader, workers, batch_size):
    n_files = len(reader.paths)
    if not n_files:
        raise ValueError('No raw files for training PCA')
    workers = min(workers, n_files)
    if workers == 1:
        return _moments(reader, range(n_files), batch_size)
    threads = max(1, (os.cpu_count() or 1) // workers)
    with threadpool_limits(limits=threads, user_api='blas'), ThreadPoolExecutor(workers) as executor:
        partials = executor.map(lambda ids: _moments(reader, ids, batch_size),
                                (range(i, n_files, workers) for i in range(workers)))
        n, total, gram = next(partials)
        for count, subtotal, subgram in partials:
            n += count
            total += subtotal
            gram += subgram
    return n, total, gram


def _covariance(gram, center, n):
    """Complete the symmetric covariance in place with a bounded workspace."""
    for start in range(0, len(center), 256):
        stop = min(start + 256, len(center))
        lower = gram[start:stop, :start]
        lower /= n
        lower -= center[start:stop, None] * center[None, :start]
        gram[:start, start:stop] = lower.T
        diagonal = np.tril(gram[start:stop, start:stop]) / n
        diagonal += np.tril(diagonal, -1).T
        diagonal -= center[start:stop, None] * center[None, start:stop]
        gram[start:stop, start:stop] = diagonal
    return gram


def fit_pca(cohort_dir, out=None, *, workers=8, batch_size=2048):
    """Stream train-only moments and atomically publish the standardized PCA."""
    if workers < 1 or batch_size < 1:
        raise ValueError('workers and batch_size must be positive')
    cohort_dir = Path(cohort_dir)
    out = Path(out) if out is not None else cohort_dir.parent / 'eval_reference/pca_64.npz'
    reader = RoleFileReader(cohort_dir, ('train',))
    if reader.n_genes < N_PCA:
        raise ValueError(f'PCA requires at least {N_PCA} genes')
    n, total, gram = _train_moments(reader, workers, batch_size)
    if not n or n != reader.conditions.loc[reader.conditions.role == 'train', 'n_cells'].sum():
        raise ValueError('Training PCA cell count differs from the cohort')
    center = total / n
    eigvals, eigvecs = np.linalg.eigh(_covariance(gram, center, n))
    del gram
    eigvals = eigvals[:-N_PCA - 1:-1].copy()
    basis = eigvecs[:, :-N_PCA - 1:-1].copy()
    del eigvecs
    signs = np.sign(basis[np.abs(basis).argmax(axis=0), np.arange(N_PCA)])
    basis *= signs
    scale = np.maximum(np.sqrt(np.maximum(eigvals, 0.0)), 1e-6)
    directions = np.random.default_rng(PCA_DIR_SEED).normal(size=(N_DIRS, N_PCA))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(out) as partial, partial.open('wb') as file:
        np.savez(file, center=center, basis=basis, scale=scale, eigvals=eigvals,
                 directions=directions, n_cells=np.int64(n))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--cohort-dir', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=2048)
    args = parser.parse_args(argv)
    return fit_pca(args.cohort_dir or args.root / GEN_DIR / 'cohort', args.out,
                   workers=args.workers, batch_size=args.batch_size)


if __name__ == '__main__':
    main()
