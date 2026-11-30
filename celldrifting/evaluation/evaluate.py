"""Evaluate three-seed Full Tahoe submissions against a single reference split."""

import argparse
import json
import math
import struct
import zipfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .. import write_json, write_parquet
from .aggregate import aggregate_scores
from .metrics import (PREDICTION_SCALES, condition_errors, condition_tables, group_metrics,
                      normalize_predictions, pca_project, swd)
from .protocol import (ERROR_METRICS, N_PRED_CELLS, PROTOCOL_VERSION, PUBLIC_COLUMNS,
                       REFERENCE_COMPLETE, ROLE_TO_TASK, SPLIT_ROLES, SUPPLEMENT_ROLES, SWD_SEEDS)

DIAGNOSTICS = ('oracle', 'protocol_baseline', 'constant')
ZIP_LOCAL_HEADER = struct.Struct('<4s22xHH')


@contextmanager
def _mapped_npy(path):
    values = np.load(path, mmap_mode='r', allow_pickle=False)
    try:
        yield values
    finally:
        values._mmap.close()


@contextmanager
def _mapped_panel(path, name):
    """Map a stored NPY member directly from the panel's ZIP container."""
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(f'{name}.npy')
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f'SWD panel {name} must be stored uncompressed in {path}')
        with path.open('rb') as file:
            file.seek(info.header_offset)
            signature, filename_bytes, extra_bytes = ZIP_LOCAL_HEADER.unpack(file.read(ZIP_LOCAL_HEADER.size))
            if signature != b'PK\x03\x04':
                raise ValueError(f'Invalid SWD panel header in {path}')
            file.seek(filename_bytes + extra_bytes, 1)
            version = np.lib.format.read_magic(file)
            read_header = {(1, 0): np.lib.format.read_array_header_1_0,
                           (2, 0): np.lib.format.read_array_header_2_0}[version]
            shape, fortran, dtype = read_header(file)
            values = np.memmap(file, dtype=dtype, mode='r', offset=file.tell(),
                               shape=shape, order='F' if fortran else 'C')
    try:
        yield values
    finally:
        values._mmap.close()


class _Reference:
    def __init__(self, directory, pca_path, stack):
        self.directory = Path(directory)
        metadata = json.loads((self.directory / REFERENCE_COMPLETE).read_text(encoding='utf-8'))
        self.split = metadata['split']
        self.n_genes = metadata['n_genes']
        manifest = pd.read_parquet(self.directory / 'public_manifest.parquet').sort_values('local_idx')
        n_conditions = len(manifest)
        if (tuple(manifest.columns) != PUBLIC_COLUMNS or n_conditions != metadata['n_conditions']
                or not np.array_equal(manifest.local_idx, np.arange(n_conditions))
                or manifest.cond_id.duplicated().any()
                or not manifest.role.isin(SPLIT_ROLES[self.split]).all()
                or not manifest.task.equals(manifest.role.map(lambda role: ROLE_TO_TASK.get(role, role)))
                or not manifest.is_supplement.equals(manifest.role.isin(SUPPLEMENT_ROLES))
                or tuple(metadata['seeds']) != SWD_SEEDS):
            raise ValueError('Reference manifest differs from its split or completion marker')
        self.manifest = manifest
        self.cond_ids = manifest.cond_id.to_numpy(copy=True)
        self.supplements = tuple(role for role in SUPPLEMENT_ROLES if role in set(manifest.role))
        self.real = stack.enter_context(_mapped_npy(self.directory / 'pert_means.npy'))
        self.dmso = stack.enter_context(_mapped_npy(self.directory / 'dmso_means.npy'))
        self.baseline = stack.enter_context(_mapped_npy(self.directory / 'mean_effect_baseline.npy'))
        expected = (n_conditions, self.n_genes)
        if self.real.shape != expected or self.baseline.shape != expected or self.dmso.shape[1] != self.n_genes:
            raise ValueError('Reference means differ from the manifest dimensions')
        with np.load(self.directory / 'deg_genes.npz') as archive:
            self.deg_genes, self.deg_counts = archive['deg_genes'], archive['deg_counts']
        with np.load(pca_path or self.directory / metadata['pca_path']) as archive:
            self.pca = {name: archive[name] for name in ('center', 'basis', 'scale', 'directions')}

    @contextmanager
    def panel(self, seed):
        path = self.directory / f'swd_ref_{seed}.npz'
        with np.load(path) as archive:
            indptr = archive['indptr']
            if (not np.array_equal(archive['cond_ids'], self.cond_ids)
                    or not np.array_equal(archive['m_counts'], self.manifest.m_swd)
                    or len(indptr) != len(self.cond_ids) + 1 or indptr[0] != 0
                    or not np.array_equal(np.diff(indptr), self.manifest.m_swd)):
                raise ValueError(f'SWD panel {seed} differs from the manifest')
        with _mapped_panel(path, 'real_pc') as real, _mapped_panel(path, 'dmso_pc') as dmso:
            if real.shape != dmso.shape or real.shape != (indptr[-1], self.pca['basis'].shape[1]):
                raise ValueError(f'SWD panels for seed {seed} have invalid dimensions')
            yield indptr, real, dmso


def _array_predictor(reference, predictions, cond_ids):
    if set(predictions) != set(SWD_SEEDS):
        raise ValueError(f'Predictions must cover seeds {SWD_SEEDS}')
    index = pd.Index(cond_ids)
    if (index.dtype.kind not in 'iu' or not index.is_unique or len(index) != len(reference.cond_ids)
            or not index.isin(reference.cond_ids).all()):
        raise ValueError('Predictions must cover exactly the manifest condition IDs')
    expected = (len(index), N_PRED_CELLS, reference.n_genes)
    for seed, values in predictions.items():
        if values.shape != expected:
            raise ValueError(f'Seed {seed} predictions must have shape {expected}, got {values.shape}')

    def predict(seed, ids):
        rows = index.get_indexer(ids)
        if rows[-1] - rows[0] == len(rows) - 1 and np.all(np.diff(rows) == 1):
            return predictions[seed][rows[0]:rows[-1] + 1]
        return predictions[seed][rows]

    return predict


def _prediction_batches(reference, predict, seed, scale, batch_size):
    for start in range(0, len(reference.cond_ids), batch_size):
        ids = reference.cond_ids[start:start + batch_size].copy()
        values = normalize_predictions(predict(seed, ids), scale, len(ids), reference.n_genes)
        yield start, values


def _score_seed(reference, seed, *, predicted=None, batches=None, mode=None):
    errors = {name: np.empty((len(reference.cond_ids), 2)) for name in
              ('population_log1p_mae', 'swd', 'deg_log1p_rmse', 'deg_sign_acc')}
    directions = reference.pca['directions']
    pools = reference.manifest.dmso_pool_id.to_numpy()
    with reference.panel(seed) as (indptr, real_pc, dmso_pc):
        def condition(i, mean, coords):
            span = slice(indptr[i], indptr[i + 1])
            target, control = real_pc[span], dmso_pc[span]
            deg = reference.deg_genes[i, :reference.deg_counts[i]]
            population, deg_error, deg_sign = condition_errors(
                mean, reference.real[i], reference.baseline[i], reference.dmso[pools[i]], deg,
                deg_at_control=mode == 'constant',
            )
            errors['population_log1p_mae'][i] = population
            errors['deg_log1p_rmse'][i] = deg_error
            errors['deg_sign_acc'][i] = deg_sign
            errors['swd'][i] = swd(target, coords, directions), swd(target, control, directions)

        if batches is not None:
            for start, cells in batches:
                means = cells.mean(axis=1)
                predicted[start:start + len(means)] = means
                for i, (mean, sample) in enumerate(zip(means, cells), start=start):
                    m = indptr[i + 1] - indptr[i]
                    condition(i, mean, pca_project(sample[:m], reference.pca).astype(np.float32))
        else:
            const_mean = np.full(reference.n_genes, 10000.0 / reference.n_genes)
            const_pc = pca_project(const_mean[None, :], reference.pca).astype(np.float32)
            for i in range(len(reference.cond_ids)):
                span = slice(indptr[i], indptr[i + 1])
                if mode == 'oracle':
                    condition(i, reference.real[i], real_pc[span])
                elif mode == 'protocol_baseline':
                    condition(i, reference.baseline[i], dmso_pc[span])
                else:
                    coords = np.broadcast_to(const_pc, (span.stop - span.start, const_pc.shape[1]))
                    condition(i, const_mean, coords)
    tables = condition_tables(reference.manifest, errors)
    tables.update(group_metrics(reference.manifest, predicted, reference.real, reference.dmso,
                                zero_delta=mode == 'protocol_baseline',
                                line_at_control=mode == 'constant'))
    return tables


def _diagnostic_results(reference):
    # The constant DEG and line-specificity inputs are zero effects against matched DMSO.
    constant = np.broadcast_to(10000.0 / reference.n_genes, reference.real.shape)
    inputs = dict(oracle=reference.real, protocol_baseline=reference.baseline, constant=constant)
    results, raw = {}, {}
    for mode in DIAGNOSTICS:
        tables = {seed: _score_seed(reference, seed, predicted=inputs[mode], mode=mode) for seed in SWD_SEEDS}
        report = aggregate_scores(tables, reference.supplements)
        results[mode], raw[mode] = report, tables
        if mode == 'oracle' and report['overall_score'] is not None:
            if not math.isclose(report['overall_score'], 100.0, rel_tol=0.0, abs_tol=1e-10):
                raise RuntimeError('Oracle did not score 100 overall')
        for task, result in (report['tasks'] | report['supplements']).items():
            for name, metric in result['metrics'].items():
                score = metric['score']
                if score is None:
                    continue
                if mode == 'oracle':
                    expected = 100.0
                elif mode == 'protocol_baseline' and name in ERROR_METRICS:
                    expected = 100.0 if metric['baseline_value'] == 0.0 else 50.0
                elif mode == 'constant' and name not in ERROR_METRICS:
                    expected = 50.0
                else:
                    continue
                if not math.isclose(score, expected, rel_tol=0.0, abs_tol=1e-10):
                    raise RuntimeError(f'{mode}/{task}/{name} scored {score}, expected {expected}')
    return results, raw


def _write_raw(path, runs):
    tables = [frame.assign(run=run, seed=seed, metric=name)
              for run, seeds in runs.items() for seed, metrics in seeds.items() for name, frame in metrics.items()]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(path, pd.concat(tables, ignore_index=True))


def evaluate_predictions(reference_dir, predict_fn=None, *, predictions=None, cond_ids=None,
                         prediction_dir=None, scale=None, pca_path=None, batch_size=4,
                         scratch_dir=None, raw_out=None, score_baselines=False):
    """Score a callable, in-memory seed arrays, or memory-mapped seed NPY files.

    Callables receive (seed, cond_ids). Array inputs use manifest order by
    default. Disk inputs contain cond_ids.npy and seed_<seed>.npy.
    """
    supplied = sum(source is not None for source in (predict_fn, predictions, prediction_dir))
    if score_baselines:
        if supplied:
            raise ValueError('Choose either a prediction source or score_baselines')
    elif supplied != 1 or scale not in PREDICTION_SCALES or batch_size < 1:
        raise ValueError('Provide one prediction source, a supported scale, and a positive batch size')
    if cond_ids is not None and predictions is None:
        raise ValueError('cond_ids applies to in-memory seed arrays')
    with ExitStack() as stack:
        reference = _Reference(reference_dir, pca_path, stack)
        if score_baselines:
            reports, raw = _diagnostic_results(reference)
            report = dict(split=reference.split, protocol_version=PROTOCOL_VERSION, **reports)
        else:
            if prediction_dir is not None:
                directory = Path(prediction_dir)
                cond_ids = np.load(directory / 'cond_ids.npy', allow_pickle=False)
                predictions = {seed: stack.enter_context(_mapped_npy(directory / f'seed_{seed}.npy'))
                               for seed in SWD_SEEDS}
            if predictions is not None:
                ids = reference.cond_ids if cond_ids is None else cond_ids
                predict_fn = _array_predictor(reference, predictions, ids)
            directory = Path(stack.enter_context(TemporaryDirectory(prefix='tahoe-eval-', dir=scratch_dir)))
            means = np.lib.format.open_memmap(directory / 'pred_means.npy', mode='w+', dtype=np.float64,
                                              shape=reference.real.shape)
            stack.callback(means._mmap.close)
            tables = {}
            for seed in SWD_SEEDS:
                batches = _prediction_batches(reference, predict_fn, seed, scale, batch_size)
                tables[seed] = _score_seed(reference, seed, predicted=means, batches=batches)
            report = dict(split=reference.split, **aggregate_scores(tables, reference.supplements))
            raw = {'submission': tables}
        if raw_out is not None:
            _write_raw(raw_out, raw)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-dir', required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--prediction-dir', type=Path)
    source.add_argument('--score-baselines', action='store_true')
    parser.add_argument('--scale', choices=PREDICTION_SCALES)
    parser.add_argument('--pca-path', type=Path)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--scratch-dir', type=Path)
    parser.add_argument('--out', type=Path, help='Write the score and coverage report as JSON')
    parser.add_argument('--raw-out', type=Path, help='Write per-item values and eligibility as Parquet')
    args = parser.parse_args(argv)
    if args.prediction_dir and args.scale is None:
        parser.error('--prediction-dir requires --scale')
    report = evaluate_predictions(args.reference_dir, prediction_dir=args.prediction_dir, scale=args.scale,
                                  pca_path=args.pca_path, batch_size=args.batch_size, scratch_dir=args.scratch_dir,
                                  raw_out=args.raw_out, score_baselines=args.score_baselines)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.out, report)
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == '__main__':
    main()
