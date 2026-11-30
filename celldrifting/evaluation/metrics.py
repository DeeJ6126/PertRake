"""Expression transforms, unequal-N DEG selection, and raw metric values."""

import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, special, stats
from scipy.spatial.distance import cdist

from .protocol import DOSES, N_PRED_CELLS, TOP_K_DEG

PREDICTION_SCALES = ('cp10k', 'proportions', 'counts')
CONDITION_KEYS = ('task', 'line', 'parent_group', 'dose', 'drug', 'plate')
VARIANCE_FLOOR = 1e-12


def sparse_cp10k(counts, library=None):
    """Normalize CSR counts in float64 over the frozen gene axis."""
    if library is None:
        library = np.asarray(counts.sum(axis=1, dtype=np.float64)).ravel()
    if np.any(library <= 0):
        raise ValueError('Empty library on the frozen gene axis')
    result = counts.tocsr().astype(np.float64)
    result.data *= np.repeat(10000.0 / library, np.diff(result.indptr))
    return result


def normalize_predictions(values, scale, n_conditions, n_genes):
    """Validate one prediction batch and normalize each cell to CP10k."""
    if scale not in PREDICTION_SCALES:
        raise ValueError(f'Unknown prediction scale {scale!r}')
    values = np.asarray(values)
    expected = (n_conditions, N_PRED_CELLS, n_genes)
    if values.shape != expected or values.dtype.kind not in 'iuf':
        raise ValueError(f'Expected real prediction array of shape {expected}, got {values.shape}')
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Predictions must be finite and non-negative')
    library = values.sum(axis=-1, dtype=np.float64, keepdims=True)
    if not np.isfinite(library).all() or np.any(library <= 0):
        raise ValueError('Prediction libraries must be positive and finite')
    normalized = np.divide(values, library, dtype=np.float64)
    normalized *= 10000.0
    return normalized


def pca_project(cp10k, pca):
    """Project cells into the standardized training PCA coordinates."""
    x = cp10k.toarray() if sparse.issparse(cp10k) else np.asarray(cp10k)
    return ((np.log1p(x) - pca['center']) @ pca['basis']) / pca['scale']


def rmse(left, right):
    return float(np.sqrt(np.mean(np.square(left - right), dtype=np.float64)))


def mae(left, right):
    return float(np.mean(np.abs(left - right), dtype=np.float64))


def swd(real_pc, other_pc, directions):
    """Average empirical Wasserstein-1 distances over fixed directions."""
    real = np.sort(real_pc @ directions.T, axis=0)
    other = np.sort(other_pc @ directions.T, axis=0)
    return float(np.mean(np.abs(real - other), dtype=np.float64))


def _positive_csc(matrix):
    matrix = matrix.tocsc().astype(np.float64, copy=False)
    if not matrix.has_canonical_format or np.any(matrix.data == 0):
        matrix = matrix.copy()
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
    if np.any(matrix.data < 0):
        raise ValueError('DEG input must be non-negative CP10k')
    return matrix


@lru_cache(maxsize=1)
def _load_wilcoxon():
    path = Path(__file__).with_name('wilcoxon_eval.so')
    if not path.is_file():
        return None
    function = ctypes.CDLL(str(path)).run_unequal
    int_vector = np.ctypeslib.ndpointer(dtype=np.intc, ndim=1, flags='C_CONTIGUOUS')
    double_vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS')
    function.argtypes = [ctypes.c_int] * 3 + [
        int_vector, int_vector, double_vector, int_vector, double_vector, double_vector,
    ]
    function.restype = None
    return function


def _wilcoxon(pert, dmso, genes, use_cpp):
    kernel = None if use_cpp is False else _load_wilcoxon()
    if use_cpp is True and kernel is None:
        raise FileNotFoundError('wilcoxon_eval.so is required with use_cpp=True')
    if not len(genes):
        return np.empty(0, dtype=np.float64)
    if kernel is not None:
        limit = np.iinfo(np.intc).max
        if max(*pert.shape, dmso.shape[0], pert.nnz, dmso.nnz) > limit:
            raise OverflowError('CSC dimensions exceed the Wilcoxon kernel integer range')
        z = np.empty(len(genes), dtype=np.float64)
        kernel(pert.shape[0], dmso.shape[0], len(genes), np.ascontiguousarray(genes, dtype=np.intc),
               np.ascontiguousarray(pert.indptr, dtype=np.intc), np.ascontiguousarray(pert.data),
               np.ascontiguousarray(dmso.indptr, dtype=np.intc), np.ascontiguousarray(dmso.data), z)
        return special.erfc(np.abs(z) / np.sqrt(2.0))
    p = np.empty(len(genes), dtype=np.float64)
    width = max(1, min(256, 1_000_000 // (pert.shape[0] + dmso.shape[0])))
    for start in range(0, len(genes), width):
        ix = genes[start:start + width]
        p[start:start + len(ix)] = stats.mannwhitneyu(
            pert[:, ix].toarray(), dmso[:, ix].toarray(), axis=0,
            alternative='two-sided', method='asymptotic', use_continuity=False,
        ).pvalue
    return np.nan_to_num(p, nan=1.0)


def _deg_inputs(pert_cp10k, dmso_cp10k):
    pert, dmso = map(_positive_csc, (pert_cp10k, dmso_cp10k))
    if min(pert.shape[0], dmso.shape[0]) < 1 or pert.shape[1] != dmso.shape[1]:
        raise ValueError('DEG inputs require nonempty samples and a shared gene axis')
    return pert, dmso


def wilcoxon_pvalues(pert_cp10k, dmso_cp10k, genes=None, *, use_cpp=None):
    """Compute two-sided asymptotic p-values with tie correction."""
    pert, dmso = _deg_inputs(pert_cp10k, dmso_cp10k)
    genes = np.arange(pert.shape[1]) if genes is None else np.asarray(genes)
    if genes.ndim != 1 or genes.dtype.kind not in 'iu' or np.any((genes < 0) | (genes >= pert.shape[1])):
        raise ValueError('Wilcoxon genes must be valid column indices')
    return _wilcoxon(pert, dmso, genes, use_cpp)


def select_top_k_degs(pert_cp10k, dmso_cp10k, ensembl_ids, *, use_cpp=None):
    """Return padded top-50 gene indices and the number selected."""
    pert, dmso = _deg_inputs(pert_cp10k, dmso_cp10k)
    ensembl_ids = np.asarray(ensembl_ids, dtype=str)
    if ensembl_ids.shape != (pert.shape[1],):
        raise ValueError('Ensembl IDs must follow the frozen gene axis')
    detected = np.diff(pert.indptr).astype(np.int64) + np.diff(dmso.indptr)
    tested = np.flatnonzero(detected >= 10)
    result = np.full(TOP_K_DEG, -1, dtype=np.int32)
    p = _wilcoxon(pert, dmso, tested, use_cpp)
    if p.size:
        qualified = tested[stats.false_discovery_control(p, method='bh') < 0.05]
        if qualified.size:
            treated = np.asarray(pert[:, qualified].mean(axis=0)).ravel()
            control = np.asarray(dmso[:, qualified].mean(axis=0)).ravel()
            effect = np.abs(np.log2((treated + 1.0) / (control + 1.0)))
            order = np.lexsort((ensembl_ids[qualified], -effect))[:TOP_K_DEG]
            result[:len(order)] = qualified[order]
            return result, np.uint8(len(order))
    return result, np.uint8(0)


def condition_errors(pred_mean, real_mean, baseline, dmso, deg, *, deg_at_control=False):
    """Return log1p population MAE, DEG RMSE, and eligible DEG sign accuracy."""
    log_real = np.log1p(real_mean)
    population = mae(np.log1p(pred_mean), log_real), mae(np.log1p(baseline), log_real)
    if not len(deg):
        return population, (np.nan, np.nan), (np.nan, np.nan)
    log_ctrl = np.log1p(dmso[deg])
    real_effect = log_real[deg] - log_ctrl
    pred_log_deg = log_ctrl if deg_at_control else np.log1p(pred_mean[deg])
    pred_effect = pred_log_deg - log_ctrl
    base_effect = np.log1p(baseline[deg]) - log_ctrl
    deg_error = rmse(pred_effect, real_effect), rmse(base_effect, real_effect)
    eligible = np.abs(real_effect) > VARIANCE_FLOOR
    if not np.any(eligible):
        return population, deg_error, (np.nan, np.nan)
    pred_sign, real_sign = pred_effect[eligible], real_effect[eligible]
    credits = np.where(np.abs(pred_sign) <= VARIANCE_FLOOR, 0.5,
                       np.where(pred_sign * real_sign > 0, 1.0, 0.0))
    return population, deg_error, (float(np.mean(credits, dtype=np.float64)), np.nan)


def _table(records, keys):
    frame = pd.DataFrame.from_records(records, columns=[*keys, 'model_value', 'baseline_value'])
    return frame.assign(valid=np.isfinite(frame.model_value.to_numpy(dtype=np.float64)))


def condition_tables(manifest, errors):
    """Attach condition keys and eligibility to per-condition error pairs."""
    keys = [*CONDITION_KEYS, 'cond_id']
    return {name: _table([(*row, *pair) for row, pair in
                          zip(manifest[keys].itertuples(index=False, name=None), pairs)], keys)
            for name, pairs in errors.items()}


def _paired_vectors(rows, predicted, real, dmso):
    indices = rows.local_idx.to_numpy()
    return predicted[indices], real[indices], dmso[rows.dmso_pool_id.to_numpy()]


def _dose_delta(manifest, predicted, real, dmso, zero_delta):
    keys = ('task', 'line', 'parent_group', 'drug')
    records = []
    for key, rows in manifest.groupby(list(keys), sort=False, observed=True):
        by_dose = {dose: group for dose, group in rows.groupby('dose', observed=True, sort=False)}
        if not all(dose in by_dose for dose in DOSES):
            records.append((*key, np.nan, np.nan))
            continue
        effects = []
        for dose in DOSES:
            pred, target, control = _paired_vectors(by_dose[dose], predicted, real, dmso)
            log_control = np.log1p(control)
            log_pred = log_control if zero_delta else np.log1p(pred)
            effects.append(((log_pred - log_control).mean(axis=0),
                            (np.log1p(target) - log_control).mean(axis=0)))
        pred_delta, real_delta = np.diff(effects, axis=0).transpose(1, 0, 2)
        baseline = sum(rmse(0, delta) for delta in real_delta) / len(real_delta)
        model = sum(rmse(p, t) for p, t in zip(pred_delta, real_delta)) / len(real_delta)
        records.append((*key, model, baseline))
    return _table(records, keys)


def _pearson(pred, real):
    pred = pred - pred.mean()
    real = real - real.mean()
    real_std = np.sqrt(np.mean(real * real))
    if real_std <= VARIANCE_FLOOR:
        return np.nan
    pred_std = np.sqrt(np.mean(pred * pred))
    if pred_std <= VARIANCE_FLOOR:
        return 0.0
    return float(np.clip(np.mean(pred * real) / (pred_std * real_std), -1.0, 1.0))


def _specificity_records(context, objects, vectors):
    if len(objects) < 2:
        return [(*context, obj, np.nan, np.nan) for obj in objects]
    vectors = np.asarray(vectors)
    centered = vectors - vectors.mean(axis=0)
    return [(*context, obj, _pearson(pred, real), np.nan)
            for obj, (pred, real) in zip(objects, centered)]


def _drug_tables(manifest, predicted, real, *scorers):
    """Aggregate and center parent profiles once for all requested drug metrics."""
    keys = ('task', 'line', 'dose', 'plate')
    records = [[] for _ in scorers]
    for key, rows in manifest.groupby(list(keys), sort=False, observed=True):
        parents, vectors = [], []
        for parent, forms in rows.groupby('parent_group', sort=False, observed=True):
            indices = forms.local_idx.to_numpy()
            target = np.log1p(real[indices].mean(axis=0))
            pred = np.log1p(predicted[indices].mean(axis=0))
            parents.append(parent)
            vectors.append((pred, target))
        if len(parents) < 2:
            for table in records:
                table.extend((*key, parent, np.nan, np.nan) for parent in parents)
            continue
        vectors = np.asarray(vectors)
        pred_c, real_c = (vectors - vectors.mean(axis=0)).transpose(1, 0, 2)
        for table, score in zip(records, scorers):
            table.extend((*key, parent, value, np.nan)
                         for parent, value in zip(parents, score(pred_c, real_c)))
    return tuple(_table(table, (*keys, 'parent_group')) for table in records)


def _drug_correlations(pred_c, real_c):
    return (_pearson(pred, real) for pred, real in zip(pred_c, real_c))


def _drug_pds_values(pred_c, real_c):
    """Yield normalized matched-parent ranks with mid-rank ties."""
    n_parents, n_genes = pred_c.shape
    if np.max(np.abs(real_c)) <= VARIANCE_FLOOR:
        yield from (np.nan for _ in range(n_parents))
        return
    distances = cdist(pred_c, real_c, metric='cityblock') / n_genes
    for i, row in enumerate(distances):
        if np.sqrt(np.mean(pred_c[i] ** 2)) <= VARIANCE_FLOOR:
            yield 0.5
            continue
        d_self = row[i]
        tol = 1e-12 * max(1.0, float(np.max(row)))
        n_better = int(np.sum(row < d_self - tol))
        n_tied = int(np.sum(np.abs(row - d_self) <= tol))
        rank = n_better + 0.5 * (n_tied - 1)
        yield float(1.0 - rank / (n_parents - 1))


def _drug_specificity(manifest, predicted, real):
    return _drug_tables(manifest, predicted, real, _drug_correlations)[0]


def _drug_pds(manifest, predicted, real):
    """Build the per-parent drug PDS table."""
    return _drug_tables(manifest, predicted, real, _drug_pds_values)[0]


def _line_specificity(manifest, predicted, real, dmso, line_at_control):
    keys = ('task', 'parent_group', 'dose')
    records = []
    for key, rows in manifest.groupby(list(keys), sort=False, observed=True):
        lines, vectors = [], []
        for line, line_rows in rows.groupby('line', sort=False, observed=True):
            plates = []
            for _, forms in line_rows.groupby('plate', sort=False, observed=True):
                pred, target, control = _paired_vectors(forms, predicted, real, dmso)
                log_control = np.log1p(control)
                real_effect = (np.log1p(target) - log_control).mean(axis=0)
                log_pred = log_control if line_at_control else np.log1p(pred)
                pred_effect = (log_pred - log_control).mean(axis=0)
                plates.append((pred_effect, real_effect))
            lines.append(line)
            vectors.append(np.mean(plates, axis=0))
        records.extend(_specificity_records(key, lines, vectors))
    return _table(records, (*keys, 'line'))


def group_metrics(manifest, predicted, real, dmso, *, zero_delta=False, line_at_control=False):
    """Build the dose, specificity, and drug PDS tables."""
    drug_spec, drug_pds = _drug_tables(manifest, predicted, real, _drug_correlations, _drug_pds_values)
    return dict(dose_delta_log1p_rmse=_dose_delta(manifest, predicted, real, dmso, zero_delta),
                drug_spec_pearson=drug_spec,
                line_spec_pearson=_line_specificity(manifest, predicted, real, dmso, line_at_control),
                drug_pds=drug_pds)
