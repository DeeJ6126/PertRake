"""[ABLATED / LEGACY v1] Fit a multi-view molecular kernel prior on matched training conditions.

Retired from the frozen simplified architecture (which uses pure RDKit ECFP4-count
with no kernel prior); retained for Route B/C ablation reproducibility.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from ... import DEFAULT_ROOT, GEN_DIR, atomic_path
from ...data.drug_features import load_drug_feature_views
from ...evaluation.protocol import DOSES
from ..pop_head import ALL_PURE_VIEWS
from ..train_pop import _training_conditions

DEFAULT_ALPHAS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
PER_DOSE_ALPHAS = (1.0, 3.0, 10.0, 30.0, 100.0)
RAW_POSITIVE_VIEWS = ('ecfp4_count', 'ecfp6_count', 'maccs', 'ecfp4_bin')


def _l2_rows(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def _view_kernels(views, drug_parents, parent_count, *, positive_views=()):
    train = drug_parents >= 0
    ids = drug_parents[train]
    counts = np.bincount(ids, minlength=parent_count)
    kernels, cross_kernels = [], []
    for name, values in views.items():
        values = values.astype(np.float64)
        if name not in positive_views:
            fit = values[train]
            values = (values - fit.mean(axis=0)) / np.maximum(fit.std(axis=0), 1e-6)
        drugs = _l2_rows(values)
        parents = np.zeros((parent_count, drugs.shape[1]))
        np.add.at(parents, ids, drugs[train])
        parents = _l2_rows(parents / counts[:, None])
        kernels.append(parents @ parents.T)
        cross_kernels.append(drugs @ parents.T)
    return np.stack(kernels), np.stack(cross_kernels)


def _positive_kernels(directory, matrices, meta, drug_parents, parent_count):
    aliases = {'ecfp4': 'ecfp4_count', 'ecfp6': 'ecfp6_count'}
    canonical = {name: aliases.get(name, name) for name in matrices}
    positive = {name: key for name, key in canonical.items() if key in RAW_POSITIVE_VIEWS}
    values = dict(matrices)
    if positive:
        with np.load(directory / 'drug_features/rdkit_features.npz') as archive:
            if not np.array_equal(archive['drug_labels'], meta.drug_label.to_numpy()):
                raise ValueError('Raw fingerprint drug labels differ from the frozen drug axis')
            for name, key in positive.items():
                raw = key + '_raw'
                values[name] = (archive[raw].astype(np.float64) if raw in archive
                                else np.maximum(matrices[name].astype(np.float64), 0.0))
                if values[name].ndim != 2 or len(values[name]) != len(meta) or not np.isfinite(values[name]).all():
                    raise ValueError(f'Invalid raw fingerprint matrix for view {name!r}')
    kernel, cross = _view_kernels(values, drug_parents, parent_count, positive_views=positive)
    kernel, cross = np.maximum(kernel, 0.0), np.maximum(cross, 0.0)
    names = [f'{name}:p{power}' for name in matrices for power in (1, 2)]
    return (names, np.stack((kernel, kernel ** 2), axis=1).reshape((-1, *kernel.shape[1:])),
            np.stack((cross, cross ** 2), axis=1).reshape((-1, *cross.shape[1:])))


def _dose_targets(summaries, conditions, parents):
    pert = np.load(summaries / 'train_pert_means.npy', mmap_mode='r')
    dmso = np.load(summaries / 'dmso_gene_means.npy', mmap_mode='r')
    if len(pert) != len(conditions):
        raise ValueError('Gene mean rows must follow the sorted training condition axis')
    with np.load(summaries / 'latent_summaries.npz') as archive:
        latent_rows = pd.Index(archive['train_cond_ids']).get_indexer(conditions.cond_id)
        pool_rows = pd.Index(archive['dmso_pool_ids']).get_indexer(conditions.dmso_pool_id)
        if (latent_rows < 0).any() or (pool_rows < 0).any():
            raise ValueError('Training condition or matched DMSO pool missing from latent summaries')
        z_effect = (archive['train_z_mean'][latent_rows].astype(np.float64)
                    - archive['dmso_in_pert_z_mean'][pool_rows])

    targets = []
    for dose in DOSES:
        frame = conditions.loc[conditions.dose.eq(dose)]
        parent = ['parent_group']
        line = [*parent, 'line']
        drug = [*line, 'drug']
        # Each parent weights lines, each line weights salts, and each salt weights plates equally.
        weights = (1.0 / frame.groupby(drug).cond_id.transform('size')
                   / frame.groupby(line).drug.transform('nunique')
                   / frame.groupby(parent).line.transform('nunique')).to_numpy()
        obs, local = np.unique(parents.get_indexer(frame.parent_group), return_inverse=True)
        gene = np.zeros((len(obs), pert.shape[1]))
        z = np.zeros((len(obs), z_effect.shape[1]))
        ids = frame.index.to_numpy()
        pools = frame.dmso_pool_id.to_numpy()
        for start in range(0, len(ids), 128):
            span = slice(start, start + 128)
            effect = np.log1p(pert[ids[span]], dtype=np.float64) - np.log1p(dmso[pools[span]], dtype=np.float64)
            np.add.at(gene, local[span], weights[span, None] * effect)
        np.add.at(z, local, weights[:, None] * z_effect[ids])
        mu_gene = gene.mean(axis=0) if len(obs) else np.zeros(pert.shape[1])
        mu_z = z.mean(axis=0) if len(obs) else np.zeros(z_effect.shape[1])
        targets.append((obs, gene - mu_gene, z - mu_z, mu_gene, mu_z))
    return targets


class _ParentCV:
    """Score held-out profiles using gene inner products on the parent axis."""

    def __init__(self, targets, parent_count, n_folds, seed, *, fit_center=False):
        self.doses = []
        self.fit_center = fit_center
        if parent_count < 2:
            return
        splitter = KFold(min(n_folds, parent_count), shuffle=True, random_state=seed)
        splits = list(splitter.split(np.arange(parent_count)))
        for obs, gene, *_ in targets:
            centered = gene - gene.mean(axis=1, keepdims=True)
            pearson_gram = centered @ centered.T
            mse_gram = (gene @ gene.T) / gene.shape[1]
            folds = []
            for train, held in splits:
                fit = np.flatnonzero(np.isin(obs, train))
                test = np.flatnonzero(np.isin(obs, held))
                if len(fit) and len(test):
                    grams = (pearson_gram, mse_gram)
                    if fit_center:
                        grams = tuple(self._center_gram(gram, fit) for gram in grams)
                    folds.append((fit, test, *grams))
            if folds:
                self.doses.append((obs, folds))

    @staticmethod
    def _center_gram(gram, fit):
        means = gram[:, fit].mean(axis=1)
        return gram - means[:, None] - means[None, :] + means[fit].mean()

    def score(self, kernel, alpha):
        doses = []
        for obs, folds in self.doses:
            dose = kernel[np.ix_(obs, obs)]
            if self.fit_center:
                try:
                    cho_factor(dose + alpha * np.eye(len(obs)))
                except (np.linalg.LinAlgError, ValueError):
                    return -1.0, float('inf')
            pearson, mse = [], []
            for fit, test, pearson_gram, mse_gram in folds:
                fit_kernel = dose[np.ix_(fit, fit)] + alpha * np.eye(len(fit))
                try:
                    coeff = cho_solve(cho_factor(fit_kernel), dose[np.ix_(fit, test)]).T
                except (np.linalg.LinAlgError, ValueError):
                    return -1.0, float('inf')
                # A ridge prediction is a linear combination of the training gene rows.
                pred_sq = ((coeff @ pearson_gram[np.ix_(fit, fit)]) * coeff).sum(axis=1)
                true_sq = pearson_gram[test, test]
                dot = (coeff * pearson_gram[np.ix_(test, fit)]).sum(axis=1)
                denom = np.sqrt(np.maximum(pred_sq, 0) * np.maximum(true_sq, 0))
                r = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 1e-12)
                pearson.extend(np.clip(r, -1, 1)[true_sq > 1e-12])
                error = (((coeff @ mse_gram[np.ix_(fit, fit)]) * coeff).sum(axis=1)
                         - 2 * (coeff * mse_gram[np.ix_(test, fit)]).sum(axis=1) + mse_gram[test, test])
                mse.extend(np.maximum(error, 0))
            doses.append((np.mean(pearson) if pearson else 0.0, np.mean(mse)))
        return tuple(map(float, np.mean(doses, axis=0))) if doses else (0.0, 0.0)


def _select_kernel(kernels, cv, alphas, *, refinement_passes=10):
    n_views = len(kernels)
    seen = {}

    def rank(result):
        return result[0][0], np.isfinite(result[0][1])

    def evaluate(weights):
        key = tuple(np.round(weights, 12))
        if key not in seen:
            combined = np.tensordot(weights, kernels, axes=1)
            seen[key] = max(((cv.score(combined, alpha), alpha, weights) for alpha in alphas), key=rank)
        return seen[key]

    uniform = np.full(n_views, 1 / n_views)
    if not cv.doses:
        return evaluate(uniform), 1
    singles = [evaluate(weights) for weights in np.eye(n_views)]
    scores, mse = np.array([metrics for metrics, _, _ in singles]).T
    inverse = 1 / np.maximum(mse, 1e-12)
    candidates = [*singles, evaluate(uniform)]
    if inverse.sum() > 0:
        candidates.append(evaluate(inverse / inverse.sum()))
    for temperature in (0.05, 0.1, 0.25, 0.5):
        soft = np.exp((scores - scores.max()) / temperature)
        candidates.append(evaluate(soft / soft.sum()))
    best = max(candidates, key=rank)
    for step in (0.25, 0.10, 0.05):
        for _ in range(refinement_passes):
            previous = best
            weights = best[2]
            for source in np.flatnonzero(weights > 1e-12):
                for target in range(n_views):
                    if source == target:
                        continue
                    refined = weights.copy()
                    mass = min(step, refined[source])
                    refined[source] -= mass
                    refined[target] += mass
                    candidate = evaluate(refined)
                    if rank(candidate) > rank(best):
                        best = candidate
            if best is previous:
                break
    return best, len(seen)


def _ridge_priors(kernel, cross, drug_parents, targets, alpha, *, recenter_lopo=False):
    n_drugs = len(drug_parents)
    gene = np.empty((n_drugs, len(targets), len(targets[0][3])), dtype=np.float32)
    z = np.empty((n_drugs, len(targets), len(targets[0][4])), dtype=np.float32)
    gene_lopo, z_lopo = np.empty_like(gene), np.empty_like(z)
    for d, (obs, y_gene, y_z, mu_gene, mu_z) in enumerate(targets):
        dose = kernel[np.ix_(obs, obs)]
        if len(obs):
            factor = cho_factor(dose + alpha * np.eye(len(obs)))
            hat = cho_solve(factor, dose).diagonal()[:, None]
        own = pd.Index(obs).get_indexer(drug_parents)
        observed = own >= 0
        own_idx = own[observed]
        if recenter_lopo and len(obs) > 1:
            # Delete the parent's influence at each drug's cross-kernel row.
            cross_hat = cho_solve(factor, cross[np.ix_(observed, obs)].T).T
            leverage = cross_hat[np.arange(len(own_idx)), own_idx, None] * alpha / (1.0 - hat[own_idx])
            inverse_mass = cho_solve(factor, np.ones((len(obs), 1)))
            retained_mass = cross_hat.sum(axis=1, keepdims=True) - leverage * inverse_mass[own_idx]
        for y, mu, full, lopo in ((y_gene, mu_gene, gene, gene_lopo), (y_z, mu_z, z, z_lopo)):
            if len(obs):
                dual = cho_solve(factor, y)
                prediction = cross[:, obs] @ dual + mu
                full[:, d] = prediction
                if recenter_lopo:
                    if len(obs) > 1:
                        # Refit the target intercept using only the retained training parents.
                        removed = (prediction[observed] - leverage * dual[own_idx]
                                   - (1.0 - retained_mass) * y[own_idx] / (len(obs) - 1))
                    else:
                        removed = 0.0
                else:
                    removed = ((dose @ dual - hat * y) / np.maximum(1.0 - hat, 1e-8) + mu)[own_idx]
            else:
                full[:, d] = mu
            lopo[:, d] = full[:, d]
            if len(obs):
                lopo[observed, d] = removed
    return gene, z, gene_lopo, z_lopo


def _similarities(cross, drug_parents, obs):
    cross = cross[:, obs]
    sim = np.clip(cross.max(axis=1, initial=0.0), 0, 1).astype(np.float32)
    own = pd.Index(obs).get_indexer(drug_parents)
    train_rows = np.flatnonzero(own >= 0)
    cross[train_rows, own[train_rows]] = -np.inf
    sim_lopo = np.clip(cross.max(axis=1, initial=0.0), 0, 1).astype(np.float32)
    return sim, sim_lopo


def _per_dose_fit(directory, matrices, meta, drug_parents, parents, targets, alphas, n_folds, seed):
    names, kernels, cross_kernels = _positive_kernels(directory, matrices, meta, drug_parents, len(parents))
    priors, per_dose, weights, alphas_selected = [], {}, [], []
    for dose, target in zip(DOSES, targets):
        cv = _ParentCV([target], len(parents), n_folds, seed, fit_center=True)
        ((pearson, mse), alpha, weight), candidates = _select_kernel(kernels, cv, alphas)
        if not np.isfinite(mse):
            raise ValueError(f'No positive definite ridge fit at dose {dose}; increase the candidate alphas')
        kernel = np.tensordot(weight, kernels, axes=1)
        cross = np.tensordot(weight, cross_kernels, axes=1)
        gene, z, gene_lopo, z_lopo = _ridge_priors(kernel, cross, drug_parents, [target], alpha, recenter_lopo=True)
        sim, sim_lopo = _similarities(cross, drug_parents, target[0])
        priors.append((gene, z, gene_lopo, z_lopo, sim[:, None], sim_lopo[:, None]))
        per_dose[str(dose)] = dict(centered_gene_pearson=pearson, centered_gene_mse=mse, alpha=alpha,
                                   view_weights=weight.tolist(), weight_candidates=candidates)
        weights.append(weight)
        alphas_selected.append(alpha)
    metrics = {name: float(np.mean([record[name] for record in per_dose.values()]))
               for name in ('centered_gene_pearson', 'centered_gene_mse')}
    metrics.update(n_folds=min(n_folds, len(parents)), seed=seed, per_dose=per_dose,
                   weight_candidates=sum(record['weight_candidates'] for record in per_dose.values()))
    return ([np.concatenate(values, axis=1) for values in zip(*priors)], np.stack(weights),
            np.asarray(alphas_selected), metrics, dict(kernel_mode='per_dose_pos', kernel_names=np.asarray(names)))


def build_drug_kernel_prior(root=DEFAULT_ROOT, *, views=ALL_PURE_VIEWS, out=None,
                            alphas=None, n_folds=5, seed=42, kernel_mode='legacy'):
    """Build full and held-parent-out predictions on the frozen drug and dose axes."""
    directory = Path(root) / GEN_DIR
    summaries = directory / 'summaries'
    out = Path(out) if out is not None else summaries / 'drug_kernel_prior.npz'
    if kernel_mode not in ('legacy', 'per_dose_pos'):
        raise ValueError(f'Unknown kernel mode {kernel_mode!r}')
    if alphas is None:
        alphas = PER_DOSE_ALPHAS if kernel_mode == 'per_dose_pos' else DEFAULT_ALPHAS
    alphas = tuple(float(alpha) for alpha in alphas)
    if not alphas or not np.isfinite(alphas).all() or min(alphas) <= 0 or n_folds < 2:
        raise ValueError('Expected positive finite ridge alphas and at least two folds')
    conditions = _training_conditions(directory)
    matrices, meta, _ = load_drug_feature_views(directory / 'drug_features', views=views)
    train = meta.split.eq('train')
    assignments = meta.loc[train].set_index('drug_label').parent_group.reindex(conditions.drug)
    if not matrices or not np.array_equal(assignments.to_numpy(), conditions.parent_group.to_numpy()):
        raise ValueError('Expected selected views and matching train drug parent labels')
    if not conditions.dose.isin(DOSES).all():
        raise ValueError(f'Expected training doses from {DOSES}')
    parents = pd.Index(sorted(meta.loc[train, 'parent_group'].unique()))
    drug_parents = np.full(len(meta), -1, dtype=np.int64)
    drug_parents[train] = parents.get_indexer(meta.loc[train, 'parent_group'])
    targets = _dose_targets(summaries, conditions, parents)
    extra = {}
    with threadpool_limits(limits=1, user_api='blas'):
        if kernel_mode == 'per_dose_pos':
            priors, weights, alpha, metrics, extra = _per_dose_fit(
                directory, matrices, meta, drug_parents, parents, targets, alphas, n_folds, seed)
            gene, z, gene_lopo, z_lopo, sim, sim_lopo = priors
        else:
            kernels, cross_kernels = _view_kernels(matrices, drug_parents, len(parents))
            cv = _ParentCV(targets, len(parents), n_folds, seed)
            ((pearson, mse), alpha, weights), candidates = _select_kernel(kernels, cv, alphas, refinement_passes=1)
            kernel = np.tensordot(weights, kernels, axes=1)
            cross = np.tensordot(weights, cross_kernels, axes=1)
            gene, z, gene_lopo, z_lopo = _ridge_priors(kernel, cross, drug_parents, targets, alpha)
            sim, sim_lopo = _similarities(cross, drug_parents, np.arange(len(parents)))
            metrics = dict(centered_gene_pearson=pearson, centered_gene_mse=mse,
                           n_folds=min(n_folds, len(parents)), weight_candidates=candidates, seed=seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(out) as partial, partial.open('wb') as handle:
        np.savez(handle, drug_labels=meta.drug_label.to_numpy(dtype=str), parent_groups=parents.to_numpy(dtype=str),
                 views=np.asarray(tuple(matrices)), view_weights=weights, alpha=alpha,
                 gene_prior_full=gene, z_prior_full=z, sim_full=sim,
                 gene_prior_lopo=gene_lopo, z_prior_lopo=z_lopo, sim_lopo=sim_lopo,
                 cv_metrics_json=json.dumps(metrics, sort_keys=True, allow_nan=False), **extra)
    pearson, mse = (metrics[name] for name in ('centered_gene_pearson', 'centered_gene_mse'))
    if kernel_mode == 'legacy':
        blend = ', '.join(f'{name}={weight:.3f}' for name, weight in zip(matrices, weights) if weight > 0)
        description = f'alpha {alpha:g}, {blend}'
    else:
        description = f'per-dose alphas {alpha.tolist()}'
    print(f'Drug kernel CV: {len(parents)} parents, Pearson {pearson:.4f}, MSE {mse:.4g}, '
          f'{description}', flush=True)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--views', nargs='+', default=ALL_PURE_VIEWS)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--alphas', nargs='+', type=float)
    parser.add_argument('--kernel-mode', choices=('legacy', 'per_dose_pos'), default='legacy')
    parser.add_argument('--n-folds', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    return build_drug_kernel_prior(**vars(parser.parse_args(argv)))


if __name__ == '__main__':
    main()
