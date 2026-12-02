"""Train the Basal-Gated Population Anchor with paired Tahoe condition batches.

Defaults to the frozen simplified architecture: pure RDKit ``ecfp4_count`` (2,048-d),
``StructuredPopResponseNet`` (``route_a``) with ``AsymmetricBasalGate`` enabled,
and zero external pretrained chemical language models. Ablated ``route_b`` and
``route_c`` architectures are lazy-loaded from ``celldrifting.model.ablations`` only
when explicitly requested.
"""

import argparse
import math
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .. import DEFAULT_ROOT, GEN_DIR, write_json
from ..evaluation.aggregate import _seed_metric
from ..evaluation.metrics import CONDITION_KEYS, VARIANCE_FLOOR
from ..evaluation.protocol import (DOSES, METRIC_NAMES, METRIC_WEIGHTS, REFERENCE_COMPLETE, TASKS,
                                   TASK_WEIGHTS, metric_to_score)
from . import _autocast, _save_checkpoint
from .pop_head import DEFAULT_VIEWS, StructuredPopResponseNet, _PopulationInputs

POP_METRICS = tuple(name for name in METRIC_NAMES if name != 'swd')
DEFAULT_LOSS_WEIGHTS = dict(cp10k=0.1, log1p=2.0, log1p_l1=1.0, dose_delta=0.5,
                            drug_spec=1.0, line_spec=1.0, latent=1.0, drug_pds=0.0)


class _ModelEMA:
    def __init__(self, model, decay, shadow=None):
        self.decay = decay
        self.model = deepcopy(model).float().eval().requires_grad_(False)
        self.shadow = self.model.state_dict()
        if shadow is not None:
            self.model.load_state_dict(shadow)

    @torch.no_grad()
    def update(self, model, step):
        weight = 1.0 - min(self.decay, (1 + step) / (10 + step))
        for name, value in model.state_dict().items():
            shadow = self.shadow[name]
            if shadow.is_floating_point():
                shadow.lerp_(value.float(), weight)
            else:
                shadow.copy_(value)


class TripletBatchSampler:
    """Sample a context-by-drug grid, keeping observed dose groups together."""

    def __init__(self, conditions, n_contexts=8, n_drugs=8, batch_size=None):
        self.n_contexts, self.n_drugs = n_contexts, n_drugs
        self.size = min(len(conditions), batch_size or n_contexts * n_drugs * len(DOSES))
        self.rows = defaultdict(list)
        self.by_context, self.by_drug = defaultdict(set), defaultdict(set)
        self.conditions = []
        for i, (line, plate, drug, dose) in enumerate(
                conditions[['line', 'plate', 'drug', 'dose']].itertuples(index=False, name=None)):
            context = (line, plate)
            self.conditions.append((context, drug))
            self.rows[context, drug].append((DOSES.index(dose), i))
            self.by_context[context].add(drug)
            self.by_drug[drug].add(context)
        self.rows = {key: [i for _, i in sorted(rows)] for key, rows in self.rows.items()}
        self.groups = list(self.rows)
        self.contexts = sorted(self.by_context)

    def __len__(self):
        return math.ceil(len(self.conditions) / self.size)

    def sample(self, rng, anchor):
        context, drug = self.conditions[anchor]
        contexts = [context]
        others = sorted(c for c in self.by_drug[drug] if c[0] != context[0])
        if others and self.n_contexts > 1:
            contexts.append(others[rng.integers(len(others))])
        matched = sorted(self.by_drug[drug].difference(contexts))
        other = [c for c in self.contexts if c not in self.by_drug[drug]]
        for candidates in (matched, other):
            take = min(len(candidates), self.n_contexts - len(contexts))
            if take:
                contexts.extend(candidates[i] for i in rng.choice(len(candidates), take, replace=False))

        # Prefer labels that create cross-context contrasts and complete dose groups.
        mass = defaultdict(int)
        for c in contexts:
            for d in self.by_context[c]:
                mass[d] += len(self.rows[c, d])
        mass.pop(drug)
        labels = sorted(mass)
        weight = np.asarray([mass[d] for d in labels], dtype=np.float64)
        drugs = [drug]
        take = min(len(labels), self.n_drugs - 1)
        if take:
            drugs.extend(labels[i] for i in rng.choice(len(labels), take, replace=False, p=weight / weight.sum()))

        batch = list(self.rows[context, drug])
        if len(batch) > self.size:
            batch = [anchor, *[i for i in batch if i != anchor]][:self.size]
        used = {(context, drug)}

        def add(key):
            rows = self.rows.get(key, ())
            if rows and key not in used and len(batch) + len(rows) <= self.size:
                batch.extend(rows)
                used.add(key)

        for d in drugs:
            for c in contexts:
                add((c, d))
        gap = self.size - len(batch)
        if gap >= len(DOSES):
            for i in rng.permutation(len(self.groups)):
                add(self.groups[i])
                if self.size - len(batch) < len(DOSES):
                    break
        gap = self.size - len(batch)
        if gap:
            available = np.ones(len(self.conditions), dtype=bool)
            available[batch] = False
            batch.extend(rng.choice(np.flatnonzero(available), gap, replace=False))
        return np.asarray(batch, dtype=np.int64)


def _dose_pairs(conditions):
    groups = defaultdict(lambda: defaultdict(dict))
    for i, row in enumerate(conditions.itertuples(index=False)):
        groups[row.line, row.parent_group, row.drug][row.dose][row.plate] = i
    pairs = []
    for doses in groups.values():
        for lo, hi in zip(DOSES, DOSES[1:]):
            low, high = doses.get(lo, {}), doses.get(hi, {})
            same = low.keys() & high.keys()
            pairs.extend((low[p], high[p]) for p in sorted(same))
            rest_low, rest_high = sorted(low.keys() - same), sorted(high.keys() - same)
            pairs.extend((low[a], high[b]) for a, b in zip(rest_low, rest_high))
    return pairs


class _GroupMean:
    def __init__(self, frame, keys, device):
        columns = frame[list(keys)]
        ids, unique = pd.factorize(pd.MultiIndex.from_frame(columns), sort=False)
        self.keys = unique.to_frame(index=False)
        self.keys.columns = list(keys)
        self.ids = torch.as_tensor(ids, dtype=torch.long, device=device)
        counts = np.bincount(ids, minlength=len(self.keys))
        self.counts = torch.as_tensor(counts, device=device)

    def __call__(self, values):
        sums = values.new_zeros((len(self.keys), values.shape[-1]))
        sums.index_add_(0, self.ids, values)
        return sums / self.counts[:, None]


class _Contrast:
    """Average replicates of each object, then center objects within context."""

    def __init__(self, frame, keys, object_key, device, *, across_plates=False):
        self.plates = _GroupMean(frame, (*keys, object_key, 'plate'), device) if across_plates else None
        self.objects = _GroupMean(self.plates.keys if self.plates else frame, (*keys, object_key), device)
        self.contexts = _GroupMean(self.objects.keys, keys, device)
        self.eligible = self.contexts.counts[self.contexts.ids] > 1

    def center(self, values, *, log_mean=False):
        if self.plates:
            values = self.plates(values)
        objects = self.objects(values)
        if log_mean:
            objects = torch.log1p(objects)
        return objects - self.contexts(objects)[self.contexts.ids]


def _rmse(error):
    return torch.linalg.vector_norm(error) / math.sqrt(error.numel())


def _specificity_loss(pred, true, *, drug=False):
    if not len(pred):
        return pred.sum()
    loss = 1 - F.cosine_similarity(pred, true, dim=-1).mean()
    if drug:
        loss = loss + (pred - true).square().mean() / true.square().mean().clamp_min(1e-4)
    return loss


def _drug_pds_loss(pred, true, contexts):
    losses = []
    for rows in contexts.ids.argsort(stable=True).split(contexts.counts.tolist()):
        if len(rows) >= 2:
            distances = torch.cdist(pred[rows], true[rows], p=1) / pred.shape[1]
            tau = (0.25 * distances.mean()).detach().clamp_min(1e-3)
            logits = -distances / tau
            targets = torch.arange(len(rows), device=pred.device)
            losses.append(0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)))
    return torch.stack(losses).mean() if losses else pred.sum() * 0


def population_losses(output, true, dmso, delta_z, conditions, deg_weight_scale=0.0, *,
                      compute_drug_pds=True):
    """Compute the supervised, dose paired, and centered specificity losses."""
    pred = output['pred_cp10k'].float()
    log_dmso = torch.log1p(dmso.float())
    log_pred, log_true = torch.log1p(pred), torch.log1p(true)
    log_pred_effect, true_log_effect = log_pred - log_dmso, log_true - log_dmso
    pairs = _dose_pairs(conditions)
    dose_loss = pred.new_zeros(())
    if pairs:
        lo, hi = torch.as_tensor(pairs, device=pred.device).T
        log_diff = log_pred - log_true
        dose_loss = _rmse(log_diff[hi] - log_diff[lo])
    drugs = _Contrast(conditions, ('plate', 'line', 'dose'), 'parent_group', pred.device)
    lines = _Contrast(conditions, ('parent_group', 'dose'), 'line', pred.device, across_plates=True)
    drug_pred, drug_true = (drugs.center(value, log_mean=True) for value in (pred, true))
    pds = _drug_pds_loss(drug_pred, drug_true, drugs.contexts) if compute_drug_pds else pred.new_zeros(())
    magnitude = true_log_effect.abs()
    deg_weight = 1.0 + deg_weight_scale * magnitude if deg_weight_scale > 0 else 1 + 4 * (magnitude > 0.1)
    return dict(cp10k=_rmse(pred - true),
                log1p=((output['delta_log1p'].float() - true_log_effect).square() * deg_weight).mean(),
                log1p_l1=(log_pred_effect - true_log_effect).abs().mean(),
                dose_delta=dose_loss, drug_spec=_specificity_loss(drug_pred[drugs.eligible],
                                                                drug_true[drugs.eligible], drug=True),
                line_spec=_specificity_loss(lines.center(log_pred_effect)[lines.eligible],
                                           lines.center(true_log_effect)[lines.eligible]),
                latent=F.smooth_l1_loss(output['delta_z'].float(), delta_z), drug_pds=pds)


def _tensor_file(path, device):
    return torch.as_tensor(np.load(path), dtype=torch.float64, device=device)


def _pearson_rows(pred, true, eligible):
    pred = pred - pred.mean(dim=-1, keepdim=True)
    true = true - true.mean(dim=-1, keepdim=True)
    p_sd = pred.square().mean(dim=-1).sqrt()
    t_sd = true.square().mean(dim=-1).sqrt()
    r = (pred * true).mean(dim=-1) / (p_sd * t_sd).clamp_min(VARIANCE_FLOOR ** 2)
    r = torch.where(p_sd > VARIANCE_FLOOR, r.clamp(-1, 1), 0)
    return torch.where(eligible & (t_sd > VARIANCE_FLOOR), r, torch.nan)


def _drug_pds_rows(pred, true, contexts):
    """Rank matched parents within each context using centered float64 profiles."""
    result = pred.new_full((len(pred),), torch.nan)
    for rows in contexts:
        if len(rows) < 2:
            continue
        p, t = pred[rows], true[rows]
        distances = torch.cdist(p, t, p=1) / p.shape[1]
        d_self = distances.diagonal()[:, None]
        tol = 1e-12 * distances.amax(dim=1, keepdim=True).clamp_min(1.0)
        better = (distances < d_self - tol).sum(dim=1, dtype=p.dtype)
        tied = ((distances - d_self).abs() <= tol).sum(dim=1, dtype=p.dtype)
        rank = better + 0.5 * (tied - 1)
        pds = torch.where(p.square().mean(dim=1).sqrt() <= VARIANCE_FLOOR,
                          0.5, 1.0 - rank / (len(rows) - 1))
        result[rows] = torch.where(t.abs().amax() <= VARIANCE_FLOOR, torch.nan, pds)
    return result


def _metric_table(keys, values, baseline=None):
    values = values.detach().cpu().numpy()
    if baseline is not None:
        baseline = baseline.detach().cpu().numpy()
    return keys.assign(model_value=values, baseline_value=np.nan if baseline is None else baseline,
                       valid=np.isfinite(values))


class FastPopulationValidation:
    """Score the seven non-SWD metrics in a single pass over means."""

    def __init__(self, directory, inputs):
        device = inputs.device
        self.manifest = pd.read_parquet(directory / 'public_manifest.parquet').sort_values('local_idx')
        self.rows = inputs.bind(self.manifest)
        self.real = _tensor_file(directory / 'pert_means.npy', device)
        self.dmso = _tensor_file(directory / 'dmso_means.npy', device)
        self.log_real = torch.log1p(self.real)
        self.log_dmso = torch.log1p(self.dmso)
        with np.load(directory / 'deg_genes.npz') as deg:
            self.deg = torch.as_tensor(deg['deg_genes'], device=device, dtype=torch.long).clamp_min_(0)
            self.deg_counts = torch.as_tensor(deg['deg_counts'], device=device, dtype=torch.long)
        self.deg_mask = torch.arange(self.deg.shape[1], device=device) < self.deg_counts[:, None]
        self.deg_log_dmso = self.log_dmso[self.rows.gene_pools[:, None], self.deg]
        self.real_deg_effect = self.log_real.gather(1, self.deg) - self.deg_log_dmso
        self.deg_sign_mask = self.deg_mask & (self.real_deg_effect.abs() > VARIANCE_FLOOR)
        self.drugs = _Contrast(self.manifest, ('task', 'line', 'dose', 'plate'), 'parent_group', device)
        contexts = self.drugs.contexts
        self.drug_contexts = contexts.ids.argsort(stable=True).split(contexts.counts.tolist())
        self.lines = _Contrast(self.manifest, ('task', 'parent_group', 'dose'), 'line', device, across_plates=True)
        dose_keys = ('task', 'line', 'parent_group', 'drug')
        self.doses = _GroupMean(self.manifest, (*dose_keys, 'dose'), device)
        dose_rows = self.doses.keys.assign(row=np.arange(len(self.doses.keys)))
        axis = dose_rows.pivot(index=list(dose_keys), columns='dose', values='row').reindex(columns=DOSES)
        self.dose_keys = axis.index.to_frame(index=False)
        valid = axis.notna().all(axis=1).to_numpy()
        self.valid_doses = torch.as_tensor(valid, device=device)
        self.triplets = torch.as_tensor(axis.to_numpy()[valid].astype(np.int64), device=device)
        log_baseline = _tensor_file(directory / 'mean_effect_baseline.npy', device).log1p_()
        self.baseline_deg = self._deg_error(self._deg_effect(log_baseline))
        self.baseline_population = log_baseline.sub_(self.log_real).abs_().mean(dim=-1)
        del log_baseline
        real_effect = self.log_real - self.log_dmso[self.rows.gene_pools]
        self.dose_baseline = self._dose_error(real_effect)
        self.real_lines = self.lines.center(real_effect)
        del real_effect
        self.real_drugs = self.drugs.center(self.real, log_mean=True)
        del self.real, self.dmso

    def _deg_effect(self, log_pred):
        return log_pred.gather(1, self.deg) - self.deg_log_dmso

    def _deg_error(self, pred_effect):
        error = (pred_effect - self.real_deg_effect).square().masked_fill_(~self.deg_mask, 0)
        return (error.sum(dim=-1) / self.deg_counts).sqrt()

    def _deg_sign_accuracy(self, pred_effect):
        credits = torch.where(pred_effect.abs() <= VARIANCE_FLOOR, 0.5,
                              (pred_effect * self.real_deg_effect > 0).to(pred_effect.dtype))
        return credits.masked_fill_(~self.deg_sign_mask, 0).sum(dim=-1) / self.deg_sign_mask.sum(dim=-1)

    def _dose_error(self, effect_error):
        errors = self.doses(effect_error)
        result = errors.new_full((len(self.dose_keys),), torch.nan)
        lo, mid, hi = self.triplets.T
        result[self.valid_doses] = 0.5 * ((errors[mid] - errors[lo]).square().mean(dim=-1).sqrt()
                                          + (errors[hi] - errors[mid]).square().mean(dim=-1).sqrt())
        return result

    def tables(self, pred):
        pred = pred.to(torch.float64)
        log_pred = torch.log1p(pred)
        log_diff = log_pred - self.log_real
        dose = self._dose_error(log_diff)
        population = log_diff.abs_().mean(dim=-1)
        del log_diff
        deg_effect = self._deg_effect(log_pred)
        deg = self._deg_error(deg_effect)
        signs = self._deg_sign_accuracy(deg_effect)
        log_pred.sub_(self.log_dmso[self.rows.gene_pools])
        line_corr = _pearson_rows(self.lines.center(log_pred), self.real_lines, self.lines.eligible)
        del log_pred
        drug_profiles = self.drugs.center(pred, log_mean=True)
        drug_corr = _pearson_rows(drug_profiles, self.real_drugs, self.drugs.eligible)
        drug_pds = _drug_pds_rows(drug_profiles, self.real_drugs, self.drug_contexts)
        keys = self.manifest[[*CONDITION_KEYS, 'cond_id']]
        drug_keys = self.drugs.objects.keys
        return dict(population_log1p_mae=_metric_table(keys, population, self.baseline_population),
                    deg_log1p_rmse=_metric_table(keys, deg, self.baseline_deg),
                    deg_sign_acc=_metric_table(keys, signs),
                    dose_delta_log1p_rmse=_metric_table(self.dose_keys, dose, self.dose_baseline),
                    drug_spec_pearson=_metric_table(drug_keys, drug_corr),
                    line_spec_pearson=_metric_table(self.lines.objects.keys, line_corr),
                    drug_pds=_metric_table(drug_keys, drug_pds))

    def score(self, model, batch_size):
        return self.score_details(model, batch_size)[0]

    @torch.inference_mode()
    def score_details(self, model, batch_size):
        """Return the overall score and each task's weighted population score."""
        model.eval()
        pred = torch.empty_like(self.log_real, dtype=torch.float32)
        for start in range(0, len(pred), batch_size):
            span = slice(start, start + batch_size)
            with _autocast(self.rows.data.device):
                pred[span] = model(**self.rows.batch(span))['pred_cp10k']
        tables = self.tables(pred)
        weighted, weights = 0.0, 0.0
        task_scores = {}
        for task in TASKS:
            task_sum, task_weight = 0.0, 0.0
            for name in POP_METRICS:
                metric = _seed_metric(tables[name], task, name)
                if metric['model_value'] is None:
                    continue
                score = metric_to_score(name, metric['model_value'], metric['baseline_value'])
                task_sum += METRIC_WEIGHTS[name][task] * score
                task_weight += METRIC_WEIGHTS[name][task]
            task_score = task_sum / task_weight if task_weight else None
            task_scores[task] = task_score
            if task_score is not None:
                weighted += TASK_WEIGHTS[task] * task_score
                weights += TASK_WEIGHTS[task]
        return (weighted / weights if weights else None), task_scores


def _training_conditions(directory):
    cohort = directory / 'cohort'
    conditions = pd.read_parquet(cohort / 'conditions.parquet', filters=[('role', '==', 'train')])
    conditions = conditions.sort_values('cond_id', ignore_index=True)
    pools = pd.read_parquet(cohort / 'dmso_pools.parquet', filters=[('ls', '==', 'train')]).set_index('dmso_pool_id')
    paired = pools.reindex(conditions.dmso_pool_id)
    if (conditions.empty or not conditions.cond_id.is_unique or not paired.ls.eq('train').all()
            or not np.array_equal(paired[['line', 'plate']].to_numpy(), conditions[['line', 'plate']].to_numpy())):
        raise ValueError('Expected training conditions with matched train DMSO pools')
    return conditions


def _latent_targets(directory, ids, device):
    with np.load(directory / 'summaries/latent_summaries.npz') as cache:
        rows = pd.Index(cache['train_cond_ids']).get_indexer(ids)
        if (rows < 0).any():
            raise ValueError('Training condition missing from latent summaries')
        return torch.as_tensor(cache['train_z_mean'][rows], device=device)


def _learning_rate(step, total, warmup, lr):
    if step <= warmup:
        return lr * step / warmup
    progress = (step - warmup - 1) / max(1, total - warmup)
    return lr * 0.5 * (1 + math.cos(math.pi * progress))


def _parent_lopo_mask(conditions, rng, probability):
    parents, unique = pd.factorize(conditions.parent_group, sort=False)
    return (rng.random(len(unique)) < probability)[parents]


def _interpolate_rows(values, i, j, lam, *, log_space=False):
    weight = lam.to(values)
    if values.ndim > 1:
        weight = weight[:, None]
    first, second = values[i], values[j]
    if log_space:
        mixed = torch.lerp(second.log1p(), first.log1p(), weight).expm1()
        mixed = 10000 * (mixed / mixed.sum(dim=-1, keepdim=True).clamp_min(1e-12))
    else:
        mixed = torch.lerp(second, first, weight)
    result = values.clone()
    result[i] = mixed
    return result


def _drug_mixup(features, true, dz, conditions, rng, probability, *, return_mask=False):
    groups = conditions.groupby(['line', 'plate', 'dose'], sort=False).indices
    mixed, partners = [], []
    for group in groups.values():
        if len(group) >= 2 and rng.random() < probability:
            mixed.extend(group)
            offset = rng.integers(1, len(group), size=len(group))
            partners.extend(group[(np.arange(len(group)) + offset) % len(group)])
    if mixed:
        i, j = torch.as_tensor([mixed, partners], device=true.device)
        lam = true.new_tensor(rng.beta(0.4, 0.4, size=len(i)))
        features['drug_feats'] = {name: _interpolate_rows(value, i, j, lam)
                                  for name, value in features['drug_feats'].items()}
        for key in ('prior_gene', 'prior_z', 'prior_sim'):
            if key in features:
                features[key] = _interpolate_rows(features[key], i, j, lam)
        true = _interpolate_rows(true, i, j, lam, log_space=True)
        dz = _interpolate_rows(dz, i, j, lam)
    if return_mask:
        mask = np.zeros(len(conditions), dtype=bool)
        mask[mixed] = True
        return true, dz, mask
    return true, dz


def _cell_mixup(features, true, dz, conditions, rng, probability, exclude_rows=None):
    excluded = np.zeros(len(conditions), dtype=bool)
    if exclude_rows is not None:
        excluded[np.asarray(exclude_rows)] = True
    groups = conditions.groupby(['parent_group', 'drug', 'dose'], sort=False).indices
    lines = conditions.line.to_numpy()
    mixed, partners = [], []
    for group in groups.values():
        group = group[~excluded[group]]
        if len(set(lines[group])) >= 2 and rng.random() < probability:
            mixed.extend(group)
            partners.extend(rng.choice(group[lines[group] != lines[row]]) for row in group)
    if not mixed:
        return true, dz
    i, j = torch.as_tensor([mixed, partners], device=true.device)
    lam = true.new_tensor(rng.beta(0.4, 0.4, size=len(i)))
    for key in ('dmso_z_mean', 'dmso_z_std', 'dmso_z_iqr', 'dmso_z_skew', 'dmso_pca64', 'dmso_cp10k'):
        if key in features:
            features[key] = _interpolate_rows(features[key], i, j, lam, log_space=key == 'dmso_cp10k')
    return _interpolate_rows(true, i, j, lam, log_space=True), _interpolate_rows(dz, i, j, lam)


def train(root=DEFAULT_ROOT, *, out_dir=None, views=DEFAULT_VIEWS, device='cuda', epochs=40,
          max_steps=None, batch_size=None, n_contexts=8, n_drugs=8, val_batch_size=256,
          lr=3e-4, weight_decay=1e-2, warmup_steps=100, grad_clip=1.0, loss_weights=None,
          seed=42, model_config=None, eval_official=False, require_val=False, vae_ckpt=None, vae_dir=None, vae=None,
          normalize_drug_views=None, drug_only_rank=None, interaction_dropout=None,
          drug_weight_decay=None, drug_mixup_prob=0.0, model_type='route_a', kernel_prior=None, p_lopo=0.5,
          basal_gating=None, basal_cell_dim=128, deg_weight_scale=0.0, cell_mixup_prob=0.0,
          cell_weight_decay=None, ema_decay=0.0, lambda_drug_pds=None):
    """Fit the population anchor and select a checkpoint by validation means."""
    root = Path(root)
    directory = root / GEN_DIR
    if model_type == 'route_a':
        model_class = StructuredPopResponseNet
    elif model_type == 'route_b':
        from .ablations.route_b_pop import KernelHybridPopNet

        model_class = KernelHybridPopNet
    elif model_type == 'route_c':
        from .ablations.route_c_pop import UnifiedCellDriftingPopNet

        model_class = UnifiedCellDriftingPopNet
    else:
        raise ValueError(f'Unknown population model type {model_type!r}')
    if not all(0 <= p <= 1 for p in (p_lopo, drug_mixup_prob, cell_mixup_prob)):
        raise ValueError('LOPO and mixup probabilities must be between 0 and 1')
    if not 0 <= ema_decay <= 1:
        raise ValueError('EMA decay must be between 0 and 1')
    route_b = model_type == 'route_b'
    route_c = model_type == 'route_c'
    run = 'Simplified_PopAnchor' if model_type == 'route_a' else ('CellDrifting_Route' + model_type[-1].upper())
    out_dir = Path(out_dir) if out_dir is not None else root / 'Runs' / run / 'pop'
    if min(epochs, n_contexts, n_drugs, val_batch_size) < 1 or (
            max_steps is not None and max_steps < 1) or (batch_size is not None and batch_size < 1):
        raise ValueError('Epoch, step and batch sizes must be positive')
    device = torch.device(device)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    conditions = _training_conditions(directory)
    prior_path = None
    if route_b:
        prior_path = Path(kernel_prior) if kernel_prior is not None else directory / 'summaries/drug_kernel_prior.npz'
        prior_path = prior_path.resolve()
    elif route_c and kernel_prior is not None:
        prior_path = Path(kernel_prior).resolve()
    overrides = dict(model_config or {})
    options = dict(normalize_drug_views=(not route_b) if normalize_drug_views is None else normalize_drug_views,
                   interaction_dropout=(0.35 if not route_b else 0.0) if interaction_dropout is None
                   else interaction_dropout)
    if not route_b:
        options.update(drug_only_rank=64 if drug_only_rank is None else drug_only_rank,
                       use_basal_gating=True if basal_gating is None else basal_gating)
    if route_c:
        options.update(basal_cell_dim=basal_cell_dim, use_cell_quantiles=True)
    options.update(overrides)
    inputs = _PopulationInputs(directory, views, device, kernel_prior_path=prior_path,
                               include_quantiles=route_c and options['use_cell_quantiles'],
                               include_basal_in_latent=route_c and options['basal_cell_dim'] > 0)
    rows = inputs.bind(conditions)
    true_z = _latent_targets(directory, conditions.cond_id, device)
    targets = np.load(directory / 'summaries/train_pert_means.npy', mmap_mode='r')
    if len(targets) != len(conditions):
        raise ValueError('Gene mean rows must follow the sorted training condition axis')
    config = dict(view_dims=inputs.view_dims, n_genes=targets.shape[1], latent_dim=true_z.shape[1],
                  pca_dim=inputs.pool['dmso_pca64'].shape[1])
    if route_b or route_c:
        config['kernel_prior_path'] = prior_path
    model = model_class(**(options | config)).to(device)
    params = model.parameters()
    if drug_weight_decay is not None or cell_weight_decay is not None:
        drug_params, cell_params, other_params = [], [], []
        for name, param in model.named_parameters():
            if 'drug' in name:
                drug_params.append(param)
            elif cell_weight_decay is not None and name.startswith(
                    ('cell_encoder.', 'basal_cell_norm.', 'basal_cell_proj.')):
                cell_params.append(param)
            else:
                other_params.append(param)
        params = [dict(params=drug_params, weight_decay=weight_decay if drug_weight_decay is None
                       else drug_weight_decay)]
        if cell_weight_decay is not None:
            params.append(dict(params=cell_params, weight_decay=cell_weight_decay))
        params.append(dict(params=other_params, weight_decay=weight_decay))
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    ema = _ModelEMA(model, ema_decay) if ema_decay > 0 else None
    weights = DEFAULT_LOSS_WEIGHTS | (loss_weights or {})
    if lambda_drug_pds is not None:
        weights['drug_pds'] = lambda_drug_pds
    sampler = TripletBatchSampler(conditions, n_contexts, n_drugs, batch_size)
    total = min(epochs * len(sampler), max_steps) if max_steps is not None else epochs * len(sampler)
    warmup = min(warmup_steps, total // 5)
    ref = directory / 'eval_reference/validation'
    validation = FastPopulationValidation(ref, inputs) if (ref / REFERENCE_COMPLETE).is_file() else None
    if (eval_official or require_val) and validation is None:
        raise FileNotFoundError(ref / REFERENCE_COMPLETE)

    out_dir.mkdir(parents=True, exist_ok=True)
    history, best, step = [], -math.inf, 0
    for epoch in range(1, math.ceil(total / len(sampler)) + 1):
        model.train()
        epoch_losses = []
        anchors = rng.permutation(len(conditions))
        seen = np.zeros(len(conditions), dtype=bool)
        cursor = 0
        for _ in range(min(len(sampler), total - step)):
            while cursor < len(anchors) and seen[anchors[cursor]]:
                cursor += 1
            anchor = anchors[cursor] if cursor < len(anchors) else rng.integers(len(conditions))
            batch = sampler.sample(rng, anchor)
            seen[batch] = True
            idx = torch.as_tensor(batch, device=device)
            true = torch.as_tensor(targets[batch], dtype=torch.float32, device=device)
            batch_conditions = conditions.iloc[batch]
            lopo_mask = _parent_lopo_mask(batch_conditions, rng, p_lopo) if inputs.has_kernel_prior else None
            features = rows.batch(idx, lopo_mask=lopo_mask)
            dz = true_z[idx] - rows.pert_baseline(idx)
            mixed = None
            if drug_mixup_prob > 0:
                true, dz, mixed = _drug_mixup(features, true, dz, batch_conditions, rng,
                                             drug_mixup_prob, return_mask=True)
            if cell_mixup_prob > 0:
                true, dz = _cell_mixup(features, true, dz, batch_conditions, rng, cell_mixup_prob, mixed)
            step += 1
            rate = _learning_rate(step, total, warmup, lr)
            for group in optimizer.param_groups:
                group['lr'] = rate
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device):
                pred = model(**features)
            losses = population_losses(pred, true, features['dmso_cp10k'], dz, batch_conditions, deg_weight_scale,
                                       compute_drug_pds=bool(weights['drug_pds']))
            loss = sum(weights[name] * value for name, value in losses.items())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
            optimizer.step()
            if ema is not None:
                ema.update(model, step)
            epoch_losses.append(torch.stack([loss.detach(), *(value.detach() for value in losses.values())]))
        means = torch.stack(epoch_losses).mean(dim=0).tolist()
        raw_score, task_scores = (validation.score_details(model, val_batch_size) if validation
                                  else (None, dict.fromkeys(TASKS)))
        ema_score = None
        if validation is not None and ema is not None:
            ema_score, ema_tasks = validation.score_details(ema.model, val_batch_size)
        used_ema = ema_score is not None and (raw_score is None or ema_score > raw_score)
        fast_score, task_scores = (ema_score, ema_tasks) if used_ema else (raw_score, task_scores)
        record = dict(epoch=epoch, step=step, loss=means[0], fast_val_score=fast_score,
                      task_scores=task_scores, losses=dict(zip(losses, means[1:])),
                      used_ema=used_ema, raw_val_score=raw_score, ema_val_score=ema_score)
        history.append(record)
        state = dict(model=model.state_dict(), config=model.config, model_type=model_type,
                     epoch=epoch, fast_val_score=fast_score,
                     selection_metric='fast_val_score' if fast_score is not None else 'neg_train_loss')
        selection = -means[0] if fast_score is None else fast_score
        if selection > best:
            best = selection
            best_model = ema.shadow if used_ema else state['model']
            _save_checkpoint(out_dir / 'best.pt', dict(state, model=best_model, used_ema=used_ema))
        if ema is not None:
            state['ema_model'] = ema.shadow
        _save_checkpoint(out_dir / 'latest.pt', state)
        write_json(out_dir / 'history.json', history)
        task_text = ' '.join(f"{short}={value:.3f}" if value is not None else f"{short}=n/a"
                             for short, value in zip(('nd', 'nl', 'co', 'dn'), task_scores.values()))
        print(f"Population epoch {epoch}, step {step}, loss {means[0]:.5g}, validation {fast_score} {task_text}",
              flush=True)

    if eval_official:
        from .infer import run_official

        del state, optimizer, model, validation
        run_official(root=root, pop_ckpt=out_dir / 'best.pt', device=device,
                     vae_ckpt=vae_ckpt, vae_dir=vae_dir, vae=vae, readout_mode='poisson_ipf',
                     out=out_dir / 'official_val_score.json')
    return history


def main(argv=None, *, vae=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--views', nargs='+', default=DEFAULT_VIEWS,
                        help='Drug feature views (default: pure RDKit ecfp4_count)')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--n-contexts', type=int, default=8)
    parser.add_argument('--n-drugs', type=int, default=8)
    parser.add_argument('--val-batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-2)
    parser.add_argument('--normalize-drug-views', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--drug-only-rank', type=int)
    parser.add_argument('--interaction-dropout', type=float)
    parser.add_argument('--drug-weight-decay', type=float)
    parser.add_argument('--drug-mixup-prob', type=float, default=0.0)
    parser.add_argument('--cell-weight-decay', type=float)
    parser.add_argument('--cell-mixup-prob', type=float, default=0.0)
    parser.add_argument('--basal-gating', action=argparse.BooleanOptionalAction, default=None,
                        help='Enable 3-scalar AsymmetricBasalGate (default: enabled for simplified route_a)')
    parser.add_argument('--basal-cell-dim', type=int, default=128)
    parser.add_argument('--deg-weight-scale', type=float, default=0.0)
    parser.add_argument('--ema-decay', type=float, default=0.0)
    parser.add_argument('--model-type', choices=('route_a', 'route_b', 'route_c'), default='route_a',
                        help='Core default: route_a; ablated/legacy variants: route_b, route_c')
    parser.add_argument('--kernel-prior', type=Path,
                        help='[ABLATED/LEGACY] Optional molecular kernel prior (.npz) for route_b/route_c')
    parser.add_argument('--p-lopo', type=float, default=0.5)
    parser.add_argument('--warmup-steps', type=int, default=100)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=42)
    for name, weight in DEFAULT_LOSS_WEIGHTS.items():
        parser.add_argument('--lambda-' + name.replace('_', '-'), type=float, default=weight)
    parser.add_argument('--eval-official', action='store_true')
    parser.add_argument('--require-val', action='store_true',
                        help='Require validation reference before training so best.pt never falls back to train loss')
    parser.add_argument('--vae-ckpt', type=Path)
    parser.add_argument('--vae-dir', type=Path)
    opts = vars(parser.parse_args(argv))
    weights = {name: opts.pop('lambda_' + name) for name in DEFAULT_LOSS_WEIGHTS}
    return train(**opts, loss_weights=weights, vae=vae)


if __name__ == '__main__':
    main()
