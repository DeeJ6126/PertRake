"""Stream calibrated single-cell perturbation predictions into the Full Tahoe evaluator.

Default active pipeline (frozen simplified architecture — zero Stage 2 transport):
  Pathway-VAE DMSO decoding -> Basal-Gated Population Anchor -> Calibrated Poisson-IPF readout.

Optional ``--drifting-ckpt`` lazy-loads the ablated Stage 2 ``AnchoredDriftingNet``
from ``celldrifting.model.ablations.drifting_net`` solely for Fig. 4 ablation
reproducibility and legacy v1 evaluation.
"""

import argparse
import json
import math
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .. import DEFAULT_ROOT, GEN_DIR, write_json
from ..data.build_train_summaries import DMSO_LIBRARY_FILE
from ..data.latent_store import STORE_NAME, LatentStore
from ..evaluation.evaluate import evaluate_predictions
from ..evaluation.protocol import N_PRED_CELLS, SPLIT_ROLES
from . import _autocast, ipf_balance, load_frozen_vae
from .pop_head import _PopulationInputs, _load_population, population_input_kwargs

CONTROL_CELLS = 64
READOUT_MODES = ('smooth_ipf', 'poisson', 'poisson_ipf', 'nb', 'nb_ipf')


def _validate_readout_mode(mode):
    if mode not in READOUT_MODES:
        raise ValueError(f'Unknown readout mode {mode!r}; expected one of {READOUT_MODES}')


def _dmso_libraries(path, pool_index, pool_ids, allowed):
    index = pool_index.sort_index()
    with np.load(path) as archive:
        ids, splits, indptr, sizes = (archive[key] for key in
                                     ('dmso_pool_ids', 'pool_splits', 'indptr', 'library_sizes'))
    if (ids.dtype != np.int64 or not np.array_equal(ids, index.index.to_numpy())
            or splits.dtype.kind != 'U' or not np.array_equal(splits, index.ls.to_numpy())):
        raise ValueError('DMSO library cache pool IDs or splits differ from dmso_index')
    if (indptr.dtype != np.int64 or indptr.shape != (len(ids) + 1,) or indptr[0] != 0
            or not np.array_equal(np.diff(indptr), index.dmso_n.to_numpy())
            or sizes.dtype != np.float32 or sizes.shape != (indptr[-1],)):
        raise ValueError('DMSO library cache offsets differ from dmso_index')
    libraries = {}
    for i in index.index.get_indexer(np.unique(pool_ids)):
        pool_id = int(ids[i])
        values = sizes[indptr[i]:indptr[i + 1]]
        if splits[i] not in allowed:
            raise ValueError(f'DMSO library pool {pool_id} lies outside the requested split')
        if not len(values) or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f'DMSO library pool {pool_id} needs finite positive sizes')
        libraries[pool_id] = values
    return libraries


def _sample_cells(values, size, rng):
    idx = rng.choice(len(values), size, replace=len(values) < size)
    return np.asarray(values[idx], dtype=np.float32)


def _pert_standardization(store):
    with np.load(store.directory / 'train_latent_stats.npz') as archive:
        return tuple(np.asarray(archive[name], dtype=np.float32) for name in ('pert_mean', 'pert_std'))


def _load_standardized_slices(slices, size, rng, mean, std):
    """Gather rows from each memmapped slice before using pert-train moments."""
    sampled = np.stack([_sample_cells(values, size, rng) for values in slices])
    return (sampled - mean) / std


def _evaluation_vae(root, device, *, vae=None, vae_ckpt=None, vae_dir=None):
    from ..data.encode import VAE_DIR

    source = vae if vae is not None else (vae_ckpt or root)
    return load_frozen_vae(source, vae_dir or root / VAE_DIR, device)


def _load_drifting(path, device):
    from .ablations.drifting_net import AnchoredDriftingNet

    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = AnchoredDriftingNet(**checkpoint['config']).to(device)
    model.load_state_dict(checkpoint['model'])
    return model.eval().requires_grad_(False)


def _population_members(models, weights):
    if not models:
        raise ValueError('Supply at least one population checkpoint')
    dims = ('n_genes', 'latent_dim')
    if any(any(model.config[key] != models[0].config[key] for key in dims) for model in models[1:]):
        raise ValueError('Population ensemble members must have matching gene and latent dimensions')
    weights = np.ones(len(models)) if weights is None else np.asarray(weights, dtype=np.float64)
    if weights.shape != (len(models),) or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('Supply one finite positive weight per population ensemble member')
    weights = weights / weights.max()
    return list(zip(models, (weights / weights.sum()).tolist()))


def _load_population_ensemble(pop_ckpt, device, weights=None):
    paths = (pop_ckpt,) if isinstance(pop_ckpt, (str, Path)) else pop_ckpt
    return _population_members([_load_population(path, device) for path in paths], weights)


class CellDriftingPredictor:
    """Callable over evaluator condition IDs with batch-independent seeded draws."""

    def __init__(self, directory, manifest, population, vae, *, device, split='validation',
                 drifting=None, calibrate_mean=True, decode_batch_size=256, population_batch_size=256,
                 readout_mode='poisson_ipf'):
        _validate_readout_mode(readout_mode)
        if split not in SPLIT_ROLES:
            raise ValueError(f'Unknown evaluation split {split!r}')
        self.device = torch.device(device)
        self.store = LatentStore(directory / STORE_NAME)
        self.vae, self.drifting = vae.eval(), drifting
        if drifting is None and not calibrate_mean:
            raise ValueError('Disabling mean calibration (--no-calibrate-mean / --raw-decode) requires a Stage 2 drifting checkpoint')
        self.calibrate = bool(calibrate_mean)
        self.readout_mode = readout_mode
        self.negative_binomial = readout_mode in ('nb', 'nb_ipf')
        self.decode_batch_size = decode_batch_size
        if isinstance(population, (list, tuple)):
            models, weights = zip(*population) if population else ([], [])
            population = _population_members(models, weights)
        else:
            population = [(population, 1.0)]
        self.n_genes, self.latent_dim = (population[0][0].config[k] for k in ('n_genes', 'latent_dim'))
        self.ids = pd.Index(manifest.cond_id)
        self.pool_ids = manifest.dmso_pool_id.to_numpy()
        pool_index = self.store._index('dmso_index', 'dmso_pool_id')
        pool_splits = pool_index.ls.reindex(self.pool_ids)
        allowed = ('train', 'validation') if split == 'validation' else ('train', 'validation', 'test')
        if not pool_splits.isin(allowed).all():
            raise ValueError(f'Manifest contains a DMSO pool outside split {split!r}')
        if self.readout_mode != 'smooth_ipf':
            self.dmso_libraries = _dmso_libraries(directory / 'summaries' / DMSO_LIBRARY_FILE,
                                                  pool_index, self.pool_ids, allowed)
        self.theta = None
        if self.negative_binomial and getattr(self.vae, 'log_theta', None) is not None:
            with torch.no_grad():
                theta = self.vae.log_theta.float().clamp(-12, 12).exp()
                self.theta = self._checked_theta(theta, 1).reshape(1, 1, self.n_genes)
        members = [(model.eval(), weight,
                    _PopulationInputs(directory, device=self.device, **population_input_kwargs(model)).bind(manifest))
                   for model, weight in population]
        self.inputs = members[0][2]
        if drifting is not None:
            self.drift_inputs = _PopulationInputs(directory, drifting.config['view_dims'], self.device).bind(manifest)
            self.pert_mean, self.pert_std = _pert_standardization(self.store)
            self.mean = torch.as_tensor(self.pert_mean, device=self.device)
            self.std = torch.as_tensor(self.pert_std, device=self.device)
        self.seed = None
        # Keep one seed of decoded pool shapes on the host.
        self.pool_cache = OrderedDict()
        self.pool_dispersion = {}
        self.pool_cache_size = 512
        self.targets, self.anchors = self._population_predictions(members, population_batch_size)

    @torch.inference_mode()
    def _population_predictions(self, members, batch_size):
        targets = torch.zeros((len(self.ids), self.n_genes), dtype=torch.float32) if self.calibrate else None
        anchors = (torch.zeros((len(self.ids), self.latent_dim), dtype=torch.float32, device=self.device)
                   if self.drifting is not None else None)
        for start in range(0, len(self.ids), batch_size):
            span = slice(start, start + batch_size)
            with _autocast(self.device):
                for model, weight, rows in members:
                    if self.calibrate:
                        if anchors is None and hasattr(model, 'predict_mean'):
                            pred_cp10k = model.predict_mean(**rows.batch(span))
                            targets[span] += weight * (pred_cp10k.float().cpu() / 10000)
                        else:
                            out = model(**rows.batch(span))
                            targets[span] += weight * (out['pred_cp10k'].float().cpu() / 10000)
                            if anchors is not None:
                                anchors[span] += weight * out['delta_z'].float()
                    else:
                        dz = model.predict_latent(**rows.batch(span, latent_only=True))
                        if anchors is not None:
                            anchors[span] += weight * dz.float()
            if anchors is not None:
                anchors[span] += self.inputs.pert_baseline(span)
        return targets, anchors

    def _checked_theta(self, theta, n_cells):
        if theta is None:
            raise ValueError('Negative-Binomial readout requires vae.log_theta or dispersion from vae.decode')
        values = torch.as_tensor(theta, dtype=torch.float32, device=self.device)
        if values.shape == (self.n_genes,):
            values = values.unsqueeze(0)
        if values.shape not in ((1, self.n_genes), (n_cells, self.n_genes)):
            raise ValueError(f'Expected Negative-Binomial dispersion per gene or cell, got {tuple(values.shape)}')
        if not torch.isfinite(values).all():
            raise ValueError('Negative-Binomial dispersion must be finite')
        return values.clamp(min=1e-6, max=math.exp(12))

    def _decode(self, latent):
        proportions = latent.new_empty((len(latent), self.n_genes), dtype=torch.float32)
        theta = torch.empty_like(proportions) if self.negative_binomial and self.theta is None else None
        with torch.autocast(self.device.type, enabled=False):
            for start in range(0, len(latent), self.decode_batch_size):
                span = slice(start, start + self.decode_batch_size)
                decoded = self.vae.decode(latent[span].float())
                if isinstance(decoded, torch.Tensor):
                    probs, dispersion = decoded, None
                else:
                    probs, dispersion = decoded[0], decoded[1] if len(decoded) > 1 else None
                proportions[span] = probs
                if theta is not None:
                    theta[span] = self._checked_theta(dispersion, len(probs))
        return proportions, theta

    def _decode_dmso(self, pool_id):
        rng = np.random.default_rng([self.seed, pool_id])
        sample = _sample_cells(self.store.read_dmso_pool(pool_id), N_PRED_CELLS, rng)
        q, theta = self._decode(torch.as_tensor(sample, device=self.device))
        if theta is not None:
            self.pool_dispersion[pool_id] = theta.cpu()
        return q.cpu()

    def _draw_controls(self, pool_id):
        rng = np.random.default_rng([self.seed, pool_id])
        sample = _load_standardized_slices([self.store.read_dmso_pool(pool_id)], CONTROL_CELLS, rng,
                                           self.pert_mean, self.pert_std)
        return torch.as_tensor(sample[0], device=self.device)

    def _pool(self, pool_id):
        if pool_id in self.pool_cache:
            self.pool_cache.move_to_end(pool_id)
        else:
            load = self._decode_dmso if self.drifting is None else self._draw_controls
            self.pool_cache[pool_id] = load(pool_id)
            if len(self.pool_cache) > self.pool_cache_size:
                evicted, _ = self.pool_cache.popitem(last=False)
                self.pool_dispersion.pop(evicted, None)
        return self.pool_cache[pool_id]

    def _proportions(self, rows, cond_ids, pools):
        if self.drifting is None:
            unique = dict.fromkeys(pools)
            cached_q, cached_theta = zip(*((self._pool(pool), self.pool_dispersion.get(pool)) for pool in unique))
            q = torch.stack(cached_q).to(self.device)
            theta = torch.stack(cached_theta).to(self.device) if cached_theta[0] is not None else None
            if len(unique) != len(pools):
                positions = {pool: i for i, pool in enumerate(unique)}
                gather = torch.tensor([positions[pool] for pool in pools], device=self.device)
                q = q[gather]
                if theta is not None:
                    theta = theta[gather]
            return q, theta
        idx = torch.as_tensor(rows, device=self.device)
        drugs, dose = self.drift_inputs.drugs_at(idx), self.drift_inputs.dose[idx]
        controls = torch.stack([self._pool(pool) for pool in pools])
        noise = np.stack([np.random.default_rng([self.seed, int(cond_id)]).standard_normal(
            (N_PRED_CELLS, self.latent_dim), dtype=np.float32) for cond_id in cond_ids])
        x0 = torch.as_tensor(noise, device=self.device)
        source_mode = getattr(self.drifting, 'source_mode', 'noise')
        jitter_std = getattr(self.drifting, 'jitter_std', 0.02)
        if source_mode == 'dmso_transport':
            centered = []
            for cond_id, pool_id in zip(cond_ids, pools):
                rng = np.random.default_rng([self.seed, int(cond_id), 29])
                sample = _sample_cells(self.store.read_dmso_pool(pool_id), N_PRED_CELLS, rng)
                sample = (sample - self.pert_mean) / self.pert_std
                centered.append(sample - sample.mean(axis=0, keepdims=True))
            x0 = torch.as_tensor(np.stack(centered), device=self.device) + self.anchors[idx, None] + jitter_std * x0
        with _autocast(self.device):
            z = self.drifting(x0, controls, drugs, dose, self.anchors[idx])
        q, theta = self._decode(z.flatten(0, 1) * self.std + self.mean)
        shape = len(rows), N_PRED_CELLS, self.n_genes
        return q.reshape(shape), theta.reshape(shape) if theta is not None else None

    def _sample_readout(self, q, theta, target, cond_id, pool_id):
        if target is not None:
            q = ipf_balance(q, target)
        rng = np.random.default_rng([self.seed, cond_id, 17])
        sizes = rng.choice(self.dmso_libraries[pool_id], N_PRED_CELLS, replace=True)
        mu = (q * torch.as_tensor(sizes, device=self.device)[:, None]).clamp_min_(0)
        seed = (self.seed * 1000003 + cond_id) & 0x7FFFFFFFFFFFFFFF
        generator = torch.Generator(device=self.device).manual_seed(seed)
        rate = mu
        if self.negative_binomial:
            if self.theta is not None:
                theta = self.theta[0]
            gamma = torch._standard_gamma(theta.expand_as(mu), generator=generator)
            rate = (mu / theta) * gamma
        counts = torch.poisson(rate.clamp_min_(0), generator=generator)
        row_sum = counts.sum(dim=-1, keepdim=True)
        q = torch.where(row_sum > 0, counts / row_sum.clamp_min(1e-12), q)
        return ipf_balance(q, target) if target is not None and self.readout_mode.endswith('_ipf') else q

    @torch.inference_mode()
    def __call__(self, seed, cond_ids):
        if self.seed != seed:
            self.seed = int(seed)
            self.pool_cache.clear()
            self.pool_dispersion.clear()
        rows = self.ids.get_indexer(cond_ids)
        if np.any(rows < 0):
            raise ValueError('Requested condition is absent from the public manifest')
        pools = [int(pool) for pool in self.pool_ids[rows]]
        targets = self.targets[rows].to(self.device) if self.calibrate else None
        if self.readout_mode == 'smooth_ipf':
            q, _ = self._proportions(rows, cond_ids, pools)
            if targets is not None:
                q = ipf_balance(q, targets)
        else:
            theta = None
            if self.drifting is None:
                q, theta = self._proportions(rows, cond_ids, pools)
            else:
                q = torch.empty((len(rows), N_PRED_CELLS, self.n_genes), device=self.device, dtype=torch.float32)
            for i, (cond_id, pool_id) in enumerate(zip(cond_ids, pools)):
                target = targets[i] if targets is not None else None
                if self.drifting is None:
                    probs, dispersion = q[i], theta[i] if theta is not None else None
                else:
                    # Keep Drifting and decoder kernel shapes fixed before count sampling.
                    span = slice(i, i + 1)
                    cloud, dispersion = self._proportions(rows[span], cond_ids[span], pools[span])
                    probs = cloud[0]
                    if dispersion is not None:
                        dispersion = dispersion[0]
                q[i] = self._sample_readout(probs, dispersion, target, int(cond_id), pool_id)
        return q.mul_(10000).cpu().numpy()


def run_official(root=DEFAULT_ROOT, *, pop_ckpt, drifting_ckpt=None, dmso_shape_only=False, split='validation',
                 batch_size=32, decode_batch_size=256, calibrate_mean=True, device='cuda', out=None,
                 raw_out=None, vae_ckpt=None, vae_dir=None, vae=None, readout_mode='poisson_ipf',
                 ensemble_weights=None):
    """Load the perturbation predictor and write its official report when requested.

    Defaults to the frozen simplified pipeline (Pathway-VAE DMSO decoding +
    Basal-Gated Population Anchor + Calibrated ``poisson_ipf`` readout) with no
    Stage 2 Drifting checkpoint required. Passing ``drifting_ckpt`` (without
    ``dmso_shape_only=True``) activates the ablated Stage 2 transport module.
    """
    if min(batch_size, decode_batch_size) < 1 or split not in SPLIT_ROLES:
        raise ValueError('Expected positive batch sizes and a supported reference split')
    _validate_readout_mode(readout_mode)
    root, device = Path(root), torch.device(device)
    directory = root / GEN_DIR
    ref = directory / 'eval_reference' / split
    manifest = pd.read_parquet(ref / 'public_manifest.parquet').sort_values('local_idx')
    population = _load_population_ensemble(pop_ckpt, device, ensemble_weights)
    drifting = None if (dmso_shape_only or drifting_ckpt is None) else _load_drifting(drifting_ckpt, device)
    vae = _evaluation_vae(root, device, vae=vae, vae_ckpt=vae_ckpt, vae_dir=vae_dir)
    predictor = CellDriftingPredictor(directory, manifest, population, vae, device=device, split=split,
                                      drifting=drifting, calibrate_mean=calibrate_mean,
                                      decode_batch_size=decode_batch_size, readout_mode=readout_mode)
    del population
    report = evaluate_predictions(ref, predictor, scale='cp10k', batch_size=batch_size, raw_out=raw_out)
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_json(out, report)
    return report


def main(argv=None, *, vae=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--split', choices=SPLIT_ROLES, default='validation')
    parser.add_argument('--pop-ckpt', nargs='+', type=Path, required=True)
    parser.add_argument('--ensemble-weights', nargs='+', type=float)
    parser.add_argument('--drifting-ckpt', type=Path,
                        help='[ABLATED/LEGACY] Optional Stage 2 Drifting checkpoint; omit for frozen simplified pipeline')
    parser.add_argument('--dmso-shape-only', action='store_true',
                        help='Explicitly disable Stage 2 Drifting (default when --drifting-ckpt is omitted)')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--decode-batch-size', type=int, default=256)
    parser.add_argument('--readout-mode', choices=READOUT_MODES, default='poisson_ipf')
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument('--calibrate-mean', action=argparse.BooleanOptionalAction, default=True)
    calibration.add_argument('--raw-decode', action='store_false', dest='calibrate_mean')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--vae-ckpt', type=Path)
    parser.add_argument('--vae-dir', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--raw-out', type=Path,
                        help='Optional Parquet path for per-condition/per-group raw metrics used by cluster bootstrap')
    args = parser.parse_args(argv)
    report = run_official(**vars(args), vae=vae)
    if args.out is None:
        print(json.dumps(report, indent=2, allow_nan=False))
    return report


PertRakePredictor = CellDriftingPredictor


if __name__ == '__main__':
    main()
