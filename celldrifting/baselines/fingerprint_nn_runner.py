"""Non-parametric Tanimoto Fingerprint Nearest-Neighbor (Fingerprint-NN) baseline.

Strictly builds perturbation deltas from `role == 'train'` precomputed summaries only
(`summaries/train_cond_ids.npy`, `summaries/train_pert_means.npy`, `summaries/dmso_gene_means.npy`)
and RDKit FCFP4 binary fingerprints (`drug_features/baseline_native_drugs.npz`).
"""

import argparse
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .. import DEFAULT_ROOT, GEN_DIR, write_json
from ..evaluation.evaluate import evaluate_predictions
from ..evaluation.protocol import N_PRED_CELLS
from .data_stream import (DMSOPoolStore, build_internal_splits, build_internal_val_cache,
                          log1p_samples_to_cp10k, open_eval_dmso_store,
                          resolve_eval_split, score_internal_cache)
from .drug_native import NATIVE_DRUG_FILE

CAP_PHYS = math.log1p(10000.0)

FINGERPRINT_NN_PRESETS = {
    'A_1nn_cp10k': dict(k=1, space='cp10k', prefer_same_line=True),
    'B_1nn_log1p': dict(k=1, space='log1p', prefer_same_line=True),
    'C_5nn_cp10k': dict(k=5, space='cp10k', prefer_same_line=True),
    'D_5nn_log1p': dict(k=5, space='log1p', prefer_same_line=True),
}


def compute_tanimoto_similarities(query_fp, cand_fps):
    """Exact binary Tanimoto similarity between `[D]` query_fp and `[M, D]` cand_fps."""
    q = (np.asarray(query_fp, dtype=np.float32) > 0.5).astype(np.float32)
    c = (np.asarray(cand_fps, dtype=np.float32) > 0.5).astype(np.float32)
    inter = c @ q
    union = c.sum(axis=1) + float(q.sum()) - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0).astype(np.float64)


class FingerprintNNPredictor:
    """Zero-leakage Tanimoto fingerprint nearest-neighbor perturbation transfer predictor."""

    def __init__(self, *, fcfp4, drug_to_idx, drug_labels, conditions_df, train_cond_ids,
                 train_pert_means, dmso_means, dmso_store, allowed_cond_ids=None,
                 k=1, space='log1p', prefer_same_line=True):
        if space not in ('cp10k', 'log1p'):
            raise ValueError(f'Unknown space {space!r}; expected cp10k or log1p')
        if int(k) < 1:
            raise ValueError(f'k must be >= 1, got {k}')
        self.fcfp4 = np.asarray(fcfp4, dtype=np.float32)
        self.drug_to_idx = dict(drug_to_idx)
        self.drug_labels = [str(x) for x in drug_labels]
        self.dmso_store = dmso_store
        self.k = int(k)
        self.space = str(space)
        self.prefer_same_line = bool(prefer_same_line)
        self.n_genes = int(dmso_means.shape[1])

        train_df = conditions_df[conditions_df.role == 'train'].copy()
        valid_train_cids = set(int(c) for c in train_df.cond_id)
        if allowed_cond_ids is None:
            keep_cids = valid_train_cids
        else:
            keep_cids = set(int(c) for c in allowed_cond_ids)
            if not keep_cids or not keep_cids.issubset(valid_train_cids):
                raise ValueError('FingerprintNNPredictor forbids non-train allowed_cond_ids')

        cid_to_row = {int(cid): i for i, cid in enumerate(train_cond_ids)}
        train_df = train_df[train_df.cond_id.isin(keep_cids)].reset_index(drop=True)
        if train_df.empty:
            raise ValueError('No eligible training conditions for FingerprintNNPredictor')

        log_dmso = np.log1p(np.asarray(dmso_means, dtype=np.float32))
        by_drug_dose_lists = defaultdict(list)
        by_drug_line_dose_lists = defaultdict(list)

        for row in train_df.itertuples(index=False):
            r_idx = cid_to_row.get(int(row.cond_id))
            if r_idx is None:
                raise KeyError(f'Training cond_id {row.cond_id} missing from train_cond_ids')
            p_cp = np.asarray(train_pert_means[r_idx], dtype=np.float32)
            d_pool = int(row.dmso_pool_id)
            if self.space == 'cp10k':
                delta = p_cp - np.asarray(dmso_means[d_pool], dtype=np.float32)
            else:
                delta = np.log1p(np.maximum(p_cp, 0.0)) - log_dmso[d_pool]
            d_i = self.drug_to_idx[str(row.drug)]
            dose_f = round(float(row.dose), 6)
            by_drug_dose_lists[(d_i, dose_f)].append(delta)
            by_drug_line_dose_lists[(d_i, str(row.line), dose_f)].append(delta)

        self.by_drug_dose = {
            key: np.mean(vals, axis=0, dtype=np.float64).astype(np.float32)
            for key, vals in by_drug_dose_lists.items()
        }
        self.by_drug_line_dose = {
            key: np.mean(vals, axis=0, dtype=np.float64).astype(np.float32)
            for key, vals in by_drug_line_dose_lists.items()
        }
        self.drugs_by_dose = defaultdict(list)
        for (d_i, dose_f) in sorted(self.by_drug_dose):
            self.drugs_by_dose[dose_f].append(d_i)
        self.all_train_drugs = sorted({d_i for (d_i, _) in self.by_drug_dose})
        self.global_mean_by_dose = {}
        for dose_f, d_list in self.drugs_by_dose.items():
            self.global_mean_by_dose[dose_f] = np.mean(
                [self.by_drug_dose[(d_i, dose_f)] for d_i in d_list], axis=0, dtype=np.float64
            ).astype(np.float32)
        self._delta_cache = {}

    def lookup_delta(self, drug_name, line_name, dose_val):
        """Compute deterministic Tanimoto-weighted delta for `(drug_name, line_name, dose_val)`."""
        q_idx = self.drug_to_idx[str(drug_name)]
        dose_f = round(float(dose_val), 6)
        cache_key = (q_idx, str(line_name), dose_f)
        cached = self._delta_cache.get(cache_key)
        if cached is not None:
            return cached

        cand_drugs = self.drugs_by_dose.get(dose_f)
        if not cand_drugs:
            available_doses = sorted(self.drugs_by_dose)
            nearest_dose = min(available_doses, key=lambda x: abs(x - dose_f))
            dose_f = nearest_dose
            cand_drugs = self.drugs_by_dose[dose_f]

        cand_arr = np.asarray(cand_drugs, dtype=np.int64)
        sims = compute_tanimoto_similarities(self.fcfp4[q_idx], self.fcfp4[cand_arr])
        # Sort by (-sim, drug_idx) for exact deterministic tie-breaking.
        order = sorted(range(len(cand_drugs)), key=lambda i: (-float(sims[i]), int(cand_drugs[i])))
        top_idx = order[:self.k]
        top_sims = [float(sims[i]) for i in top_idx]
        if self.k > 1 and any(s > 0.0 for s in top_sims):
            pos = [(cand_drugs[i], float(sims[i])) for i in top_idx if float(sims[i]) > 0.0]
            w_sum = sum(w for _, w in pos)
            nbrs = [(d_i, w / w_sum) for d_i, w in pos]
        else:
            nbrs = [(cand_drugs[order[0]], 1.0)]

        delta = np.zeros(self.n_genes, dtype=np.float64)
        for d_i, w in nbrs:
            vec = None
            if self.prefer_same_line:
                vec = self.by_drug_line_dose.get((d_i, str(line_name), dose_f))
            if vec is None:
                vec = self.by_drug_dose[(d_i, dose_f)]
            delta += w * vec.astype(np.float64)
        out = delta.astype(np.float32)
        self._delta_cache[cache_key] = out
        return out

    def predict_manifest(self, manifest, seed):
        """Generate `(len(manifest), N_PRED_CELLS, n_genes)` CP10K single-cell predictions."""
        out = np.empty((len(manifest), N_PRED_CELLS, self.n_genes), dtype=np.float32)
        for i, row in enumerate(manifest.itertuples(index=False)):
            rng = np.random.default_rng([int(seed), int(row.cond_id), 41])
            ctrl_log1p = self.dmso_store.sample_pool_dense(int(row.dmso_pool_id), N_PRED_CELLS, rng, n_genes=self.n_genes)
            delta = self.lookup_delta(row.drug, row.line, row.dose)
            if self.space == 'cp10k':
                ctrl_cp = np.expm1(ctrl_log1p)
                pred = np.clip(ctrl_cp + delta[None, :], 0.0, None).astype(np.float32)
            else:
                pred_log1p = np.clip(ctrl_log1p + delta[None, :], 0.0, CAP_PHYS).astype(np.float32)
                pred = log1p_samples_to_cp10k(pred_log1p, max_log1p=CAP_PHYS)
            row_sum = pred.sum(axis=-1, keepdims=True)
            bad = row_sum[..., 0] <= 0.0
            if np.any(bad):
                pred[bad] = 10000.0 / self.n_genes
                row_sum = pred.sum(axis=-1, keepdims=True)
            out[i] = pred / row_sum * 10000.0
        return out


def _load_shared_inputs(root, allowed_dmso_roles=('train',), split=None):
    root = Path(root)
    gen = root / GEN_DIR
    with np.load(gen / 'drug_features' / NATIVE_DRUG_FILE) as df:
        drug_labels = df['drug_labels']
        fcfp4 = df['prnet_fcfp4']
    drug_to_idx = {str(lbl): i for i, lbl in enumerate(drug_labels)}
    conditions = pd.read_parquet(gen / 'cohort' / 'conditions.parquet')
    dmso_pools = pd.read_parquet(gen / 'cohort' / 'dmso_pools.parquet')
    if split is not None:
        dmso_store = open_eval_dmso_store(root, split, dmso_pools)
    else:
        dmso_store = DMSOPoolStore(gen / 'summaries' / 'dmso_tv_csr', dmso_pools, allowed_roles=allowed_dmso_roles)
    train_cond_ids = np.load(gen / 'summaries' / 'train_cond_ids.npy')
    train_pert_means = np.load(gen / 'summaries' / 'train_pert_means.npy', mmap_mode='r')
    dmso_means = np.load(gen / 'summaries' / 'dmso_gene_means.npy')
    return dict(
        gen=gen, fcfp4=fcfp4, drug_labels=drug_labels, drug_to_idx=drug_to_idx,
        conditions=conditions, dmso_store=dmso_store, train_cond_ids=train_cond_ids,
        train_pert_means=train_pert_means, dmso_means=dmso_means,
    )


def select_internal_fingerprint_nn(root=DEFAULT_ROOT, *, out_dir=None, seed=42):
    """Evaluate all 4 Fingerprint-NN presets strictly on internal splits and select winner."""
    root = Path(root)
    v2 = Path(out_dir) if out_dir is not None else root / 'Runs' / 'Baselines_v2'
    v2.mkdir(parents=True, exist_ok=True)
    inp = _load_shared_inputs(root, allowed_dmso_roles=('train',))

    split_path = v2 / 'internal_splits.parquet'
    internal_df = pd.read_parquet(split_path) if split_path.is_file() else build_internal_splits(inp['conditions'], seed=seed)
    if not split_path.is_file():
        internal_df.to_parquet(split_path, index=False)
    allowed_cids = internal_df[internal_df.internal_role == 'internal_train'].cond_id.to_numpy()
    cache_npz_path = v2 / 'internal_val_cache.npz'
    if not cache_npz_path.is_file():
        build_internal_val_cache(root, cache_npz_path, internal_df, inp['dmso_store'], seed=seed)
    cache_npz = np.load(cache_npz_path)
    manifest = pd.read_parquet(cache_npz_path.with_suffix('.parquet')).sort_values('local_idx')
    with np.load(inp['gen'] / 'eval_reference' / 'pca_64.npz') as arc:
        pca = {k: arc[k] for k in ('center', 'basis', 'scale', 'directions')}

    candidates = []
    for idx, (preset, cfg) in enumerate(FINGERPRINT_NN_PRESETS.items()):
        t0 = time.time()
        pred = FingerprintNNPredictor(
            fcfp4=inp['fcfp4'], drug_to_idx=inp['drug_to_idx'], drug_labels=inp['drug_labels'],
            conditions_df=inp['conditions'], train_cond_ids=inp['train_cond_ids'],
            train_pert_means=inp['train_pert_means'], dmso_means=inp['dmso_means'],
            dmso_store=inp['dmso_store'], allowed_cond_ids=allowed_cids, **cfg,
        )
        cells = pred.predict_manifest(manifest, seed=71042)
        ev = score_internal_cache(cache_npz, manifest, cells, pca)
        wall = time.time() - t0
        candidates.append(dict(
            preset=preset, config=cfg, order_idx=idx,
            best_internal_sel=float(ev['mean_selection_index']),
            tasks=ev['tasks'], wall_seconds=float(wall),
        ))
        print(f'[Fingerprint-NN internal] {preset}: sel={ev["mean_selection_index"]:.4f} '
              + ' '.join(f'{k}={v["selection_index"]:.2f}' for k, v in ev['tasks'].items()), flush=True)

    winner = max(candidates, key=lambda c: (float(c['best_internal_sel']), -c['config']['k'], -c['order_idx']))
    report = dict(
        family='fingerprint_nn',
        surrogate_objective_name='wave1_internal_fast_surrogate_index',
        winner_preset=winner['preset'],
        winner_config=winner['config'],
        winner_best_internal_sel=winner['best_internal_sel'],
        candidates=candidates,
    )
    write_json(v2 / 'fingerprint_nn_stageA_selection.json', report)
    return report


def eval_official_fingerprint_nn(root=DEFAULT_ROOT, *, preset, out_dir=None,
                                 split='validation', out_native=None, raw_out=None):
    """Run one locked official 3-seed eval for the Stage A winning Fingerprint-NN preset."""
    if preset not in FINGERPRINT_NN_PRESETS:
        raise ValueError(f'Unknown Fingerprint-NN preset {preset!r}')
    spec = resolve_eval_split(split)
    root = Path(root)
    gen = root / GEN_DIR
    out_dir = Path(out_dir) if out_dir is not None else root / 'Runs' / 'Baselines_v2' / 'fingerprint_nn_full'
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(FINGERPRINT_NN_PRESETS[preset])

    t0 = time.time()
    inp = _load_shared_inputs(root, split=split)
    ref = gen / 'eval_reference' / spec['ref_name']
    manifest = pd.read_parquet(ref / 'public_manifest.parquet').sort_values('local_idx')
    ids = pd.Index(manifest.cond_id)

    predictor_obj = FingerprintNNPredictor(
        fcfp4=inp['fcfp4'], drug_to_idx=inp['drug_to_idx'], drug_labels=inp['drug_labels'],
        conditions_df=inp['conditions'], train_cond_ids=inp['train_cond_ids'],
        train_pert_means=inp['train_pert_means'], dmso_means=inp['dmso_means'],
        dmso_store=inp['dmso_store'], allowed_cond_ids=None, **cfg,
    )

    def _predict_fn(seed, cond_ids):
        rows = ids.get_indexer(cond_ids)
        if np.any(rows < 0):
            raise ValueError('Requested cond_id missing from evaluation manifest')
        return predictor_obj.predict_manifest(manifest.iloc[rows], seed)

    report = evaluate_predictions(ref, _predict_fn, scale='cp10k', batch_size=32, raw_out=raw_out)
    wall = time.time() - t0
    report['model_meta'] = dict(
        model='Fingerprint-NN', split=spec['ref_name'], preset=preset, config=cfg,
        readout=f'tanimoto_{cfg["space"]}_transfer',
        n_params=0, n_train_conditions=len(inp['train_cond_ids']),
        wall_seconds=float(wall),
    )
    out_path = (Path(out_native) if out_native is not None else out_dir / (
        'official_val_v2_native.json' if spec['ref_name'] == 'validation' else 'official_test_v2_native.json'
    ))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, report)
    summary_name = 'summary.json' if spec['ref_name'] == 'validation' else 'summary_test.json'
    write_json(out_dir / summary_name, report['model_meta'])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    st_a = sub.add_parser('internal')
    st_a.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    st_a.add_argument('--out-dir', type=Path)
    st_a.add_argument('--seed', type=int, default=42)

    ev = sub.add_parser('eval')
    ev.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    ev.add_argument('--preset', required=True, choices=tuple(FINGERPRINT_NN_PRESETS))
    ev.add_argument('--out-dir', type=Path)
    ev.add_argument('--out-native', type=Path)
    ev.add_argument('--raw-out', type=Path)
    ev.add_argument('--split', choices=('validation', 'test_locked'), default='validation')

    args = parser.parse_args(argv)
    if args.cmd == 'internal':
        select_internal_fingerprint_nn(root=args.root, out_dir=args.out_dir, seed=args.seed)
    else:
        eval_official_fingerprint_nn(root=args.root, preset=args.preset, out_dir=args.out_dir,
                                     split=args.split, out_native=args.out_native, raw_out=args.raw_out)


if __name__ == '__main__':
    main()
