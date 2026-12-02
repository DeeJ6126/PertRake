"""CellDrifting tests for pytest and direct module execution."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch import nn

from celldrifting import GEN_DIR
from celldrifting.data import build_train_summaries, drug_features, fit_pca, latent_store
from celldrifting.evaluation import build_reference
from celldrifting.evaluation.aggregate import _seed_metric
from celldrifting.evaluation.metrics import condition_errors, condition_tables, group_metrics
from celldrifting.evaluation.protocol import METRIC_NAMES, SWD_SEEDS, TASKS, TASK_WEIGHTS
from tests.test_evaluator import _fixture, _raises
from celldrifting.model import DOSE_LEVELS, compute_effect_cp10k, encode_dose_features, ipf_balance
from celldrifting.model.ablations.drifting_net import AnchoredDriftingNet, multi_temp_drift
from celldrifting.model.ablations.train_drifting import train as train_drifting
from celldrifting.model.infer import READOUT_MODES, CellDriftingPredictor, main as infer, _load_drifting
from celldrifting.model.pop_head import StructuredPopResponseNet, _load_population, _PopulationInputs
from celldrifting.model.train_pop import FastPopulationValidation, TripletBatchSampler, _dose_pairs, train as train_pop


def test_ipf_balance_exact_mean_and_simplex():
    rng = torch.Generator().manual_seed(72)
    q = torch.rand((3, 64, 12), generator=rng)
    q /= q.sum(dim=-1, keepdim=True)
    target = torch.rand((3, 12), generator=rng)
    target[:, 0] = 0
    target /= target.sum(dim=-1, keepdim=True)
    result = ipf_balance(q, target)
    assert (result >= 0).all()
    torch.testing.assert_close(result.sum(dim=-1), torch.ones_like(q[..., 0]), rtol=0, atol=1e-6)
    torch.testing.assert_close(result.mean(dim=-2), target, rtol=0, atol=1e-4)
    torch.testing.assert_close(ipf_balance(q, target[:, None]), result)

    # A zero-support gene in a decoded pool can still receive positive target mass.
    sparse = torch.tensor([[1., 0.], [1., 0.]])
    balanced = ipf_balance(sparse, torch.tensor([0., 1.]))
    torch.testing.assert_close(balanced, torch.tensor([[0., 1.], [0., 1.]]))
    cp10k = compute_effect_cp10k(torch.tensor([[0., 1.]]), torch.tensor([[1200., 1180.]]))
    torch.testing.assert_close(cp10k.sum(dim=-1), torch.tensor([10000.]))


def test_pop_head_zeroshot_and_monotonic_dose():
    torch.manual_seed(42)
    model = StructuredPopResponseNet(dict(ecfp4_count=7, maccs=5), n_genes=12, latent_dim=8, pca_dim=4,
                                     hidden_dim=16, view_dim=8, main_rank=6, res_rank=4, cell_rank=3,
                                     view_dropout=1.0)
    dose, idx = encode_dose_features(DOSE_LEVELS)
    torch.testing.assert_close(dose[:, 0], torch.tensor([-1., 0., 1.]))
    torch.testing.assert_close(dose[:, 1:], torch.eye(3))
    torch.testing.assert_close(idx, torch.arange(3))
    features = dict(dmso_z_mean=torch.randn(1, 8).expand(3, -1), dmso_z_std=torch.rand(1, 8).expand(3, -1),
                    dmso_pca64=torch.randn(1, 4).expand(3, -1),
                    drug_feats={'ecfp4_count': torch.randn(1, 7).expand(3, -1),
                                'maccs': torch.randn(1, 5).expand(3, -1)})
    cp10k = torch.softmax(torch.randn(1, 12), dim=-1).expand(3, -1) * 10000
    result = model(**features, dose_feats=dose, dose_idx=idx, dmso_cp10k=cp10k)
    assert result['delta_z'].shape == (3, 8)
    assert all(torch.isfinite(tensor).all() for tensor in result.values())
    torch.testing.assert_close(result['pred_cp10k'].sum(dim=1), cp10k.sum(dim=1), atol=2e-3, rtol=0)
    torch.testing.assert_close(result['view_weights'].sum(dim=1), torch.ones(3))
    assert (result['view_weights'] > 0).sum(dim=1).eq(1).all()
    (result['pred_cp10k'][:, 0].mean() + result['delta_z'].square().mean()).backward()
    for parameter in (model.W_main, model.u_dir.weight, model.drug_encoder.fuse[0].weight,
                      model.latent_direction.weight, model.cell_encoder[1].weight):
        assert torch.isfinite(parameter.grad).all() and torch.count_nonzero(parameter.grad)
    model.eval()
    with torch.no_grad():
        gates = model.monotonic_dose_gates(**features)
        assert (gates[:, 0] <= gates[:, 1]).all() and (gates[:, 1] <= gates[:, 2]).all()
        result = model(**features, dose_feats=dose, dose_idx=idx, dmso_cp10k=cp10k)
        torch.testing.assert_close(model.predict_latent(**features, dose_feats=dose, dose_idx=idx), result['delta_z'])


def test_drifting_net_and_multi_temp_drift():
    torch.manual_seed(42)
    model = AnchoredDriftingNet(dict(fp=5), latent_dim=8, hidden_dim=16, attention_dim=8,
                                drug_dim=4, drug_view_dim=4, dropout=0)
    controls = torch.randn(2, 7, 8)
    x0, anchors = torch.randn(2, 6, 8), torch.randn(2, 8)
    dose, _ = encode_dose_features([0.05, 5.0])
    drug = {'fp': torch.randn(2, 5)}
    estimate = model(x0, controls, drug, dose, anchors)
    groups = torch.arange(2).repeat_interleave(6)
    flat = model(x0.flatten(0, 1), controls, {'fp': drug['fp'][groups]}, dose[groups], anchors[groups], groups)
    torch.testing.assert_close(flat, estimate.flatten(0, 1))
    assert (estimate - anchors[:, None]).abs().max() < 0.01
    assert estimate.std(dim=1).max() > 0
    cloud = 16 * torch.cat((torch.eye(8), -torch.eye(8)), dim=0)[None]
    matched = multi_temp_drift(cloud, cloud)
    torch.testing.assert_close(matched, torch.zeros_like(matched), rtol=0, atol=1e-5)
    real = torch.randn_like(estimate)
    field = multi_temp_drift(estimate, real)
    assert torch.isfinite(field).all() and not field.requires_grad
    torch.testing.assert_close(multi_temp_drift(estimate + 2, real + 2), field, atol=1e-6, rtol=1e-5)
    before = model.residual_head[-1].weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = (estimate - (estimate.detach() + field)).square().mean()
    loss = loss + 0.25 * (estimate.mean(dim=1) - real.mean(dim=1)).square().mean()
    loss.backward()
    optimizer.step()
    assert not torch.equal(model.residual_head[-1].weight, before)


class _MockVAE(nn.Module):
    def __init__(self, latent_dim, genes):
        super().__init__()
        self.decoder = nn.Linear(latent_dim, genes)

    def decode(self, z):
        assert z.dtype == torch.float32 and not self.training
        return self.decoder(z).softmax(dim=-1), None, None, None


class _MockNBVAE(_MockVAE):
    def __init__(self, latent_dim, genes, *, decode_theta=False):
        super().__init__(latent_dim, genes)
        if not decode_theta:
            self.register_buffer('log_theta', torch.full((genes,), -2.0))

    def decode(self, z):
        probs, _, _, _ = super().decode(z)
        theta = (0.1 + z[:, :1].sigmoid()).expand_as(probs)
        return probs, theta, None, None


def _prepare_fixture(root, latent_dim):
    directory = root / GEN_DIR
    directory.mkdir(parents=True)
    cohort, conditions, counts, controls, _ = _fixture(directory, expanded=True)
    rng = np.random.default_rng(12)
    width = next(iter(counts.values())).shape[-1]
    encoder = rng.standard_normal((width, latent_dim))

    def encode(rows):
        return (np.log1p(np.stack(rows)) @ encoder / math.sqrt(width)).astype(np.float16)

    latent_dir = directory / latent_store.STORE_NAME
    latent_dir.mkdir()
    train = latent_store._perturbation_index(conditions, ('train',))
    pools = latent_store.dmso_index(pd.read_parquet(cohort / 'dmso_pools.parquet'))
    train.to_parquet(latent_dir / 'latent_index.parquet', index=False)
    pools.to_parquet(latent_dir / 'dmso_index.parquet', index=False)
    np.save(latent_dir / 'train.fp16.npy', np.concatenate([encode(counts[cond_id]) for cond_id in train.cond_id]))
    for split, pool in pools.groupby('ls', sort=False):
        np.save(latent_dir / f'dmso_{split}.fp16.npy',
                np.concatenate([encode(controls[pool_id]) for pool_id in pool.dmso_pool_id]))
    with patch.object(latent_store, 'LATENT_DIM', latent_dim):
        latent_store.write_train_stats(latent_dir)
    pca = fit_pca.fit_pca(cohort, workers=1)
    vae_dir, test_dir = directory / 'vae', directory / 'test-vae'
    reference = build_reference.main(['--cohort-dir', str(cohort), '--vae-dir', str(vae_dir),
                                      '--test-vae-dir', str(test_dir), '--workers', '1'])
    with patch.object(build_train_summaries, 'LATENT_DIM', latent_dim):
        build_train_summaries.build_train_summaries(root, pca_path=pca, dmso_dirs=(vae_dir, test_dir),
                                                    workers=1)

    drugs = conditions[['drug', 'parent_group', 'role']].drop_duplicates('drug').sort_values('drug')
    drug_split = drugs.role.str.split('_').str[0]
    drug_split = drug_split.where(drug_split.isin(drug_features.SPLITS), 'test')
    axis = pd.DataFrame(dict(drug_label=drugs.drug, parent_group=drugs.parent_group,
                             split=drug_split, smiles_joined='CCCC'))
    axis['drug_idx'] = np.arange(len(axis))
    feature_dir = directory / 'drug_features'
    feature_dir.mkdir()
    axis.to_csv(feature_dir / drug_features.SMILES_FILE, index=False)
    np.savez(feature_dir / 'rdkit_features.npz', **drug_features._axis_arrays(axis),
             ecfp4_count=rng.standard_normal((len(axis), 7)).astype(np.float32),
             maccs=rng.standard_normal((len(axis), 5)).astype(np.float32))
    return directory, conditions, reference, width, len(axis)


def _check_report(path):
    report = json.loads(path.read_text(encoding='utf-8'))
    assert report['split'] == 'validation' and math.isfinite(report['overall_score'])
    assert report['protocol_version'] == 'v2-2a'
    for task in TASKS:
        assert set(report['tasks'][task]['metrics']) == set(METRIC_NAMES)
        for metric in report['tasks'][task]['metrics'].values():
            assert math.isfinite(metric['model_value']) and math.isfinite(metric['score'])
            assert set(metric['per_seed']) == {str(seed) for seed in SWD_SEEDS}


def _check_fast_validation(reference, inputs, model, record):
    fast = FastPopulationValidation(reference, inputs)
    real = np.load(reference / 'pert_means.npy')
    dmso = np.load(reference / 'dmso_means.npy')
    baseline = np.load(reference / 'mean_effect_baseline.npy')
    with np.load(reference / 'deg_genes.npz') as pack:
        genes, counts = pack['deg_genes'], pack['deg_counts']
    pools = fast.manifest.dmso_pool_id.to_numpy()
    pred = torch.tensor(0.7 * real + 0.3 * dmso[pools], dtype=torch.float32, device=inputs.device)
    values = pred.cpu().numpy().astype(np.float64)
    errors = [condition_errors(values[i], real[i], baseline[i], dmso[pool], genes[i, :counts[i]])
              for i, pool in enumerate(pools)]
    names = ('population_log1p_mae', 'deg_log1p_rmse', 'deg_sign_acc')
    official = condition_tables(fast.manifest, dict(zip(names, zip(*errors))))
    official.update(group_metrics(fast.manifest, values, real, dmso))
    quick = fast.tables(pred)
    assert set(quick) == set(official) == set(METRIC_NAMES) - {'swd'}
    columns = ['model_value', 'baseline_value', 'valid']
    for name, table in official.items():
        keys = [column for column in table if column not in columns]
        expected_rows = table.set_index(keys)
        actual_rows = quick[name].set_index(keys).reindex(expected_rows.index)
        assert len(quick[name]) == len(table)
        np.testing.assert_array_equal(actual_rows.valid, expected_rows.valid)
        np.testing.assert_allclose(actual_rows[columns[:2]], expected_rows[columns[:2]], atol=2e-5, rtol=0)
        for task in TASKS:
            expected = _seed_metric(table, task, name)
            actual = _seed_metric(quick[name], task, name)
            assert (actual['valid_items'], actual['total_items']) == (expected['valid_items'], expected['total_items'])
            np.testing.assert_allclose(actual['model_value'], expected['model_value'], atol=2e-5, rtol=0)
    score, tasks = fast.score_details(model, 256)
    assert set(tasks) == set(TASKS) and all(math.isfinite(v) for v in tasks.values())
    assert score == fast.score(model, 256) == record['fast_val_score']
    assert tasks == record['task_scores']
    np.testing.assert_allclose(score, sum(TASK_WEIGHTS[task] * tasks[task] for task in TASKS))


def _check_readouts(directory, manifest, pop_path, drift_path, vae, nb_vae, device):
    population = _load_population(pop_path, device)
    drifting = _load_drifting(drift_path, device)
    vae, nb_vae = vae.to(device), nb_vae.to(device)
    ids = manifest.cond_id.to_numpy()
    for model in (None, drifting):
        errors = {}
        for mode in READOUT_MODES:
            decoder = nb_vae if mode.startswith('nb') else vae
            readout = CellDriftingPredictor(directory, manifest, population, decoder, device=device, drifting=model,
                                       readout_mode=mode)
            before = torch.random.get_rng_state()
            q = readout(SWD_SEEDS[0], ids)
            first = readout(SWD_SEEDS[0], ids[:1])
            if mode != 'smooth_ipf' or (model is None and device.type == 'cpu'):
                np.testing.assert_array_equal(q[:1], first)
            else:
                np.testing.assert_allclose(q[:1], first, rtol=1e-5, atol=2e-3)
            assert torch.equal(torch.random.get_rng_state(), before)
            assert np.isfinite(q).all() and (q >= 0).all()
            np.testing.assert_allclose(q.sum(axis=-1), 10000, atol=2e-3)
            assert readout.pool_cache_size == 512
            assert set(readout.pool_cache) == set(manifest.dmso_pool_id)
            if model is None:
                assert all(cached.device.type == 'cpu' and cached.dtype == torch.float32
                           for cached in readout.pool_cache.values())
            if mode != 'smooth_ipf':
                assert (q == 0).any()
                assert not np.array_equal(readout(SWD_SEEDS[1], ids[:1]), first)
                assert len(readout.pool_cache) == 1
                errors[mode] = np.abs(q.mean(axis=1) / 10000 - readout.targets.numpy()).max()
        for mode in ('poisson', 'nb'):
            assert errors[mode + '_ipf'] < min(0.1 * errors[mode], 1e-3)


def _check_readout_errors(directory, manifest, population, vae, latent_dim, width):
    device = torch.device('cpu')
    ids = manifest.cond_id.to_numpy()
    missing = CellDriftingPredictor(directory, manifest, population, vae, device=device, readout_mode='nb')
    with _raises(ValueError, 'requires vae.log_theta or dispersion from vae.decode'):
        missing(SWD_SEEDS[0], ids)

    decode_vae = _MockNBVAE(latent_dim, width, decode_theta=True)
    fallback = CellDriftingPredictor(directory, manifest, population, decode_vae, device=device, readout_mode='nb',
                                decode_batch_size=53)
    q = fallback(SWD_SEEDS[0], ids)
    assert np.isfinite(q).all() and (q == 0).any()
    np.testing.assert_allclose(q.sum(axis=-1), 10000, atol=2e-3)

    pools = pd.read_parquet(directory / latent_store.STORE_NAME / 'dmso_index.parquet')
    test_pool = pools.loc[pools.ls.eq('test'), 'dmso_pool_id'].iloc[0]
    with _raises(ValueError, 'outside split'):
        CellDriftingPredictor(directory, manifest.assign(dmso_pool_id=test_pool), population, vae,
                         device=device, readout_mode='poisson')
    path = directory / 'summaries' / build_train_summaries.DMSO_LIBRARY_FILE
    with np.load(path) as archive:
        libraries = dict(archive)
    splits = libraries['pool_splits'].copy()
    splits[manifest.dmso_pool_id.iloc[0]] = 'test'
    try:
        np.savez(path, **(libraries | dict(pool_splits=splits)))
        with _raises(ValueError, 'pool IDs or splits differ'):
            CellDriftingPredictor(directory, manifest, population, vae, device=device, readout_mode='poisson')
        sizes = libraries['library_sizes'].copy()
        sizes[libraries['indptr'][manifest.dmso_pool_id.iloc[0]]] = np.nan
        np.savez(path, **(libraries | dict(library_sizes=sizes)))
        with _raises(ValueError, 'needs finite positive sizes'):
            CellDriftingPredictor(directory, manifest, population, vae, device=device, readout_mode='poisson')
    finally:
        np.savez(path, **libraries)


@threadpool_limits.wrap(limits=1, user_api='blas')
def test_synthetic_end_to_end_pipeline(tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _synthetic_pipeline(tmp_path)
    finally:
        torch.set_num_threads(threads)


def _synthetic_pipeline(root):
    latent_dim = 8
    directory, conditions, ref, width, n_drugs = _prepare_fixture(root, latent_dim)
    torch.manual_seed(98)
    vae = _MockVAE(latent_dim, width)
    nb_vae = _MockNBVAE(latent_dim, width)
    nb_vae.decoder.load_state_dict(vae.decoder.state_dict())
    train = conditions.query('role == "train"').reset_index(drop=True)
    sampler = TripletBatchSampler(train, n_contexts=4, n_drugs=3, batch_size=16)
    chosen = sampler.sample(np.random.default_rng(1), 0)
    assert len(np.unique(chosen)) == 16 and 0 in chosen
    assert _dose_pairs(train.iloc[chosen])
    views = ('ecfp4_count', 'maccs')
    pop_dir, drift_dir = root / 'pop', root / 'drift'
    with patch.object(drug_features, 'N_DRUGS', n_drugs):
        pop_history = train_pop(root, out_dir=pop_dir, views=views, device='cpu', max_steps=2, batch_size=16,
                                n_contexts=4, n_drugs=3, eval_official=True, vae=vae,
                                model_config=dict(hidden_dim=16, view_dim=8, main_rank=6, res_rank=4, cell_rank=3))
        assert pop_history[-1]['step'] == 2 and math.isfinite(pop_history[-1]['fast_val_score'])
        assert all(math.isfinite(value) for value in pop_history[-1]['losses'].values())
        _check_report(pop_dir / 'official_val_score.json')
        pop_path = pop_dir / 'best.pt'
        device = torch.device('cpu')
        population = _load_population(pop_path, device)
        history = json.loads((pop_dir / 'history.json').read_text(encoding='utf-8'))
        _check_fast_validation(ref, _PopulationInputs(directory, views, device), population, history[-1])
        drift_args = dict(pop_ckpt=pop_path, out_dir=drift_dir, device='cpu', groups=3, cells=8, val_every=1,
                          val_conditions=6, vae=nb_vae, readout_mode='nb_ipf')
        train_drifting(root, max_steps=1, eval_official=False, **drift_args,
                       model_config=dict(hidden_dim=16, attention_dim=8, drug_dim=8, drug_view_dim=4))
        drift_history = train_drifting(root, max_steps=2, resume=True, **drift_args)
        assert drift_history[-1]['step'] == 2 and math.isfinite(drift_history[-1]['validation_value'])
        assert drift_history[-1]['readout_mode'] == 'nb_ipf'
        for name in ('best.pt', 'latest.pt'):
            state = torch.load(drift_dir / name, map_location='cpu', weights_only=True)
            assert state['readout_mode'] == 'nb_ipf'
        _check_report(drift_dir / 'official_val_score.json')
        common = ['--root', str(root), '--pop-ckpt', str(pop_path), '--device', 'cpu', '--batch-size', '19']
        drift_path = drift_dir / 'best.pt'
        with patch.object(latent_store.LatentStore, 'read_condition', side_effect=AssertionError('perturbation read')):
            for mode in READOUT_MODES:
                path = root / f'dmso_{mode}.json'
                infer([*common, '--dmso-shape-only', '--readout-mode', mode, '--out', str(path)],
                      vae=nb_vae if mode.startswith('nb') else vae)
                _check_report(path)
            path = root / 'full.json'
            infer([*common, '--drifting-ckpt', str(drift_path), '--out', str(path)], vae=vae)
            _check_report(path)
            public = pd.read_parquet(ref / 'public_manifest.parquet')
            manifest = pd.concat([public.iloc[:2], public.drop_duplicates('dmso_pool_id').iloc[1:3]])
            _check_readout_errors(directory, manifest, population, vae, latent_dim, width)
            _check_readouts(directory, manifest, pop_path, drift_path, vae, nb_vae, device)
            raw = CellDriftingPredictor(directory, manifest, population, vae, device=device,
                                  drifting=_load_drifting(drift_path, device), calibrate_mean=False)
            ids = manifest.cond_id.to_numpy()
            first = raw(SWD_SEEDS[0], ids)
            np.testing.assert_allclose(first.sum(-1), 10000, atol=2e-3)
            np.testing.assert_allclose(raw(SWD_SEEDS[0], ids[:1]), first[:1], atol=2e-3)
            assert not np.array_equal(raw(SWD_SEEDS[1], ids), first)
            if torch.cuda.is_available():
                _check_readouts(directory, manifest, pop_path, drift_path, vae, nb_vae, torch.device('cuda'))
    assert not vae.training and not any(p.requires_grad for p in vae.parameters())


def run_all_tests():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for test in (test_ipf_balance_exact_mean_and_simplex, test_pop_head_zeroshot_and_monotonic_dose,
                     test_drifting_net_and_multi_temp_drift):
            test()
            print(f'PASS {test.__name__}')
        with TemporaryDirectory() as directory:
            test_synthetic_end_to_end_pipeline(Path(directory))
        print('PASS test_synthetic_end_to_end_pipeline')
    finally:
        torch.set_num_threads(threads)


if __name__ == '__main__':
    run_all_tests()
