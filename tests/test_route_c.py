"""Phase 4C regression tests runnable with pytest or as a module."""

import json
import math
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from celldrifting import GEN_DIR
from celldrifting.data import drug_features, latent_store
from celldrifting.evaluation.protocol import DOSES, SWD_SEEDS
from tests.test_evaluator import _raises
from celldrifting.model import encode_dose_features
from celldrifting.model.ablations.drifting_net import AnchoredDriftingNet, TRANSPORT_TEMPERATURES
from celldrifting.model.ablations.drug_kernel import PER_DOSE_ALPHAS, _ParentCV, _positive_kernels, build_drug_kernel_prior
from celldrifting.model.ablations.route_c_pop import UnifiedCellDriftingPopNet
from celldrifting.model.ablations.train_drifting import _drifting_loss, main as drift_main, train as train_drifting
from celldrifting.model.infer import CellDriftingPredictor, _load_drifting, _load_population_ensemble, main as infer
from celldrifting.model.pop_head import AsymmetricBasalGate, StructuredPopResponseNet, _PopulationInputs, _load_population
from celldrifting.model.pop_head import population_input_kwargs
from celldrifting.model.train_pop import FastPopulationValidation, _cell_mixup, _drug_mixup, population_losses, train as train_pop
from tests.test_celldrifting import _MockVAE, _check_fast_validation, _check_report, _prepare_fixture

VIEWS = ('ecfp4_count', 'maccs')
DEVICE = torch.device('cpu')
POP_CONFIG = dict(hidden_dim=16, view_dim=8, main_rank=6, res_rank=4, cell_rank=3)
ROUTE_C_CONFIG = POP_CONFIG | dict(drug_only_rank=4, basal_rank=3, basal_cell_dim=5)
DRIFT_CONFIG = dict(hidden_dim=16, attention_dim=8, drug_dim=8, drug_view_dim=4)


def _small_threads(test):
    @wraps(test)
    def run(*args, **kwargs):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with threadpool_limits(limits=1, user_api='blas'):
                return test(*args, **kwargs)
        finally:
            torch.set_num_threads(threads)

    return run


def _kernel_fixture(root):
    directory = root / GEN_DIR
    for name in ('cohort', 'summaries', 'drug_features'):
        (directory / name).mkdir(parents=True)
    meta = pd.DataFrame(dict(drug_label=['a', 'a_salt', 'b', 'c', 'd', 'e', 'v', 'z'],
                             parent_group=['p', 'p', 'q', 'r', 's', 't', 'u', 'w'],
                             split=['train'] * 6 + ['validation', 'test'],
                             smiles_joined='CCCC', drug_idx=np.arange(8)))
    pools = pd.DataFrame(dict(dmso_pool_id=[0, 1, 2], line=['t0', 'v0', 'z0'], plate='a',
                              ls=['train', 'validation', 'test']))
    records = []
    for drug in meta.itertuples(index=False):
        pool = pools.iloc[('train', 'validation', 'test').index(drug.split)]
        for dose in DOSES[:-1] if drug.drug_label == 'e' else DOSES:
            records.append(dict(cond_id=3 * len(records) + 1, role=drug.split, drug=drug.drug_label,
                                parent_group=drug.parent_group, dose=dose, line=pool.line, plate=pool.plate,
                                dmso_pool_id=pool.dmso_pool_id))
    conditions = pd.DataFrame(records)
    train = conditions.loc[conditions.role.eq('train')]
    conditions.to_parquet(directory / 'cohort/conditions.parquet', index=False)
    pools.to_parquet(directory / 'cohort/dmso_pools.parquet', index=False)
    rng = np.random.default_rng(27)
    dmso = rng.uniform(1, 10, (len(pools), 9)).astype(np.float32)
    gene = rng.uniform(1, 10, (len(train), dmso.shape[1])).astype(np.float32)
    dmso_z = rng.standard_normal((len(pools), 4)).astype(np.float32)
    z = rng.standard_normal((len(conditions), 4)).astype(np.float32)
    np.save(directory / 'summaries/train_pert_means.npy', gene)
    np.save(directory / 'summaries/dmso_gene_means.npy', dmso)
    np.savez(directory / 'summaries/latent_summaries.npz', train_cond_ids=conditions.cond_id.to_numpy(),
             train_z_mean=z, dmso_pool_ids=pools.dmso_pool_id.to_numpy(), dmso_in_pert_z_mean=dmso_z)
    raw = rng.integers(0, 6, (len(meta), 7)).astype(np.float32)
    dense = rng.standard_normal((len(meta), 5)).astype(np.float32)
    fallback = rng.standard_normal((len(meta), 4)).astype(np.float32)
    meta.to_csv(directory / 'drug_features' / drug_features.SMILES_FILE, index=False)
    np.savez(directory / 'drug_features/rdkit_features.npz', **drug_features._axis_arrays(meta),
             ecfp4_count=-raw, ecfp4_count_raw=raw, physchem=dense, maccs=fallback)
    gene_eff = np.log1p(gene.astype(np.float64)) - np.log1p(dmso[0].astype(np.float64))
    return directory, conditions, train, meta, (raw, dense, fallback), (gene_eff, z[:len(train)] - dmso_z[0])


def _archive(path):
    with np.load(path) as cache:
        return dict(cache)


@_small_threads
def test_per_dose_kernel_lopo_and_raw_positive(tmp_path):
    directory, conditions, train, meta, matrices, effects = _kernel_fixture(tmp_path)
    views = ('ecfp4', 'physchem', 'maccs')
    options = dict(views=views, kernel_mode='per_dose_pos')
    with patch.object(drug_features, 'N_DRUGS', len(meta)):
        pack = _archive(build_drug_kernel_prior(tmp_path, **options))
    assert pack['kernel_mode'].item() == 'per_dose_pos'
    assert pack['kernel_names'].tolist() == [f'{view}:p{power}' for view in views for power in (1, 2)]
    assert pack['alpha'].shape == (len(DOSES),) and np.isin(pack['alpha'], PER_DOSE_ALPHAS).all()
    assert pack['view_weights'].shape == (len(DOSES), 2 * len(views))
    np.testing.assert_allclose(pack['view_weights'].sum(axis=1), 1)
    assert (pack['view_weights'] >= 0).all()
    for key in ('sim_full', 'sim_lopo'):
        assert pack[key].shape == (len(meta), len(DOSES)) and pack[key].dtype == np.float32
    metrics = json.loads(pack['cv_metrics_json'].item())
    assert metrics['n_folds'] == 5 and set(metrics['per_dose']) == set(map(str, DOSES))
    for name in ('centered_gene_pearson', 'centered_gene_mse'):
        np.testing.assert_allclose(metrics[name], np.mean([dose[name] for dose in metrics['per_dose'].values()]))

    parents = pd.Index(pack['parent_groups'])
    ids = parents.get_indexer(meta.parent_group)
    raw, dense, fallback = (mat.astype(np.float64) for mat in matrices)
    dense_fit = dense[ids >= 0]
    values = (raw, (dense - dense_fit.mean(0)) / dense_fit.std(0), fallback.clip(min=0))
    kernels, crosses = [], []
    for view in values:
        rows = view / np.linalg.norm(view, axis=1, keepdims=True).clip(min=1e-12)
        centroids = np.stack([rows[ids == i].mean(axis=0) for i in range(len(parents))])
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True).clip(min=1e-12)
        gram, cross = (centroids @ centroids.T).clip(min=0), (rows @ centroids.T).clip(min=0)
        kernels.extend([gram, gram ** 2])
        crosses.extend([cross, cross ** 2])
    names, actual_kernels, actual_crosses = _positive_kernels(
        directory, dict(zip(views, (-raw, dense, fallback))), meta, ids, len(parents))
    assert names == pack['kernel_names'].tolist()
    np.testing.assert_allclose(actual_kernels, kernels, atol=1e-12)
    np.testing.assert_allclose(actual_crosses, crosses, atol=1e-12)
    assert (actual_crosses[0] >= 0).all() and actual_crosses[0, 0, 1] > 0

    for d, dose in enumerate(DOSES):
        kernel = np.average(kernels, weights=pack['view_weights'][d], axis=0)
        cross = np.average(crosses, weights=pack['view_weights'][d], axis=0)
        selected = train.dose.eq(dose)
        obs = parents.get_indexer(sorted(train.loc[selected, 'parent_group'].unique()))
        ridge = kernel + pack['alpha'][d] * np.eye(len(kernel))
        np.testing.assert_allclose(pack['sim_full'][:, d], cross[:, obs].max(axis=1).clip(0, 1), atol=1e-6)
        for drug, own in enumerate(ids):
            keep = obs[obs != own]
            np.testing.assert_allclose(pack['sim_lopo'][drug, d], cross[drug, keep].max().clip(0, 1), atol=1e-6)
        for name, effect in zip(('gene', 'z'), effects):
            averages = pd.DataFrame(effect[selected]).groupby(train.loc[selected, 'parent_group'].to_numpy()).mean()
            full, lopo = (pack[f'{name}_prior_{mode}'][:, d] for mode in ('full', 'lopo'))
            assert full.dtype == lopo.dtype == np.float32
            for drug, own in enumerate(ids):
                for keep, actual in ((obs, full), (obs[obs != own], lopo)):
                    target = averages.reindex(parents[keep]).to_numpy(dtype=np.float64)
                    mean = target.mean(axis=0)
                    expected = mean + cross[drug, keep] @ np.linalg.solve(ridge[np.ix_(keep, keep)], target - mean)
                    np.testing.assert_allclose(actual[drug], expected, atol=1e-5, rtol=0)
    assert _ParentCV([(np.arange(4), np.eye(4))], 4, 2, 42).score(-np.eye(4), 0.1) == (-1.0, math.inf)

    held = conditions.role.ne('train')
    conditions.loc[held, ['drug', 'parent_group', 'line', 'plate']] = 'poisoned'
    conditions.loc[held, 'dmso_pool_id'] = -1
    conditions.to_parquet(directory / 'cohort/conditions.parquet', index=False)
    summaries = directory / 'summaries'
    dmso = np.load(summaries / 'dmso_gene_means.npy')
    dmso[1:] = np.nan
    np.save(summaries / 'dmso_gene_means.npy', dmso)
    latents = _archive(summaries / 'latent_summaries.npz')
    latents['dmso_in_pert_z_mean'][1:] = np.nan
    latents['train_z_mean'][held] = np.nan
    np.savez(summaries / 'latent_summaries.npz', **latents)
    with patch.object(drug_features, 'N_DRUGS', len(meta)):
        rebuilt = _archive(build_drug_kernel_prior(tmp_path, **options))
    for key in pack:
        np.testing.assert_array_equal(pack[key], rebuilt[key])


def test_asymmetric_basal_gate():
    gate = AsymmetricBasalGate()
    delta = torch.tensor([[-2., 2., 0., -2., 2.]], requires_grad=True)
    basal = torch.tensor([[0., 0., 0., 10., 10.]], requires_grad=True)
    result = gate(delta, basal)
    assert result.dtype == torch.float32
    torch.testing.assert_close(result[0, :3], torch.tensor([0., 0.5, 0.]), rtol=0, atol=0)
    assert -2 < result[0, 3] < 0 and 0.5 < result[0, 4] < 2
    result.sum().backward()
    for value in (delta, basal, *gate.parameters()):
        assert torch.isfinite(value.grad).all() and torch.count_nonzero(value.grad)


@_small_threads
def test_route_c_forward_predict_latent_and_checkpoint(tmp_path):
    torch.manual_seed(49)
    dose, idx = encode_dose_features(DOSES)
    batch = dict(dmso_z_mean=torch.randn(3, 8), dmso_z_std=torch.rand(3, 8), dmso_pca64=torch.randn(3, 4),
                 dmso_z_iqr=torch.rand(3, 8), dmso_z_skew=torch.randn(3, 8),
                 dmso_cp10k=10000 * torch.randn(3, 12).softmax(-1),
                 drug_feats={'fp': torch.randn(3, 5), 'other': torch.randn(3, 4)}, dose_feats=dose, dose_idx=idx)
    batch['dmso_cp10k'][0, :2] = 0
    prior = dict(prior_gene=0.2 * torch.randn(3, 12), prior_z=torch.randn(3, 8),
                 prior_sim=torch.tensor([0., 0.5, 1.]))
    for basal in (0, 5):
        for with_prior in (False, True):
            config = ROUTE_C_CONFIG | dict(basal_cell_dim=basal, kernel_prior_path='prior.npz' if with_prior else None)
            model = UnifiedCellDriftingPopNet(dict(fp=5, other=4), n_genes=12, latent_dim=8, pca_dim=4, **config)
            args = batch | prior if with_prior else batch
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
            for _ in range(2):
                optimizer.zero_grad()
                output = model(**args)
                (output['delta_log1p'].square().mean() + output['delta_z'].square().mean()).backward()
                optimizer.step()
            for name, param in model.named_parameters():
                assert param.grad is not None and torch.isfinite(param.grad).all(), name
                # The shared bias adds the same constant to every view logit.
                if name == 'drug_encoder.view_logits.bias':
                    torch.testing.assert_close(param.grad, torch.zeros_like(param.grad), atol=1e-7, rtol=0)
                else:
                    assert torch.count_nonzero(param.grad), name
            model.eval()
            output = model(**args)
            latent_args = {name: value for name, value in args.items() if name != 'dmso_cp10k' or basal}
            torch.testing.assert_close(model.predict_latent(**latent_args), output['delta_z'], rtol=0, atol=0)
            torch.testing.assert_close(output['pred_cp10k'].sum(-1), torch.full((3,), 10000.))
            gate_args = {key: value for key, value in latent_args.items() if key in (
                'dmso_z_mean', 'dmso_z_std', 'dmso_pca64', 'dmso_z_iqr', 'dmso_z_skew', 'dmso_cp10k', 'drug_feats')}
            assert (model.monotonic_dose_gates(**gate_args).diff(dim=1) > 0).all()
            path = tmp_path / 'route_c.pt'
            _write_population(path, model, 'route_c')
            restored = _load_population(path, DEVICE)
            assert isinstance(restored, UnifiedCellDriftingPopNet) and restored.config == model.config
            assert not restored.training and all(not p.requires_grad for p in restored.parameters())
            for name, expected in output.items():
                torch.testing.assert_close(restored(**args)[name], expected, rtol=0, atol=0)


def _write_population(path, model, model_type):
    torch.save(dict(model=model.state_dict(), config=model.config, model_type=model_type), path)


def _check_cell_mixup_and_losses():
    conditions = pd.DataFrame(dict(line=['a', 'b', 'b', 'a', 'a'], plate='m', dose=DOSES[0],
                                   drop=['keep', 'keep', 'exclude', 'keep', 'keep'],
                                   parent_group=['p', 'p', 'p', 'q', 's'], drug=['a', 'a', 'a', 'b', 'c']))
    true = torch.tensor([[1000., 9000.], [8000., 2000.], [5000., 5000.], [3000., 7000.], [6000., 4000.]])
    dz = torch.arange(10, dtype=torch.float32).reshape(5, 2)
    keys = ('dmso_z_mean', 'dmso_z_std', 'dmso_z_iqr', 'dmso_z_skew', 'dmso_pca64')
    original = {key: (i + 1) * dz for i, key in enumerate(keys)}
    original.update(dmso_cp10k=true.flip(-1), drug_feats={'fp': dz + 3}, prior_z=-dz)
    features = dict(original)
    mixed_true, mixed_z = _cell_mixup(features, true, dz, conditions, np.random.default_rng(9), 1.0,
                                     conditions['drop'].eq('exclude').to_numpy())
    partner = [1, 0]
    lam = (mixed_z[:2, 0] - dz[partner, 0]) / (dz[:2, 0] - dz[partner, 0])
    assert ((0 < lam) & (lam < 1)).all()
    for key in keys:
        expected = torch.lerp(original[key][partner], original[key][:2], lam[:, None])
        torch.testing.assert_close(features[key][:2], expected)
        torch.testing.assert_close(features[key][2:], original[key][2:], rtol=0, atol=0)
    for mixed, values in ((mixed_true, true), (features['dmso_cp10k'], original['dmso_cp10k'])):
        expected = torch.lerp(values[partner].log1p(), values[:2].log1p(), lam[:, None]).expm1()
        torch.testing.assert_close(mixed[:2], 10000 * expected / expected.sum(dim=-1, keepdim=True))
        torch.testing.assert_close(mixed[2:], values[2:], rtol=0, atol=0)
        torch.testing.assert_close(mixed.sum(-1), torch.full((5,), 10000.))
    torch.testing.assert_close(mixed_z[2:], dz[2:], rtol=0, atol=0)
    assert features['drug_feats'] is original['drug_feats'] and features['prior_z'] is original['prior_z']
    _, _, mask = _drug_mixup(dict(original), true, dz, conditions, np.random.default_rng(10), 1.0,
                             return_mask=True)
    np.testing.assert_array_equal(mask, np.ones(len(conditions), dtype=bool))
    excluded = dict(original)
    t, z = _cell_mixup(excluded, true, dz, conditions, np.random.default_rng(10), 1.0, mask)
    assert t is true and z is dz

    pred = torch.roll(true, shifts=1, dims=0).requires_grad_()
    basal = original['dmso_cp10k']
    result = dict(pred_cp10k=pred, delta_log1p=pred.log1p() - basal.log1p(), delta_z=dz)
    losses = population_losses(result, true, basal, dz, conditions, deg_weight_scale=6.0)
    p, t = (v[[0, 3, 4]].log1p() for v in (pred, true))
    dist = torch.cdist(p - p.mean(0), t - t.mean(0), p=1) / p.shape[1]
    logits = -dist / (0.25 * dist.mean()).detach().clamp_min(1e-3)
    expected = 0.5 * (F.cross_entropy(logits, torch.arange(3)) + F.cross_entropy(logits.T, torch.arange(3)))
    torch.testing.assert_close(losses['drug_pds'], expected)
    weight = 1 + 6 * (true.log1p() - basal.log1p()).abs()
    torch.testing.assert_close(losses['log1p'], ((pred.log1p() - true.log1p()).square() * weight).mean())
    losses['drug_pds'].backward()
    assert torch.isfinite(pred.grad).all() and torch.count_nonzero(pred.grad)


@_small_threads
def test_route_c_training_mixups_pds_ema_and_cell_wd(tmp_path):
    _check_cell_mixup_and_losses()
    directory, _, reference, _, n_drugs = _prepare_fixture(tmp_path, 8)
    adamw = torch.optim.AdamW
    optimizers = []

    def record_optimizer(*args, **kwargs):
        optimizer = adamw(*args, **kwargs)
        optimizers.append(optimizer)
        return optimizer

    with patch.object(drug_features, 'N_DRUGS', n_drugs):
        prior = build_drug_kernel_prior(tmp_path, views=VIEWS, kernel_mode='per_dose_pos')
        with patch.object(torch.optim, 'AdamW', side_effect=record_optimizer):
            history = train_pop(tmp_path, views=VIEWS, device=DEVICE, model_type='route_c', kernel_prior=prior,
                                batch_size=24, max_steps=3, model_config=ROUTE_C_CONFIG, p_lopo=1.0,
                                deg_weight_scale=6.0, lambda_drug_pds=0.25, drug_mixup_prob=0.5,
                                cell_mixup_prob=0.5, drug_weight_decay=0.1, cell_weight_decay=0.2, ema_decay=0.99)
        assert [group['weight_decay'] for group in optimizers[0].param_groups] == [0.1, 0.2, 0.01]
        params = [param for group in optimizers[0].param_groups for param in group['params']]
        assert len(params) == len({id(param) for param in params})
        out = tmp_path / 'Runs/CellDrifting_RouteC/pop'
        record = max(history, key=lambda row: row['fast_val_score'])
        for epoch in history:
            assert math.isfinite(epoch['raw_val_score']) and math.isfinite(epoch['ema_val_score'])
            assert epoch['used_ema'] == (epoch['ema_val_score'] > epoch['raw_val_score'])
            assert epoch['fast_val_score'] == max(epoch['raw_val_score'], epoch['ema_val_score'])
        assert any(epoch['losses']['drug_pds'] > 0 for epoch in history)
        latest = torch.load(out / 'latest.pt', weights_only=True)
        best = torch.load(out / 'best.pt', weights_only=True)
        assert best['used_ema'] == record['used_ema']
        assert any(not torch.equal(v, latest['model'][k]) for k, v in latest['ema_model'].items())
        assert all(v.dtype == torch.float32 for v in latest['ema_model'].values())
        model = _load_population(out / 'best.pt', DEVICE)
        options = population_input_kwargs(model)
        assert options['include_quantiles'] and options['include_basal_in_latent']
        assert options['kernel_prior_path'] == str(prior) and model.config['use_basal_gating']
        inputs = _PopulationInputs(directory, device=DEVICE, **options)
        _check_fast_validation(reference, inputs, model, record)
        validation = FastPopulationValidation(reference, inputs)
        rows = validation.rows.batch(slice(0, 3), latent_only=True)
        assert {'dmso_z_iqr', 'dmso_z_skew', 'dmso_cp10k', 'prior_z'} <= rows.keys()
        path = directory / 'summaries/latent_summaries.npz'
        cache = _archive(path)
        mean = cache['dmso_z_mean']
        q25, q75 = (cache.pop(f'dmso_z_q{p}') for p in (25, 75))
        torch.testing.assert_close(inputs.pool['dmso_z_iqr'], torch.from_numpy(q75 - q25))
        torch.testing.assert_close(inputs.pool['dmso_z_skew'], torch.from_numpy(0.5 * (q75 + q25) - mean))
        np.savez(path, **cache)
        fallback = _PopulationInputs(directory, device=DEVICE, **options)
        for key in ('dmso_z_iqr', 'dmso_z_skew'):
            torch.testing.assert_close(fallback.pool[key], torch.zeros_like(inputs.pool[key]))


def _fixture_populations(root, width, *, with_prior):
    prior = build_drug_kernel_prior(root, views=VIEWS, kernel_mode='per_dose_pos') if with_prior else None
    torch.manual_seed(51)
    route_c = UnifiedCellDriftingPopNet(dict(ecfp4_count=7, maccs=5), n_genes=width, latent_dim=8,
                                  kernel_prior_path=prior, **ROUTE_C_CONFIG)
    route_a = StructuredPopResponseNet(dict(maccs=5), n_genes=width, latent_dim=8, **POP_CONFIG)
    route_c_path, route_a_path = root / 'route-c.pt', root / 'route-a.pt'
    _write_population(route_c_path, route_c, 'route_c')
    _write_population(route_a_path, route_a, 'route_a')
    return route_c_path, route_a_path


@_small_threads
def test_drifting_swd_latent_and_ema_on_route_c(tmp_path):
    _, _, _, width, n_drugs = _prepare_fixture(tmp_path, 8)
    with patch.object(drug_features, 'N_DRUGS', n_drugs):
        pop_path, _ = _fixture_populations(tmp_path, width, with_prior=False)
        vae = _MockVAE(8, width)
        options = dict(pop_ckpt=pop_path, device=DEVICE, groups=3, cells=8, val_every=1, val_conditions=4,
                       vae=vae, readout_mode='poisson_ipf', eval_official=False, source_mode='dmso_transport',
                       lambda_std=0.5, lambda_swd_latent=0.5, swd_projections=9, ema_decay=0.99)
        full = train_drifting(tmp_path, max_steps=2, model_config=DRIFT_CONFIG, **options)
        full_dir = tmp_path / 'Runs/CellDrifting_RouteC/drifting'
        resumed_dir = tmp_path / 'resume'
        partial = train_drifting(tmp_path, out_dir=resumed_dir, max_steps=1, model_config=DRIFT_CONFIG, **options)
        resume_args = ['--root', str(tmp_path), '--out-dir', str(resumed_dir), '--pop-ckpt', str(pop_path),
                       '--resume', '--max-steps', '2', '--device', 'cpu', '--groups', '3', '--cells', '8',
                       '--val-every', '1', '--val-conditions', '4', '--source-mode', 'dmso_transport',
                       '--lambda-std', '0.5', '--lambda-swd-latent', '0.5', '--swd-projections', '9',
                       '--readout-mode', 'poisson_ipf', '--no-eval-official']
        resumed = drift_main(resume_args, vae=vae)
    assert partial + resumed == full
    assert all(row['swd_latent_loss'] > 0 and row['std_loss'] > 0 and row['used_ema'] for row in full)
    latest, restarted = (torch.load(path / 'latest.pt', weights_only=True) for path in (full_dir, resumed_dir))
    for key in ('model', 'ema_model'):
        for name, value in latest[key].items():
            torch.testing.assert_close(value, restarted[key][name], rtol=0, atol=0)
    assert any(not torch.equal(value, latest['ema_model'][key]) for key, value in latest['model'].items())
    best = torch.load(full_dir / 'best.pt', weights_only=True)
    assert best['used_ema'] and best['validation_value'] == min(record['validation_value'] for record in full)
    assert any(not torch.equal(value, best['raw_model'][key]) for key, value in best['model'].items())
    if best['step'] == latest['step']:
        for name, value in best['model'].items():
            torch.testing.assert_close(value, latest['ema_model'][name], rtol=0, atol=0)

    model = _load_drifting(full_dir / 'best.pt', DEVICE).requires_grad_(True)
    rng = torch.Generator().manual_seed(9)
    x0 = torch.randn(3, 8, 8, generator=rng)
    dose, _ = encode_dose_features(DOSES)
    batch = (2 * x0, x0, x0, {'ecfp4_count': torch.randn(3, 7), 'maccs': torch.randn(3, 5)}, dose, x0.mean(dim=1))
    with patch.object(torch, 'randn', return_value=torch.eye(8)):
        total, drift, center, std, swd = _drifting_loss(model, batch, TRANSPORT_TEMPERATURES, 0.25, 0.5,
                                                        0.5, 8, return_swd=True)
    with torch.no_grad():
        expected = (model(*batch[1:]).sort(dim=1).values - batch[0].sort(dim=1).values).abs().mean()
    torch.testing.assert_close(swd, expected)
    torch.testing.assert_close(total, drift + 0.25 * center + 0.5 * (std + swd))
    total.backward()
    assert torch.count_nonzero(model.residual_head[-1].weight.grad)


@_small_threads
def test_multi_ckpt_ensemble_predictor_and_cli(tmp_path):
    directory, _, reference, width, n_drugs = _prepare_fixture(tmp_path, 8)
    with patch.object(drug_features, 'N_DRUGS', n_drugs):
        paths = _fixture_populations(tmp_path, width, with_prior=True)
        weights = (0.7, 0.3)
        members = _load_population_ensemble(paths, DEVICE, (7, 3))
        np.testing.assert_allclose([weight for _, weight in members], weights)
        assert _load_population_ensemble(str(paths[0]), DEVICE)[0][1] == 1.0
        with _raises(ValueError, 'one finite positive weight'):
            _load_population_ensemble(paths, DEVICE, (1, 0))
        incompatible = tmp_path / 'incompatible.pt'
        _write_population(incompatible, StructuredPopResponseNet(dict(maccs=5), n_genes=width + 1,
                                                                  latent_dim=8, **POP_CONFIG), 'route_a')
        with _raises(ValueError, 'matching gene and latent dimensions'):
            _load_population_ensemble([paths[0], incompatible], DEVICE)
        vae = _MockVAE(8, width)
        drift = AnchoredDriftingNet(dict(maccs=5), latent_dim=8, source_mode='dmso_transport', **DRIFT_CONFIG)
        drift_path = tmp_path / 'drifting.pt'
        torch.save(dict(model=drift.state_dict(), config=drift.config), drift_path)
        drift = _load_drifting(drift_path, DEVICE)
        manifest = pd.read_parquet(reference / 'public_manifest.parquet').sort_values('local_idx').iloc[:4]
        ids = manifest.cond_id.to_numpy()
        args = dict(device=DEVICE, readout_mode='poisson_ipf')
        with patch.object(latent_store.LatentStore, 'read_condition', side_effect=AssertionError('perturbation read')):
            for model in (None, drift):
                predictors = [CellDriftingPredictor(directory, manifest, member, vae, drifting=model, **args)
                              for member, _ in members]
                ensemble = CellDriftingPredictor(directory, manifest, members, vae, drifting=model, **args)
                expected = sum(w * predictor.targets for w, predictor in zip(weights, predictors))
                torch.testing.assert_close(ensemble.targets, expected, rtol=0, atol=0)
                torch.testing.assert_close(ensemble.targets.sum(-1), torch.ones(len(ids)))
                if model is not None:
                    assert list(ensemble.drift_inputs.data.view_dims) == ['maccs']
                    assert ensemble.inputs.data.include_basal_in_latent
                    expected_anchor = sum(w * predictor.anchors for w, predictor in zip(weights, predictors))
                    torch.testing.assert_close(ensemble.anchors, expected_anchor)
                    latent_only = CellDriftingPredictor(directory, manifest, members, vae, drifting=model,
                                                  calibrate_mean=False, **args)
                    assert latent_only.targets is None
                    torch.testing.assert_close(latent_only.anchors, ensemble.anchors, atol=0, rtol=0)
                full = ensemble(SWD_SEEDS[0], ids)
                chunked = np.concatenate([ensemble(SWD_SEEDS[0], ids[:1]), ensemble(SWD_SEEDS[0], ids[1:])])
                np.testing.assert_array_equal(full, chunked)
                np.testing.assert_allclose(full.mean(axis=1) / 10000, expected.numpy(), atol=1e-3)
                report = tmp_path / ('shape.json' if model is None else 'drifting.json')
                mode_args = ['--dmso-shape-only'] if model is None else ['--drifting-ckpt', str(drift_path)]
                infer(['--root', str(tmp_path), '--pop-ckpt', *map(str, paths), '--ensemble-weights', '0.7', '0.3',
                       *mode_args, '--device', 'cpu', '--readout-mode', 'poisson_ipf', '--batch-size', '7',
                       '--out', str(report)], vae=vae)
                _check_report(report)


def run_all_tests():
    with TemporaryDirectory(prefix='celldrifting-route-c-') as path:
        for test in (test_per_dose_kernel_lopo_and_raw_positive, test_asymmetric_basal_gate,
                     test_route_c_forward_predict_latent_and_checkpoint, test_route_c_training_mixups_pds_ema_and_cell_wd,
                     test_drifting_swd_latent_and_ema_on_route_c, test_multi_ckpt_ensemble_predictor_and_cli):
            if test is test_asymmetric_basal_gate:
                test()
            else:
                directory = Path(path) / test.__name__
                directory.mkdir()
                test(directory)
            print(f'PASS {test.__name__}', flush=True)
    print('6 Route C tests passed', flush=True)


if __name__ == '__main__':
    run_all_tests()


def test_celldrifting_root_env_and_kernel_prior_fallback(tmp_path, monkeypatch):
    from celldrifting import resolve_root

    custom = tmp_path / 'custom_workspace'
    monkeypatch.setenv('CELLDRIFTING_ROOT', str(custom))
    assert resolve_root() == custom
    monkeypatch.delenv('CELLDRIFTING_ROOT', raising=False)
    default_root = resolve_root()
    assert (default_root / 'celldrifting' / '__init__.py').is_file()

    directory, _, _, _, n_drugs = _prepare_fixture(tmp_path, 8)
    with patch.object(drug_features, 'N_DRUGS', n_drugs):
        prior_path = build_drug_kernel_prior(tmp_path, views=VIEWS, kernel_mode='per_dose_pos')
        moved_path = Path('/nonexistent/previous_host/summaries') / Path(prior_path).name
        inputs = _PopulationInputs(directory, VIEWS, DEVICE, kernel_prior_path=str(moved_path))
        assert inputs.has_kernel_prior
        assert inputs.prior['sim_full'].shape == (n_drugs, len(DOSES))
        win_moved = r'C:\nonexistent\previous_host\summaries\\' + Path(prior_path).name
        inputs_win = _PopulationInputs(directory, VIEWS, DEVICE, kernel_prior_path=win_moved)
        assert inputs_win.prior['sim_full'].shape == (n_drugs, len(DOSES))
