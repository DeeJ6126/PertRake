"""Phase 4B kernel, regularization, and transport regression tests."""

import json
import math
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
from threadpoolctl import threadpool_limits

from celldrifting import GEN_DIR
from celldrifting.data import drug_features, latent_store
from celldrifting.evaluation.protocol import DOSES, SWD_SEEDS, TASKS
from celldrifting.model import encode_dose_features
from celldrifting.model.ablations import train_drifting as drifting_training
from celldrifting.model.ablations.drifting_net import TRANSPORT_TEMPERATURES, AnchoredDriftingNet
from celldrifting.model.ablations.drug_kernel import build_drug_kernel_prior
from celldrifting.model.ablations.route_b_pop import KernelHybridPopNet
from celldrifting.model.ablations.train_drifting import _TrainingClouds, _cache_anchors, _drifting_loss, train as train_drifting
from celldrifting.model.infer import CellDriftingPredictor, _load_drifting, main as infer
from celldrifting.model.pop_head import StructuredPopResponseNet, _PopulationInputs, _load_population
from celldrifting.model.train_pop import FastPopulationValidation, _drug_mixup, _parent_lopo_mask, train as train_pop
from tests.test_celldrifting import _MockVAE, _check_report, _prepare_fixture

VIEWS = ('ecfp4_count', 'maccs')
POP_CONFIG = dict(hidden_dim=16, view_dim=8, main_rank=6, res_rank=4, cell_rank=3)
DRIFT_CONFIG = dict(hidden_dim=16, attention_dim=8, drug_dim=8, drug_view_dim=4)


@pytest.fixture(autouse=True)
def small_thread_pools():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1, user_api='blas'):
            yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def kernel_data(tmp_path):
    rng = np.random.default_rng(11)
    directory = tmp_path / GEN_DIR
    for name in ('cohort', 'summaries', 'drug_features', latent_store.STORE_NAME):
        (directory / name).mkdir(parents=True)
    meta = pd.DataFrame(dict(drug_label=['a', 'a_salt', 'b', 'c', 'd', 'e', 'v', 'z'],
                             parent_group=['p', 'p', 'q', 'r', 's', 't', 'u', 'w'],
                             split=['train'] * 6 + ['validation', 'test'],
                             smiles_joined='CCCC', drug_idx=np.arange(8)))
    pools = pd.DataFrame(dict(dmso_pool_id=np.arange(5), line=['t0', 't0', 't1', 'v0', 'z0'],
                              plate=['a', 'b', 'b', 'c', 'd'], ls=['train'] * 3 + ['validation', 'test']))
    records = []
    for drug in meta.itertuples(index=False):
        paired = {'a': (0, 1, 2), 'a_salt': (0,), 'b': (0, 2), 'c': (0,),
                  'd': (1, 2), 'e': (0,), 'v': (3,), 'z': (4,)}[drug.drug_label]
        role = 'train' if drug.split == 'train' else drug.split + '_double_new'
        for pool in paired:
            for dose in DOSES[:-1] if drug.drug_label == 'e' else DOSES:
                records.append(dict(cond_id=3 * len(records) + 1, role=role, drug=drug.drug_label,
                                    parent_group=drug.parent_group, dose=dose, dmso_pool_id=pool,
                                    line=pools.line[pool], plate=pools.plate[pool]))
    conditions = pd.DataFrame(records)
    conditions.sample(frac=1, random_state=17).to_parquet(directory / 'cohort/conditions.parquet', index=False)
    pools.to_parquet(directory / 'cohort/dmso_pools.parquet', index=False)
    train = conditions.query('role == "train"').reset_index(drop=True)
    genes = rng.uniform(1, 10, (len(train), 9)).astype(np.float32)
    dmso = rng.uniform(1, 10, (len(pools), 9)).astype(np.float32)
    z = rng.normal(size=(len(train), 4)).astype(np.float32)
    dmso_z = rng.normal(size=(len(pools), 4)).astype(np.float32)
    np.save(directory / 'summaries/train_pert_means.npy', genes)
    np.save(directory / 'summaries/dmso_gene_means.npy', dmso)
    perm = rng.permutation(len(train))
    pool_order = rng.permutation(len(pools))
    np.savez(directory / 'summaries/latent_summaries.npz', train_cond_ids=train.cond_id.to_numpy()[perm],
             train_z_mean=z[perm], dmso_pool_ids=pools.dmso_pool_id.to_numpy()[pool_order],
             dmso_in_pert_z_mean=dmso_z[pool_order])
    raw_views = {name: rng.normal(size=(len(meta), width)).astype(np.float32)
                 for name, width in zip(VIEWS, (7, 5))}
    meta.to_csv(directory / 'drug_features' / drug_features.SMILES_FILE, index=False)
    np.savez(directory / 'drug_features/rdkit_features.npz', **drug_features._axis_arrays(meta), **raw_views)
    return directory, conditions, train, meta, raw_views, genes, dmso, z, dmso_z


def test_kernel_lopo_matches_brute_force_centered_ridge(tmp_path, kernel_data, monkeypatch):
    _, _, train, meta, views, gene, dmso, z, dmso_z = kernel_data
    monkeypatch.setattr(drug_features, 'N_DRUGS', len(meta))
    path = build_drug_kernel_prior(tmp_path, views=VIEWS, alphas=(0.03, 0.3, 3))
    with np.load(path) as archive:
        pack = dict(archive)
    parents = pack['parent_groups']
    ids = pd.Index(parents).get_indexer(meta.parent_group)
    assert set(pack['views']) == set(VIEWS)
    assert pack['view_weights'].sum() == pytest.approx(1)
    assert json.loads(str(pack['cv_metrics_json']))['n_folds'] == 5
    assert pack['gene_prior_full'].dtype == pack['z_prior_lopo'].dtype == np.float32

    parent_kernels, cross_kernels = [], []
    for values in views.values():
        values = values.astype(np.float64)
        fit = values[ids >= 0]
        rows = (values - fit.mean(axis=0)) / fit.std(axis=0)
        rows /= np.linalg.norm(rows, axis=1, keepdims=True)
        centers = np.stack([rows[ids == i].mean(axis=0) for i in range(len(parents))])
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        parent_kernels.append(centers @ centers.T)
        cross_kernels.append(rows @ centers.T)
    kernel = np.average(parent_kernels, weights=pack['view_weights'], axis=0)
    cross = np.average(cross_kernels, weights=pack['view_weights'], axis=0)
    np.testing.assert_allclose(pack['sim_full'], cross.max(axis=1).clip(0, 1), atol=1e-6)
    for drug, own in enumerate(ids):
        mask = np.arange(len(parents)) != own
        assert pack['sim_lopo'][drug] == pytest.approx(cross[drug, mask].max().clip(0, 1), abs=1e-6)

    gene_eff = np.log1p(gene.astype(np.float64)) - np.log1p(dmso[train.dmso_pool_id].astype(np.float64))
    z_eff = z.astype(np.float64) - dmso_z[train.dmso_pool_id]
    for d, dose in enumerate(DOSES):
        selected = train.dose.eq(dose)
        for name, effect in (('gene', gene_eff), ('z', z_eff)):
            keys = ['parent_group', 'line', 'drug']
            frame = pd.DataFrame(effect[selected], index=pd.MultiIndex.from_frame(train.loc[selected, keys]))
            averages = frame.groupby(level=keys).mean().groupby(level=keys[:2]).mean().groupby(level=keys[:1]).mean()
            obs = pd.Index(parents).get_indexer(averages.index)
            mu = averages.to_numpy().mean(axis=0)
            y = averages.to_numpy() - mu
            ridge = kernel[np.ix_(obs, obs)] + float(pack['alpha']) * np.eye(len(obs))
            full, lopo = pack[name + '_prior_full'][:, d], pack[name + '_prior_lopo'][:, d]
            np.testing.assert_allclose(full, cross[:, obs] @ np.linalg.solve(ridge, y) + mu, atol=1e-5)
            np.testing.assert_array_equal(lopo[~np.isin(ids, obs)], full[~np.isin(ids, obs)])
            for i, own in enumerate(obs):
                keep = np.arange(len(obs)) != i
                expected = kernel[own, obs[keep]] @ np.linalg.solve(ridge[np.ix_(keep, keep)], y[keep]) + mu
                for sample in lopo[ids == own]:
                    np.testing.assert_allclose(sample, expected, atol=1e-5)


def test_kernel_ignores_all_heldout_perturbations_and_latents(tmp_path, monkeypatch):
    directory, conditions, _, _, n_drugs = _prepare_fixture(tmp_path, 8)
    monkeypatch.setattr(drug_features, 'N_DRUGS', n_drugs)
    cohort = directory / 'cohort'
    latent_dir = directory / latent_store.STORE_NAME
    held = conditions.role.ne('train')
    latent_names = [*(f'{role}.fp16.npy' for role in conditions.loc[held, 'role'].unique()),
                    'dmso_validation.fp16.npy', 'dmso_test.fp16.npy']
    for name in latent_names:
        if not (latent_dir / name).exists():
            np.save(latent_dir / name, np.ones((16, 8), dtype=np.float16))
    original = build_drug_kernel_prior(tmp_path, views=VIEWS).read_bytes()

    file_ids = np.load(cohort / 'source_file_id.npy')
    file_rows = np.load(cohort / 'source_row_in_file.npy')
    held_rows = np.concatenate([np.arange(lo, hi) for lo, hi in
                                conditions.loc[held, ['start_row', 'stop_row']].itertuples(index=False, name=None)])
    for file_id, relative in pd.read_csv(cohort / 'file_manifest.csv').itertuples(index=False, name=None):
        path = directory / relative
        raw = pd.read_parquet(path)
        rows = file_rows[held_rows[file_ids[held_rows] == file_id]]
        raw.loc[rows, 'expressions'] = raw.loc[rows, 'expressions'].map(np.zeros_like)
        raw.to_parquet(path, index=False)
    conditions.loc[held, ['line', 'plate', 'drug', 'parent_group']] = 'corrupt'
    conditions.loc[held, ['dose', 'dmso_pool_id']] = -1
    conditions.to_parquet(cohort / 'conditions.parquet', index=False)
    for name in latent_names:
        (latent_dir / name).write_bytes(b'invalid latent store')
    summaries = directory / 'summaries'
    pools = pd.read_parquet(cohort / 'dmso_pools.parquet')
    held_pools = pools.loc[pools.ls.ne('train'), 'dmso_pool_id'].to_numpy()
    means = np.load(summaries / 'dmso_gene_means.npy')
    means[held_pools] = np.nan
    np.save(summaries / 'dmso_gene_means.npy', means)
    with np.load(summaries / 'latent_summaries.npz') as archive:
        pack = dict(archive)
    pack['dmso_in_pert_z_mean'][np.isin(pack['dmso_pool_ids'], held_pools)] = np.nan
    np.savez(summaries / 'latent_summaries.npz', **pack)
    out = tmp_path / 'rebuilt.npz'
    build_drug_kernel_prior(tmp_path, views=list(VIEWS), out=out)
    assert out.read_bytes() == original


def _population_batch():
    dose, idx = encode_dose_features(DOSES)
    return dict(dmso_z_mean=torch.randn(3, 8), dmso_z_std=torch.rand(3, 8), dmso_pca64=torch.randn(3, 4),
                drug_feats={'fp': torch.randn(3, 5)}, dose_feats=dose, dose_idx=idx,
                dmso_cp10k=10000 * torch.randn(3, 12).softmax(dim=-1))


def test_hybrid_forward_gradient_flow_and_checkpoint(tmp_path):
    torch.manual_seed(23)
    model = KernelHybridPopNet(dict(fp=5), n_genes=12, latent_dim=8, pca_dim=4, dropout=0,
                               feature_noise_std=0, view_dropout=0, **POP_CONFIG,
                               kernel_prior_path=tmp_path / 'prior.npz')
    batch = _population_batch() | dict(prior_gene=torch.randn(3, 12) * 0.2, prior_z=torch.randn(3, 8),
                                       prior_sim=torch.tensor([0., 0.5, 1.]))
    output = model.eval()(**batch)
    assert set(output) == {'delta_log1p', 'pred_cp10k', 'delta_z', 'view_weights', 'dose_gate'}
    torch.testing.assert_close(output['delta_log1p'], batch['prior_gene'], atol=0.003, rtol=0)
    torch.testing.assert_close(output['delta_z'], batch['prior_z'], atol=0.003, rtol=0)
    torch.testing.assert_close(output['pred_cp10k'].sum(-1), torch.full((3,), 10000.))

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(2):
        optimizer.zero_grad()
        output = model(**batch)
        (output['delta_log1p'].square().mean() + output['delta_z'].square().mean()).backward()
        for parameter in (model.prior_scale_gene.weight, model.prior_scale_z.weight, model.W_cell_gain,
                          model.cell_gain_z[-1].weight, model.res_gate_net[0].weight,
                          model.drug_encoder.proj['fp'][1].weight, model.cell_encoder[1].weight):
            assert torch.isfinite(parameter.grad).all() and torch.count_nonzero(parameter.grad)
        optimizer.step()
    # Zero-start output matrices let gradients reach their input projections after the first update.
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    for parameter in (model.cell_gain_proj[0].weight, model.cell_gain_z[0].weight, model.r_dose[0].weight):
        assert torch.count_nonzero(parameter.grad)

    latent = {name: value for name, value in batch.items() if name != 'dmso_cp10k'}
    torch.testing.assert_close(model.predict_latent(**latent), model(**batch)['delta_z'], rtol=0, atol=0)
    path = tmp_path / 'population.pt'
    torch.save(dict(model=model.state_dict(), config=model.config, model_type='route_b'), path)
    restored = _load_population(path, 'cpu')
    assert isinstance(restored, KernelHybridPopNet) and not restored.training
    assert restored.config == model.config
    for name, expected in model(**batch).items():
        torch.testing.assert_close(restored(**batch)[name], expected, rtol=0, atol=0)


def test_route_a_legacy_checkpoint_and_regularized_head(tmp_path):
    args = dict(view_dims=dict(fp=5), n_genes=12, latent_dim=8, pca_dim=4, **POP_CONFIG)
    model = StructuredPopResponseNet(**args).eval()
    legacy = tmp_path / 'legacy.pt'
    torch.save(dict(model=model.state_dict(), config=args), legacy)
    batch = _population_batch()
    restored = _load_population(legacy, 'cpu')
    assert not restored.config['normalize_drug_views'] and restored.config['drug_only_rank'] == 0
    assert restored.config['interaction_dropout'] == 0
    for name, expected in model(**batch).items():
        torch.testing.assert_close(restored(**batch)[name], expected, rtol=0, atol=0)

    regularized = StructuredPopResponseNet(**args, normalize_drug_views=True,
                                           drug_only_rank=4, interaction_dropout=0.35).eval()
    with patch.object(regularized.drug_encoder.proj['fp'], 'forward',
                      wraps=regularized.drug_encoder.proj['fp'].forward) as projection:
        regularized(**batch)['delta_log1p'].sum().backward()
        torch.testing.assert_close(projection.call_args.args[0].norm(dim=-1), torch.ones(3))
    assert regularized.inter_drop.p == 0.35
    assert regularized.W_drug_only.shape == (4, 12) and torch.count_nonzero(regularized.W_drug_only.grad)


def test_drug_mixup_is_matched_and_closes_log_targets():
    conditions = pd.DataFrame(dict(line=['a', 'a', 'a', 'b'], plate=['m', 'm', 'n', 'm'],
                                   dose=[0.05, 0.05, 0.05, 0.5], parent_group=['a', 'b', 'a', 'c']))
    true = torch.tensor([[1000., 9000.], [8000., 2000.], [5000., 5000.], [3000., 7000.]])
    drug = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    features = dict(drug_feats={'fp': drug, 'other': 2 * drug})
    rng = np.random.default_rng(9)
    mixed_true, mixed_z = _drug_mixup(features, true, drug, conditions, rng, 1.0)
    assert torch.all(mixed_z[:2] != drug[:2])
    torch.testing.assert_close(mixed_z[2:], drug[2:], rtol=0, atol=0)
    torch.testing.assert_close(mixed_true[2:], true[2:], rtol=0, atol=0)
    torch.testing.assert_close(features['drug_feats']['fp'], mixed_z)
    torch.testing.assert_close(features['drug_feats']['other'], 2 * mixed_z)
    lam = (mixed_z[:2, 0] - drug[[1, 0], 0]) / (drug[:2, 0] - drug[[1, 0], 0])
    expected = torch.lerp(true[[1, 0]].log1p(), true[:2].log1p(), lam[:, None]).expm1()
    torch.testing.assert_close(mixed_true[:2], 10000 * expected / expected.sum(-1, keepdim=True))
    mask = _parent_lopo_mask(conditions, rng, 0.5)
    assert mask[0] == mask[2]


def test_dmso_transport_initial_output_and_variance_gradient():
    torch.manual_seed(8)
    model = AnchoredDriftingNet(dict(fp=5), latent_dim=8, dropout=0, source_mode='dmso_transport',
                                **DRIFT_CONFIG).eval()
    batch = _population_batch()
    x0, controls, anchor = torch.randn(3, 6, 8), torch.randn(3, 9, 8), torch.randn(3, 8)
    args = (x0, controls, batch['drug_feats'], batch['dose_feats'], anchor)
    torch.testing.assert_close(model(*args), x0, atol=0.01, rtol=0)
    real = x0 * 2
    with patch.object(drifting_training, 'multi_temp_drift',
                      side_effect=lambda estimate, *_: torch.zeros_like(estimate)):
        total, drift, _, std = _drifting_loss(model, (real, *args), TRANSPORT_TEMPERATURES, 0.0, 1.0)
    assert drift == 0 and std > 0
    torch.testing.assert_close(total, std)
    total.backward()
    assert torch.count_nonzero(model.residual_head[-1].weight.grad)


def test_route_b_end_to_end_and_route_a_regularized_training(tmp_path, monkeypatch):
    directory, conditions, ref, width, n_drugs = _prepare_fixture(tmp_path, 8)
    monkeypatch.setattr(drug_features, 'N_DRUGS', n_drugs)
    prior_path = build_drug_kernel_prior(tmp_path, views=VIEWS)
    device = torch.device('cpu')
    train = conditions.query('role == "train"').reset_index(drop=True)
    inputs = _PopulationInputs(directory, dict.fromkeys(VIEWS), device, kernel_prior_path=prior_path)
    rows = inputs.bind(train)
    span = slice(0, len(train))
    mask = train.parent_group.eq(train.parent_group.iloc[0]).to_numpy()
    both = rows.batch(span, lopo_mask=mask, latent_only=True)
    full, lopo = rows.batch(span), rows.batch(span, lopo_mask=np.ones(len(train), dtype=bool))
    for name in ('prior_gene', 'prior_z', 'prior_sim'):
        torch.testing.assert_close(both[name][mask], lopo[name][mask], rtol=0, atol=0)
        torch.testing.assert_close(both[name][~mask], full[name][~mask], rtol=0, atol=0)
    assert not torch.equal(full['prior_gene'][mask], lopo['prior_gene'][mask])

    common = dict(views=VIEWS, device='cpu', max_steps=2, batch_size=16, n_contexts=4, n_drugs=3,
                  model_config=POP_CONFIG)
    route_a = tmp_path / 'pop-a'
    optimizers = []
    adamw = torch.optim.AdamW

    def record_optimizer(*args, **kwargs):
        optimizer = adamw(*args, **kwargs)
        optimizers.append(optimizer)
        return optimizer

    with patch.object(torch.optim, 'AdamW', side_effect=record_optimizer):
        history = train_pop(tmp_path, out_dir=route_a, normalize_drug_views=True, drug_only_rank=4,
                            interaction_dropout=0.35, drug_weight_decay=0.3, drug_mixup_prob=0.5, **common)
    assert math.isfinite(history[-1]['fast_val_score'])
    assert [group['weight_decay'] for group in optimizers[0].param_groups] == [0.3, 0.01]
    assert len({group['lr'] for group in optimizers[0].param_groups}) == 1
    regularized = _load_population(route_a / 'best.pt', device)
    assert torch.count_nonzero(regularized.W_drug_only)

    out = tmp_path / 'pop-b'
    history = train_pop(tmp_path, out_dir=out, model_type='route_b', p_lopo=1.0, **common)
    for checkpoint in ('best.pt', 'latest.pt'):
        state = torch.load(out / checkpoint, map_location='cpu', weights_only=True)
        assert state['model_type'] == 'route_b' and state['config']['kernel_prior_path'] == str(prior_path)
    pop_path = out / 'best.pt'
    population = _load_population(pop_path, device)
    validation = FastPopulationValidation(ref, inputs)
    score, tasks = validation.score_details(population, 256)
    assert score == pytest.approx(history[-1]['fast_val_score']) and set(tasks) == set(TASKS)
    assert all(math.isfinite(value) for value in tasks.values())

    torch.manual_seed(12)
    vae = _MockVAE(8, width)
    manifest = validation.manifest.iloc[:4]
    ids = manifest.cond_id.to_numpy()
    readout = CellDriftingPredictor(directory, manifest, population, vae, device=device, readout_mode='poisson_ipf')
    samples = readout(SWD_SEEDS[0], ids)
    np.testing.assert_array_equal(samples[:1], readout(SWD_SEEDS[0], ids[:1]))
    np.testing.assert_allclose(samples.mean(axis=1) / 10000, readout.targets.numpy(), atol=1e-3)

    anchors = _cache_anchors(population, rows, 256)
    clouds = _TrainingClouds(directory, train, rows, anchors)
    real, x0, _, _, _, group_anchors = clouds.draw(np.random.default_rng(3), torch.Generator().manual_seed(4),
                                                   3, 8, source_mode='dmso_transport', jitter_std=0.0)
    assert real.shape == x0.shape and x0.std(dim=1).max() > 0
    torch.testing.assert_close(x0.mean(dim=1), group_anchors, atol=1e-6, rtol=0)

    drift = tmp_path / 'drift'
    drift_args = dict(pop_ckpt=pop_path, out_dir=drift, device='cpu', groups=3, cells=8, val_every=1,
                      val_conditions=4, vae=vae, readout_mode='poisson_ipf', eval_official=False,
                      source_mode='dmso_transport', jitter_std=0.03, lambda_std=0.2)
    history = train_drifting(tmp_path, max_steps=1, model_config=DRIFT_CONFIG, **drift_args)
    assert math.isfinite(history[-1]['validation_value']) and history[-1]['std_loss'] > 0
    with pytest.raises(ValueError, match='source mode or jitter'):
        train_drifting(tmp_path, max_steps=2, resume=True, **(drift_args | dict(jitter_std=0.02)))
    assert train_drifting(tmp_path, max_steps=2, resume=True, **drift_args)[-1]['step'] == 2
    drift_path = drift / 'best.pt'
    transport = _load_drifting(drift_path, device)
    assert transport.source_mode == 'dmso_transport' and transport.jitter_std == 0.03
    readout = CellDriftingPredictor(directory, manifest, population, vae, device=device,
                               drifting=transport, readout_mode='poisson_ipf')
    full = readout(SWD_SEEDS[0], ids)
    chunks = np.concatenate([readout(SWD_SEEDS[0], ids[:1]), readout(SWD_SEEDS[0], ids[1:])])
    np.testing.assert_array_equal(full, chunks)
    np.testing.assert_allclose(full.sum(axis=-1), 10000, atol=2e-3)
    report = tmp_path / 'transport.json'
    with patch.object(latent_store.LatentStore, 'read_condition', side_effect=AssertionError('perturbation read')):
        infer(['--root', str(tmp_path), '--pop-ckpt', str(pop_path), '--drifting-ckpt', str(drift_path),
               '--device', 'cpu', '--readout-mode', 'poisson_ipf', '--batch-size', '7', '--out', str(report)], vae=vae)
    _check_report(report)
