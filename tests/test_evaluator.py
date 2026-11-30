"""Protocol tests runnable under pytest and directly without pytest."""

import json
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse, stats
from threadpoolctl import threadpool_limits

from celldrifting.data import fit_pca
from celldrifting.evaluation import build_reference, evaluate
from celldrifting.evaluation.aggregate import aggregate_scores
from celldrifting.evaluation.metrics import (VARIANCE_FLOOR, _drug_pds, condition_errors, condition_tables, group_metrics,
                                             normalize_predictions, pca_project, select_top_k_degs,
                                             swd, wilcoxon_pvalues)
from celldrifting.evaluation.protocol import (CORR_METRICS, DOSES, ERROR_METRICS, METRIC_NAMES, METRIC_WEIGHTS,
                                              N_PRED_CELLS, PUBLIC_COLUMNS, RATE_METRICS, SPLIT_ROLES,
                                              SUPPLEMENT_ROLES, SWD_SEEDS, TASKS)


@contextmanager
def _raises(error, message):
    try:
        yield
    except error as exc:
        assert message in str(exc), str(exc)
    else:
        raise AssertionError(f'Expected {error.__name__}: {message}')


def test_wilcoxon_unequal_matches_scipy():
    rng = np.random.default_rng(91)
    kernel = Path(evaluate.__file__).with_name('wilcoxon_eval.so')
    modes = (False, True, None) if kernel.is_file() else (False, None)
    for n_t, n_c in ((1, 9), (21, 42), (4200, 8051)):
        treated = rng.choice([0., 1., 2., 3.], (n_t, 12), p=[.91, .03, .04, .02])
        controls = rng.choice([0., 1., 2., 3.], (n_c, 12), p=[.98, .01, .005, .005])
        treated[:, 0] = controls[:, 0] = 0
        treated[:, 1] = controls[:, 1] = 3
        treated[0, 2] = controls[-1, 2] = 2
        with np.errstate(invalid='ignore', divide='ignore'):
            expected = stats.mannwhitneyu(treated, controls, axis=0, alternative='two-sided',
                                          method='asymptotic', use_continuity=False).pvalue
        matrices = sparse.csc_matrix(treated), sparse.csc_matrix(controls)
        for use_cpp in modes:
            got = wilcoxon_pvalues(*matrices, use_cpp=use_cpp)
            np.testing.assert_allclose(got, np.nan_to_num(expected, nan=1.0), rtol=1e-12, atol=1e-14)
    treated = np.ones((20, 55))
    controls = np.ones((35, 55))
    treated[:, :52] = 5
    treated[:9, 52] = 10_000
    treated[9:, 52] = controls[:, 52] = 0
    ensembl = np.array([f'ENSG{i:04d}' for i in range(55)][::-1])
    for use_cpp in modes:
        control = sparse.csc_matrix(controls)
        indices, count = select_top_k_degs(sparse.csc_matrix(treated), control, ensembl, use_cpp=use_cpp)
        assert indices.dtype == np.int32 and isinstance(count, np.uint8) and count == 50
        np.testing.assert_array_equal(indices, np.arange(51, 1, -1))
        small = treated.copy()
        small[:, 3:52] = 1
        indices, count = select_top_k_degs(sparse.csc_matrix(small), control, ensembl, use_cpp=use_cpp)
        assert count == 3
        np.testing.assert_array_equal(indices[:count], [2, 1, 0])
        np.testing.assert_array_equal(indices[count:], -1)
        indices, count = select_top_k_degs(control[:20], control, ensembl, use_cpp=use_cpp)
        assert count == 0
        np.testing.assert_array_equal(indices, -1)


def _cp10k(values):
    return values.astype(np.float64) * (10_000.0 / values.sum(axis=1, dtype=np.float64))[:, None]


def _fixture(root, *, expanded, plate_shards=0):
    rng = np.random.default_rng(975)
    n_genes = 68
    cohort = root / 'cohort'
    cohort.mkdir()
    axis = pd.DataFrame(dict(gene_index=np.arange(n_genes), token_id=np.arange(3, n_genes + 3),
                             ensembl_id=[f'ENSG{i:06d}' for i in range(n_genes)]))
    axis.iloc[::-1].to_csv(root / 'gene_axis_14000.csv', index=False)
    n_files = 2 * (plate_shards + 1) if plate_shards else 3
    raw = [[] for _ in range(n_files)]
    files = [f'raw-{i}.parquet' for i in range(len(raw))]
    rows, locations, all_counts, heldout = [], [], {}, []
    pools = []
    for split, names in [('train', ('t0', 't1')), ('validation', ('v0', 'v1')), ('test', ('z0', 'z1'))]:
        for line in names:
            for plate in ('a', 'b'):
                pool_id = len(pools)
                pools.append(dict(dmso_pool_id=pool_id, ls=split, line=line, plate=plate,
                                  dmso_n=16 + pool_id % 7))
    pool_lookup = {(pool['line'], pool['plate']): pool for pool in pools}
    role_lines = {'train': ('t0', 't1')}
    for split, prefix in [('validation', 'v'), ('test_locked', 'z')]:
        roles = SPLIT_ROLES[split][:4]
        for role, code in zip(roles, ('t', prefix, 't', prefix)):
            role_lines[role] = (f'{code}0', f'{code}1')
    role_lines.update(dict(zip(SUPPLEMENT_ROLES, (('v0', 'v1'), ('z0', 'z1')))))
    if not expanded:
        role_lines = {key: role_lines[key] for key in ('train', 'validation_new_drug')}
    for role, lines in sorted(role_lines.items()):
        for l, line in enumerate(lines):
            for p, plate in enumerate(('a', 'b')):
                pool = pool_lookup[line, plate]
                for parent, forms in enumerate((('a0', 'a1'), ('b0',))):
                    for form in forms:
                        if p and form != 'a0':
                            continue
                        for d, dose in enumerate(DOSES):
                            cond = len(rows)
                            n = 14 + (cond % 5) + plate_shards
                            counts = rng.integers(1, 25, size=(n, n_genes), dtype=np.int32)
                            counts[:, parent * 4:parent * 4 + 4] += 100 + 35 * d
                            counts[:, 12 + l * 3:15 + l * 3] += 85 + 5 * p
                            members = []
                            for i, values in enumerate(counts):
                                if not plate_shards:
                                    f = (i + cond) % len(raw)
                                elif role == 'train':
                                    f = 2 * plate_shards + p
                                else:
                                    f = p * plate_shards + (i + cond) % plate_shards
                                entry = dict(genes=axis.token_id.to_list(), expressions=values.tolist())
                                members.append((f, len(raw[f]), values))
                                raw[f].append(entry)
                                if role != 'train':
                                    heldout.append(entry)
                            members.sort(key=lambda row: row[:2])
                            start = len(locations)
                            locations.extend(row[:2] for row in members)
                            all_counts[cond] = np.stack([row[2] for row in members])
                            rows.append(dict(cond_id=cond, role=role, ls=pool['ls'], line=line, plate=plate,
                                             drug=f'{role}-{form}', parent_group=f'{role}-{parent}', dose=dose,
                                             n_cells=n, dmso_pool_id=pool['dmso_pool_id'], dmso_n=pool['dmso_n'],
                                             start_row=start, stop_row=start + n))
    conditions = pd.DataFrame(rows)
    for name, records in zip(files, raw):
        pq.write_table(pa.Table.from_pylist(records), root / name, row_group_size=59)
    pd.DataFrame(dict(file_id=np.arange(len(files)), rel_path=files)).to_csv(cohort / 'file_manifest.csv', index=False)
    conditions.to_parquet(cohort / 'conditions.parquet', index=False)
    pd.DataFrame(pools).to_parquet(cohort / 'dmso_pools.parquet', index=False)
    (cohort / 'cohort.complete.json').write_text(json.dumps(dict(root='..', gene_axis='../gene_axis_14000.csv')),
                                               encoding='utf-8')
    loc = np.asarray(locations)
    order = np.lexsort((loc[:, 1], loc[:, 0]))
    arrays = dict(source_file_id=loc[:, 0].astype(np.uint16), source_row_in_file=loc[:, 1].astype(np.uint32),
                  file_sorted_dest=order.astype(np.int64), file_sorted_rows=loc[order, 1].astype(np.uint32),
                  file_offsets=np.r_[0, np.bincount(loc[:, 0]).cumsum()])
    for name, array in arrays.items():
        np.save(cohort / f'{name}.npy', array)
    dmso_counts = defaultdict(list)
    if expanded:
        for directory, splits in [('vae', ('train', 'validation')), ('test-vae', ('test',))]:
            directory = root / directory
            directory.mkdir()
            axis.to_csv(directory / 'genes.csv', index=False)
            shards, strata = [], []
            for split in splits:
                split_dir = directory / split
                split_dir.mkdir()
                samples = []
                for pool in pools:
                    if pool['ls'] != split:
                        continue
                    pid = pool['dmso_pool_id']
                    stratum = 100 - pid * 2
                    strata.append(dict(stratum=stratum, **pool))
                    counts = rng.integers(1, 20, size=(pool['dmso_n'], n_genes), dtype=np.int32)
                    counts[:, 31 + pid % 3] += 40
                    samples.extend((pid, stratum, row) for row in counts)
                samples = [samples[i] for i in rng.permutation(len(samples))]
                for shard, part in enumerate((samples[::2], samples[1::2])):
                    stem = split_dir / f'{shard:03d}'
                    matrix = sparse.csr_matrix(np.stack([entry[2] for entry in part]))
                    np.savez(stem.with_suffix('.npz'), counts=matrix.data, indices=matrix.indices, indptr=matrix.indptr)
                    pd.DataFrame(dict(stratum=[entry[1] for entry in part])).to_parquet(stem.with_suffix('.parquet'))
                    shards.append(dict(role=split, shard=shard, rows=len(part)))
                    for pid, _, row in part:
                        dmso_counts[pid].append(row)
            pd.DataFrame(shards[::-1]).to_csv(directory / 'shards.csv', index=False)
            pd.DataFrame(strata[::-1]).to_csv(directory / 'strata.csv', index=False)
    return cohort, conditions, all_counts, dmso_counts, (files, raw, heldout)


def _load_pca(path):
    with np.load(path) as archive:
        return dict(archive)


def test_streamed_pca_and_swd_parity(tmp_path):
    cohort, conditions, counts, _, (files, raw, heldout) = _fixture(tmp_path, expanded=False)
    pca_path = fit_pca.main(['--cohort-dir', str(cohort), '--workers', '2', '--batch-size', '13'])
    pca = _load_pca(pca_path)
    train = _cp10k(np.concatenate([counts[c] for c in conditions.loc[conditions.role == 'train', 'cond_id']]))
    x = np.log1p(train)
    center = x.mean(axis=0)
    _, singular, components = np.linalg.svd((x - center) / np.sqrt(len(x)), full_matrices=False)
    basis = components[:64].T
    basis *= np.sign(basis[np.abs(basis).argmax(axis=0), np.arange(64)])
    scale = np.maximum(singular[:64], 1e-6)
    directions = np.random.default_rng(42).normal(size=(128, 64))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    assert pca['n_cells'] == len(x)
    np.testing.assert_allclose(pca['center'], center, atol=1e-12)
    np.testing.assert_allclose(pca['eigvals'], singular[:64] ** 2, atol=1e-12)
    np.testing.assert_allclose(pca['scale'], scale, atol=1e-12)
    np.testing.assert_allclose(pca['basis'], basis, atol=1e-9)
    np.testing.assert_array_equal(pca['directions'], directions)
    expected = ((x - center) @ basis) / scale
    projected = pca_project(train, pca).astype(np.float32)
    np.testing.assert_allclose(projected, expected, atol=1e-6)
    expected_swd = np.mean(np.abs(np.sort(expected[:17] @ directions.T, axis=0)
                                  - np.sort(expected[17:34] @ directions.T, axis=0)))
    np.testing.assert_allclose(swd(projected[:17], projected[17:34], directions), expected_swd, atol=1e-5)
    for entry in heldout:
        entry['expressions'] = [100_000] + [0] * 67
    for name, rows in zip(files, raw):
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / name, row_group_size=59)
    after = _load_pca(fit_pca.fit_pca(cohort, tmp_path / 'after.npz', workers=2, batch_size=13))
    for key in pca:
        np.testing.assert_array_equal(pca[key], after[key])


def _hand_tables(seed_index):
    cases = [
        # line, parent, drug, plate, dose offsets, true amplitudes, model errors, baseline errors
        ('A', 'p', 'a', 'x', (0, 1, 2), (100, 200, 300), (0, 2, 4), (1, 1, 1)),
        ('A', 'p', 'a', 'y', (0,), (180,), (8,), (3,)),
        ('A', 'p', 'b', 'x', (0, 1, 2), (120, 220, 320), (2, 0, 0), (2, 2, 2)),
        ('B', 'p', 'a', 'x', (0, 1, 2), (200, 300, 400), (1, 1, 1), (4, 4, 4)),
        ('A', 'q', 'c', 'x', (0, 1, 2), (300, 400, 500), (4, 4, 4), (2, 2, 2)),
        ('B', 'q', 'c', 'x', (0, 1, 2), (400, 500, 600), (0, 0, 0), (0, 0, 0)),
        ('A', 'r', 'd', 'x', (0, 1, 2), (900, 1000, 1100), (6, 8, 10), (1, 3, 5)),
    ]
    manifest, real, predicted = [], [], []
    names = ('population_log1p_mae', 'swd', 'deg_log1p_rmse', 'deg_sign_acc')
    errors = {name: [] for name in names}
    expected = {name: [] for name in names}
    dmso = np.full((1, 2), 5000.)
    for multiplier, task in enumerate(TASKS, 1):
        factor = multiplier * (seed_index + 1)
        for line, parent, drug, plate, doses, means, model, baseline in cases:
            for dose_idx, a, e, b in zip(doses, means, model, baseline):
                i = len(manifest)
                n_cells = 3 + i % 11
                manifest.append(dict(local_idx=i, cond_id=1000 + i, task=task, line=line, parent_group=parent,
                                     drug=drug, dose=DOSES[dose_idx], plate=plate, dmso_pool_id=0,
                                     n_cells=n_cells, dmso_n=7, m_swd=min(n_cells, 7)))
                unit = np.array([.001, -.001])
                log_mean = np.log1p(dmso[0]) + a * unit
                mean = np.expm1(log_mean)
                pred = np.expm1(log_mean + factor * e * unit)
                base = np.expm1(log_mean + b * unit)
                eligible = (line, drug, plate, dose_idx) != ('A', 'a', 'x', 0)
                deg = np.array([0], dtype=np.int32) if eligible else np.empty(0, dtype=np.int32)
                real.append(mean)
                predicted.append(pred)
                population, deg_error, deg_sign = condition_errors(pred, mean, base, dmso[0], deg)
                errors['population_log1p_mae'].append(population)
                errors['deg_log1p_rmse'].append(deg_error)
                errors['deg_sign_acc'].append(deg_sign)
                pair = (.001 * factor * e, .001 * b)
                expected['population_log1p_mae'].append(pair)
                expected['deg_log1p_rmse'].append(pair if eligible else (np.nan, np.nan))
                expected['deg_sign_acc'].append((1.0 if eligible else np.nan, np.nan))
                target_pc = np.zeros((min(n_cells, 7), 1))
                errors['swd'].append((swd(target_pc, target_pc + 2 * factor * e, np.ones((1, 1))),
                                      swd(target_pc, target_pc + 3 * b, np.ones((1, 1)))))
                expected['swd'].append((2 * factor * e, 3 * b))
    manifest = pd.DataFrame(manifest)
    tables = condition_tables(manifest, errors)
    for name, values in expected.items():
        np.testing.assert_allclose(tables[name][['model_value', 'baseline_value']], values, atol=1e-12)
    tables.update(group_metrics(manifest, np.stack(predicted), np.stack(real), dmso))
    raw_dose = {('A', 'a'): (2., 80.), ('A', 'b'): (1., 100.), ('B', 'a'): (0., 100.),
                ('A', 'c'): (0., 100.), ('B', 'c'): (0., 100.), ('A', 'd'): (2., 100.)}
    for row in tables['dose_delta_log1p_rmse'].itertuples():
        e, b = raw_dose[row.line, row.drug]
        expected_error = e * (TASKS.index(row.task) + 1) * (seed_index + 1)
        np.testing.assert_allclose((row.model_value, row.baseline_value),
                                   (.001 * expected_error, .001 * b), atol=1e-12)
        assert row.valid
    for name, excluded in [('drug_spec_pearson', lambda row: row.plate == 'y'),
                           ('drug_pds', lambda row: row.plate == 'y'),
                           ('line_spec_pearson', lambda row: row.parent_group == 'r')]:
        for row in tables[name].itertuples():
            assert np.isnan(row.baseline_value)
            if excluded(row):
                assert not row.valid and np.isnan(row.model_value)
            else:
                assert row.valid
                np.testing.assert_allclose(row.model_value, 1.0, atol=1e-12)
    return tables


def test_hand_calculated_hierarchy_and_edge_cases():
    weights = dict(population_log1p_mae=(10, 10, 10, 10), swd=(15, 15, 15, 15),
                   deg_log1p_rmse=(10, 10, 10, 10), dose_delta_log1p_rmse=(15, 15, 15, 15),
                   deg_sign_acc=(5, 5, 5, 5), drug_spec_pearson=(30, 10, 20, 20),
                   line_spec_pearson=(10, 30, 20, 20), drug_pds=(5, 5, 5, 5))
    assert METRIC_NAMES == tuple(weights)
    assert METRIC_WEIGHTS == {name: dict(zip(TASKS, row)) for name, row in weights.items()}
    assert np.sum(list(weights.values()), axis=0).tolist() == [100] * len(TASKS)
    tables = {seed: _hand_tables(i) for i, seed in enumerate(SWD_SEEDS)}
    report = aggregate_scores(tables)
    assert all(row.model_value == row.baseline_value == 0
               for row in tables[SWD_SEEDS[0]]['population_log1p_mae'].query('line == "B" and drug == "c"').itertuples())
    hierarchy = [(31 / 12, 19 / 9, 19, 19), (31 / 6, 19 / 3, 19, 19),
                 (97 / 36, 77 / 36, 18, 19), (7 / 12, 295 / 3, 6, 6)]
    task_scores = []
    for k, task in enumerate(TASKS, 1):
        metrics = report['tasks'][task]['metrics']
        exact = []
        for name, (factor, baseline, valid, eligible) in zip(ERROR_METRICS, hierarchy):
            if name != 'swd':
                factor, baseline = .001 * factor, .001 * baseline
            mean = factor * k * 2
            score = 100 * baseline / (baseline + mean)
            exact.append(score)
            metric = metrics[name]
            np.testing.assert_allclose([metric['model_value'], metric['baseline_value'], metric['score']],
                                       [mean, baseline, score])
            assert metric['coverage'] == dict(valid_items=valid * 3, total_items=eligible * 3)
            for s, seed in enumerate(SWD_SEEDS, 1):
                per_seed = metric['per_seed'][seed]
                np.testing.assert_allclose([per_seed['model_value'], per_seed['baseline_value']],
                                           [factor * k * s, baseline])
                assert per_seed['valid_items'] == valid and per_seed['total_items'] == eligible
        for name, valid, eligible in [('deg_sign_acc', 18, 19), ('drug_spec_pearson', 15, 16),
                                      ('line_spec_pearson', 12, 15), ('drug_pds', 15, 16)]:
            metric = metrics[name]
            assert metric['baseline_value'] is None
            assert metric['coverage'] == dict(valid_items=valid * 3, total_items=eligible * 3)
            np.testing.assert_allclose([metric['model_value'], metric['score']], [1, 100])
        task_score = np.dot([.10, .15, .10, .15], exact) + 50
        task_scores.append(task_score)
        np.testing.assert_allclose(report['tasks'][task]['score'], task_score)
    np.testing.assert_allclose(report['overall_score'], np.mean(task_scores))
    items = pd.concat([tables[seed]['population_log1p_mae'].query('task == "new_drug"') for seed in SWD_SEEDS])
    item_scores = [100 * b / (b + e) if b + e else 100 for e, b in zip(items.model_value, items.baseline_value)]
    metric = report['tasks']['new_drug']['metrics']['population_log1p_mae']
    assert not np.isclose(metric['score'], np.mean(item_scores))
    seed_scores = [100 * (19 / 9) / (19 / 9 + s * 31 / 12) for s in (1, 2, 3)]
    assert not np.isclose(metric['score'], np.mean(seed_scores))

    # Unequal line coverage makes changing the line/parent order observable.
    for seed in SWD_SEEDS:
        line = tables[seed]['line_spec_pearson']
        patch = (line.task == 'new_drug') & (line.line == 'A') & (line.parent_group == 'r')
        line.loc[patch, ['model_value', 'valid']] = [0.0, True]
        line.loc[line.valid & (line.task != 'new_drug'), 'model_value'] = -0.4
        drug = tables[seed]['drug_spec_pearson']
        drug.loc[drug.valid, 'model_value'] = 0.2
        sign = tables[seed]['deg_sign_acc']
        sign.loc[sign.valid, 'model_value'] = 0.25
        pds = tables[seed]['drug_pds']
        pds.loc[pds.valid, 'model_value'] = 0.75
        pop = tables[seed]['population_log1p_mae']
        only_zero = (pop.task != 'double_new') | ((pop.line == 'B') & (pop.drug == 'c'))
        tables[seed]['population_log1p_mae'] = pop.loc[only_zero]
        for name in METRIC_NAMES:
            table = tables[seed][name]
            supplement = table.loc[table.task == 'combo'].assign(task=SUPPLEMENT_ROLES[0])
            tables[seed][name] = pd.concat([table, supplement], ignore_index=True)
    report = aggregate_scores(tables, SUPPLEMENT_ROLES[:1])
    assert report['tasks']['double_new']['metrics']['population_log1p_mae']['score'] == 100.0
    np.testing.assert_allclose(report['tasks']['new_drug']['metrics']['line_spec_pearson']['model_value'], 5 / 6)
    for task, (drug_weight, line_weight), line_score in zip(
            TASKS, ((.3, .1), (.1, .3), (.2, .2), (.2, .2)), (50 * (1 + 5 / 6), 30, 30, 30)):
        error_scores = [report['tasks'][task]['metrics'][name]['score'] for name in ERROR_METRICS]
        expected = (np.dot([.10, .15, .10, .15], error_scores) + drug_weight * 60 + line_weight * line_score
                    + .05 * 25 + .05 * 75)
        np.testing.assert_allclose(report['tasks'][task]['score'], expected)
    assert report['supplements'][SUPPLEMENT_ROLES[0]]['metrics'] == report['tasks']['combo']['metrics']
    assert report['overall_score'] == aggregate_scores(tables)['overall_score']


def test_deg_sign_acc_edge_cases():
    control = np.expm1(np.full(5, 2.0))
    real = np.expm1(2 + np.array([.5, -.5, .5, 0., .5 * VARIANCE_FLOOR]))
    predicted = np.expm1(2 + np.array([.2, .2, -.5 * VARIANCE_FLOOR, .2, -.2]))
    deg = np.arange(len(real))
    population, error, sign = condition_errors(predicted, real, control, control, deg)
    np.testing.assert_array_equal(sign, [.5, np.nan])
    constant_population, constant_error, constant_sign = condition_errors(
        predicted, real, control, control, deg, deg_at_control=True,
    )
    assert constant_population == population
    assert constant_error == (error[1], error[1])
    np.testing.assert_array_equal(constant_sign, [.5, np.nan])
    assert np.isnan(condition_errors(predicted, real, control, control, deg[3:])[2]).all()
    assert np.isnan(condition_errors(predicted, real, control, control, deg[:0])[1:]).all()


def test_drug_pds_edge_cases():
    manifest = pd.DataFrame(dict(task='new_drug', line='A', dose=DOSES[0], plate='x',
                                 parent_group=['a', 'b', 'c'], local_idx=np.arange(3)))
    real = np.expm1([[1., 5.], [3., 3.], [5., 1.]])
    ties = np.expm1([[2., 4.], [3., 3.], [4., 2.]])
    cases = [
        (manifest.iloc[:2], real[:2], real[:2], [1., 1.]),
        (manifest.iloc[:2], real[:2][::-1], real[:2], [0., 0.]),
        (manifest, ties, real, [.75, .5, .75]),
        (manifest, np.broadcast_to(real[0], real.shape), real, [.5, .5, .5]),
        (manifest.iloc[:1], real[:1], real[:1], [np.nan]),
        (manifest, real, np.broadcast_to(real[0], real.shape), [np.nan] * 3),
    ]
    for rows, predicted, actual, expected in cases:
        table = _drug_pds(rows, predicted, actual)
        np.testing.assert_array_equal(table.parent_group, rows.parent_group)
        np.testing.assert_array_equal(table.model_value, expected)
        np.testing.assert_array_equal(table.valid, np.isfinite(expected))
        assert table.baseline_value.isna().all()


def _expected_baselines(conditions, train, counts, controls):
    def line_dose(rows):
        parents = []
        for _, parent in rows.groupby('parent_group'):
            forms = []
            for _, form in parent.groupby('drug'):
                effects = [_cp10k(counts[row.cond_id]).mean(axis=0) - controls[row.dmso_pool_id]
                           for row in form.itertuples()]
                forms.append(np.mean(effects, axis=0))
            parents.append(np.mean(forms, axis=0))
        return np.mean(parents, axis=0)

    effects = {key: line_dose(rows) for key, rows in train.groupby(['line', 'dose'])}
    expected = []
    for row in conditions.itertuples():
        effect = effects.get((row.line, row.dose))
        if effect is None:
            effect = np.mean([x for (_, dose), x in effects.items() if dose == row.dose], axis=0)
        clipped = np.maximum(controls[row.dmso_pool_id] + effect, 0.0)
        expected.append(clipped * 10000 / clipped.sum())
    return expected


def test_target_reference_streams_each_raw_file_once(tmp_path):
    shards = 40
    cohort, conditions, counts, _, (files, _, _) = _fixture(tmp_path, expanded=False, plate_shards=shards)
    roles = ('validation_new_drug',)
    targets = conditions[conditions.role.isin(roles)].sample(frac=1, random_state=13).reset_index(drop=True)
    targets = targets.assign(local_idx=np.arange(len(targets)), m_swd=np.minimum(targets.n_cells, targets.dmso_n))
    axis = build_reference.load_gene_axis(tmp_path / 'gene_axis_14000.csv')
    pca = _load_pca(fit_pca.fit_pca(cohort, workers=1))
    scratch = tmp_path / 'scratch'
    stage = tmp_path / 'stage'
    scratch.mkdir()
    stage.mkdir()
    for pool_id, rows in targets.groupby('dmso_pool_id'):
        control = sparse.csr_matrix(np.ones((rows.dmso_n.iloc[0], len(axis)), dtype=np.int32))
        build_reference._append_pool(scratch, pool_id, control)

    opened = Counter()
    parquet_file = pq.ParquetFile

    def track_open(path, *args, **kwargs):
        opened[Path(path).name] += 1
        return parquet_file(path, *args, **kwargs)

    with patch.object(pq, 'ParquetFile', track_open):
        build_reference._target_reference(stage, scratch, cohort, axis, targets, roles, pca, workers=3)
    assert opened == Counter(files[:2 * shards])
    assert not list(scratch.glob('target-*'))
    np.testing.assert_allclose(np.load(stage / 'pert_means.npy'),
                               [_cp10k(counts[cond]).mean(axis=0) for cond in targets.cond_id])
    with np.load(stage / f'swd_ref_{SWD_SEEDS[0]}.npz') as archive:
        offsets = archive['pert_local_offsets']
        real_pc = archive['real_pc']
        for row, start, stop in zip(targets.itertuples(), archive['indptr'][:-1], archive['indptr'][1:]):
            drawn = _cp10k(counts[row.cond_id][offsets[start:stop]])
            np.testing.assert_allclose(real_pc[start:stop], pca_project(drawn, pca), atol=1e-6)

    row = targets.iloc[0]
    destinations_path = cohort / 'file_sorted_dest.npy'
    destinations = np.load(destinations_path)
    destinations[destinations == row.start_row] = row.start_row + 1
    np.save(destinations_path, destinations)
    with _raises(ValueError, f'Target condition {row.cond_id} rows differ from the cohort'):
        build_reference._target_reference(stage, scratch, cohort, axis, targets, roles, pca, workers=3)


@threadpool_limits.wrap(limits=1, user_api='blas')
def test_oracle_baseline_constant_and_ref_pack_roundtrip(tmp_path):
    cohort, conditions, counts, controls, _ = _fixture(tmp_path, expanded=True)
    pca_path = fit_pca.fit_pca(cohort, workers=1, batch_size=29)
    pca = _load_pca(pca_path)
    common = ['--cohort-dir', str(cohort), '--vae-dir', str(tmp_path / 'vae'), '--workers', '2']
    reference = build_reference.main([*common, '--test-vae-dir', str(tmp_path / 'missing')])
    manifest = pd.read_parquet(reference / 'public_manifest.parquet')
    assert tuple(manifest.columns) == PUBLIC_COLUMNS
    assert set(manifest.role) == set(SPLIT_ROLES['validation'])
    assert not manifest.is_supplement.any()
    np.testing.assert_array_equal(manifest.local_idx, np.arange(len(manifest)))
    np.testing.assert_array_equal(manifest.m_swd, np.minimum(manifest.n_cells, manifest.dmso_n))
    expected_controls = {pid: _cp10k(np.stack(rows)).mean(axis=0) for pid, rows in controls.items()}
    packed_dmso = np.load(reference / 'dmso_means.npy')
    assert packed_dmso.dtype == np.float64
    np.testing.assert_allclose(packed_dmso[:8], [expected_controls[pid] for pid in range(8)])
    assert np.isnan(packed_dmso[8:]).all()
    packed_pert = np.load(reference / 'pert_means.npy')
    assert packed_pert.dtype == np.float64
    np.testing.assert_allclose(packed_pert, [_cp10k(counts[cond]).mean(axis=0) for cond in manifest.cond_id])
    packed_baseline = np.load(reference / 'mean_effect_baseline.npy')
    assert packed_baseline.dtype == np.float64
    expected_baseline = _expected_baselines(manifest, conditions.query('role == "train"'), counts, expected_controls)
    np.testing.assert_allclose(packed_baseline, expected_baseline, atol=2e-12)
    with np.load(reference / 'deg_genes.npz') as pack:
        assert pack['deg_counts'].dtype == np.uint8 and pack['deg_genes'].dtype == np.int32
        assert np.all(pack['deg_counts'] > 0)
        assert pack['deg_genes'].shape == (len(manifest), 50)

    ids = manifest.cond_id.to_numpy()
    prediction_dir = tmp_path / 'predictions'
    prediction_dir.mkdir()
    np.save(prediction_dir / 'cond_ids.npy', ids[::-1])
    seed_predictions = {}
    for seed in SWD_SEEDS:
        with np.load(reference / f'swd_ref_{seed}.npz') as archive:
            panel = dict(archive)
        assert panel['real_pc'].dtype == panel['dmso_pc'].dtype == np.float32
        np.testing.assert_array_equal(panel['cond_ids'], ids)
        np.testing.assert_array_equal(np.diff(panel['indptr']), manifest.m_swd)
        batches = []
        for row in manifest.itertuples():
            span = slice(panel['indptr'][row.local_idx], panel['indptr'][row.local_idx + 1])
            rng = np.random.default_rng(seed + row.cond_id)
            pert_offsets = rng.choice(row.n_cells, row.m_swd, replace=False)
            dmso_offsets = rng.choice(row.dmso_n, row.m_swd, replace=False)
            np.testing.assert_array_equal(panel['pert_local_offsets'][span], pert_offsets)
            np.testing.assert_array_equal(panel['dmso_local_offsets'][span], dmso_offsets)
            pert = counts[row.cond_id]
            control = np.stack(controls[row.dmso_pool_id])
            np.testing.assert_allclose(panel['real_pc'][span], pca_project(_cp10k(pert[pert_offsets]), pca), atol=1e-6)
            np.testing.assert_allclose(panel['dmso_pc'][span], pca_project(_cp10k(control[dmso_offsets]), pca), atol=1e-6)
            offsets = np.arange(N_PRED_CELLS) % row.n_cells
            offsets[:row.m_swd] = pert_offsets
            batches.append(pert[offsets])
        seed_predictions[seed] = np.stack(batches)
        np.save(prediction_dir / f'seed_{seed}.npy', seed_predictions[seed][::-1])

    scores_path = tmp_path / 'diagnostics.json'
    raw_path = tmp_path / 'raw.parquet'
    diagnostic = evaluate.main(['--reference-dir', str(reference), '--score-baselines',
                                '--out', str(scores_path), '--raw-out', str(raw_path)])
    assert json.loads(scores_path.read_text())['oracle']['overall_score'] == 100.0
    assert diagnostic['protocol_version'] == 'v2-2a'
    assert diagnostic['oracle']['overall_score'] == 100.0
    raw = pd.read_parquet(raw_path)
    assert set(raw.run) == {'oracle', 'protocol_baseline', 'constant'}
    assert set(raw.seed) == set(SWD_SEEDS)
    assert set(raw.metric) == set(METRIC_NAMES)
    for task in TASKS:
        oracle = diagnostic['oracle']['tasks'][task]['metrics']
        assert set(oracle) == set(METRIC_NAMES)
        np.testing.assert_allclose([metric['score'] for metric in oracle.values()], 100.0)
        for metric in ERROR_METRICS:
            result = diagnostic['protocol_baseline']['tasks'][task]['metrics'][metric]
            expected = 100.0 if result['baseline_value'] == 0.0 else 50.0
            np.testing.assert_allclose(result['score'], expected, atol=1e-10, rtol=0)
        for metric in CORR_METRICS:
            result = diagnostic['constant']['tasks'][task]['metrics'][metric]
            assert result['model_value'] == 0.0 and result['score'] == 50.0
        for metric in RATE_METRICS:
            result = diagnostic['constant']['tasks'][task]['metrics'][metric]
            assert result['model_value'] == 0.5 and result['score'] == 50.0

    calls = defaultdict(list)

    def predict(seed, selected):
        calls[seed].extend(selected)
        assert len(selected) <= 7
        return seed_predictions[seed][np.searchsorted(ids, selected)]

    callable_report = evaluate.evaluate_predictions(reference, predict, scale='counts', batch_size=7)
    disk = evaluate.evaluate_predictions(reference, prediction_dir=prediction_dir, scale='counts', batch_size=9)
    memory = evaluate.evaluate_predictions(reference, predictions={seed: values / 256 for seed, values in
                                                                   seed_predictions.items()},
                                           scale='proportions', batch_size=11)
    assert callable_report == disk == memory
    assert disk['protocol_version'] == 'v2-2a'
    assert all(np.array_equal(calls[seed], ids) for seed in SWD_SEEDS)
    assert all(disk['tasks'][task]['metrics']['swd']['model_value'] < 1e-7 for task in TASKS)
    shape = (1, 256, pca['basis'].shape[0])
    for invalid, message in [(np.ones((1, 255, shape[-1])), 'shape'), (np.zeros(shape), 'positive'),
                             (np.full(shape, -1.), 'non-negative'), (np.full(shape, np.nan), 'finite'),
                             (np.full(shape, np.inf), 'finite')]:
        with _raises(ValueError, message):
            normalize_predictions(invalid, 'cp10k', 1, shape[-1])
    with _raises(ValueError, 'manifest condition IDs'):
        evaluate.evaluate_predictions(reference, predictions=seed_predictions, cond_ids=ids[:-1], scale='counts')
    with _raises(ValueError, 'cover seeds'):
        evaluate.evaluate_predictions(reference, predictions={SWD_SEEDS[0]: seed_predictions[SWD_SEEDS[0]]},
                                        scale='counts')

    locked_args = [*common, '--test-vae-dir', str(tmp_path / 'test-vae'), '--split', 'test_locked']
    with _raises(ValueError, 'different split'):
        build_reference.main([*locked_args, '--out', str(reference)])
    locked = build_reference.main(locked_args)
    locked_manifest = pd.read_parquet(locked / 'public_manifest.parquet')
    assert set(locked_manifest.role) == set(SPLIT_ROLES['test_locked'])
    assert set(locked_manifest.loc[locked_manifest.is_supplement, 'role']) == set(SUPPLEMENT_ROLES)
    assert set(locked_manifest.cond_id).isdisjoint(manifest.cond_id)
    np.testing.assert_allclose(np.load(locked / 'dmso_means.npy'), [expected_controls[pid] for pid in range(12)])
    pd.testing.assert_frame_equal(pd.read_parquet(reference / 'public_manifest.parquet'), manifest)
    locked_diagnostic = evaluate.evaluate_predictions(locked, score_baselines=True)
    assert locked_diagnostic['oracle']['overall_score'] == 100.0
    assert set(locked_diagnostic['oracle']['supplements']) == set(SUPPLEMENT_ROLES)


def run_all_tests():
    """Run the same tests with temporary directories and no pytest dependency."""
    for test in (test_wilcoxon_unequal_matches_scipy, test_hand_calculated_hierarchy_and_edge_cases,
                 test_deg_sign_acc_edge_cases, test_drug_pds_edge_cases):
        test()
        print(f'PASS {test.__name__}')
    for test in (test_streamed_pca_and_swd_parity, test_target_reference_streams_each_raw_file_once,
                 test_oracle_baseline_constant_and_ref_pack_roundtrip):
        with TemporaryDirectory() as directory:
            test(Path(directory))
        print(f'PASS {test.__name__}')


if __name__ == '__main__':
    run_all_tests()
