import json
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from scipy import sparse

from celldrifting import GEN_DIR
from celldrifting.data import cohort, encode
from celldrifting.data.latent_store import (DMSO_SPLITS, LATENT_DIM, MIN_STD, OPTION_C_PERT_ROLES,
                                                 STORE_NAME, LatentStore, initialize_perturbations,
                                                 write_train_stats)
from celldrifting.data.raw_reader import (IndexedRawDataset, build_token_map, iter_role_file_chunks,
                                               load_gene_axis, read_file_rows_csr)


ROLE_SPLITS = [
    ('train', 'train', 'train'),
    ('validation_new_drug', 'train', 'validation'),
    ('validation_new_line', 'validation', 'train'),
    ('validation_combo', 'train', 'train'),
    ('validation_double_new', 'validation', 'validation'),
    ('test_new_drug', 'train', 'test'),
    ('test_new_line', 'test', 'train'),
    ('test_combo', 'train', 'train'),
    ('test_double_new', 'test', 'test'),
    ('supplement_test_drug_validation_line', 'validation', 'test'),
    ('supplement_validation_drug_test_line', 'test', 'validation'),
]


def _counts(number):
    data = [number % 11 + 1, number % 7 + 3, number % 5 + 2]
    tokens = [9, 3, 5, 3, 0, 1, 2, -1, 501, 8, 9]
    values = [data[2], 1, data[0], data[1] - 1, 99, 89, 79, 69, 59, 49, -2]
    return tokens, values, data


@pytest.fixture
def tahoe(tmp_path):
    root = tmp_path
    raw = root / 'RawData/Tahoe'
    (raw / 'full_expression').mkdir(parents=True)
    (raw / 'metadata').mkdir()
    audits = root / 'audits'
    (audits / 'full_axis_split').mkdir(parents=True)
    (audits / 'dose_coverage').mkdir()
    vae_dir = root / encode.VAE_DIR
    (vae_dir / 'P768').mkdir(parents=True)
    axis = vae_dir / 'genes.csv'
    pd.DataFrame({'gene_index': [2, 0, 1], 'token_id': [9, 5, 3],
                  'ensembl_id': ['E2', 'E0', 'E1']}).to_csv(axis, index=False)

    files = [[] for _ in range(5)]
    observations, roles, plates, expected_conditions, expected_pools = [], [], [], [], []

    def add_cell(file_id, plate, sample, barcode, line, line_id, drug, dose, passed='full', include=True):
        genes, expressions, counts = _counts(len(observations))
        observations.append(dict(plate=plate, sample=sample, cell_name=line, cell_line=line_id,
                                 drug=f' {drug} ', drugname_drugconc=repr([(drug, str(dose), 'uM')]),
                                 pass_filter=passed, BARCODE_SUB_LIB_ID=barcode))
        raw_row = dict(plate=plate, sample=sample, cell_line_id=line_id, BARCODE_SUB_LIB_ID=barcode,
                       genes=genes, expressions=expressions)
        row_index = len(files[file_id])
        files[file_id].append(raw_row)
        if passed == 'full' and include:
            return (file_id, row_index, counts)
        return None

    for line_id, (role, ls, ds) in enumerate(ROLE_SPLITS):
        line, drug = f'line-{line_id:02d}', f'drug-{line_id:02d}'
        pair = dict(line=line, drug=f' {drug} ', role=role, ls=ls, ds=ds, parent_group=f'parent-{line_id}')
        totals = dict.fromkeys(cohort.DOSES, 0)
        for plate_index in range(2 if role == 'train' else 1):
            plate = f'plate-{line_id:02d}-{plate_index}'
            dmso_n = 100 + (line_id + plate_index) % 4
            expected_pools.append(dict(ls=ls, line=line, plate=plate, dmso_n=dmso_n))
            for dose_index, dose_label in enumerate(cohort.DOSES[:1] if plate_index else cohort.DOSES):
                dose = float(dose_label)
                n = 100 + dose_index
                totals[dose_label] += n
                plates.append(dict(line=line, plate=plate, drug=f'{drug}  ', dose=dose, n=n, dmso=dmso_n))
                sample = f'sample-{dose_index}'
                cells = []
                for i in range(n):
                    raw_file = (i + dose_index) % 3 if role in OPTION_C_PERT_ROLES else 3
                    barcode = 'reused-barcode' if line_id == plate_index == dose_index == i == 0 else f'b-{sample}-{i}'
                    cells.append(add_cell(raw_file, plate, sample, barcode, line, line_id, drug, dose))
                bad_barcode = 'reused-barcode' if line_id == 1 and dose_index == 0 else f'bad-{sample}'
                add_cell(0, plate, sample, bad_barcode, line, line_id, drug, dose, passed='partial')
                expected_conditions.append(dict(pair, drug=drug, plate=plate, dose=dose,
                                                n_cells=n, dmso_n=dmso_n, cells=sorted(cells)))
        roles.append(dict(pair, **totals, cells=sum(totals.values())))

    for plate, n, dmso in [('low-pert', 99, 100), ('low-dmso', 100, 99)]:
        plates.append(dict(line='line-00', plate=plate, drug=' drug-00 ', dose=0.05, n=n, dmso=dmso))
        add_cell(4, plate, 'sample-0', 'unqualified', 'line-00', 0, 'drug-00', 0.05, include=False)
    add_cell(4, 'plate-00-0', 'dmso', 'control', 'line-00', 0, 'DMSO_TF', 0.0, include=False)

    names = [f'train-{i:05d}.parquet' for i in [2, 4, 10, 13, 21]]
    for name, records in reversed(list(zip(names, files))):
        pq.write_table(pa.Table.from_pylist(records), raw / 'full_expression' / name, row_group_size=89)
    pq.write_table(pa.Table.from_pylist(observations), raw / 'metadata/obs_metadata.parquet', row_group_size=99)
    plate_path = audits / 'dose_coverage/plate_counts.csv'
    final_path = audits / 'full_axis_split/final_role_counts.csv'
    role_path = audits / 'full_axis_split/condition_roles.csv'
    pd.DataFrame(plates[::-1]).to_csv(plate_path, index=False)
    pd.DataFrame(roles[::-1]).to_csv(role_path, index=False)
    final_roles = pd.DataFrame(roles).groupby('role').cells.agg(label_line_pairs='size', cells='sum')
    final_roles.to_csv(final_path)

    conditions = pd.DataFrame(expected_conditions).sort_values(['role', 'line', 'plate', 'drug', 'dose'], ignore_index=True)
    pools = pd.DataFrame(expected_pools).sort_values(['ls', 'line', 'plate'], ignore_index=True)
    pools.insert(0, 'dmso_pool_id', np.arange(len(pools), dtype=np.int32))
    conditions.insert(0, 'cond_id', np.arange(len(conditions), dtype=np.int32))
    conditions = conditions.merge(pools, on=['ls', 'line', 'plate', 'dmso_n'])
    conditions['stop_row'] = conditions.n_cells.cumsum()
    conditions['start_row'] = conditions.stop_row - conditions.n_cells
    cells = [cell for condition in conditions.cells for cell in condition]
    out = root / GEN_DIR / 'cohort'
    cohort.build_cohort(root, workers=1)
    return dict(root=root, out=out, axis=axis, vae_dir=vae_dir, conditions=conditions, pools=pools, cells=cells,
                files=files, filenames=names, plate_path=plate_path, final_path=final_path, role_path=role_path,
                roles=final_roles, obs_path=raw / 'metadata/obs_metadata.parquet')


def test_cohort_exact_audits_and_indices(tahoe):
    out = tahoe['out']
    manifest = pd.read_csv(out / 'file_manifest.csv')
    assert list(manifest.columns) == ['file_id', 'filename', 'rel_path', 'num_rows']
    assert list(manifest.filename) == tahoe['filenames']
    assert list(manifest.file_id) == list(range(5))
    assert list(manifest.num_rows) == list(map(len, tahoe['files']))
    for rel_path, name in zip(manifest.rel_path, tahoe['filenames']):
        assert rel_path == f'RawData/Tahoe/full_expression/{name}'
    pd.testing.assert_frame_equal(pd.read_parquet(out / 'conditions.parquet'),
                                  tahoe['conditions'][cohort.CONDITION_COLUMNS])
    pd.testing.assert_frame_equal(pd.read_parquet(out / 'dmso_pools.parquet'), tahoe['pools'])

    files, rows, _ = zip(*tahoe['cells'])
    np.testing.assert_array_equal(np.load(out / 'source_file_id.npy'), np.array(files, dtype=np.uint16), strict=True)
    np.testing.assert_array_equal(np.load(out / 'source_row_in_file.npy'), np.array(rows, dtype=np.uint32), strict=True)
    inv = sorted(range(len(files)), key=lambda i: (files[i], rows[i]))
    offsets = np.r_[0, np.bincount(files, minlength=5).cumsum()]
    np.testing.assert_array_equal(np.load(out / 'file_offsets.npy'), offsets.astype(np.int64), strict=True)
    np.testing.assert_array_equal(np.load(out / 'file_sorted_rows.npy'), np.array(rows, dtype=np.uint32)[inv], strict=True)
    np.testing.assert_array_equal(np.load(out / 'file_sorted_dest.npy'), np.array(inv, dtype=np.int64), strict=True)
    complete = json.loads((out / 'cohort.complete.json').read_text())
    assert complete['role_counts'] == tahoe['roles'].to_dict(orient='index')
    assert complete['total_cells'] == len(files)
    assert complete['num_conditions'] == len(tahoe['conditions'])
    assert complete['num_dmso_pools'] == len(tahoe['pools'])

    # Exercise explicit inputs and parallel manifest/row scans with a relocated output.
    explicit = tahoe['root'] / 'flat-audits'
    explicit.mkdir()
    for name in ('plate_path', 'role_path', 'final_path'):
        path = tahoe[name]
        (explicit / path.name).write_bytes(path.read_bytes())
    parallel = tahoe['root'] / 'parallel-cohort'
    cohort.main(['--root', str(tahoe['root']), '--out', str(parallel), '--workers', '2',
                 '--audits-dir', str(explicit), '--gene-axis', str(tahoe['axis'])])
    pd.testing.assert_frame_equal(pd.read_parquet(parallel / 'conditions.parquet'),
                                  pd.read_parquet(out / 'conditions.parquet'))
    np.testing.assert_array_equal(np.load(parallel / 'file_sorted_dest.npy'), inv)


@pytest.mark.parametrize(('path_key', 'column', 'error'), [
    ('plate_path', 'n', 'plate_counts'),
    ('role_path', '0.05', 'condition_roles counts'),
    ('final_path', 'cells', 'final_role_counts'),
])
def test_cohort_rejects_one_cell_mismatch(tahoe, path_key, column, error):
    path = tahoe[path_key]
    table = pd.read_csv(path)
    table.loc[2, column] += 1
    table.to_csv(path, index=False)
    out = tahoe['root'] / 'failed-cohort'
    with pytest.raises(ValueError, match=error):
        cohort.build_cohort(tahoe['root'], out=out, workers=1)
    assert not (out / 'cohort.complete.json').exists()


def test_cohort_rejects_metadata_key_conflict(tahoe, monkeypatch):
    obs = pd.read_parquet(tahoe['obs_path'])
    conflict = obs.iloc[[0]].assign(drug='DMSO_TF', drugname_drugconc="[('DMSO_TF', '0', 'uM')]")
    pd.concat([obs, conflict], ignore_index=True).to_parquet(tahoe['obs_path'], row_group_size=101)
    parquet_file = pq.ParquetFile

    def small_batches(*args, **kwargs):
        parquet = parquet_file(*args, **kwargs)
        iter_batches = parquet.iter_batches
        parquet.iter_batches = lambda **kw: iter_batches(**dict(kw, batch_size=41))
        return parquet

    monkeypatch.setattr(pq, 'ParquetFile', small_batches)
    with pytest.raises(ValueError, match='Conflicting condition for metadata key'):
        cohort.build_cohort(tahoe['root'], workers=1)


def test_raw_csr_and_role_iteration(tahoe, monkeypatch):
    axis = load_gene_axis(tahoe['axis'])
    token_map = build_token_map(axis)
    np.testing.assert_array_equal(token_map, [-1, -1, -1, 1, -1, 0, -1, -1, -1, 2])
    manifest = pd.read_csv(tahoe['out'] / 'file_manifest.csv')
    path = tahoe['root'] / manifest.rel_path[0]
    picked = [i for file_id, i, _ in tahoe['cells'] if file_id == 0 and i >= 178][:2]
    picked = [picked[0], 0, picked[1], picked[0]]
    expected = {(file_id, row): counts for file_id, row, counts in tahoe['cells']}
    parquet_file = pq.ParquetFile
    seen = []

    def trace_groups(*args, **kwargs):
        parquet = parquet_file(*args, **kwargs)
        read_group = parquet.read_row_group

        def read(group, **kw):
            seen.append((group, kw))
            return read_group(group, **kw)

        parquet.read_row_group = read
        return parquet

    with monkeypatch.context() as patch:
        patch.setattr(pq, 'ParquetFile', trace_groups)
        matrix, library = read_file_rows_csr(path, picked, token_map, n_genes=3)
    assert seen == [(group, {'columns': ['genes', 'expressions'], 'use_threads': False})
                    for group in sorted({row // 89 for row in picked})]
    dense = np.array([expected[0, row] for row in picked], dtype=np.int32)
    assert matrix.has_canonical_format and matrix.has_sorted_indices
    np.testing.assert_array_equal(matrix.toarray(), dense, strict=True)
    np.testing.assert_array_equal(library, dense.sum(axis=1), strict=True)

    condition = tahoe['conditions'].query('role == "train"').iloc[0]
    all_counts = np.asarray([cell[2] for cell in tahoe['cells']], dtype=np.int32)
    with IndexedRawDataset(tahoe['out'], tahoe['axis']) as dataset:
        matrix, library = dataset.get_condition_csr(condition.cond_id)
        expected_condition = all_counts[condition.start_row:condition.stop_row]
        np.testing.assert_array_equal(matrix.toarray(), expected_condition, strict=True)
        np.testing.assert_array_equal(library, expected_condition.sum(axis=1), strict=True)
        rows = [len(all_counts) - 1, 0, 55, 0]
        matrix, library = dataset.get_rows_csr(rows)
        np.testing.assert_array_equal(matrix.toarray(), all_counts[rows], strict=True)
        np.testing.assert_array_equal(library, all_counts[rows].sum(axis=1), strict=True)
        assert dataset.get_rows_csr([])[0].shape == (0, 3)
    with IndexedRawDataset(tahoe['out'], tahoe['axis'], roles='train') as dataset:
        with pytest.raises(ValueError, match='outside the selected roles'):
            dataset.get_rows_csr([0])

    streamed = []
    chunks = iter_role_file_chunks(tahoe['out'], ['train'], batch_size=13)
    for file_id, destinations, matrix, library in chunks:
        assert 0 < len(destinations) <= 13
        assert all(tahoe['cells'][dest][0] == file_id for dest in destinations)
        np.testing.assert_array_equal(matrix.toarray(), all_counts[destinations])
        np.testing.assert_array_equal(library, all_counts[destinations].sum(axis=1))
        streamed.extend(destinations)
    train = tahoe['conditions'].query('role == "train"')
    assert sorted(streamed) == list(range(train.start_row.min(), train.stop_row.max()))


def _build_vae_inputs(tahoe):
    rng = np.random.default_rng(5)
    vae_dir = tahoe['vae_dir']
    test_dir = tahoe['root'] / encode.TEST_VAE_DIR
    directories = {'train': vae_dir, 'validation': vae_dir, 'test': test_dir}
    expected = defaultdict(list)
    manifests, strata = defaultdict(list), defaultdict(list)
    for split, directory in directories.items():
        (directory / split).mkdir(parents=True)
        pools = tahoe['pools'].query('ls == @split')
        samples = []
        for pool in pools.itertuples():
            stratum = 30 + 2 * (len(tahoe['pools']) - 1 - pool.dmso_pool_id)
            strata[directory].append(dict(stratum=stratum, line=pool.line, plate=pool.plate, ls=split, dmso=pool.dmso_n))
            samples.extend((pool.dmso_pool_id, stratum, pool.plate) for _ in range(pool.dmso_n))
        rng.shuffle(samples)
        for shard_id, shard_samples in enumerate((samples[::2], samples[1::2])):
            stem = directory / split / f'{shard_id:03d}'
            count_rows, metadata = [], []
            for i, (pool_id, stratum, plate) in enumerate(shard_samples):
                values = rng.integers(1, 12, size=3, dtype=np.int32)
                expected[pool_id].append(values)
                count_rows.append(values)
                metadata.append(dict(stratum=stratum, plate=plate, BARCODE_SUB_LIB_ID=f'{shard_id}-{i}'))
            csr = sparse.csr_matrix(np.asarray(count_rows))
            library = np.asarray(csr.sum(axis=1)).ravel()
            log_cp10k = np.log1p(csr.data * np.repeat(10000 / library, np.diff(csr.indptr))).astype(np.float32)
            np.savez(stem.with_suffix('.npz'), counts=csr.data, indices=csr.indices, indptr=csr.indptr,
                     library_size=library, log1p_cp10k=log_cp10k)
            pd.DataFrame(metadata).to_parquet(stem.with_suffix('.parquet'), index=False)
            manifests[directory].append(dict(role=split, shard=shard_id, rows=csr.shape[0], nnz=csr.nnz))
    for directory in manifests:
        pd.DataFrame(manifests[directory][::-1]).to_csv(directory / 'shards.csv', index=False)
        pd.DataFrame(strata[directory][::-1]).to_csv(directory / 'strata.csv', index=False)
    return expected


@pytest.fixture
def tiny_vae(tahoe):
    vae_dir = tahoe['vae_dir']
    mask = np.eye(3, dtype=bool)[np.arange(768) % 3]
    sparse.save_npz(vae_dir / 'P768/mask.npz', sparse.csr_matrix(mask))
    train_vae = encode._training_module()
    config = dict(genes=3, pathways=768, residual_dim=256, encoder_hidden=[8, 4],
                  residual_hidden=[4], dropout=0.1, leak_scale=0.0, encoder_input='logcp10k')
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]), pytest.MonkeyPatch.context() as patch:
            torch.manual_seed(1256)
            patch.setattr(train_vae, 'DATA', vae_dir)
            direct = train_vae.build_model(config).eval()
        checkpoint = tahoe['root'] / encode.CHECKPOINT
        checkpoint.parent.mkdir(parents=True)
        torch.save(dict(config=config, model=direct.state_dict()), checkpoint)
        yield direct
    finally:
        torch.set_num_threads(old_threads)


def _direct_encode(model, rows):
    with torch.inference_mode(), torch.autocast('cpu', enabled=False):
        mu, _ = model.encode(torch.as_tensor(np.asarray(rows), dtype=torch.float32))
    return mu.half().numpy()


def test_latent_store_role_guard(tahoe):
    directory = tahoe['root'] / 'manual-latents'
    conditions = tahoe['conditions'][cohort.CONDITION_COLUMNS]
    for role in ['test_new_line', 'supplement_test_drug_validation_line']:
        with pytest.raises(ValueError, match='outside Option C'):
            initialize_perturbations(directory, conditions, roles=[role])
        for mode in ('r', 'r+', 'w+'):
            with pytest.raises(ValueError, match='outside Option C'):
                LatentStore(directory).open_role_memmap(role, mode)
    assert not directory.exists()
    initialize_perturbations(directory, conditions)
    index_path = directory / 'latent_index.parquet'
    leaked = conditions.query('role == "test_new_line"').assign(role_start_row=0, role_stop_row=100)
    leaked.to_parquet(index_path, index=False)
    with pytest.raises(ValueError, match='outside Option C'):
        LatentStore(directory).read_condition(leaked.iloc[0].cond_id)


def test_encoder_end_to_end_with_resume_and_fp64_stats(tahoe, tiny_vae):
    expected_dmso = _build_vae_inputs(tahoe)
    root = tahoe['root']
    store_dir = root / GEN_DIR / STORE_NAME
    cli = ['--root', str(root), '--gpu', 'cpu', '--batch-size', '37', '--workers', '2']
    encode.main(cli + ['--check-precision', '--encode-dmso', '--init-pert'])
    precision = json.loads((store_dir / 'precision_check.json').read_text())
    expected_validation = tahoe['pools'].query('ls == "validation"').dmso_n.sum()
    assert precision['cells'] == expected_validation and precision['device'] == 'cpu'
    first_shard = tahoe['vae_dir'] / 'validation/000.npz'
    validation_rows = []
    for path in [first_shard, first_shard.with_name('001.npz')]:
        with np.load(path) as shard:
            validation_rows.extend(sparse.csr_matrix((shard['counts'], shard['indices'], shard['indptr']),
                                                     shape=(len(shard['indptr']) - 1, 3)).toarray())
    with torch.inference_mode():
        mu, _ = tiny_vae.encode(torch.tensor(np.asarray(validation_rows), dtype=torch.float32))
        decoded_delta = (10000 * tiny_vae.decode(mu)[0]) - (10000 * tiny_vae.decode(mu.half().float())[0])
    delta = mu - torch.from_numpy(_direct_encode(tiny_vae, validation_rows)).float()
    assert precision['mu_rmse'] == pytest.approx(delta.square().mean().sqrt().item())
    assert precision['mu_max_abs'] == pytest.approx(delta.abs().max().item())
    assert precision['decoded_cp10k_rmse'] == pytest.approx(decoded_delta.square().mean().sqrt().item())

    shard_0 = ['--shard-id', '0', '--num-shards', '2']
    encode.main(cli + shard_0)
    done = store_dir / 'chunks_done'
    assert sorted(path.name for path in done.iterdir()) == ['00000.done', '00002.done']
    with pytest.raises(ValueError, match='Missing completion marker for file 1'):
        encode.main(cli + ['--finalize'])
    first_marker_time = (done / '00000.done').stat().st_mtime_ns
    encode.main(cli + ['--init-pert'] + shard_0)
    assert (done / '00000.done').stat().st_mtime_ns == first_marker_time
    encode.main(cli + ['--shard-id', '1', '--num-shards', '2', '--finalize'])
    assert sorted(path.name for path in done.iterdir()) == ['00000.done', '00001.done', '00002.done']

    store = LatentStore(store_dir)
    conditions = tahoe['conditions']
    index = pd.read_parquet(store_dir / 'latent_index.parquet')
    selected = conditions[conditions.role.isin(OPTION_C_PERT_ROLES)]
    assert index.cond_id.to_list() == selected.cond_id.to_list()
    assert set(path.name for path in store_dir.glob('*.fp16.npy')) == {
        *[f'{role}.fp16.npy' for role in OPTION_C_PERT_ROLES], *[f'dmso_{split}.fp16.npy' for split in DMSO_SPLITS],
    }
    expected_pert_train, expected_dmso_train = [], []
    for row in conditions.itertuples(index=False):
        if row.role in OPTION_C_PERT_ROLES:
            stored = store.read_condition(row.cond_id)
            direct = _direct_encode(tiny_vae, [values for _, _, values in row.cells])
            assert stored.dtype == np.float16 and stored.shape == direct.shape
            np.testing.assert_allclose(stored, direct, rtol=1e-3, atol=5e-4)
            if row.role == 'train':
                expected_pert_train.append(stored)
        else:
            with pytest.raises(KeyError):
                store.read_condition(row.cond_id)
    dmso = pd.read_parquet(store_dir / 'dmso_index.parquet')
    for ls, pools in dmso.groupby('ls'):
        np.testing.assert_array_equal(pools.split_start_row, np.r_[0, pools.dmso_n.cumsum().to_numpy()[:-1]])
        for pool in pools.itertuples():
            stored = store.read_dmso_pool(pool.dmso_pool_id)
            direct = _direct_encode(tiny_vae, expected_dmso[pool.dmso_pool_id])
            assert stored.dtype == np.float16 and stored.shape == direct.shape
            np.testing.assert_allclose(stored, direct, rtol=1e-3, atol=5e-4)
            if ls == 'train':
                expected_dmso_train.append(stored)

    complete = json.loads((store_dir / 'encode.complete.json').read_text())
    assert complete == dict(perturbation_cells=int(selected.n_cells.sum()), dmso_cells=int(dmso.dmso_n.sum()),
                            files_done=3, pert_train_cells=sum(map(len, expected_pert_train)),
                            dmso_train_cells=sum(map(len, expected_dmso_train)))
    streaming = write_train_stats(store_dir, batch_size=31)
    with np.load(store_dir / 'train_latent_stats.npz') as stats:
        assert stats['ddof'] == 0 and stats['min_std'] == MIN_STD
        for kind, expected in [('pert', expected_pert_train), ('dmso', expected_dmso_train)]:
            values = np.vstack(expected).astype(np.float64)
            mean, std = values.mean(axis=0), np.maximum(values.std(axis=0, ddof=0), MIN_STD)
            assert stats[f'{kind}_count'] == len(values)
            assert stats[f'{kind}_mean'].dtype == stats[f'{kind}_std'].dtype == np.float64
            np.testing.assert_allclose(stats[f'{kind}_mean'], mean, rtol=1e-14, atol=1e-15)
            np.testing.assert_allclose(stats[f'{kind}_std'], std, rtol=1e-14, atol=1e-15)
            np.testing.assert_array_equal(stats[f'{kind}_mean'], streaming[f'{kind}_mean'])
            standard = (expected[0] - stats[f'{kind}_mean']) / stats[f'{kind}_std']
            np.testing.assert_array_equal(store.standardize(expected[0], kind), standard.astype(np.float32))
    cond = selected.query('role == "train"').cond_id.iloc[0]
    pool = dmso.query('ls == "train"').dmso_pool_id.iloc[0]
    np.testing.assert_array_equal(store.read_condition(cond, standardized=True), store.standardize(store.read_condition(cond)))
    np.testing.assert_array_equal(store.read_dmso_pool(pool, standardized=True), store.standardize(store.read_dmso_pool(pool), 'dmso'))
    assert store.open_role_memmap('train').shape == (complete['pert_train_cells'], LATENT_DIM)
    assert list(store_dir.rglob('*.partial')) == []


def test_dmso_mismatch_does_not_publish_maps(tahoe, tiny_vae):
    _build_vae_inputs(tahoe)
    pool_path = tahoe['out'] / 'dmso_pools.parquet'
    pools = pd.read_parquet(pool_path)
    pools.loc[pools.index[0], 'dmso_n'] += 1
    pools.to_parquet(pool_path, index=False)
    store = tahoe['root'] / GEN_DIR / STORE_NAME
    with pytest.raises(ValueError, match='DMSO count differs from dmso_pools'):
        encode.main(['--root', str(tahoe['root']), '--gpu', 'cpu', '--encode-dmso'])
    assert list(store.iterdir()) == []
