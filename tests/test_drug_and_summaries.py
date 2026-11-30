"""Structure and training-cache tests runnable with or without pytest."""

import json
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy import sparse

from celldrifting.data import build_train_summaries as summaries
from celldrifting.data import drug_features as drugs
from celldrifting.data.latent_store import (LATENT_DIM, LatentStore, dmso_index,
                                                 initialize_perturbations, write_train_stats)
from celldrifting.evaluation.protocol import N_PCA


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def _raises(error, message):
    try:
        yield
    except error as exc:
        assert message in str(exc), str(exc)
    else:
        raise AssertionError(f'Expected {error.__name__}: {message}')


def test_drug_inventory_and_component_pooling():
    with patch.object(drugs, '_optional_chem', return_value=None):
        meta = drugs.build_drug_smiles(ROOT)
    assert len(meta) == meta.drug_label.nunique() == 376
    assert meta.drug_label.to_list() == sorted(meta.drug_label.str.strip())
    inventory = drugs._component_smiles(meta, augment=True)
    assert all(parts and all(forms and all(forms) for forms in parts) for parts in inventory)
    by_label = meta.set_index('drug_label')
    assert by_label.loc['Sacubitril/Valsartan', 'n_components'] == 2
    assert by_label.loc['Verteporfin', 'n_components'] == 2
    salts = meta.loc[meta.smiles_joined.str.contains('.', regex=False) & meta.n_components.eq(1)]
    assert not salts.empty
    for row in salts.itertuples(index=False):
        assert inventory[row.drug_idx] == [[row.smiles_joined]]

    idx = by_label.loc['Sacubitril/Valsartan', 'drug_idx']
    (first,), (second,) = inventory[idx]
    assert first != second
    augment = 'CC'
    assert augment not in (first, second)
    inventory[idx][0].append(augment)
    by_smiles = {first: [3, 0], augment: [1, 0], second: [0, 8]}
    pooled = drugs._pool_drugs(inventory, lambda strings: [by_smiles.get(s, [1, 1]) for s in strings])
    np.testing.assert_array_equal(pooled[idx], [0.5, 0.5])


def test_train_only_standardization():
    raw = np.array([[3., 4., 8., 4.], [5., 8., 8., 6.], [6., 10., 6., np.inf], [8., 12., 7., 9.]])
    mask = np.array([True, True, False, False])
    scaled, mean, std, keep = drugs.fit_standardize(raw, mask)
    np.testing.assert_array_equal(keep, [True, True, False, False])
    np.testing.assert_array_equal(mean, [4., 6.])
    np.testing.assert_array_equal(std, [1., 2.])
    np.testing.assert_array_equal(scaled[:3], [[-1., -1.], [1., 1.], [2., 2.]])
    raw[-1, :3] = 10_000
    other, other_mean, other_std, other_keep = drugs.fit_standardize(raw, mask)
    for a, b in zip((scaled[:3], mean, std, keep), (other[:3], other_mean, other_std, other_keep)):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(other[-1], [10., 10.])
    scaled, mean, std, keep = drugs.fit_standardize(raw[:, :3], mask, clip_z=None, drop_zero_var=False)
    assert scaled.dtype == mean.dtype == std.dtype == np.float32 and keep.all()
    np.testing.assert_array_equal(std, np.array([1., 2., 1e-6], dtype=np.float32))
    assert scaled[-1, 0] > 10.0


def test_rdkit_component_averaging_and_runtime_views():
    chem = drugs._optional_chem()
    if chem is None:
        return
    with TemporaryDirectory() as directory:
        out = Path(directory)
        drugs.main(['--root', str(ROOT), '--out-dir', str(out), '--extract-rdkit'])
        views, meta, indices = drugs.load_drug_feature_views(out, ('rdkit', 'ecfp4', 'ecfp6', 'maccs', 'physchem'))
        np.testing.assert_array_equal(views['rdkit'], np.concatenate(list(views.values())[1:], axis=1))
        repeat = drugs.build_drug_smiles(ROOT, augment=True)
        assert meta.aug_smiles_json.equals(repeat.aug_smiles_json)
        inventory = drugs._component_smiles(meta, augment=True)
        from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

        with np.load(out / 'rdkit_features.npz') as archive:
            for label in drugs.MULTICOMPONENT_SMILES:
                idx = indices[label]
                mols = [chem.MolFromSmiles(forms[0]) for forms in inventory[idx]]
                assert len(mols) == 2 and all(len(forms) == 5 for forms in inventory[idx])
                for forms in inventory[idx]:
                    assert {chem.MolToSmiles(chem.MolFromSmiles(form)) for form in forms} == {forms[0]}
                for radius, name in [(2, 'ecfp4'), (3, 'ecfp6')]:
                    generator = rdFingerprintGenerator.GetMorganGenerator(
                        radius=radius, fpSize=2048, includeChirality=True)
                    counts = np.stack([generator.GetCountFingerprintAsNumPy(mol) for mol in mols])
                    np.testing.assert_allclose(archive[f'{name}_count_raw'][idx], np.log1p(counts).mean(axis=0))
                    if radius == 2:
                        np.testing.assert_array_equal(archive['ecfp4_bin_raw'][idx], (counts > 0).mean(axis=0))
                keys = [np.asarray(MACCSkeys.GenMACCSKeys(mol)) for mol in mols]
                np.testing.assert_array_equal(archive['maccs_raw'][idx], np.mean(keys, axis=0))
                col = archive['physchem_names'].tolist().index('MolWt')
                np.testing.assert_allclose(archive['physchem_raw'][idx, col], np.mean([Descriptors.MolWt(m) for m in mols]))
            for name in (*drugs.RDKIT_VIEWS, 'ecfp4_bin'):
                assert archive[name].dtype == np.float32 and np.isfinite(archive[name]).all()
            reordered = dict(archive)
        reordered['drug_labels'] = reordered['drug_labels'][::-1]
        np.savez(out / 'rdkit_features.npz', **reordered)
        with _raises(ValueError, 'differs from the frozen drug axis'):
            drugs.load_drug_feature_views(out)


def test_pretrained_cache_and_attention_mask():
    class Tokenizer:
        def __call__(self, strings, **kwargs):
            assert kwargs == dict(padding=True, truncation=True, max_length=512,
                                  return_special_tokens_mask=True, return_tensors='pt')
            n = len(strings)
            return dict(input_ids=torch.tensor([[99, len(s), s.count('C'), 97, 42] for s in strings]),
                        attention_mask=torch.tensor([[1, 1, 1, 1, 0]] * n),
                        special_tokens_mask=torch.tensor([[1, 0, 0, 1, 0]] * n))

    class Model(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            assert torch.is_inference_mode_enabled() and not self.training
            ids = input_ids.float()
            return SimpleNamespace(last_hidden_state=torch.stack((ids, ids.square()), dim=-1))

    def load_tokenizer(model, **kwargs):
        if model == drugs.MODELS['molformer']:
            assert kwargs['trust_remote_code']
            raise ImportError('missing einops')
        if model == drugs.MODELS['chemberta_mlm']:
            raise OSError('missing ChemBERTa weights')
        return Tokenizer()

    mock = SimpleNamespace(__version__='5.0.0', AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
                           AutoModel=SimpleNamespace(from_pretrained=lambda *a, **kw: Model()))
    np.testing.assert_array_equal(drugs._embed_smiles(['CCCC'], Model().eval(), Tokenizer(), 'cpu', 1), [[4, 16]])
    with TemporaryDirectory() as directory, patch.dict(sys.modules, {'transformers': mock}):
        out = Path(directory)
        with patch.object(drugs, '_optional_chem', return_value=None):
            meta = drugs.build_drug_smiles(ROOT)
        meta.to_csv(out / drugs.SMILES_FILE, index=False)
        with patch.object(drugs, '_optional_chem', side_effect=AssertionError('Used RDKit for cached SMILES')):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                drugs.main(['--extract-pretrained', '--out-dir', directory, '--models', 'chemberta_mtr', 'molformer'])
            assert any('Skipping' in str(w.message) and 'missing einops' in str(w.message) for w in caught)
        marker = json.loads((out / 'drug_features.complete.json').read_text(encoding='utf-8'))
        assert marker['loaded_models'] == ['chemberta_mtr']
        views, _, _ = drugs.load_drug_feature_views(out, 'chemberta_mtr')
        features = views['chemberta_mtr']
        assert features.shape == (376, 2) and features.dtype == np.float32
        assert np.isfinite(features).all()
        inventory = drugs._component_smiles(meta)
        raw = drugs._pool_drugs(inventory, lambda batch: drugs._embed_smiles(batch, Model().eval(), Tokenizer(), 'cpu', 32))
        training = raw[meta.split.eq('train')]
        expected = (raw - training.mean(axis=0)) / training.std(axis=0)
        np.testing.assert_array_equal(features, np.clip(expected, -10, 10).astype(np.float32))
        with _raises(OSError, 'missing ChemBERTa weights'):
            drugs.main(['--extract-pretrained', '--out-dir', directory, '--models', 'chemberta_mlm'])


def _summary_fixture(root):
    cohort, latent, shards = (root / name for name in ('cohort', 'latent', 'test-dmso'))
    cohort.mkdir()
    shards.mkdir()
    train_counts = {9: np.array([[2, 4, 1], [1, 0, 3], [4, 0, 0]]), 2: np.array([[4, 1, 7], [0, 6, 2]])}
    train_rows = np.concatenate(list(train_counts.values()))
    conditions = pd.DataFrame([
        dict(cond_id=9, role='train', n_cells=3, start_row=0, stop_row=3),
        dict(cond_id=2, role='train', n_cells=2, start_row=3, stop_row=5),
        dict(cond_id=4, role='validation_new_drug', n_cells=1, start_row=5, stop_row=6),
        dict(cond_id=5, role='test_new_drug', n_cells=1, start_row=6, stop_row=7),
        dict(cond_id=6, role='supplement_test_drug_validation_line', n_cells=1, start_row=7, stop_row=8),
    ])
    condition_path = cohort / 'conditions.parquet'
    conditions.iloc[::-1].to_parquet(condition_path, index=False)
    axis = pd.DataFrame(dict(gene_index=[0, 1, 2], token_id=[3, 7, 9], ensembl_id=['E0', 'E1', 'E2']))
    axis.to_csv(root / 'axis.csv', index=False)
    (cohort / 'cohort.complete.json').write_text(json.dumps(dict(root='..', gene_axis='../axis.csv')), encoding='utf-8')
    files = [[0, 3, 6, 2], [4, 1, 5, 7]]
    names = [f'raw-{i}.parquet' for i in range(len(files))]
    for name, destinations in zip(names, files):
        rows = [dict(genes=[3, 7, 9], expressions=train_rows[d].tolist()) if d < len(train_rows)
                else dict(genes=[], expressions=[]) for d in destinations]
        pq.write_table(pa.Table.from_pylist(rows), root / name, row_group_size=2)
    pd.DataFrame(dict(file_id=range(len(names)), rel_path=names)).to_csv(cohort / 'file_manifest.csv', index=False)
    np.save(cohort / 'file_offsets.npy', np.r_[0, np.cumsum(list(map(len, files)))])
    np.save(cohort / 'file_sorted_rows.npy', np.concatenate([np.arange(len(f), dtype=np.uint32) for f in files]))
    np.save(cohort / 'file_sorted_dest.npy', np.concatenate(files).astype(np.int64))

    pools = pd.DataFrame(dict(dmso_pool_id=[0, 1, 2], ls=['train', 'validation', 'test'],
                              line=['t', 'v', 'z'], plate=['a'] * 3, dmso_n=[4, 3, 2]))
    pools.iloc[::-1].to_parquet(cohort / 'dmso_pools.parquet', index=False)
    controls = [np.array([[2, 1, 5], [0, 2, 7], [3, 2, 1], [4, 5, 6]]),
                np.array([[1, 3, 2], [4, 6, 2], [3, 1, 1]]), np.array([[0, 1, 9], [4, 6, 1]])]
    expected_means = np.stack([_cp10k(x).mean(axis=0) for x in controls])
    source = root / 'dmso_means.npy'
    np.save(source, np.vstack((expected_means[:2], np.full(3, np.nan))))
    strata = pools.assign(stratum=[29, 28, 27])
    strata.to_csv(shards / 'strata.csv', index=False)
    strata.rename(columns={'ls': 'role', 'dmso_n': 'rows'}).assign(shard=0)[
        ['role', 'shard', 'rows']].to_csv(shards / 'shards.csv', index=False)
    for pool, counts in zip(strata.itertuples(index=False), controls):
        split_dir = shards / pool.ls
        split_dir.mkdir()
        pd.DataFrame(dict(stratum=np.full(len(counts), pool.stratum))).to_parquet(
            split_dir / '000.parquet', index=False)
        csr = sparse.csr_matrix(counts)
        arrays = dict(counts=csr.data, indices=csr.indices, indptr=csr.indptr)
        if pool.ls == 'train':
            arrays['library_size'] = counts.sum(axis=1)
        np.savez(split_dir / '000.npz', **arrays)

    latent_index = initialize_perturbations(latent, conditions, ('train', 'validation_new_drug'))
    assert set(latent_index.role) == {'train', 'validation_new_drug'}
    (latent / 'validation_new_drug.fp16.npy').unlink()
    rng = np.random.default_rng(42)
    pert = rng.normal(size=(len(train_rows), LATENT_DIM)).astype(np.float16)
    np.save(latent / 'train.fp16.npy', pert)
    dmso_latents = [rng.normal(loc=i, size=(n, LATENT_DIM)).astype(np.float16) for i, n in enumerate(pools.dmso_n)]
    for split, values in zip(pools.ls, dmso_latents):
        np.save(latent / f'dmso_{split}.fp16.npy', values)
    dmso_index(pools).to_parquet(latent / 'dmso_index.parquet', index=False)
    latent_stats = write_train_stats(latent, batch_size=2)
    pca = dict(center=np.array([1.0, 2.0, 3.0]), basis=rng.normal(size=(3, N_PCA)),
               scale=np.linspace(0.5, 2.0, N_PCA))
    pca_path = root / 'pca_64.npz'
    np.savez(pca_path, **pca)
    return SimpleNamespace(cohort=cohort, latent=latent, shards=shards, conditions=conditions, controls=controls,
                           train_counts=train_counts, source=source, expected_means=expected_means,
                           pert=pert, dmso=dmso_latents, stats=latent_stats, pca=pca, pca_path=pca_path)


def _cp10k(values):
    return values * (10_000.0 / values.sum(axis=1))[:, None]


def _check_dmso_libraries(out, controls):
    with np.load(out / summaries.DMSO_LIBRARY_FILE) as archive:
        ids, indptr, sizes = (archive[key] for key in ('dmso_pool_ids', 'indptr', 'library_sizes'))
        assert ids.dtype == indptr.dtype == np.int64 and sizes.dtype == np.float32
        assert archive['pool_splits'].dtype.kind == 'U'
        np.testing.assert_array_equal(ids, [0, 1, 2])
        np.testing.assert_array_equal(archive['pool_splits'], ['train', 'validation', 'test'])
        np.testing.assert_array_equal(indptr, [0, 4, 7, 9])
        np.testing.assert_array_equal(sizes, np.concatenate([rows.sum(axis=1) for rows in controls]))


def test_train_summaries_parity_and_role_lock():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        f = _summary_fixture(root)
        out = root / 'summaries'
        result = summaries.main(['--mode', 'all', '--cohort-dir', str(f.cohort), '--latent-dir', str(f.latent),
                                 '--out-dir', str(out), '--batch-size', '2', '--workers', '2',
                                 '--dmso-means-path', str(f.source), '--dmso-dirs', str(f.shards),
                                 '--pca-path', str(f.pca_path)])
        assert result == out
        ids = np.load(out / 'train_cond_ids.npy')
        np.testing.assert_array_equal(ids, [2, 9])
        gene_means = np.load(out / 'train_pert_means.npy')
        expected_gene = np.stack([_cp10k(f.train_counts[i]).mean(axis=0) for i in ids]).astype(np.float32)
        np.testing.assert_array_equal(gene_means, expected_gene)
        np.testing.assert_array_equal(np.load(out / 'dmso_gene_means.npy'), f.expected_means.astype(np.float32))
        dmso_genes = f.expected_means.astype(np.float32).astype(np.float64)
        expected_pca = ((np.log1p(dmso_genes) - f.pca['center']) @ f.pca['basis']) / f.pca['scale']
        np.testing.assert_array_equal(np.load(out / 'dmso_pca64.npy'), expected_pca.astype(np.float32))
        with np.load(out / 'latent_summaries.npz') as latent:
            np.testing.assert_array_equal(latent['train_cond_ids'], ids)
            pert_z = (f.pert.astype(np.float64) - f.stats['pert_mean']) / f.stats['pert_std']
            for i, expected in enumerate((pert_z[3:], pert_z[:3])):
                np.testing.assert_array_equal(latent['train_z_mean'][i], expected.mean(axis=0).astype(np.float32))
                np.testing.assert_array_equal(latent['train_z_std'][i], expected.std(axis=0).astype(np.float32))
            np.testing.assert_array_equal(latent['dmso_pool_ids'], [0, 1, 2])
            for i, raw in enumerate(f.dmso):
                z = (raw.astype(np.float64) - f.stats['dmso_mean']) / f.stats['dmso_std']
                in_pert = (raw.astype(np.float64) - f.stats['pert_mean']) / f.stats['pert_std']
                expected = dict(dmso_z_mean=z.mean(axis=0), dmso_z_std=z.std(axis=0),
                                dmso_z_q25=np.quantile(z, .25, axis=0), dmso_z_q75=np.quantile(z, .75, axis=0),
                                dmso_in_pert_z_mean=in_pert.mean(axis=0))
                for key, values in expected.items():
                    np.testing.assert_allclose(latent[key][i], values.astype(np.float32), rtol=0, atol=2e-15)
            np.testing.assert_array_equal(latent['dmso_pca64'], expected_pca.astype(np.float32))
        marker = json.loads((out / summaries.COMPLETE).read_text(encoding='utf-8'))
        assert marker['mode'] == 'all' and marker['train_cells'] == 5 and marker['perturbation_role'] == 'train'
        assert sorted(path.name for path in out.iterdir()) == sorted([summaries.COMPLETE, *marker['files']])
        _check_dmso_libraries(out, f.controls)
        summaries.main(['--mode', 'dmso_libs', '--cohort-dir', str(f.cohort), '--out-dir', str(out),
                        '--dmso-dirs', str(f.shards)])
        updated = json.loads((out / summaries.COMPLETE).read_text(encoding='utf-8'))
        assert updated['mode'] == 'dmso_libs' and updated['files'] == marker['files']
        _check_dmso_libraries(out, f.controls)

        store = LatentStore(f.latent)
        train = f.conditions.loc[f.conditions.role == 'train']
        with patch.object(store, 'open_role_memmap', side_effect=AssertionError('Opened a perturbation store')):
            for role in f.conditions.role.unique()[1:]:
                with _raises(ValueError, 'require the train role'):
                    summaries._train_latent_summary(store, train, None, None, role=role)
            with _raises(ValueError, 'require the train role'):
                summaries._train_latent_summary(store, f.conditions, None, None)


def test_dmso_libraries_standalone_and_validation():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        f = _summary_fixture(root)
        out = root / 'summaries'
        options = dict(cohort_dir=f.cohort, out_dir=out, dmso_dirs=[f.shards])
        summaries.build_train_summaries(root, mode='dmso_libs', **options)
        _check_dmso_libraries(out, f.controls)
        assert {path.name for path in out.iterdir()} == {summaries.COMPLETE, summaries.DMSO_LIBRARY_FILE}
        summaries.build_train_summaries(root, mode='latent', latent_dir=f.latent, **options)
        marker = json.loads((out / summaries.COMPLETE).read_text(encoding='utf-8'))
        assert set(marker['files']) == {summaries.DMSO_LIBRARY_FILE, 'latent_summaries.npz'}

        pools_path = f.cohort / 'dmso_pools.parquet'
        pools = pd.read_parquet(pools_path)
        pools.assign(dmso_n=pools.dmso_n + pools.ls.eq('test')).to_parquet(pools_path, index=False)
        with _raises(ValueError, 'DMSO pool count mismatch for ID 2: observed 2, expected 3'):
            summaries.build_train_summaries(root, mode='dmso_libs', **options)
        pools.to_parquet(pools_path, index=False)

        shard_path = f.shards / 'train/000.npz'
        with np.load(shard_path) as archive:
            arrays = dict(archive)
        arrays['library_size'] = np.array([8.0, np.nan, 6.0, 15.0])
        np.savez(shard_path, **arrays)
        with _raises(ValueError, 'Invalid DMSO library sizes'):
            summaries.build_train_summaries(root, mode='dmso_libs', **options)
        assert json.loads((out / summaries.COMPLETE).read_text(encoding='utf-8')) == marker
        _check_dmso_libraries(out, f.controls)


def test_gene_count_mismatch_cannot_publish():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        f = _summary_fixture(root)
        paths = f.cohort / 'file_sorted_dest.npy'
        destinations = np.load(paths)
        destinations[0] = 6
        np.save(paths, destinations)
        out = root / 'summaries'
        with _raises(ValueError, 'Training condition count mismatch for ID 9: observed 2, expected 3'):
            summaries.build_train_summaries(root, mode='gene', cohort_dir=f.cohort, out_dir=out,
                                            dmso_means_path=f.source, dmso_dirs=[f.shards], workers=1, batch_size=2)
        assert not list(out.iterdir())


def run_all_tests():
    test_drug_inventory_and_component_pooling()
    test_train_only_standardization()
    test_rdkit_component_averaging_and_runtime_views()
    test_pretrained_cache_and_attention_mask()
    test_train_summaries_parity_and_role_lock()
    test_dmso_libraries_standalone_and_validation()
    test_gene_count_mismatch_cannot_publish()


if __name__ == '__main__':
    run_all_tests()
