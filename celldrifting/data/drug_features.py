"""Build drug feature views from molecular structures on the frozen Tahoe axis."""

import argparse
import json
import os
import re
import warnings
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .. import DEFAULT_ROOT, GEN_DIR, atomic_path, write_json
from .cohort import _first_file


N_DRUGS = 376
SPLITS = ('train', 'validation', 'test')
SMILES_FILE = 'drug_smiles_376.csv'
COMPLETE = 'drug_features.complete.json'
MULTICOMPONENT_SMILES = {
    'Sacubitril/Valsartan': (
        'CCOC(=O)[C@H](C)C[C@@H](CC1=CC=C(C=C1)C2=CC=CC=C2)NC(=O)CCC(=O)O',
        'CCCCC(=O)N(CC1=CC=C(C=C1)C2=CC=CC=C2C3=NNN=N3)[C@@H](C(C)C)C(=O)O',
    ),
    'Verteporfin': (
        'CC1=C(C2=CC3=NC(=CC4=C(C(=C(N4)C=C5[C@@]6([C@@H](C(=CC=C6C(=N5)C=C1N2)C(=O)OC)C(=O)OC)C)C)CCC(=O)OC)C(=C3C)CCC(=O)O)C=C',
        'CC1=C(C2=CC3=NC(=CC4=C(C(=C(N4)C=C5[C@@]6([C@@H](C(=CC=C6C(=N5)C=C1N2)C(=O)OC)C(=O)OC)C)C)CCC(=O)O)C(=C3C)CCC(=O)OC)C=C',
    ),
}
MODELS = {
    'chemberta_mtr': 'DeepChem/ChemBERTa-77M-MTR',
    'chemberta_mlm': 'DeepChem/ChemBERTa-77M-MLM',
    'molformer': 'ibm/MoLFormer-XL-both-10pct',
}
RDKIT_VIEWS = ('ecfp4_count', 'ecfp6_count', 'maccs', 'physchem')
SMILES_PATTERN = re.compile(
    r'(?:\[\d*(?:[A-Z][a-z]?|[bcnops]|se|as|\*)(?:@(?:@|(?:TH|AL|SP|TB|OH)\d+)?)?'
    r'(?:H\d?)?(?:[+-](?:\d+|[+-]*))?(?::\d+)?\]|Br|Cl|[BCNOPSFIbcnops*]|%\d{2}|[\d().=#\-\\/:$])+')


def fit_standardize(raw_matrix, train_mask, clip_z=10.0, drop_zero_var=True):
    """Fit population mean and scale on training rows and transform all rows."""
    values = np.asarray(raw_matrix, dtype=np.float64)
    train_mask = np.asarray(train_mask)
    if (values.ndim != 2 or train_mask.shape != (len(values),)
            or train_mask.dtype.kind != 'b' or not train_mask.any()):
        raise ValueError('Expected a 2D matrix and a nonempty boolean training mask')
    keep = np.isfinite(values).all(axis=0) if drop_zero_var else np.ones(values.shape[1], dtype=bool)
    train = values[train_mask][:, keep]
    mean = train.mean(axis=0)
    std = train.std(axis=0, ddof=0)
    if drop_zero_var:
        variable = std > 1e-8
        keep[keep] = variable
        mean, std = mean[variable], std[variable]
    else:
        std = np.maximum(std, 1e-6)
    standardized = (values[:, keep] - mean) / std
    if clip_z is not None:
        np.clip(standardized, -clip_z, clip_z, out=standardized)
    return standardized.astype(np.float32), mean.astype(np.float32), std.astype(np.float32), keep


def _optional_chem():
    try:
        from rdkit import Chem
    except ImportError:
        return None
    return Chem


def _validate_axis(meta):
    labels = meta.drug_label.to_list()
    if (len(labels) != N_DRUGS or not meta.drug_label.is_unique or labels != sorted(labels)
            or not all(label and label == label.strip() for label in labels)
            or not np.array_equal(meta.drug_idx, np.arange(N_DRUGS))):
        raise ValueError(f'Expected {N_DRUGS} unique drug labels in canonical order')
    if (set(meta.split) != set(SPLITS) or meta.parent_group.eq('').any()
            or meta.groupby('parent_group').split.nunique().ne(1).any()):
        raise ValueError('Every drug parent must have one train, validation, or test assignment')


def _validate_smiles(smiles, label):
    if (not isinstance(smiles, str) or not SMILES_PATTERN.fullmatch(smiles)
            or not all(part and any(char.isalpha() or char == '*' for char in part)
                       for part in smiles.split('.'))):
        raise ValueError(f'Invalid or empty SMILES for {label!r}: {smiles!r}')
    depth = 0
    for branch in re.findall(r'[()]', smiles):
        depth += 1 if branch == '(' else -1
        if depth < 0:
            break
    if depth:
        raise ValueError(f'Unbalanced SMILES branches for {label!r}: {smiles!r}')


def build_drug_smiles(root=DEFAULT_ROOT, drug_label_to_parent=None, drug_parent_splits=None, *, augment=False):
    """Resolve audited structures, optionally including four seeded SMILES per component."""
    root = Path(root)
    audit = root / 'audits/full_axis_split'
    mapping = drug_label_to_parent or _first_file(
        root / 'Runs/Tahoe_full_drug_identity_20261121/drug_label_to_parent.csv',
        audit / 'drug_label_to_parent.csv', root / 'drug_label_to_parent.csv')
    splits_path = drug_parent_splits or _first_file(
        root / 'Runs/Tahoe_full_axis_split_20261121/drug_parent_splits.csv',
        audit / 'drug_parent_splits.csv', root / 'drug_parent_splits.csv')
    columns = ['drug_label', 'parent_group', 'entity_type', 'parent_smiles']
    drugs = pd.read_csv(mapping, dtype=str, keep_default_na=False, usecols=columns)
    parents = pd.read_csv(splits_path, dtype=str, keep_default_na=False,
                          usecols=lambda name: name in ('parent_group', 'split', 'labels'))
    drugs = drugs.apply(lambda column: column.str.strip())
    parents = parents.apply(lambda column: column.str.strip())
    if set(drugs.parent_group) != set(parents.parent_group) or not parents.parent_group.is_unique:
        raise ValueError('Drug mapping and split table must have matching, uniquely assigned parents')
    if 'labels' in parents:
        listed = {(row.parent_group, label.strip()) for row in parents.itertuples(index=False)
                  for label in row.labels.split(' | ')}
        if listed != set(zip(drugs.parent_group, drugs.drug_label)):
            raise ValueError('Drug labels in the split table differ from the drug mapping')
    meta = drugs.merge(parents[['parent_group', 'split']], on='parent_group', validate='many_to_one')
    meta = meta.sort_values('drug_label', kind='stable', ignore_index=True)
    meta.insert(0, 'drug_idx', np.arange(len(meta)))
    _validate_axis(meta)

    chem = _optional_chem()
    if augment and chem is None:
        raise ImportError('RDKit is required to extract fingerprints and augment SMILES')
    resolved, augmented = [], []
    seeds = np.random.default_rng(0)
    for row in meta.itertuples(index=False):
        components = MULTICOMPONENT_SMILES.get(row.drug_label, (row.parent_smiles,))
        canonical, variants = [], []
        for smiles in components:
            _validate_smiles(smiles, row.drug_label)
            if chem is not None:
                molecule = chem.MolFromSmiles(smiles)
                if molecule is None or not molecule.GetNumAtoms():
                    raise ValueError(f'Invalid SMILES for {row.drug_label!r}: {smiles!r}')
                smiles = chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
            canonical.append(smiles)
            if augment:
                random_smiles = chem.MolToRandomSmilesVect(
                    chem.MolFromSmiles(smiles), 4, randomSeed=int(seeds.integers(1, 2**31)))
                variants.append([smiles, *random_smiles])
        resolved.append(canonical)
        augmented.append(variants)

    result = meta[['drug_idx', 'drug_label', 'parent_group', 'split', 'entity_type']].assign(
        smiles_joined=['.'.join(parts) for parts in resolved], n_components=list(map(len, resolved)),
        components_json=list(map(json.dumps, resolved)))
    if augment:
        result['aug_smiles_json'] = list(map(json.dumps, augmented))
    return result


def _component_smiles(meta, *, augment=False):
    """Return a list of SMILES variants for each component of each drug."""
    inventory = []
    for row in meta.itertuples(index=False):
        if hasattr(row, 'components_json'):
            components = json.loads(row.components_json)
        elif row.n_components == 1:
            components = [row.smiles_joined]
        else:
            components = row.smiles_joined.split('.')
        if (not components or len(components) != row.n_components
                or '.'.join(components) != row.smiles_joined):
            raise ValueError(f'Conflicting component inventory for {row.drug_label!r}')
        variants = (json.loads(row.aug_smiles_json) if augment and getattr(row, 'aug_smiles_json', '')
                    else [[component] for component in components])
        if len(variants) != len(components) or any(not forms or forms[0] != component
                                                  for forms, component in zip(variants, components)):
            raise ValueError(f'Conflicting augmented SMILES for {row.drug_label!r}')
        for forms in variants:
            for smiles in forms:
                _validate_smiles(smiles, row.drug_label)
        inventory.append(variants)
    return inventory


def _rdkit_raw(meta):
    from rdkit import Chem, rdBase
    from rdkit.Chem import AllChem, Descriptors, MACCSkeys

    try:
        from rdkit.Chem import rdFingerprintGenerator
    except ImportError:
        rdFingerprintGenerator = None
    get_morgan = getattr(rdFingerprintGenerator, 'GetMorganGenerator', None)
    generators = {} if get_morgan is None else {
        radius: get_morgan(radius=radius, fpSize=2048, includeChirality=True)
        for radius in (2, 3)
    }
    names, descriptors = zip(*Descriptors._descList)

    def fingerprints(mol, radius):
        if generators:
            fp = generators[radius].GetCountFingerprint(mol)
        else:
            fp = AllChem.GetHashedMorganFingerprint(mol, radius, nBits=2048, useChirality=True)
        counts = np.zeros(2048, dtype=np.float32)
        for bit, count in fp.GetNonzeroElements().items():
            counts[bit] = count
        return counts

    def descriptor_value(descriptor, mol):
        try:
            return float(descriptor(mol))
        except (ArithmeticError, RuntimeError, TypeError, ValueError):
            return np.nan

    matrices = {name: [] for name in (*RDKIT_VIEWS, 'ecfp4_bin')}
    with nullcontext() if generators else rdBase.BlockLogs():
        for drug in _component_smiles(meta):
            rows = {name: [] for name in matrices}
            for (smiles,) in drug:
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    raise ValueError(f'RDKit could not parse {smiles!r}')
                ecfp4 = fingerprints(mol, 2)
                rows['ecfp4_count'].append(np.log1p(ecfp4))
                rows['ecfp4_bin'].append(ecfp4 > 0)
                rows['ecfp6_count'].append(np.log1p(fingerprints(mol, 3)))
                rows['maccs'].append(np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32))
                rows['physchem'].append([descriptor_value(func, mol) for func in descriptors])
            for name in matrices:
                matrices[name].append(np.mean(rows[name], axis=0, dtype=np.float64))
    return {name: np.asarray(rows) for name, rows in matrices.items()}, np.asarray(names, dtype=str)


def _axis_arrays(meta):
    return dict(drug_labels=meta.drug_label.to_numpy(dtype=str), parent_groups=meta.parent_group.to_numpy(dtype=str),
                splits=meta.split.to_numpy(dtype=str), train_mask=meta.split.eq('train').to_numpy(),
                smiles_joined=meta.smiles_joined.to_numpy(dtype=str))


def _save_features(path, arrays):
    with atomic_path(path) as partial, partial.open('wb') as file:
        np.savez(file, **arrays)


def extract_rdkit(meta, out_dir):
    """Average component fingerprints and descriptors, then fit training scalers."""
    raw, names = _rdkit_raw(meta)
    arrays = _axis_arrays(meta)
    for name, matrix in raw.items():
        is_descriptor = name == 'physchem'
        values, _, _, keep = fit_standardize(matrix, arrays['train_mask'], drop_zero_var=is_descriptor)
        arrays[name] = values
        arrays[f'{name}_raw'] = matrix[:, keep].astype(np.float32)
        if not np.isfinite(values).all() or not np.isfinite(arrays[f'{name}_raw']).all():
            raise ValueError(f'Non-finite RDKit feature values in {name}')
        if is_descriptor:
            arrays['physchem_names'] = names[keep]
    _save_features(Path(out_dir) / 'rdkit_features.npz', arrays)


def _embed_smiles(smiles, model, tokenizer, device, batch_size):
    import torch

    rows = []
    with torch.inference_mode():
        for start in range(0, len(smiles), batch_size):
            tokens = tokenizer(smiles[start:start + batch_size], padding=True, truncation=True, max_length=512,
                               return_special_tokens_mask=True, return_tensors='pt')
            special = tokens.pop('special_tokens_mask').to(device).bool()
            inputs = {key: value.to(device) for key, value in tokens.items()}
            mask = inputs['attention_mask'].bool() & ~special
            length = mask.sum(dim=1, keepdim=True)
            if (length == 0).any():
                raise ValueError('SMILES tokenization produced an empty molecular sequence')
            hidden = model(**inputs).last_hidden_state.float()
            pooled = (hidden.masked_fill(~mask.unsqueeze(-1), 0).sum(dim=1) / length)
            rows.append(pooled.cpu().numpy())
    return np.concatenate(rows)


def _pool_drugs(inventory, embed):
    strings = list(dict.fromkeys(smiles for drug in inventory for forms in drug for smiles in forms))
    embeddings = np.asarray(embed(strings), dtype=np.float64)
    if embeddings.ndim != 2 or len(embeddings) != len(strings) or not np.isfinite(embeddings).all():
        raise ValueError('Invalid molecular embeddings')
    by_smiles = dict(zip(strings, embeddings))
    drugs = []
    for drug in inventory:
        components = np.stack([np.mean([by_smiles[smiles] for smiles in forms], axis=0) for forms in drug])
        norms = np.linalg.norm(components, axis=1, keepdims=True)
        drugs.append((components / np.maximum(norms, 1e-12)).mean(axis=0))
    return np.stack(drugs)


def extract_pretrained(meta, out_dir, models=tuple(MODELS), batch_size=32):
    """Embed molecule-only tokens using masked means and per-component L2 normalization."""
    import torch
    import transformers

    inventory = _component_smiles(meta, augment=True)
    arrays = _axis_arrays(meta)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loaded = []
    for name in dict.fromkeys(models):
        model_id = MODELS[name]
        options = {}
        if name == 'molformer':
            options['trust_remote_code'] = True
            if transformers.__version__.split('.')[0] == '4':
                options['revision'] = 'compat-v4'
        try:
            tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, **options)
            model_options = {**options, 'deterministic_eval': True} if name == 'molformer' else options
            model = transformers.AutoModel.from_pretrained(model_id, **model_options).to(device).eval()
        except Exception as exc:
            if name != 'molformer':
                raise
            warnings.warn(f'Skipping {model_id}: {type(exc).__name__}: {exc}', stacklevel=2)
            continue
        raw = _pool_drugs(inventory, lambda smiles: _embed_smiles(smiles, model, tokenizer, device, batch_size))
        arrays[name], _, _, _ = fit_standardize(raw, arrays['train_mask'])
        del model
        loaded.append(name)
    arrays['loaded_models'] = np.asarray(loaded, dtype=str)
    _save_features(Path(out_dir) / 'pretrained_chem.npz', arrays)
    return loaded


def _read_meta(directory):
    meta = pd.read_csv(directory / SMILES_FILE, keep_default_na=False,
                       dtype={'drug_label': str, 'parent_group': str, 'split': str})
    _validate_axis(meta)
    return meta


def load_drug_feature_views(feature_dir, views=('rdkit',)):
    """Return requested float32 views, their frozen drug axis, and its label lookup."""
    directory = Path(feature_dir)
    meta = _read_meta(directory)
    expected = _axis_arrays(meta)
    views = (views,) if isinstance(views, str) else tuple(views)
    keys = dict(ecfp4='ecfp4_count', ecfp6='ecfp6_count')
    result = {}
    for file, supported in [('rdkit_features.npz', (*RDKIT_VIEWS, 'rdkit', 'ecfp4', 'ecfp6', 'ecfp4_bin')),
                            ('pretrained_chem.npz', MODELS)]:
        requested = [name for name in views if name in supported]
        if not requested:
            continue
        with np.load(directory / file) as archive:
            for field, values in expected.items():
                if field == 'smiles_joined' and field not in archive:
                    continue
                if field == 'splits' and file == 'pretrained_chem.npz' and field not in archive:
                    continue
                if not np.array_equal(archive[field], values):
                    raise ValueError(f'{file} {field} differs from the frozen drug axis')
            for name in requested:
                fields = RDKIT_VIEWS if name == 'rdkit' else (keys.get(name, name),)
                if any(field not in archive for field in fields):
                    raise ValueError(f'Drug feature view {name!r} is unavailable in {file}')
                matrices = [archive[field].astype(np.float32, copy=False) for field in fields]
                if any(x.ndim != 2 or x.shape[0] != len(meta) or not np.isfinite(x).all() for x in matrices):
                    raise ValueError(f'Invalid matrix shape or non-finite values for {name!r}')
                result[name] = matrices[0] if len(matrices) == 1 else np.concatenate(matrices, axis=1)
    if missing := set(views).difference(result):
        raise ValueError(f'Unknown drug feature views: {sorted(missing)}')
    return {name: result[name] for name in views}, meta, dict(zip(meta.drug_label, meta.drug_idx))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--drug-label-to-parent', type=Path)
    parser.add_argument('--drug-parent-splits', type=Path)
    parser.add_argument('--out-dir', '--out', type=Path)
    parser.add_argument('--extract-rdkit', action='store_true')
    parser.add_argument('--extract-pretrained', action='store_true')
    parser.add_argument('--models', nargs='+', choices=MODELS, default=tuple(MODELS))
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args(argv)
    if not (args.extract_rdkit or args.extract_pretrained) or args.batch_size < 1:
        parser.error('Select an extraction stage and a positive batch size')

    out = args.out_dir or args.root / GEN_DIR / 'drug_features'
    out.mkdir(parents=True, exist_ok=True)
    lock = out / '.extracting'
    lock.mkdir()
    try:
        with TemporaryDirectory(prefix='.drug-features-', dir=out) as directory:
            stage = Path(directory)
            if args.extract_rdkit or not (out / SMILES_FILE).is_file() or args.drug_label_to_parent or args.drug_parent_splits:
                meta = build_drug_smiles(args.root, args.drug_label_to_parent, args.drug_parent_splits,
                                         augment=args.extract_rdkit)
                meta.to_csv(stage / SMILES_FILE, index=False)
            else:
                meta = _read_meta(out)
            if args.extract_rdkit:
                extract_rdkit(meta, stage)
            if args.extract_pretrained:
                loaded = extract_pretrained(meta, stage, args.models, args.batch_size)
                write_json(stage / COMPLETE, dict(n_drugs=len(meta), loaded_models=loaded,
                                                   rdkit=args.extract_rdkit or (out / 'rdkit_features.npz').is_file()))
            (out / COMPLETE).unlink(missing_ok=True)
            for path in stage.iterdir():
                if path.name != COMPLETE:
                    os.replace(path, out / path.name)
            if (stage / COMPLETE).is_file():
                os.replace(stage / COMPLETE, out / COMPLETE)
    finally:
        lock.rmdir()
    return out


if __name__ == '__main__':
    main()
