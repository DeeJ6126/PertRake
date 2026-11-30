"""Build native pure-structure drug representations for PRnet and chemCPA.

Uses ONLY pure chemical structures (`drug_smiles_376.csv`) and fits all scalers
strictly on `train_mask` (zero validation/test leakage). Must be run in an
environment with RDKit installed (e.g. `prompt` on shy-server).
"""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd

from .. import DEFAULT_ROOT, GEN_DIR, atomic_path
from ..data.drug_features import SMILES_FILE, fit_standardize

NATIVE_DRUG_FILE = 'baseline_native_drugs.npz'


def compute_prnet_fcfp4(components_list, n_bits=1024):
    """Compute 1024-bit RDKit FCFP4 (radius=2, useFeatures=True) across components."""
    from rdkit import Chem, rdBase
    from rdkit.Chem import AllChem

    try:
        from rdkit.Chem import rdFingerprintGenerator
    except ImportError:
        rdFingerprintGenerator = None

    get_morgan = getattr(rdFingerprintGenerator, 'GetMorganGenerator', None)
    gen = (get_morgan(radius=2, fpSize=n_bits,
                      atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen())
           if get_morgan is not None and hasattr(rdFingerprintGenerator, 'GetMorganFeatureAtomInvGen')
           else None)

    rows = np.zeros((len(components_list), n_bits), dtype=np.float32)
    with nullcontext() if gen is not None else rdBase.BlockLogs():
        for i, components in enumerate(components_list):
            acc = np.zeros(n_bits, dtype=np.float32)
            for smi in components:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    raise ValueError(f'RDKit failed to parse SMILES: {smi!r}')
                if gen is not None:
                    arr = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
                else:
                    bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, useFeatures=True, nBits=n_bits)
                    arr = np.frombuffer(bv.ToBitString().encode('ascii'), dtype=np.uint8).astype(np.float32) - ord('0')
                acc += arr
            rows[i] = np.clip(acc, 0.0, 1.0)
    if not np.isfinite(rows).all():
        raise ValueError('Non-finite values in PRnet FCFP4 features')
    return rows


def scale_prnet_fcfp4_by_dose(fcfp4, dose_uM):
    """Scale FCFP4 by log10(dose_nM + 1.0) where dose_nM = dose_uM * 1000.0."""
    dose_nm = np.asarray(dose_uM, dtype=np.float32) * 1000.0
    scale = np.log10(np.maximum(dose_nm, 0.0) + 1.0)
    if scale.ndim == 1:
        scale = scale[:, None]
    return fcfp4 * scale


def compute_chemcpa_rdkit2d(components_list, train_mask):
    """Compute train-standardized RDKit 2D physicochemical descriptors (clip [-10, 10])."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    names, descriptors = zip(*Descriptors._descList)

    def desc_val(fn, mol):
        try:
            return float(fn(mol))
        except (ArithmeticError, RuntimeError, TypeError, ValueError):
            return np.nan

    raw = np.empty((len(components_list), len(descriptors)), dtype=np.float64)
    for i, components in enumerate(components_list):
        comp_vals = []
        for smi in components:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                raise ValueError(f'RDKit failed to parse SMILES: {smi!r}')
            comp_vals.append([desc_val(fn, mol) for fn in descriptors])
        raw[i] = np.mean(comp_vals, axis=0, dtype=np.float64)

    standardized, mean, std, keep = fit_standardize(raw, train_mask, clip_z=10.0, drop_zero_var=True)
    if not np.isfinite(standardized).all():
        raise ValueError('Non-finite values in chemCPA RDKit 2D features')
    return standardized, raw[:, keep].astype(np.float32), np.asarray(names, dtype=str)[keep], mean, std


def build_native_drug_features(drug_features_dir):
    """Generate and save baseline_native_drugs.npz from drug_smiles_376.csv and rdkit_features.npz."""
    drug_features_dir = Path(drug_features_dir)
    meta = pd.read_csv(drug_features_dir / SMILES_FILE, dtype={'drug_label': str, 'parent_group': str, 'split': str})
    meta = meta.sort_values('drug_idx', kind='stable', ignore_index=True)
    with np.load(drug_features_dir / 'rdkit_features.npz') as rd_ref:
        ref_labels = rd_ref['drug_labels']
        train_mask = rd_ref['train_mask']
        ref_physchem = rd_ref['physchem']

    if not np.array_equal(meta.drug_label.to_numpy(dtype=str), ref_labels):
        raise ValueError('drug_smiles_376.csv does not align with rdkit_features.npz')

    components_list = [json.loads(c) for c in meta.components_json]
    prnet_fcfp4 = compute_prnet_fcfp4(components_list, n_bits=1024)
    chemcpa_rdkit, chemcpa_raw, chemcpa_names, mean, std = compute_chemcpa_rdkit2d(components_list, train_mask)

    if chemcpa_rdkit.shape == ref_physchem.shape and not np.allclose(chemcpa_rdkit, ref_physchem, atol=1e-4):
        raise ValueError('Computed chemCPA RDKit 2D descriptors diverge from rdkit_features.npz physchem')

    out_path = drug_features_dir / NATIVE_DRUG_FILE
    with atomic_path(out_path) as partial, partial.open('wb') as f:
        np.savez(
            f,
            drug_labels=meta.drug_label.to_numpy(dtype=str),
            parent_groups=meta.parent_group.to_numpy(dtype=str),
            splits=meta.split.to_numpy(dtype=str),
            train_mask=train_mask,
            prnet_fcfp4=prnet_fcfp4,
            chemcpa_rdkit=chemcpa_rdkit,
            chemcpa_rdkit_raw=chemcpa_raw,
            chemcpa_rdkit_names=chemcpa_names,
            chemcpa_mean=mean,
            chemcpa_std=std,
        )
    return out_path, prnet_fcfp4.shape, chemcpa_rdkit.shape


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args(argv)
    out_dir = args.root / GEN_DIR / 'drug_features'
    out_path, fcfp_shape, rdkit_shape = build_native_drug_features(out_dir)
    print(f'WROTE {out_path} prnet_fcfp4={fcfp_shape} chemcpa_rdkit={rdkit_shape}')


if __name__ == '__main__':
    main()
