"""Build train/validation/test DMSO CSR shards for the Tahoe-100M PertRake VAE.

Works directly from a fresh checkout + downloaded RawData/Tahoe shards using the
shipped 14,000-gene axis (Runs/Tahoe_full_features_20261121/gene_axis_14000.csv)
and split manifest (Runs/Tahoe_full_axis_split_20261121/condition_roles.csv).
Pass --build-plate-counts to generate audits/dose_coverage/plate_counts.csv from
RawData/Tahoe/metadata/obs_metadata.parquet on first run.
"""
from __future__ import annotations

import argparse
import ast
import json
import multiprocessing as mp
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from scipy import sparse

from .. import DEFAULT_ROOT
from ..data.cohort import find_gene_axis

COLS = ['plate', 'BARCODE_SUB_LIB_ID', 'genes', 'expressions']
_WORKER_STATE: dict = {}


def _parse_dose(spec) -> float:
    item = ast.literal_eval(str(spec))[0]
    return float(item[1])


def build_plate_counts(root: Path, out_path: Path | None = None) -> Path:
    """Derive audits/dose_coverage/plate_counts.csv from RawData/Tahoe/metadata/obs_metadata.parquet."""
    root = Path(root).resolve()
    dest = (out_path or root / 'audits/dose_coverage/plate_counts.csv').resolve()
    obs_path = root / 'RawData/Tahoe/metadata/obs_metadata.parquet'
    table = ds.dataset(str(obs_path)).to_table(
        columns=['plate', 'cell_name', 'drug', 'drugname_drugconc'],
        filter=ds.field('pass_filter') == 'full',
    ).to_pandas()
    table['drug_clean'] = table['drug'].astype(str).str.strip()
    dmso = (
        table[table['drug_clean'] == 'DMSO_TF']
        .groupby(['plate', 'cell_name'], observed=True)
        .size()
        .rename('dmso')
        .reset_index()
        .rename(columns={'cell_name': 'line'})
    )
    treated = table[table['drug_clean'] != 'DMSO_TF'].copy()
    treated['dose'] = [_parse_dose(v) for v in treated['drugname_drugconc']]
    counts = (
        treated.groupby(['plate', 'cell_name', 'drug_clean', 'dose'], observed=True)
        .size()
        .rename('n')
        .reset_index()
        .rename(columns={'cell_name': 'line', 'drug_clean': 'drug'})
    )
    merged = counts.merge(dmso, on=['plate', 'line'], how='left')
    merged['dmso'] = merged['dmso'].fillna(0).astype(int)
    merged = merged[['plate', 'line', 'drug', 'dose', 'n', 'dmso']].sort_values(
        ['plate', 'line', 'drug', 'dose'], ignore_index=True
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(dest, index=False)
    print(f'Wrote {dest} ({len(merged):,} plate-condition rows)', flush=True)
    return dest


def _build_shard(i: int):
    st = _WORKER_STATE
    files = st['files']
    roles = st['roles']
    barcode_map = st['barcode_map']
    group_roles = st['group_roles']
    token_map = st['token_map']
    n_genes = st['n_genes']
    out_dir = st['out_dir']

    records = []
    matrices = {role: [] for role in roles}
    metadata = {role: [] for role in roles}
    for path in files[i * 16 : i * 16 + 16]:
        table = pq.read_table(path, columns=COLS, filters=[('drug', '=', 'DMSO_TF')], use_threads=False)
        for batch in table.to_batches(max_chunksize=2048):
            obs = batch.select([0, 1]).to_pandas()
            strata = np.full(len(obs), -1, np.int32)
            for plate, rows in obs.groupby('plate', observed=True).indices.items():
                ref = barcode_map.get(plate)
                if ref is not None:
                    strata[rows] = ref.reindex(obs.iloc[rows, 1]).fillna(-1).to_numpy(np.int32)
            for role in roles:
                rows = np.flatnonzero((strata >= 0) & (group_roles[strata] == role))
                if not len(rows):
                    continue
                genes = batch.column(2).take(rows)
                expr = batch.column(3).take(rows)
                raw_tokens = genes.values.to_numpy()
                in_bounds = (raw_tokens >= 0) & (raw_tokens < len(token_map))
                cols = np.full(len(raw_tokens), -1, dtype=np.int32)
                cols[in_bounds] = token_map[raw_tokens[in_bounds]]
                counts = expr.values.to_numpy()
                keep = (cols >= 0) & (counts > 0)
                lengths = np.add.reduceat(keep, genes.offsets.to_numpy()[:-1], dtype=np.int32)
                matrix = sparse.csr_matrix(
                    (counts[keep].astype(np.int32), cols[keep], np.r_[0, lengths.cumsum()]),
                    shape=(len(rows), n_genes),
                )
                matrix.sum_duplicates()
                matrix.sort_indices()
                matrices[role].append(matrix)
                frame = obs.iloc[rows].copy()
                frame['stratum'] = strata[rows]
                metadata[role].append(frame)
    for role in roles:
        if not matrices[role]:
            continue
        x = sparse.vstack(matrices[role], format='csr')
        lib = np.asarray(x.sum(axis=1)).ravel()
        if np.any(lib <= 0):
            raise ValueError(f'Empty library in {role} shard {i}')
        norm = np.log1p(x.data * np.repeat(10000 / lib, np.diff(x.indptr))).astype('f4')
        prefix = out_dir / role / f'{i:03d}'
        np.savez(
            prefix.with_suffix('.npz'),
            indptr=x.indptr,
            indices=x.indices,
            counts=x.data,
            log1p_cp10k=norm,
            library_size=lib,
        )
        obs = pd.concat(metadata[role], ignore_index=True)
        obs.to_parquet(prefix.with_suffix('.parquet'), index=False)
        records.append(dict(role=role, shard=i, rows=x.shape[0], nnz=x.nnz))
    return records


def make_legacy_masks(out_dir: Path):
    """Optional legacy Stage-0 Reactome-only P512/P768 masks (superseded by Runs/pertrake_mask_768)."""
    from .pathway_ranking import BASE, prepare

    table, transpose = prepare()
    ranks = pd.read_csv(BASE / 'pathways/ranked.csv').sort_values('rank')
    positions = pd.Index(table.pathway_id).get_indexer(ranks.pathway_id)
    assert len(positions) == 881 and min(positions) >= 0
    for k in (512, 768):
        dest = out_dir / f'P{k}'
        dest.mkdir(exist_ok=True)
        top = ranks.iloc[:k].copy()
        top.insert(0, 'pathway_index', np.arange(k))
        top.to_csv(dest / 'pathways.csv', index=False)
        mask = transpose.T.tocsr()[positions[:k]].astype(bool)
        sparse.save_npz(dest / 'mask.npz', mask)
        weights = sparse.diags(1 / top.matched.to_numpy()) @ mask
        sparse.save_npz(dest / 'score_weights.npz', weights.astype('float32'))


def _find_first(root: Path, *rels: str) -> Path:
    for rel in rels:
        p = root / rel
        if p.is_file():
            return p
    raise FileNotFoundError(f'Missing required file under {root}: {rels}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--test', action='store_true', help='Build test-split DMSO shards into ProcessedData/tahoe_full_vae_test')
    parser.add_argument('--build-plate-counts', action='store_true', help='Generate audits/dose_coverage/plate_counts.csv from obs_metadata.parquet and exit')
    parser.add_argument('--legacy-p768', action='store_true', help='Also generate historical Reactome-only P512/P768 masks')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    if args.build_plate_counts:
        build_plate_counts(root)
        return

    raw = root / 'RawData/Tahoe'
    files = sorted((raw / 'full_expression').glob('*.parquet'))
    if not files:
        raise FileNotFoundError(f'No Tahoe expression shards found under {raw / "full_expression"}')

    roles = ('test',) if args.test else ('train', 'validation')
    out_dir = root / ('ProcessedData/tahoe_full_vae_test' if args.test else 'ProcessedData/tahoe_full_vae')
    for role in roles:
        (out_dir / role).mkdir(parents=True, exist_ok=True)
    if args.legacy_p768 and not args.test:
        make_legacy_masks(out_dir)

    axis_path = find_gene_axis(root)
    axis = pd.read_csv(axis_path).sort_values('gene_index', ignore_index=True)
    dest_genes = out_dir / 'genes.csv'
    if axis_path.resolve() != dest_genes.resolve():
        shutil.copy2(axis_path, dest_genes)

    plate_path = root / 'audits/dose_coverage/plate_counts.csv'
    if not plate_path.is_file():
        plate_path = build_plate_counts(root, plate_path)
    roles_path = _find_first(
        root,
        'audits/full_axis_split/condition_roles.csv',
        'Runs/Tahoe_full_axis_split_20261121/condition_roles.csv',
    )
    groups = pd.read_csv(plate_path)
    triplets = pd.read_csv(roles_path)[['line', 'drug', 'ls']]
    groups = groups.query('n >= 100 and dmso >= 100').merge(triplets, on=['line', 'drug'])
    groups = (
        groups[groups.ls.isin(roles)][['line', 'plate', 'ls', 'dmso']]
        .drop_duplicates()
        .sort_values(['ls', 'line', 'plate'])
        .reset_index(drop=True)
    )
    groups.index.name = 'stratum'
    groups.to_csv(out_dir / 'strata.csv')
    group_roles = groups.ls.to_numpy()

    d = ds.dataset(str(raw / 'metadata/obs_metadata.parquet')).to_table(
        columns=['plate', 'BARCODE_SUB_LIB_ID', 'cell_name'],
        filter=(ds.field('drug') == 'DMSO_TF') & (ds.field('pass_filter') == 'full'),
    ).to_pandas()
    d = d.merge(groups.reset_index().rename(columns={'line': 'cell_name'}), on=['plate', 'cell_name'], validate='many_to_one')
    barcode_map = {plate: frame.set_index('BARCODE_SUB_LIB_ID').stratum for plate, frame in d.groupby('plate')}
    token_map = np.full(int(axis.token_id.max()) + 1, -1, np.int32)
    token_map[axis.token_id.to_numpy(dtype=np.int64)] = axis.gene_index.to_numpy(dtype=np.int32)

    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        files=files,
        roles=roles,
        barcode_map=barcode_map,
        group_roles=group_roles,
        token_map=token_map,
        n_genes=len(axis),
        out_dir=out_dir,
    )

    n_shards = (len(files) + 15) // 16
    records = []
    if args.workers > 1 and os.name != 'nt':
        with mp.get_context('fork').Pool(args.workers) as pool:
            for n, res in enumerate(pool.imap_unordered(_build_shard, range(n_shards)), 1):
                records.extend(res)
                if n % 40 == 0:
                    print('shards', n, flush=True)
    else:
        for i in range(n_shards):
            records.extend(_build_shard(i))
            if (i + 1) % 40 == 0:
                print('shards', i + 1, flush=True)

    manifest = pd.DataFrame(records).sort_values(['role', 'shard'])
    totals = manifest.groupby('role').rows.sum().to_dict()
    expected = {'test': 312689} if args.test else {'train': 1650465, 'validation': 241106}
    assert totals == expected, totals
    manifest.to_csv(out_dir / 'shards.csv', index=False)
    (out_dir / 'complete.json').write_text(
        json.dumps(dict(genes=len(axis), rows=totals, shards=manifest.groupby('role').size().to_dict()), indent=2) + '\n',
        encoding='utf-8',
    )


if __name__ == '__main__':
    main()
