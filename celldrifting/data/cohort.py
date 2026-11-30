"""Build the audited, condition-major index over raw Tahoe expression rows."""

import argparse
import ast
import multiprocessing as mp
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .. import DEFAULT_ROOT, GEN_DIR, atomic_path, mapped_output, write_json, write_parquet


DOSES = ('0.05', '0.5', '5.0')
PAIR = ['line', 'drug']
CONDITION_KEY = ['plate', 'line', 'drug', 'dose']
BARCODE = 'BARCODE_SUB_LIB_ID'
OBS_COLUMNS = ['plate', 'sample', 'cell_name', 'cell_line', 'drug', 'drugname_drugconc',
               'pass_filter', BARCODE]
EXPR_COLUMNS = ['plate', 'sample', 'cell_line_id', BARCODE]
CONDITION_COLUMNS = ['cond_id', 'role', 'ls', 'ds', 'line', 'plate', 'drug', 'parent_group',
                     'dose', 'n_cells', 'dmso_pool_id', 'dmso_n', 'start_row', 'stop_row']
FULL_ROLES = {
    'train', 'validation_new_drug', 'validation_new_line', 'validation_combo', 'validation_double_new',
    'test_new_drug', 'test_new_line', 'test_combo', 'test_double_new',
    'supplement_test_drug_validation_line', 'supplement_validation_drug_test_line',
}


def _first_file(*candidates):
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError('Expected one of: ' + ', '.join(map(str, candidates)))


def find_gene_axis(root):
    """Find the server gene axis or its VAE/local copy."""
    return _first_file(root / 'features/v1/gene_axis_14000.csv',
                       root / 'ProcessedData/tahoe_full_vae/genes.csv',
                       root / 'Runs/Tahoe_full_features_20261121/gene_axis_14000.csv')


def _audit_paths(root, audits_dir):
    audits = Path(audits_dir) if audits_dir is not None else root / 'audits'
    runs = root / 'Runs'
    local_split = runs / 'Tahoe_full_axis_split_20261121'
    files = []
    for folder, name in [('dose_coverage', 'plate_counts.csv'),
                         ('full_axis_split', 'condition_roles.csv'),
                         ('full_axis_split', 'final_role_counts.csv')]:
        candidates = [audits / folder / name, audits / name]
        if audits_dir is None:
            candidates.extend([local_split / name, runs / folder / name])
            if folder == 'dose_coverage':
                candidates.extend(sorted(runs.glob('Tahoe*dose*coverage*/plate_counts.csv')))
        files.append(_first_file(*candidates))
    return files


def _eligible_conditions(plate_path, roles_path):
    plates = pd.read_csv(plate_path)
    roles = pd.read_csv(roles_path)
    plates['drug'] = plates.drug.str.strip()
    roles['drug'] = roles.drug.str.strip()
    conditions = plates.query('n >= 100 and dmso >= 100').merge(
        roles[PAIR + ['role', 'ls', 'ds', 'parent_group']], on=PAIR, validate='many_to_one')
    if len(conditions[PAIR].drop_duplicates()) != len(roles):
        raise ValueError('Some condition_roles pairs have no eligible plate condition')
    if not conditions.dose.isin(tuple(map(float, DOSES))).all():
        raise ValueError('Eligible plate doses must be 0.05, 0.5, or 5.0')
    if conditions.duplicated(CONDITION_KEY).any():
        raise ValueError('Duplicate eligible plate condition')
    conditions = conditions.sort_values(['role', 'line', 'plate', 'drug', 'dose'], ignore_index=True)
    conditions = conditions.rename(columns={'n': 'n_cells', 'dmso': 'dmso_n'})
    conditions.insert(0, 'cond_id', np.arange(len(conditions), dtype=np.int32))

    pool_keys = ['ls', 'line', 'plate', 'dmso_n']
    pools = conditions[pool_keys].drop_duplicates().sort_values(pool_keys[:3], ignore_index=True)
    if pools.duplicated(['line', 'plate']).any():
        raise ValueError('Conflicting DMSO counts or splits for the same line and plate')
    pools.insert(0, 'dmso_pool_id', np.arange(len(pools), dtype=np.int32))
    conditions['dmso_pool_id'] = pools.set_index(pool_keys).dmso_pool_id.reindex(
        pd.MultiIndex.from_frame(conditions[pool_keys])).to_numpy()
    return conditions, pools, roles


def _scan_obs(path, conditions):
    lookup = conditions.set_index(CONDITION_KEY).cond_id.to_dict()
    bad = defaultdict(set)
    sample_conditions = {}
    doses = {}
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=500_000, columns=OBS_COLUMNS, use_threads=False):
            obs = batch.to_pandas()
            for plate, rows in obs.loc[obs.pass_filter != 'full'].groupby('plate', observed=True):
                bad[plate].update(rows[BARCODE])
            samples = obs[OBS_COLUMNS[:6]].drop_duplicates()
            for plate, sample, name, line_id, drug, spec in samples.itertuples(index=False, name=None):
                if spec not in doses:
                    doses[spec] = float(ast.literal_eval(spec)[0][1])
                dose = doses[spec]
                label = drug.strip() if dose > 0 else ''
                cond_id = lookup.get((plate, name, label, dose), -1) if dose > 0 and label != 'DMSO_TF' else -1
                key = plate, sample, line_id
                if sample_conditions.setdefault(key, cond_id) != cond_id:
                    raise ValueError(f'Conflicting condition for metadata key {key!r}')
    return sample_conditions, bad


def _init_scan(sample_conditions, bad):
    global _sample_conditions, _bad
    _sample_conditions, _bad = sample_conditions, bad


def _scan_worker(path):
    return _scan_expression(path, _sample_conditions, _bad)


def _scan_expression(path, sample_conditions, bad):
    with pq.ParquetFile(path) as parquet:
        num_rows = parquet.metadata.num_rows
        if num_rows > 2**32:
            raise ValueError(f'Row indices exceed uint32 for {path}')
        obs = parquet.read(columns=EXPR_COLUMNS, use_threads=False).to_pandas()
    keys = pd.MultiIndex.from_frame(obs[EXPR_COLUMNS[:3]])
    unique = keys.unique()
    values = np.fromiter((sample_conditions.get(key, -1) for key in unique), np.int32, count=len(unique))
    cond_ids = values[unique.get_indexer(keys)]
    for plate, row_ids in obs.groupby('plate', observed=True).indices.items():
        excluded = bad.get(plate)
        if excluded:
            bad_rows = obs[BARCODE].iloc[row_ids].isin(excluded).to_numpy()
            cond_ids[row_ids[bad_rows]] = -1
    rows = np.flatnonzero(cond_ids >= 0).astype(np.uint32)
    return num_rows, cond_ids[rows], rows


def _validate_counts(conditions, actual, roles, final_path, full_tahoe):
    expected = conditions.n_cells.to_numpy()
    mismatch = np.flatnonzero(actual != expected)
    if len(mismatch):
        cond_id = int(mismatch[0])
        raise ValueError(f'plate_counts mismatch for cond_id {cond_id}: {actual[cond_id]} != {expected[cond_id]}')

    by_dose = conditions.assign(cells=actual).groupby(PAIR + ['dose']).cells.sum().unstack(fill_value=0)
    by_dose = by_dose.reindex(columns=list(map(float, DOSES)), fill_value=0)
    by_dose.columns = list(DOSES)
    by_dose['cells'] = by_dose.sum(axis=1)
    expected_pairs = roles.set_index(PAIR)[[*DOSES, 'cells']].sort_index()
    aligned = by_dose.reindex(expected_pairs.index)
    if not np.array_equal(aligned.to_numpy(), expected_pairs.to_numpy()):
        different = (aligned != expected_pairs).any(axis=1)
        raise ValueError(f'condition_roles counts mismatch for {different[different].index[0]!r}')

    observed_roles = roles.assign(cells=by_dose.cells.reindex(roles.set_index(PAIR).index).to_numpy())
    observed_roles = observed_roles.groupby('role').cells.agg(label_line_pairs='size', cells='sum')
    final = pd.read_csv(final_path).set_index('role')[['label_line_pairs', 'cells']].sort_index()
    if (not final.index.is_unique or not final.index.isin(FULL_ROLES).all()
            or not observed_roles.index.isin(final.index).all()
            or not np.array_equal(observed_roles.reindex(final.index, fill_value=0).to_numpy(), final.to_numpy())):
        raise ValueError('final_role_counts mismatch in label_line_pairs or cells')
    if full_tahoe and (set(final.index) != FULL_ROLES or observed_roles.cells.get('train') != 48_325_263
                       or actual.sum() != 92_338_638):
        raise ValueError('Full Tahoe roles, train count, or total count differ from the frozen split')
    return observed_roles.reindex(final.index, fill_value=0).astype('int64').to_dict(orient='index')


def _write_indices(out, conditions, scans, file_offsets):
    total = int(file_offsets[-1])
    cursor = conditions.start_row.to_numpy(copy=True)
    with ExitStack() as stack:
        def array(name, dtype):
            return stack.enter_context(mapped_output(out / f'{name}.npy', dtype, (total,)))

        source_files = array('source_file_id', np.uint16)
        source_rows = array('source_row_in_file', np.uint32)
        file_rows = array('file_sorted_rows', np.uint32)
        file_dest = array('file_sorted_dest', np.int64)
        # Within a file, stable grouping preserves increasing raw row order.
        for file_id, (_, ids, rows) in enumerate(scans):
            if not len(rows):
                continue
            order = np.argsort(ids, kind='stable')
            counts = np.bincount(ids, minlength=len(conditions))
            within_condition = np.arange(len(ids)) - np.repeat(counts.cumsum() - counts, counts)
            dest = np.empty(len(ids), dtype=np.int64)
            dest[order] = np.repeat(cursor, counts) + within_condition
            cursor += counts
            source_files[dest] = file_id
            source_rows[dest] = rows
            begin, end = file_offsets[file_id:file_id + 2]
            file_rows[begin:end] = rows
            file_dest[begin:end] = dest

    with atomic_path(out / 'file_offsets.npy') as partial, partial.open('wb') as file:
        np.save(file, file_offsets)


def _relative_path(path, out):
    if path.drive != out.drive:
        return str(path)
    return Path(os.path.relpath(path, out)).as_posix()


def build_cohort(root=DEFAULT_ROOT, out=None, workers=32, audits_dir=None, gene_axis=None):
    """Validate all audit counts, then publish both cell indices and their manifest."""
    root = Path(root).resolve()
    out = Path(out).resolve() if out is not None else root / GEN_DIR / 'cohort'
    gene_axis = Path(gene_axis).resolve() if gene_axis is not None else find_gene_axis(root)
    plates, role_path, final_path = _audit_paths(root, audits_dir)
    conditions, pools, roles = _eligible_conditions(plates, role_path)
    raw = root / 'RawData/Tahoe'
    paths = sorted((raw / 'full_expression').glob('train-*.parquet'), key=lambda p: p.name)
    if not 0 < len(paths) <= 2**16:
        raise ValueError(f'Expected 1 to 65,536 expression files, found {len(paths)}')

    sample_conditions, bad = _scan_obs(raw / 'metadata/obs_metadata.parquet', conditions)
    if workers == 1:
        scans = [_scan_expression(path, sample_conditions, bad) for path in paths]
    else:
        context = mp.get_context('fork' if os.name == 'posix' else 'spawn')
        with ProcessPoolExecutor(max_workers=min(workers, len(paths)), mp_context=context,
                                 initializer=_init_scan, initargs=(sample_conditions, bad)) as executor:
            scans = list(executor.map(_scan_worker, paths))

    actual = np.zeros(len(conditions), dtype=np.int64)
    for _, ids, _ in scans:
        actual += np.bincount(ids, minlength=len(actual))
    role_counts = _validate_counts(conditions, actual, roles, final_path, len(paths) == 3388)
    conditions['n_cells'] = actual
    conditions['stop_row'] = actual.cumsum()
    conditions['start_row'] = conditions.stop_row - actual
    file_offsets = np.r_[0, np.cumsum([len(rows) for _, _, rows in scans], dtype=np.int64)]
    manifest = pd.DataFrame([(i, p.name, p.relative_to(root).as_posix(), scan[0])
                             for i, (p, scan) in enumerate(zip(paths, scans))],
                            columns=['file_id', 'filename', 'rel_path', 'num_rows'])

    out.mkdir(parents=True, exist_ok=True)
    completion = out / 'cohort.complete.json'
    completion.unlink(missing_ok=True)
    _write_indices(out, conditions, scans, file_offsets)
    write_parquet(out / 'conditions.parquet', conditions[CONDITION_COLUMNS])
    write_parquet(out / 'dmso_pools.parquet', pools)
    with atomic_path(out / 'file_manifest.csv') as partial:
        manifest.to_csv(partial, index=False)
    result = dict(role_counts=role_counts, total_cells=int(file_offsets[-1]),
                  num_conditions=len(conditions), num_dmso_pools=len(pools),
                  root=_relative_path(root, out), gene_axis=_relative_path(gene_axis, out))
    write_json(completion, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--workers', type=int, default=32)
    parser.add_argument('--audits-dir', type=Path)
    parser.add_argument('--gene-axis', type=Path)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')
    print(build_cohort(**vars(args)), flush=True)


if __name__ == '__main__':
    main()
