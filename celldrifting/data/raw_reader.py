"""Read frozen-axis count matrices from raw expression Parquets."""

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

from .cohort import find_gene_axis


def load_gene_axis(path):
    """Read the frozen axis in model column order."""
    return pd.read_csv(path).sort_values('gene_index', ignore_index=True)


def build_token_map(axis_df):
    """Map Tahoe tokens to model columns, using -1 for omitted tokens."""
    tokens = axis_df.token_id.to_numpy()
    columns = axis_df.gene_index.to_numpy()
    if (not len(tokens) or tokens.dtype.kind not in 'iu' or np.any(tokens < 3)
            or len(np.unique(tokens)) != len(tokens)
            or not np.array_equal(np.sort(columns), np.arange(len(columns)))):
        raise ValueError('Invalid token_id or gene_index in the frozen gene axis')
    token_map = np.full(int(tokens.max()) + 1, -1, dtype=np.int32)
    token_map[tokens] = columns
    return token_map


def _row_indices(indices, size):
    rows = np.asarray(indices)
    if rows.ndim != 1 or (rows.size and (rows.dtype.kind not in 'iu' or np.any(rows < 0) or np.any(rows >= size))):
        raise IndexError(f'Expected one-dimensional integer row indices in [0, {size})')
    return rows.astype(np.int64, copy=False)


def rows_in_ranges(rows, ranges):
    keep = np.zeros(len(rows), dtype=bool)
    for start, stop in ranges:
        keep |= (rows >= start) & (rows < stop)
    return keep


def _table_csr(table, token_map, n_genes):
    genes = table['genes'].combine_chunks()
    counts = table['expressions'].combine_chunks().flatten().to_numpy()
    tokens = genes.flatten().to_numpy()
    cols = np.full(len(tokens), -1, dtype=np.int32)
    valid = (tokens >= 0) & (tokens < len(token_map))
    cols[valid] = token_map[tokens[valid]]
    keep = (cols >= 0) & (counts > 0)
    offsets = genes.offsets.to_numpy()
    offsets = offsets - offsets[0]
    indptr = np.searchsorted(np.flatnonzero(keep), offsets)
    x = sparse.csr_matrix((counts[keep].astype(np.int32), cols[keep], indptr), shape=(len(table), n_genes))
    x.sum_duplicates()
    x.sort_indices()
    library = np.asarray(x.sum(axis=1, dtype=np.int64)).ravel()
    if np.any(library <= 0):
        raise ValueError('Empty library on the frozen gene axis')
    return x, library


def _iter_sorted_rows(parquet, rows, token_map, n_genes, batch_size=None):
    """Read each touched row group once and convert bounded subsets to CSR."""
    start = left = 0
    for group in range(parquet.num_row_groups):
        if left == len(rows):
            break
        stop = start + parquet.metadata.row_group(group).num_rows
        right = rows.searchsorted(stop)
        if right > left:
            table = parquet.read_row_group(group, columns=['genes', 'expressions'], use_threads=False)
            begin = left
            while begin < right:
                end = min((begin // batch_size + 1) * batch_size, right) if batch_size else right
                selected = table.take(rows[begin:end].astype(np.int64, copy=False) - start)
                yield begin, end, *_table_csr(selected, token_map, n_genes)
                begin = end
        start, left = stop, right


def _join_csr(pieces, libraries, n_genes):
    if pieces:
        return sparse.vstack(pieces, format='csr'), np.concatenate(libraries)
    return sparse.csr_matrix((0, n_genes), dtype=np.int32), np.empty(0, dtype=np.int64)


def _read_file_handle(parquet, row_indices, token_map, n_genes):
    rows = _row_indices(row_indices, parquet.metadata.num_rows)
    order = None
    if np.any(rows[1:] < rows[:-1]):
        order = np.argsort(rows, kind='stable')
        rows = rows[order]
    pieces, libraries = [], []
    for _, _, matrix, library in _iter_sorted_rows(parquet, rows, token_map, n_genes):
        pieces.append(matrix)
        libraries.append(library)
    matrix, library = _join_csr(pieces, libraries, n_genes)
    if order is not None:
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        matrix, library = matrix[inverse], library[inverse]
    return matrix, library


def read_file_rows_csr(parquet_path, row_indices, token_map, n_genes=14000):
    """Read raw count rows and axis library sizes in the requested order."""
    with pq.ParquetFile(parquet_path) as parquet:
        return _read_file_handle(parquet, row_indices, token_map, n_genes)


class _CohortInputs:
    def __init__(self, cohort_dir, gene_axis_path=None):
        self.directory = Path(cohort_dir).resolve()
        manifest = json.loads((self.directory / 'cohort.complete.json').read_text(encoding='utf-8'))
        root = (self.directory / manifest['root']).resolve()
        if gene_axis_path is None:
            gene_axis_path = self.directory / manifest['gene_axis'] if 'gene_axis' in manifest else find_gene_axis(root)
        axis = load_gene_axis(gene_axis_path)
        self.token_map = build_token_map(axis)
        self.n_genes = len(axis)
        files = pd.read_csv(self.directory / 'file_manifest.csv').sort_values('file_id')
        self.paths = [root / path for path in files.rel_path]
        self.conditions = pd.read_parquet(self.directory / 'conditions.parquet').set_index('cond_id', drop=False)

    def load_array(self, name):
        return np.load(self.directory / f'{name}.npy', mmap_mode='r')

    def role_ranges(self, roles):
        if isinstance(roles, str):
            roles = (roles,)
        conditions = self.conditions if roles is None else self.conditions[self.conditions.role.isin(roles)]
        return conditions.groupby('role', sort=False).agg(start=('start_row', 'min'), stop=('stop_row', 'max'))


class RoleFileReader(_CohortInputs):
    """Share the inverted index across independent per-file streams."""

    def __init__(self, cohort_dir, roles, gene_axis_path=None):
        super().__init__(cohort_dir, gene_axis_path)
        self.ranges = self.role_ranges(roles)
        self._bounds = self.ranges.to_numpy()
        self.offsets = self.load_array('file_offsets')
        self.rows = self.load_array('file_sorted_rows')
        self.dest = self.load_array('file_sorted_dest')

    def selection(self, file_id):
        begin, end = self.offsets[file_id:file_id + 2]
        dest = self.dest[begin:end]
        keep = rows_in_ranges(dest, self._bounds)
        return self.rows[begin:end][keep], dest[keep]

    def iter_file(self, file_id, batch_size):
        rows, destinations = self.selection(file_id)
        if len(rows):
            batch_start = 0
            pieces, libraries = [], []
            with pq.ParquetFile(self.paths[file_id]) as parquet:
                for begin, end, counts, library in _iter_sorted_rows(
                        parquet, rows, self.token_map, self.n_genes, batch_size):
                    full_batch = end % batch_size == 0 or end == len(rows)
                    if not full_batch or pieces:
                        pieces.append(counts)
                        libraries.append(library)
                    if full_batch:
                        if pieces:
                            counts, library = _join_csr(pieces, libraries, self.n_genes)
                            pieces.clear()
                            libraries.clear()
                        yield file_id, destinations[batch_start:end], counts, library
                        batch_start = end


def iter_role_file_chunks(cohort_dir, roles, file_ids=None, batch_size=2048):
    """Yield file ID, condition-major destinations, CSR counts, and libraries."""
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    reader = RoleFileReader(cohort_dir, roles)
    for file_id in range(len(reader.paths)) if file_ids is None else file_ids:
        yield from reader.iter_file(file_id, batch_size)


class IndexedRawDataset(_CohortInputs):
    """Random access to global cohort rows with a bounded Parquet handle cache."""

    def __init__(self, cohort_dir, gene_axis_path, roles=None):
        super().__init__(cohort_dir, gene_axis_path)
        self.ranges = self.role_ranges(roles)
        self.source_files = self.load_array('source_file_id')
        self.source_rows = self.load_array('source_row_in_file')
        self._files = OrderedDict()

    def _open(self, file_id):
        if file_id not in self._files:
            self._files[file_id] = pq.ParquetFile(self.paths[file_id])
            if len(self._files) > 32:
                _, oldest = self._files.popitem(last=False)
                oldest.close()
        self._files.move_to_end(file_id)
        return self._files[file_id]

    def close(self):
        for parquet in self._files.values():
            parquet.close()
        self._files.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def get_condition_csr(self, cond_id):
        row = self.conditions.loc[cond_id]
        return self.get_rows_csr(np.arange(row.start_row, row.stop_row, dtype=np.int64))

    def get_rows_csr(self, global_indices):
        rows = _row_indices(global_indices, len(self.source_rows))
        allowed = rows_in_ranges(rows, self.ranges.itertuples(index=False, name=None))
        if not allowed.all():
            raise ValueError('Requested rows outside the selected roles')
        files = self.source_files[rows]
        order = np.argsort(files, kind='stable')
        pieces, libraries = [], []
        if len(rows):
            splits = np.flatnonzero(np.diff(files[order])) + 1
            for positions in np.split(order, splits):
                matrix, library = _read_file_handle(self._open(int(files[positions[0]])),
                                                    self.source_rows[rows[positions]], self.token_map, self.n_genes)
                pieces.append(matrix)
                libraries.append(library)
        matrix, library = _join_csr(pieces, libraries, self.n_genes)
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        return matrix[inverse], library[inverse]
