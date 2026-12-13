"""Frozen reference-cell access and readouts used in the 381-condition raking analysis."""

import time
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from .paths import ROOT, OLD, GEN
from celldrifting.data.raw_reader import RoleFileReader, read_file_rows_csr
from celldrifting.data.encode import TEST_VAE_DIR, VAE_DIR, _dmso_shards

COHORT = GEN / "cohort"
BIO = OLD / "Runs/Fig5_bio"
N_GENES = 14000
N_PRED = 256


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] [EXP1] {msg}", flush=True)


def load_hallmark_sets():
    genes = pd.read_csv(ROOT / "ProcessedData/tahoe_full_vae/genes.csv").sort_values("gene_index")
    sym2idx = dict(
        zip(genes["gene_symbol"].astype(str).str.upper(), genes["gene_index"].astype(int))
    )
    hm_path = BIO / "h.all.v2024.1.Hs.symbols.gmt"
    sets = {}
    for line in hm_path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        name = parts[0]
        idxs = sorted({sym2idx[g.upper()] for g in parts[2:] if g.upper() in sym2idx})
        if len(idxs) >= 10:
            sets[name] = np.array(idxs, dtype=np.int64)
    return sets


def _read_worker(args):
    file_jobs, token_map, starts, stops, order_to_pos = args
    out_x, out_l = defaultdict(list), defaultdict(list)
    for path_str, rows, dest in file_jobs:
        idx = np.searchsorted(stops, dest, side="right")
        in_b = idx < len(starts)
        ok = np.zeros_like(in_b, dtype=bool)
        if in_b.any():
            ib = idx[in_b]
            ok[in_b] = (dest[in_b] >= starts[ib]) & (dest[in_b] < stops[ib])
        if not ok.any():
            continue
        rows = rows[ok]
        pos_arr = order_to_pos[idx[ok]]
        mat, lib = read_file_rows_csr(path_str, rows, token_map, N_GENES)
        ord_p = np.argsort(pos_arr, kind="stable")
        pos_s = pos_arr[ord_p]
        uniq, first, cnts = np.unique(pos_s, return_index=True, return_counts=True)
        for u, f0, c in zip(uniq, first, cnts):
            sel = ord_p[f0 : f0 + c]
            out_x[int(u)].append(mat[sel])
            out_l[int(u)].append(lib[sel])
    return dict(out_x), dict(out_l)


def load_real_cells_for_conds(selected_df, *, role="test_new_line"):
    """Stream raw counts from one cohort role for the selected condition IDs."""
    from concurrent.futures import ProcessPoolExecutor
    from scipy import sparse

    t0 = time.time()
    cond_ids = selected_df["cond_id"].to_numpy(dtype=np.int64)
    reader = RoleFileReader(COHORT, roles=(role,))
    cond_meta = reader.conditions.loc[cond_ids]
    starts_u = cond_meta["start_row"].to_numpy(dtype=np.int64)
    stops_u = cond_meta["stop_row"].to_numpy(dtype=np.int64)
    srt = np.argsort(starts_u)
    starts, stops, order_to_pos = starts_u[srt], stops_u[srt], srt.astype(np.int64)

    file_jobs = []
    for fid in range(len(reader.paths)):
        rows, dest = reader.selection(fid)
        if len(rows) > 0:
            file_jobs.append((str(reader.paths[fid]), rows.copy(), dest.copy()))

    n_workers = 12
    chunks = [file_jobs[i::n_workers] for i in range(n_workers)]
    collected_x = [[] for _ in range(len(cond_ids))]
    collected_lib = [[] for _ in range(len(cond_ids))]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for ox, ol in ex.map(
            _read_worker, [(ch, reader.token_map, starts, stops, order_to_pos) for ch in chunks]
        ):
            for u, lst in ox.items():
                collected_x[u].extend(lst)
                collected_lib[u].extend(ol[u])

    out = {}
    for pos, cid in enumerate(cond_ids):
        if collected_x[pos]:
            X = sparse.vstack(collected_x[pos], format="csr")
            L = np.concatenate(collected_lib[pos]).astype(np.float32)
            out[int(cid)] = (X, L)
    log(
        f"Loaded real single cells for {len(out)}/{len(cond_ids)} conditions in {time.time()-t0:.1f}s"
    )
    return out


def apply_poisson(q, dmso_lib, eval_seed, cond_id, device):
    rng = np.random.default_rng([eval_seed, cond_id, 17])
    sizes = rng.choice(dmso_lib, N_PRED, replace=True)
    mu = (q * torch.as_tensor(sizes, device=device)[:, None]).clamp_min_(0)
    seed = (eval_seed * 1000003 + cond_id) & 0x7FFFFFFFFFFFFFFF
    gen = torch.Generator(device=device).manual_seed(seed)
    counts = torch.poisson(mu, generator=gen)
    rs = counts.sum(dim=-1, keepdim=True)
    return torch.where(rs > 0, counts / rs.clamp_min(1e-12), q)


def w1_1d_batch(a, b):
    """Mean 1D Wasserstein-1 across columns between a (Na, K) and b (Nb, K) via 101 quantile grid."""
    qs = np.linspace(0.0, 1.0, 101)
    qa = np.quantile(a, qs, axis=0)
    qb = np.quantile(b, qs, axis=0)
    return np.abs(qa - qb).mean(axis=0)


def pairwise_corr_subset(x_log, idx_a, idx_b):
    """Vectorized Pearson r for paired gene indices (M,) across cells (N, G)."""
    xa = x_log[:, idx_a]
    xb = x_log[:, idx_b]
    xa = xa - xa.mean(axis=0, keepdims=True)
    xb = xb - xb.mean(axis=0, keepdims=True)
    na = np.sqrt((xa * xa).sum(axis=0))
    nb = np.sqrt((xb * xb).sum(axis=0))
    denom = na * nb
    r = np.where(denom > 1e-8, (xa * xb).sum(axis=0) / np.maximum(denom, 1e-8), 0.0)
    return np.clip(r, -0.999, 0.999)


def cell_entropy(cp10k):
    """Per-cell normalized Shannon entropy over 14,000 genes."""
    p = np.maximum(cp10k, 0.0)
    s = p.sum(axis=1, keepdims=True)
    p = np.where(s > 1e-12, p / np.maximum(s, 1e-12), 1.0 / p.shape[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(p > 1e-12, p * np.log(np.maximum(p, 1e-12)), 0.0).sum(axis=1)
    return h


def build_raw_dmso_pool_cache(needed_pools):
    """Collect exact raw-count DMSO cells per pool_id in identical shard order as celldrifting.data.encode."""
    pools_df = pd.read_parquet(GEN / "cohort/dmso_pools.parquet")
    needed_set = set(int(p) for p in needed_pools)
    dirs = {"train": ROOT / VAE_DIR, "validation": ROOT / VAE_DIR, "test": ROOT / TEST_VAE_DIR}
    pool_chunks = {p: [] for p in needed_set}
    for split, directory in dirs.items():
        sp = pools_df.loc[pools_df.ls == split]
        sp_need = sp.loc[sp.dmso_pool_id.isin(needed_set)]
        if sp_need.empty:
            continue
        keys = sp.set_index(["line", "plate"]).dmso_pool_id
        strata = pd.read_csv(directory / "strata.csv").query("ls == @split").set_index("stratum")
        by_stratum = pd.Series(
            keys.reindex(pd.MultiIndex.from_frame(strata[["line", "plate"]])).to_numpy(
                dtype=np.int64
            ),
            index=strata.index,
        )
        for counts, strata_ids in _dmso_shards(directory, split, N_GENES):
            labels = by_stratum.reindex(strata_ids).to_numpy(dtype=np.int64)
            for pid in np.unique(labels):
                pid_i = int(pid)
                if pid_i in needed_set:
                    pool_chunks[pid_i].append(counts[labels == pid_i])
    cache = {}
    for pid_i, chunks in pool_chunks.items():
        cache[pid_i] = sparse.vstack(chunks, format="csr")
    return cache
