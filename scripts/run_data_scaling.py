#!/usr/bin/env python3
"""Reproduce Fig. 2d Tahoe-100M data-scaling curves with strict per-subset retraining.

Modes:
  --mode prepare_splits
      Construct deterministic nested training subsets along the drug-parent
      (3, 13, 26, 66, 132, 265 parents), cell-line (1, 2, 4, 9, 18, 36 lines),
      and cell-line x drug-parent pair (265..8,106 pairs) axes, together with
      invariant evaluation panels (eval_drug.csv, eval_line.csv, eval_combo.csv).

  --mode matched_line
      For each cell-line subset (line_001 [SW480] through line_050), strictly
      retrain a matched 7.40M PertRake control-only VAE on ONLY that subset's
      training cell lines' DMSO cells, re-encode DMSO and stream subset
      perturbation latents + subset-only 64D input PCA, train the basal-gated
      population anchor, and score on eval_line.csv across all 3 SWD draws.

  --mode drug_combo
      For drug_{001..100}, combo_{001..100}, and line_100, train the population
      anchor on each nested training subset and score on the invariant task panel.

Requirements:
  - Prepared Tahoe-100M workspace under --root (ProcessedData/tahoe_full_gen,
    ProcessedData/tahoe_full_vae, ProcessedData/tahoe_full_vae_test)
  - Linux + CUDA GPU (for matched_line / drug_combo modes); networkx (for prepare_splits)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from celldrifting import DEFAULT_ROOT, GEN_DIR, atomic_path, write_json
from celldrifting.data.encode import TEST_VAE_DIR, VAE_DIR, _prefetch_files, encode_dmso, load_vae
from celldrifting.data.latent_store import LATENT_DIM, MIN_STD, STORE_NAME, LatentStore, _dmso_path
from celldrifting.data.raw_reader import RoleFileReader
from celldrifting.evaluation.aggregate import _seed_metric
from celldrifting.evaluation.evaluate import _Reference, _prediction_batches, _score_seed
from celldrifting.evaluation.metrics import pca_project
from celldrifting.evaluation.protocol import (
    ERROR_METRICS,
    METRIC_NAMES,
    METRIC_WEIGHTS,
    N_PCA,
    SWD_SEEDS,
    metric_to_score,
)
from celldrifting.model import train_pop
from celldrifting.model.infer import CellDriftingPredictor, _load_population_ensemble
from celldrifting.vae.base_common import alignment
from celldrifting.vae.base_model import MergedPathwayVAE
from celldrifting.vae.hardmask_model import (
    PERTRAKE_VAE_CONFIG,
    HardMaskPathwayVAE,
    mask_edge_sha256,
)
from celldrifting.vae.layers import objective
from celldrifting.vae.train_vae import BATCH as VAE_BATCH, Dataset as VAEDataset, store as vae_store, validate as vae_validate

TASK_MAP = {"drug": "new_drug", "line": "new_line", "combo": "combo"}
MATCHED_LINE_KEYS = ("line_001", "line_005", "line_010", "line_025", "line_050")
PCT_KEYS = ("001", "005", "010", "025", "050", "100")


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _order_entities(df: pd.DataFrame, unit: str, other: str, rng: np.random.Generator) -> list:
    cover = {k: set(v[other]) for k, v in df.groupby(unit, observed=True)}
    remaining = list(rng.permutation(sorted(cover)))
    unseen = set(df[other])
    order = []
    while unseen:
        pick = max(remaining, key=lambda k: len(cover[k] & unseen))
        order.append(pick)
        remaining.remove(pick)
        unseen -= cover[pick]
    return order + remaining


DEFAULT_COMBO_MIN_PAIRS = REPO_ROOT / "figures/reproduction/scaling_combo_001_pairs.csv"


def _combo_order(
    df: pd.DataFrame,
    rng: np.random.Generator,
    min_pairs_csv: Path | None = DEFAULT_COMBO_MIN_PAIRS,
) -> tuple[list, int]:
    edges = sorted(set(zip(df.line, df.parent_group)))
    edge_set = set(edges)
    shuffle = [edges[i] for i in rng.permutation(len(edges))]
    lines = sorted(set(df.line))
    parents = sorted(set(df.parent_group))

    if min_pairs_csv is not None and min_pairs_csv.is_file():
        pdf = pd.read_csv(min_pairs_csv)
        cover = set(zip(pdf["line"].astype(str), pdf["parent_group"].astype(str)))
        if not cover.issubset(edge_set):
            raise ValueError(f"{min_pairs_csv} contains pairs not present in training conditions")
        if {l for l, _ in cover} != set(lines) or {p for _, p in cover} != set(parents):
            raise ValueError(f"{min_pairs_csv} does not cover all training lines and drug parents")
        return [v for v in shuffle if v in cover] + [v for v in shuffle if v not in cover], len(cover)

    import networkx as nx

    graph = nx.Graph()
    graph.add_edges_from(shuffle)
    match = nx.bipartite.maximum_matching(graph, top_nodes=lines)
    cover = {(line, match[line]) for line in lines if line in match}
    lcovered = {line for line, _ in cover}
    pcovered = {parent for _, parent in cover}
    for line, parent in shuffle:
        if line not in lcovered or parent not in pcovered:
            cover.add((line, parent))
            lcovered.add(line)
            pcovered.add(parent)
    return [v for v in shuffle if v in cover] + [v for v in shuffle if v not in cover], len(cover)


def prepare_splits(
    root: Path,
    splits_dir: Path,
    seed: int = 42,
    combo_min_pairs: Path | None = DEFAULT_COMBO_MIN_PAIRS,
) -> None:
    """Create nested train-only coverage panels and invariant task evaluation panels."""
    gen = root / GEN_DIR
    splits_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_parquet(gen / "cohort/conditions.parquet").query("role == 'train'").sort_values("cond_id")
    test_df = pd.read_parquet(gen / "eval_reference/test_locked/public_manifest.parquet").query("not is_supplement")

    points = []
    for axis, task in TASK_MAP.items():
        rng = np.random.default_rng(seed)
        if axis == "combo":
            order, minimum = _combo_order(train_df, rng, min_pairs_csv=combo_min_pairs)
            values = pd.Series(list(zip(train_df.line, train_df.parent_group)), index=train_df.index)
        else:
            unit, other = ("line", "parent_group") if axis == "line" else ("parent_group", "line")
            order = _order_entities(train_df, unit, other, rng)
            minimum = 1
            values = train_df[unit]
        n_all = len(order)
        panel = test_df[test_df.task == task].copy()
        for nominal in (1, 5, 10, 25, 50, 100):
            n_units = max(minimum, round(n_all * nominal / 100), 1)
            chosen = set(order[:n_units])
            sub = train_df[values.isin(chosen)]
            if nominal == 1:
                if axis == "line":
                    panel = panel[panel.parent_group.isin(sub.parent_group)]
                elif axis == "drug":
                    panel = panel[panel.line.isin(sub.line)]
                panel.cond_id.to_csv(splits_dir / f"eval_{axis}.csv", index=False)
            key = f"{axis}_{nominal:03d}"
            loc = splits_dir / key
            loc.mkdir(parents=True, exist_ok=True)
            np.save(loc / "ids.npy", sub.cond_id.to_numpy(np.int64))
            points.append(
                dict(
                    key=key,
                    axis=axis,
                    task=task,
                    nominal=nominal,
                    units=n_units,
                    total=n_all,
                    actual_pct=100.0 * n_units / n_all,
                    parents=int(sub.parent_group.nunique()),
                    lines=int(sub.line.nunique()),
                    conditions=int(len(sub)),
                    cells=int(sub.n_cells.sum()),
                    eval_conditions=int(len(panel)),
                )
            )
    df = pd.DataFrame(points)
    df.to_csv(splits_dir / "panels.csv", index=False)
    log(f"Prepared scaling splits in {splits_dir}:\n{df.to_string(index=False)}")


class Panel:
    """Slice an official _Reference object down to a fixed subset of condition IDs."""

    def __init__(self, base: _Reference, eval_ids: np.ndarray):
        self.base = base
        self.rows = pd.Index(base.cond_ids).get_indexer(eval_ids)
        if min(self.rows) < 0:
            raise ValueError("Unknown evaluation condition ID")
        self.manifest = base.manifest.iloc[self.rows].reset_index(drop=True)
        self.manifest["local_idx"] = np.arange(len(eval_ids))
        self.cond_ids = eval_ids
        self.pca, self.n_genes, self.dmso = base.pca, base.n_genes, base.dmso
        for key in ("real", "baseline", "deg_genes", "deg_counts"):
            setattr(self, key, getattr(base, key)[self.rows])

    @contextmanager
    def panel(self, seed: int):
        with self.base.panel(seed) as (ptr, real, dmso):
            sizes = np.diff(ptr)[self.rows]
            new_ptr = np.r_[0, sizes.cumsum()]
            if np.all(np.diff(self.rows) == 1):
                sel = slice(ptr[self.rows[0]], ptr[self.rows[-1] + 1])
            else:
                sel = np.concatenate([np.arange(ptr[i], ptr[i + 1]) for i in self.rows])
            yield new_ptr, real[sel], dmso[sel]


class SubsetTrainDMSODataset:
    """In-GPU CSR dataset restricted strictly to allowed training cell lines' DMSO."""

    def __init__(self, allowed_strata: set[int], expected_rows: int, vae_dir: Path, device: torch.device):
        table = pd.read_csv(vae_dir / "shards.csv").query('role == "train"').sort_values("shard")
        val_parts, col_parts, len_parts, lib_parts = [], [], [], []
        total_rows = 0
        total_nnz = 0
        for rec in table.itertuples(index=False):
            stem = vae_dir / "train" / f"{rec.shard:03d}"
            stratum = pd.read_parquet(stem.with_suffix(".parquet"), columns=["stratum"]).stratum.to_numpy()
            keep = np.isin(stratum, list(allowed_strata))
            if not keep.any():
                continue
            with np.load(stem.with_suffix(".npz")) as f:
                x = sparse.csr_matrix((f["counts"], f["indices"], f["indptr"]), shape=(len(stratum), 14000))
                sub = x[keep]
                sub.sort_indices()
                val_parts.append(sub.data.astype(np.int32, copy=False))
                col_parts.append(sub.indices.astype(np.int32, copy=False))
                len_parts.append(np.diff(sub.indptr).astype(np.int64, copy=False))
                lib_parts.append(f["library_size"][keep].astype(np.float32, copy=False))
                total_rows += sub.shape[0]
                total_nnz += sub.nnz
        if total_rows != expected_rows:
            raise ValueError(f"Subset train DMSO mismatch: loaded {total_rows}, expected {expected_rows}")
        self.size = total_rows
        self.device = device
        ptr = np.zeros(total_rows + 1, dtype=np.int64)
        ptr[1:] = np.cumsum(np.concatenate(len_parts))
        if int(ptr[-1]) != total_nnz:
            raise ValueError("CSR indptr sum mismatch")
        self.val = torch.from_numpy(np.concatenate(val_parts)).to(device=device, dtype=torch.int32)
        self.col = torch.from_numpy(np.concatenate(col_parts)).to(device=device, dtype=torch.int32)
        self.ptr = torch.from_numpy(ptr).to(device=device, dtype=torch.int64)
        self.library = torch.from_numpy(np.concatenate(lib_parts)).to(device=device, dtype=torch.float32)

    def batch(self, rows: torch.Tensor):
        starts = self.ptr[rows]
        length = self.ptr[rows + 1] - starts
        rr = torch.repeat_interleave(torch.arange(len(rows), device=self.device), length)
        loc = torch.arange(len(rr), device=self.device) + (starts - length.cumsum(0) + length)[rr]
        counts = torch.zeros((len(rows), 14000), device=self.device)
        counts[rr, self.col[loc].long()] = self.val[loc].float()
        return counts, self.library[rows, None]


class SubsetRoleFileReader(RoleFileReader):
    """Stream ONLY training perturbation rows belonging to the subset conditions."""

    def __init__(self, cohort_dir: Path, sub_cond: pd.DataFrame):
        super().__init__(cohort_dir, ("train",))
        ordered = sub_cond.sort_values("start_row", ignore_index=True)
        self.sub_starts = ordered.start_row.to_numpy(dtype=np.int64)
        self.sub_stops = ordered.stop_row.to_numpy(dtype=np.int64)

    def selection(self, file_id: int):
        rows, dest = super().selection(file_id)
        if not len(dest):
            return rows, dest
        pos = np.searchsorted(self.sub_starts, dest, side="right") - 1
        keep = (pos >= 0) & (dest < self.sub_stops[np.maximum(pos, 0)])
        return rows[keep], dest[keep]


def _welford_merge(count_a: int, mean_a: np.ndarray, m2_a: np.ndarray, batch_f64: np.ndarray):
    n = len(batch_f64)
    if n == 0:
        return count_a, mean_a, m2_a
    batch_mean = batch_f64.mean(axis=0)
    delta = batch_mean - mean_a
    centered = batch_f64 - batch_mean
    batch_m2 = np.einsum("ij,ij->j", centered, centered)
    total = count_a + n
    m2 = m2_a + batch_m2 + (delta ** 2) * (count_a * n / total)
    mean = mean_a + delta * (n / total)
    return total, mean, m2


def _subset_info(root: Path, splits_dir: Path, key: str):
    gen = root / GEN_DIR
    vae_dir = root / VAE_DIR
    ids = np.load(splits_dir / key / "ids.npy")
    cond = pd.read_parquet(gen / "cohort/conditions.parquet", filters=[("role", "==", "train")])
    sub_cond = cond[cond.cond_id.isin(ids)].sort_values("cond_id", ignore_index=True)
    if len(sub_cond) != len(ids):
        raise ValueError(f"{key}: expected {len(ids)} conditions, matched {len(sub_cond)}")
    allowed_lines = sorted(sub_cond.line.unique().tolist())
    strata = pd.read_csv(vae_dir / "strata.csv")
    train_strata = strata[(strata.ls == "train") & (strata.line.isin(allowed_lines))]
    expected_dmso_n = int(train_strata.dmso.sum())
    allowed_strata = set(train_strata.stratum.to_numpy(dtype=np.int64).tolist())
    return ids, sub_cond, allowed_lines, allowed_strata, expected_dmso_n


def score_on_eval_csv(
    eval_csv: Path, task: str, root: Path, ws_dir: Path, pop_ckpt: Path, vae, device: torch.device
) -> dict:
    eval_ids = pd.read_csv(eval_csv)["cond_id"].to_numpy(dtype=np.int64)
    gen_dir = ws_dir / GEN_DIR
    ref_dir = root / GEN_DIR / "eval_reference/test_locked"
    with ExitStack() as stack:
        base_ref = _Reference(ref_dir, None, stack)
        panel = Panel(base_ref, eval_ids)
        pop_ens = _load_population_ensemble(pop_ckpt, device)
        pred = CellDriftingPredictor(
            gen_dir,
            panel.manifest,
            pop_ens,
            vae,
            device=device,
            split="test_locked",
            drifting=None,
            calibrate_mean=True,
            decode_batch_size=256,
            readout_mode="poisson_ipf",
        )
        means = np.empty(panel.real.shape, dtype=np.float64)
        draws = {}
        for draw_seed in SWD_SEEDS:
            tables = _score_seed(
                panel, draw_seed, predicted=means, batches=_prediction_batches(panel, pred, draw_seed, "cp10k", 16)
            )
            draws[draw_seed] = {n: _seed_metric(tables[n], task, n) for n in METRIC_NAMES}
        del pred, pop_ens
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    metrics = {}
    for n in METRIC_NAMES:
        model_val = float(np.mean([draws[s][n]["model_value"] for s in SWD_SEEDS]))
        base_val = float(np.mean([draws[s][n]["baseline_value"] for s in SWD_SEEDS])) if n in ERROR_METRICS else None
        metrics[n] = dict(model_value=model_val, baseline_value=base_val, score=float(metric_to_score(n, model_val, base_val)))
    total = float(sum(METRIC_WEIGHTS[n][task] * metrics[n]["score"] / 100.0 for n in METRIC_NAMES))
    return {"task": task, "eval_conditions": int(len(eval_ids)), "score": total, "metrics": metrics}


def make_subset_ws(root: Path, sub_dir: Path, train_ids: np.ndarray) -> Path:
    gen = root / GEN_DIR
    ws_sub = sub_dir / "workspace"
    sub_gen = ws_sub / GEN_DIR
    sub_gen.mkdir(parents=True, exist_ok=True)
    for item in ("drug_features", "eval_reference", STORE_NAME):
        dst = sub_gen / item
        if not (dst.is_symlink() or dst.exists()):
            dst.symlink_to(gen / item)

    coh_dst = sub_gen / "cohort"
    coh_dst.mkdir(parents=True, exist_ok=True)
    for f in (gen / "cohort").iterdir():
        if f.name == "conditions.parquet":
            continue
        t = coh_dst / f.name
        if not (t.is_symlink() or t.exists()):
            t.symlink_to(f)
    conds = pd.read_parquet(gen / "cohort/conditions.parquet")
    sub_cond = conds[(conds["role"] == "train") & conds["cond_id"].isin(set(train_ids.tolist()))].sort_values(
        "cond_id", ignore_index=True
    )
    sub_cond.to_parquet(coh_dst / "conditions.parquet", index=False)

    sum_dst = sub_gen / "summaries"
    sum_dst.mkdir(parents=True, exist_ok=True)
    for f in (gen / "summaries").iterdir():
        if f.name in ("train_pert_means.npy", "train_cond_ids.npy", "latent_summaries.npz"):
            continue
        t = sum_dst / f.name
        if not (t.is_symlink() or t.exists()):
            t.symlink_to(f)
    if not (sum_dst / "train_pert_means.npy").exists():
        full_ids = np.load(gen / "summaries/train_cond_ids.npy")
        pos_idx = pd.Index(full_ids).get_indexer(sub_cond["cond_id"].to_numpy())
        if min(pos_idx) < 0:
            raise ValueError("Missing training gene means for subset")
        full_means = np.load(gen / "summaries/train_pert_means.npy", mmap_mode="r")
        sub_means = np.asarray(full_means[pos_idx], dtype=full_means.dtype)
        np.save(sum_dst / "train_pert_means.npy", sub_means)
        np.save(sum_dst / "train_cond_ids.npy", sub_cond["cond_id"].to_numpy(dtype=np.int32))
        with np.load(gen / "summaries/latent_summaries.npz") as z:
            z_ids = z["train_cond_ids"]
            z_pos = pd.Index(z_ids).get_indexer(sub_cond["cond_id"].to_numpy())
            if min(z_pos) < 0:
                raise ValueError("Missing training latent summaries for subset")
            payload = {k: z[k] for k in z.files}
            payload["train_cond_ids"] = sub_cond["cond_id"].to_numpy(dtype=np.int32)
            payload["train_z_mean"] = z["train_z_mean"][z_pos]
            payload["train_z_std"] = z["train_z_std"][z_pos]
            np.savez(sum_dst / "latent_summaries.npz", **payload)
    return ws_sub


def train_anchor(ws_dir: Path, out_dir: Path, device: torch.device, seed: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "best.pt").exists():
        return
    train_pop.train(
        root=ws_dir,
        out_dir=out_dir,
        views=("ecfp4_count",),
        device=str(device),
        epochs=45,
        model_type="route_a",
        normalize_drug_views=True,
        drug_only_rank=64,
        interaction_dropout=0.35,
        basal_gating=True,
        drug_weight_decay=0.10,
        drug_mixup_prob=0.15,
        cell_mixup_prob=0.10,
        deg_weight_scale=6.0,
        ema_decay=0.995,
        seed=seed,
        require_val=True,
        loss_weights=dict(
            cp10k=0.1,
            log1p=2.0,
            log1p_l1=2.0,
            dose_delta=1.5,
            drug_spec=1.0,
            line_spec=1.0,
            latent=1.0,
            drug_pds=0.25,
        ),
        eval_official=False,
    )


def train_matched_pertrake_vae(
    root: Path,
    mask_dir: Path,
    loc: Path,
    allowed_strata: set[int],
    expected_rows: int,
    device: torch.device,
    seed: int,
    epochs: int = 50,
) -> Path:
    """Strictly retrain the 7.40M PertRake VAE on ONLY the subset training cell lines' DMSO."""
    ckpt_p = loc / "vae/best.pt"
    if ckpt_p.exists():
        return ckpt_p
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    vae_dir = root / VAE_DIR
    t0 = time.time()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    mask_arr = sparse.load_npz(mask_dir / "mask.npz").toarray()
    cfg = dict(
        **PERTRAKE_VAE_CONFIG,
        seed=seed,
        mask_dir=mask_dir.name,
        mask_sha256=mask_edge_sha256(mask_arr),
        arch="HardMaskPathwayVAE",
    )
    model = HardMaskPathwayVAE(MergedPathwayVAE(mask_arr, cfg)).to(device)
    weights = torch.from_numpy(sparse.load_npz(mask_dir / "score_weights.npz").toarray().astype("f4")).to(device).T
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-5, fused=(device.type == "cuda"))

    train_ds = SubsetTrainDMSODataset(allowed_strata, expected_rows, vae_dir, device)
    val_ds = VAEDataset("validation", directory=vae_dir)
    nstep = math.ceil(train_ds.size / VAE_BATCH)
    best = float("inf")
    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.manual_seed(seed + epoch)
        rows = torch.randperm(
            train_ds.size, device=device, generator=torch.Generator(device=device).manual_seed(10000 + epoch)
        )
        for batch in rows.split(VAE_BATCH):
            step += 1
            t = (step - 75) / max(nstep * epochs - 75, 1)
            lr = 0.01 * (0.1 + 0.9 * step / 75 if step <= 75 else 0.1 + 0.45 * (1 + math.cos(math.pi * t)))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            x, lib = train_ds.batch(batch)
            with torch.autocast(device.type, torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(x)
            warm = min(1.0, step / 160.0)
            base, _ = objective(model, x, out, 0.0004 * warm, 0.002 * warm)
            targets = torch.log1p(x / lib * 10000.0) @ weights
            al, _ = alignment(out["m"][:, :768], targets)
            loss = base + 100.0 * al
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
        score, _ = vae_validate(model, val_ds)
        if score < best - 1e-5:
            best = score
            vae_store(ckpt_p, dict(model=model.state_dict(), config=cfg, epoch=epoch, validation_nll=score), torch.save)

    del model, train_ds, val_ds, weights
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    log(f"  Trained matched 7.40M PertRake VAE ({expected_rows:,} cells, best_val_nll={best:.5f}) in {time.time() - t0:.1f}s")
    return ckpt_p


@torch.inference_mode()
def encode_and_build_matched_workspace(
    root: Path,
    key: str,
    sub_cond: pd.DataFrame,
    allowed_lines: list[str],
    expected_dmso_n: int,
    vae_ckpt: Path,
    loc: Path,
    device: torch.device,
) -> Path:
    """Re-encode DMSO and subset perturbations with the subset-retrained VAE and fit subset-only 64D PCA."""
    full_gen = root / GEN_DIR
    vae_dir = root / VAE_DIR
    test_vae_dir = root / TEST_VAE_DIR

    ws = loc / "workspace"
    gen = ws / GEN_DIR
    store_dir = gen / STORE_NAME
    summaries_dir = gen / "summaries"
    cohort_dir = gen / "cohort"
    complete_marker = summaries_dir / "summaries.complete.json"
    if (
        complete_marker.is_file()
        and (store_dir / "train_latent_stats.npz").is_file()
        and (summaries_dir / "dmso_pca64.npy").is_file()
    ):
        return ws

    t0 = time.monotonic()
    summaries_dir.mkdir(parents=True, exist_ok=True)
    cohort_dir.mkdir(parents=True, exist_ok=True)
    model = load_vae(vae_ckpt, vae_dir, device)

    if not (
        (store_dir / "dmso_index.parquet").is_file()
        and all(_dmso_path(store_dir, sp).is_file() for sp in ("train", "validation", "test"))
    ):
        encode_dmso(model, full_gen / "cohort", vae_dir, test_vae_dir, store_dir, device, batch_size=2048)

    lstore = LatentStore(store_dir)
    pools = pd.read_parquet(store_dir / "dmso_index.parquet").sort_values("dmso_pool_id", ignore_index=True)
    dmso_train_arr = np.load(_dmso_path(store_dir, "train"), mmap_mode="r")
    dmso_count = 0
    dmso_mean = np.zeros(LATENT_DIM, dtype=np.float64)
    dmso_m2 = np.zeros(LATENT_DIM, dtype=np.float64)
    for row in pools[(pools.ls == "train") & (pools.line.isin(allowed_lines))].itertuples(index=False):
        sl = dmso_train_arr[row.split_start_row : row.split_stop_row].astype(np.float64)
        dmso_count, dmso_mean, dmso_m2 = _welford_merge(dmso_count, dmso_mean, dmso_m2, sl)
    if dmso_count != expected_dmso_n:
        raise ValueError(f"[{key}] Subset DMSO latent count mismatch: {dmso_count} vs {expected_dmso_n}")
    dmso_std = np.maximum(np.sqrt(dmso_m2 / dmso_count), MIN_STD)

    ordered = sub_cond.sort_values("start_row", ignore_index=True)
    starts = ordered.start_row.to_numpy(dtype=np.int64)
    stops = ordered.stop_row.to_numpy(dtype=np.int64)
    n_conds = len(ordered)
    expected_pert_n = int(ordered.n_cells.sum())

    cond_z_sum = np.zeros((n_conds, LATENT_DIM), dtype=np.float64)
    cond_z_sq = np.zeros((n_conds, LATENT_DIM), dtype=np.float64)
    cond_obs = np.zeros(n_conds, dtype=np.int64)
    pert_count = 0
    pert_mean = np.zeros(LATENT_DIM, dtype=np.float64)
    pert_m2 = np.zeros(LATENT_DIM, dtype=np.float64)
    pca_total = torch.zeros(14000, dtype=torch.float64, device=device)
    pca_gram = torch.zeros((14000, 14000), dtype=torch.float64, device=device)

    reader = SubsetRoleFileReader(full_gen / "cohort", ordered)
    active_files = [fid for fid in range(len(reader.paths)) if len(reader.selection(fid)[0]) > 0]
    with closing(_prefetch_files(reader, active_files, batch_size=2048, workers=4)) as chunks:
        for _, chunk in chunks:
            if chunk is None:
                continue
            _, dest, counts_csr, library = chunk
            pos = np.searchsorted(starts, dest, side="right") - 1
            if np.any(pos < 0) or np.any(dest >= stops[pos]):
                raise ValueError("Streamed destination outside subset training conditions")
            x_gpu = torch.as_tensor(counts_csr.toarray(), dtype=torch.float32, device=device)
            lib_gpu = torch.as_tensor(library, dtype=torch.float32, device=device)
            with torch.autocast(device.type, enabled=False):
                mu_fp16 = model.encode(x_gpu)[0].to(dtype=torch.float16)
            mu_np = mu_fp16.cpu().numpy().astype(np.float64)
            pert_count, pert_mean, pert_m2 = _welford_merge(pert_count, pert_mean, pert_m2, mu_np)
            for p_idx in np.unique(pos):
                sub_mu = mu_np[pos == p_idx]
                cond_z_sum[p_idx] += sub_mu.sum(axis=0)
                cond_z_sq[p_idx] += np.einsum("ij,ij->j", sub_mu, sub_mu)
                cond_obs[p_idx] += sub_mu.shape[0]
            log_x = torch.log1p(x_gpu * (10000.0 / lib_gpu[:, None])).double()
            pca_total += log_x.sum(dim=0)
            pca_gram.addmm_(log_x.T, log_x)

    if pert_count != expected_pert_n or not np.array_equal(cond_obs, ordered.n_cells.to_numpy()):
        raise ValueError(f"[{key}] Pert cell count mismatch: observed {pert_count}, expected {expected_pert_n}")
    pert_std = np.maximum(np.sqrt(pert_m2 / pert_count), MIN_STD)

    with atomic_path(store_dir / "train_latent_stats.npz") as tmp, tmp.open("wb") as f:
        np.savez(
            f,
            ddof=0,
            min_std=MIN_STD,
            pert_mean=pert_mean,
            pert_std=pert_std,
            pert_count=np.int64(pert_count),
            dmso_mean=dmso_mean,
            dmso_std=dmso_std,
            dmso_count=np.int64(dmso_count),
        )

    center = (pca_total / pert_count).cpu().numpy()
    gram_np = pca_gram.cpu().numpy()
    del pca_gram, pca_total, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cov = gram_np / pert_count - np.outer(center, center)
    del gram_np
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    del cov
    eigvals = eigvals[: -N_PCA - 1 : -1].copy()
    basis = eigvecs[:, : -N_PCA - 1 : -1].copy()
    del eigvecs
    signs = np.sign(basis[np.abs(basis).argmax(axis=0), np.arange(N_PCA)])
    signs[signs == 0] = 1.0
    basis *= signs
    scale = np.maximum(np.sqrt(np.maximum(eigvals, 0.0)), 1e-6)
    pca_path = loc / "subset_input_pca_64.npz"
    with atomic_path(pca_path) as tmp, tmp.open("wb") as f:
        np.savez(f, center=center, basis=basis, scale=scale, eigvals=eigvals, n_cells=np.int64(pert_count))

    dmso_gene_means = np.load(full_gen / "summaries/dmso_gene_means.npy")
    with np.load(pca_path) as pca_arch:
        dmso_pca64 = pca_project(dmso_gene_means.astype(np.float64), pca_arch).astype(np.float32)
    with atomic_path(summaries_dir / "dmso_pca64.npy") as tmp, tmp.open("wb") as f:
        np.save(f, dmso_pca64)

    id_order = np.argsort(ordered.cond_id.to_numpy())
    c_n = cond_obs[id_order, None].astype(np.float64)
    c_mean = cond_z_sum[id_order] / c_n
    c_var = np.maximum(cond_z_sq[id_order] / c_n - c_mean ** 2, 0.0)
    train_z_mean = ((c_mean - pert_mean) / pert_std).astype(np.float32)
    train_z_std = (np.sqrt(c_var) / pert_std).astype(np.float32)

    dmso_arrays = {
        name: np.empty((len(pools), LATENT_DIM), dtype=np.float32)
        for name in ("dmso_z_mean", "dmso_z_std", "dmso_z_q25", "dmso_z_q75", "dmso_in_pert_z_mean")
    }
    for pool_id, n_cells in pools[["dmso_pool_id", "dmso_n"]].itertuples(index=False, name=None):
        raw = lstore.read_dmso_pool(pool_id).astype(np.float64)
        m = raw.mean(axis=0)
        q25, q75 = np.quantile(raw, (0.25, 0.75), axis=0)
        dmso_arrays["dmso_z_mean"][pool_id] = (m - dmso_mean) / dmso_std
        dmso_arrays["dmso_z_std"][pool_id] = raw.std(axis=0, ddof=0) / dmso_std
        dmso_arrays["dmso_z_q25"][pool_id] = (q25 - dmso_mean) / dmso_std
        dmso_arrays["dmso_z_q75"][pool_id] = (q75 - dmso_mean) / dmso_std
        dmso_arrays["dmso_in_pert_z_mean"][pool_id] = (m - pert_mean) / pert_std

    with atomic_path(summaries_dir / "latent_summaries.npz") as tmp, tmp.open("wb") as f:
        np.savez(
            f,
            train_cond_ids=sub_cond.cond_id.to_numpy(dtype=np.int32),
            dmso_pool_ids=pools.dmso_pool_id.to_numpy(dtype=np.int32),
            train_z_mean=train_z_mean,
            train_z_std=train_z_std,
            dmso_pca64=dmso_pca64,
            **dmso_arrays,
        )

    for name in ("drug_features", "eval_reference"):
        dst = gen / name
        if not dst.exists():
            dst.symlink_to(full_gen / name)
    for name in ("dmso_gene_means.npy", "dmso_library_sizes.npz"):
        dst = summaries_dir / name
        if not dst.exists():
            dst.symlink_to(full_gen / "summaries" / name)
    pool_dst = cohort_dir / "dmso_pools.parquet"
    if not pool_dst.exists():
        pool_dst.symlink_to(full_gen / "cohort/dmso_pools.parquet")

    sub_cond.to_parquet(cohort_dir / "conditions.parquet", index=False)
    full_ids = np.load(full_gen / "summaries/train_cond_ids.npy")
    pos_idx = pd.Index(full_ids).get_indexer(sub_cond.cond_id.to_numpy())
    full_means = np.load(full_gen / "summaries/train_pert_means.npy", mmap_mode="r")
    compact = np.lib.format.open_memmap(
        summaries_dir / "train_pert_means.npy", mode="w+", dtype=full_means.dtype, shape=(len(pos_idx), full_means.shape[1])
    )
    for i in range(0, len(pos_idx), 256):
        compact[i : i + 256] = full_means[pos_idx[i : i + 256]]
    del compact

    write_json(
        complete_marker,
        dict(
            key=key,
            matched_lines=allowed_lines,
            train_dmso_cells=dmso_count,
            train_conditions=len(sub_cond),
            train_pert_cells=pert_count,
            wall_s=time.monotonic() - t0,
        ),
    )
    return ws


def run_drug_combo(
    root: Path, splits_dir: Path, out_dir: Path, vae_ckpt: Path, anchor_ckpt: Path, device: torch.device, seed: int
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    vae = load_vae(vae_ckpt, root / VAE_DIR, device)
    res_json = out_dir / "scaling_drug_combo.json"
    results = json.loads(res_json.read_text(encoding="utf-8")) if res_json.exists() else {}

    if "line_100" not in results:
        t0 = time.time()
        sc = score_on_eval_csv(splits_dir / "eval_line.csv", "new_line", root, root, anchor_ckpt, vae, device)
        results["line_100"] = sc
        write_json(res_json, results)
        log(f"[SCALING line_100] score={sc['score']:.4f} ({time.time() - t0:.1f}s)")

    for family in ("drug", "combo"):
        eval_csv = splits_dir / f"eval_{family}.csv"
        task_name = TASK_MAP[family]
        for pct in PCT_KEYS:
            key = f"{family}_{pct}"
            if key in results:
                log(f"[CACHED] {key} -> {results[key]['score']:.4f}")
                continue
            t0 = time.time()
            if pct == "100":
                sc = score_on_eval_csv(eval_csv, task_name, root, root, anchor_ckpt, vae, device)
            else:
                ids = np.load(splits_dir / key / "ids.npy")
                sub_dir = out_dir / key
                ws_sub = make_subset_ws(root, sub_dir, ids)
                train_anchor(ws_sub, sub_dir / "anchor", device, seed)
                sc = score_on_eval_csv(eval_csv, task_name, root, ws_sub, sub_dir / "anchor/best.pt", vae, device)
            results[key] = sc
            write_json(res_json, results)
            log(f"[SCALING {key} DONE in {time.time() - t0:.1f}s] score={sc['score']:.4f}")


def run_matched_line(
    root: Path,
    splits_dir: Path,
    out_dir: Path,
    mask_dir: Path,
    keys: tuple[str, ...],
    device: torch.device,
    seed: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    res_json = out_dir / "scaling_matched_line.json"
    results = json.loads(res_json.read_text(encoding="utf-8")) if res_json.exists() else {}

    for key in keys:
        if key in results:
            log(f"[CACHED] {key} -> {results[key]['score']:.4f}")
            continue
        t0 = time.time()
        _, sub_cond, allowed_lines, allowed_strata, expected_dmso_n = _subset_info(root, splits_dir, key)
        log(f"=== MATCHED LINE {key} | lines={len(allowed_lines)} | dmso={expected_dmso_n:,} ===")
        loc = out_dir / "matched_line" / key
        loc.mkdir(parents=True, exist_ok=True)
        ckpt_p = train_matched_pertrake_vae(root, mask_dir, loc, allowed_strata, expected_dmso_n, device, seed)
        ws_sub = encode_and_build_matched_workspace(root, key, sub_cond, allowed_lines, expected_dmso_n, ckpt_p, loc, device)
        train_anchor(ws_sub, loc / "anchor", device, seed)
        vae = load_vae(ckpt_p, root / VAE_DIR, device)
        sc = score_on_eval_csv(splits_dir / "eval_line.csv", "new_line", root, ws_sub, loc / "anchor/best.pt", vae, device)
        results[key] = sc
        write_json(res_json, results)
        log(f"[MATCHED LINE {key} DONE in {time.time() - t0:.1f}s] score={sc['score']:.4f}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["prepare_splits", "matched_line", "drug_combo"])
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--splits-dir", type=Path, default=None, help="Directory holding nested scaling splits (default: <root>/Runs/fig2d_scaling/splits)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <root>/Runs/fig2d_scaling)")
    ap.add_argument("--mask-dir", type=Path, default=None, help="768-module sparse mask directory (default: <root>/Runs/pertrake_mask_768)")
    ap.add_argument("--vae-ckpt", type=Path, default=None, help="Full-cohort PertRake VAE checkpoint (for drug_combo mode)")
    ap.add_argument("--anchor-ckpt", type=Path, default=None, help="Full-cohort PertRake anchor checkpoint (for full-data points)")
    ap.add_argument(
        "--combo-min-pairs",
        type=str,
        default=str(DEFAULT_COMBO_MIN_PAIRS),
        help="Frozen 265-pair CSV for deterministic combo_001 cover (pass 'none' to recompute via NetworkX with PYTHONHASHSEED=42)",
    )
    ap.add_argument("--keys", nargs="+", default=list(MATCHED_LINE_KEYS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", default="0", help="CUDA device index or cpu")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    out_dir = (args.out_dir or root / "Runs/fig2d_scaling").resolve()
    splits_dir = (args.splits_dir or out_dir / "splits").resolve()

    if args.mode == "prepare_splits":
        min_pairs = None if args.combo_min_pairs.lower() == "none" else Path(args.combo_min_pairs).resolve()
        prepare_splits(root, splits_dir, seed=args.seed, combo_min_pairs=min_pairs)
        return

    device = torch.device("cpu" if args.gpu == "cpu" else f"cuda:{int(args.gpu)}")
    if args.mode == "matched_line":
        mask_dir = (args.mask_dir or root / "Runs/pertrake_mask_768").resolve()
        run_matched_line(root, splits_dir, out_dir, mask_dir, tuple(args.keys), device, args.seed)
    else:
        vae_ckpt = (args.vae_ckpt or root / "Runs/pertrake_vae/seed42/best.pt").resolve()
        anchor_ckpt = (args.anchor_ckpt or root / "Runs/pertrake_anchor/seed42/best.pt").resolve()
        run_drug_combo(root, splits_dir, out_dir, vae_ckpt, anchor_ckpt, device, args.seed)


if __name__ == "__main__":
    main()
