"""Tahoe CP10K cache readers and the gene-wise Pearson estimator used for Fig. 3c."""

import numpy as np
import pandas as pd
from .paths import ROOT, OLD, REF

OLD_FIG3 = OLD / "Runs/Fig3_analysis"
OLD_FIG5 = OLD / "Runs/Fig5_bio"
FIG5 = ROOT / "Runs/Fig5_pertrake"
OUT = ROOT / "Runs/Fig3_pertrake"
RECOVERY = OUT / "v4_missing_pseudobulks"
N_GENES = 14000
TASK_COUNTS = {"combo": 1322, "new_line": 5762, "new_drug": 5562, "double_new": 984}


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected finite metrics for every unit in the distribution")
    q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
    return dict(
        n=len(values),
        median=float(median),
        q25=float(q25),
        q75=float(q75),
        mean=float(values.mean()),
    )


def row_pearson(a, b):
    # Match the arithmetic in the frozen three-seed Fig. 3c export.
    a0 = a - a.mean(axis=1, keepdims=True)
    b0 = b - b.mean(axis=1, keepdims=True)
    denom = np.sqrt(np.sum(a0 * a0, axis=1) * np.sum(b0 * b0, axis=1))
    if np.any(denom <= 1e-12):
        raise ValueError("Unexpected constant delta vector")
    return (np.sum(a0 * b0, axis=1) / denom).astype(np.float64)


def primary_manifest():
    manifest = pd.read_parquet(REF / "public_manifest.parquet")
    manifest = manifest[~manifest.is_supplement].sort_values("local_idx")
    if manifest.groupby("task").size().to_dict() != TASK_COUNTS:
        raise ValueError("Unexpected test_locked primary task coverage")
    return manifest


def by_ids(array, ids, requested):
    positions = pd.Index(ids).get_indexer(requested)
    if (positions < 0).any() or array.shape != (len(ids), N_GENES):
        raise ValueError("Pseudobulk rows differ from the requested manifest")
    return array[positions].astype(np.float32, copy=False)


def pair_cache(directory, tag, ids, means_suffix="_means.npy", meta_suffix="_meta.npz"):
    matrix = np.load(directory / (tag + means_suffix), mmap_mode="r")
    with np.load(directory / (tag + meta_suffix), allow_pickle=True) as meta:
        return by_ids(matrix, meta["cond_ids"], ids)


def recovery_cache(model, ids):
    path = RECOVERY / f"{model}.npz"
    with np.load(path) as cache:
        return by_ids(cache["means"], cache["cond_ids"], ids), str(path)


def baseline_cache(model, task, ids, local_indices):
    if model == "protocol_baseline":
        path = REF / "mean_effect_baseline.npy"
        return np.load(path, mmap_mode="r")[local_indices].astype(np.float32), str(path)
    if model in {"fingerprint_nn", "prnet", "perturbnet_morgan"} and task in {"combo", "new_drug"}:
        directory = OLD_FIG3 / "gpu_exports"
        tag = f"{model}_s0of1"
        return pair_cache(directory, tag, ids), str(directory / f"{tag}_means.npy")
    if task == "new_line" and model == "prnet":
        tag = "prnet_native_newline"
        return pair_cache(OLD_FIG5, tag, ids), str(OLD_FIG5 / f"{tag}_means.npy")
    if task == "new_line" and model == "state_st_6k":
        path = FIG5 / "state_st_6k_newline_means.npy"
        with np.load(FIG5 / "fig5_newline_meta.npz") as meta:
            return by_ids(np.load(path, mmap_mode="r"), meta["cond_ids"], ids), str(path)
    return recovery_cache(model, ids)


def residual_centers():
    with np.load(OLD_FIG3 / "train_line_dose_deltas.npz", allow_pickle=True) as cache:
        exact = {
            tuple(key.rsplit("|", 1)): delta for key, delta in zip(cache["keys"], cache["deltas"])
        }
    doses = sorted({dose for _, dose in exact})
    pooled = {
        dose: np.mean(
            [delta for (_, d), delta in exact.items() if d == dose], axis=0, dtype=np.float64
        ).astype(np.float32)
        for dose in doses
    }
    return exact, pooled


def pertrake_seed_cache(seed, task, ids):
    if task == "new_line":
        means = FIG5 / f"pertrake_s{seed}_newline_means.npy"
        with np.load(FIG5 / "fig5_newline_meta.npz") as meta:
            return by_ids(np.load(means, mmap_mode="r"), meta["cond_ids"], ids), [str(means)]
    if seed == 42 and task in {"combo", "new_drug"}:
        directory = OUT / "gpu_exports"
        shards, values, positions = [], [], []
        for part in range(2):
            tag = f"pertrake_s{part}of2"
            means = directory / f"{tag}_means.npy"
            with np.load(directory / f"{tag}_meta.npz", allow_pickle=True) as meta:
                match = pd.Index(meta["cond_ids"]).get_indexer(ids)
            present = np.flatnonzero(match >= 0)
            shards.append(str(means))
            positions.append(present)
            values.append(np.load(means, mmap_mode="r")[match[present]])
        order = np.concatenate(positions)
        if not np.array_equal(np.sort(order), np.arange(len(ids))):
            raise ValueError("PertRake seed 42 shards have incomplete coverage")
        return np.concatenate(values)[np.argsort(order)], shards
    means, path = recovery_cache(f"pertrake_s{seed}", ids)
    return means, [path]
