#!/usr/bin/env python3
"""Run on Linux with numpy, pandas, a parquet engine, and the PertRake checkout."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/shy/PertRake")
OLD = Path("/home/shy/CellDee")
OUT = ROOT / "Runs/Fig2_pertrake"
RAW = OLD / "Runs/Fig2_raw_metrics"
sys.path.insert(0, str(ROOT))

from celldrifting.evaluation.aggregate import AXES, aggregate_scores
from celldrifting.evaluation.protocol import (
    ERROR_METRICS, METRIC_NAMES, METRIC_WEIGHTS, SWD_SEEDS, TASKS, metric_to_score,
)

TRAIN_SEEDS = (42, 43, 44)
SEED_KEYS = tuple(f"pertrake_s{s}" for s in TRAIN_SEEDS)
OFFICIAL = {
    "fingerprint_nn": OLD / "Runs/Baselines_v2/fingerprint_nn_full/official_test_v2_native.json",
    "protocol_baseline": OLD / "ProcessedData/tahoe_full_gen/eval_reference/test_locked/baseline_selfcheck_v2.json",
    "perturbnet_morgan": OLD / "Runs/Baselines_v2/perturbnet_full/official_test_v2_native.json",
    "prnet": OLD / "Runs/Baselines_v2/prnet_full/official_test_v2_native.json",
    "chemcpa_v2": OLD / "Runs/Baselines_v2/chemcpa_v2_full/official_test_v2_native.json",
    "state_st_6k": OLD / "Runs/Baselines_v2/state_st_full_6k/official_test_v2_native.json",
}
NA = {
    "perturbnet_morgan": {"new_line", "double_new"},
    "chemcpa_v2": {"new_line", "double_new"},
}
NAMES = tuple(METRIC_NAMES)
FIELDS = ("score", *NAMES)
TOL = 1e-8


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def mean(values):
    return math.fsum(values) / len(values)


def sd(values):
    return float(np.std(values, ddof=1))


def compare(actual, expected, where):
    err = abs(float(actual) - float(expected))
    if not err < TOL:
        raise ValueError(f"{where}: {actual} vs {expected}, expected absolute error < {TOL}")
    return err


def load_tables(name, path):
    frame = pd.read_parquet(path)
    if "run" in frame:
        tags = frame["run"].dropna().unique()
        tag = "protocol_baseline" if name == "protocol_baseline" else "model"
        if tag in tags:
            frame = frame.loc[frame["run"].eq(tag)]
        elif name in tags:
            frame = frame.loc[frame["run"].eq(name)]
        elif len(tags) != 1:
            raise ValueError(f"{path}: ambiguous run column {tags}")
    frame = frame.loc[frame["task"].isin(set(TASKS) - NA.get(name, set()))]
    tables = {seed: {} for seed in SWD_SEEDS}
    for (seed, metric), sub in frame.groupby(["seed", "metric"], sort=False, observed=True):
        if seed not in tables or metric not in NAMES:
            continue
        cols = [c for c in sub if c not in ("run", "seed", "metric")
                and (c not in AXES or sub[c].notna().any())]
        tables[seed][metric] = sub[cols].reset_index(drop=True)
    return tables


def reference_tasks(doc, name, path):
    """Accept a native aggregate or a verification report wrapping that aggregate."""
    if name in doc and isinstance(doc[name], dict):
        doc = doc[name]
    required = set(TASKS) - NA.get(name, set())

    def candidates(node):
        if not isinstance(node, dict):
            return
        block = node.get("tasks", node)
        if isinstance(block, dict) and required <= block.keys() and all(
            isinstance(block[t], dict) and {"score", "metrics"} <= block[t].keys()
            for t in required
        ):
            yield block
            return
        for key, value in node.items():
            if key != "protocol_baseline":
                yield from candidates(value)

    blocks = list(candidates(doc))
    if not blocks:
        raise ValueError(f"{path}: need locked task scores and per-metric model_value "
                         f"for {name} to independently verify the parquet")
    return blocks


def verify(name, tables, path):
    report = aggregate_scores(tables)["tasks"]
    maximum = 0.0
    for block in reference_tasks(read(path), name, path):
        for task in TASKS:
            if task in NA.get(name, set()):
                continue
            got, ref = report[task], block[task]
            maximum = max(maximum, compare(got["score"], ref["score"], f"{name}/{task}"))
            for metric in NAMES:
                gm, rm = got["metrics"][metric], ref["metrics"][metric]
                fields = ["model_value"]
                if metric in ERROR_METRICS and rm.get("baseline_value") is not None:
                    fields.append("baseline_value")
                for field in fields:
                    maximum = max(maximum, compare(gm[field], rm[field],
                                                   f"{name}/{task}/{metric}/{field}"))
    print(f"[verified] {name}  max_abs_error={maximum:.3g}", flush=True)
    return report, maximum


def build_matrices(tables, task):
    """Apply the protocol hierarchy below parent and line to each SWD seed."""
    reduced = {}
    lines, parents = set(), set()
    for metric in NAMES:
        fields = ["model_value", "baseline_value"] if metric in ERROR_METRICS else ["model_value"]
        frames = []
        for seed in SWD_SEEDS:
            table = tables[seed][metric]
            axes = [axis for axis in AXES if axis in table]
            cur = table.loc[table["task"].eq(task) & table["valid"], axes + fields]
            if cur.empty:
                continue
            for i, axis in enumerate(axes):
                if axis in ("line", "parent_group"):
                    break
                cur = cur.groupby(axes[i+1:], observed=True, sort=False,
                                  as_index=False)[fields].mean()
            cell = cur.groupby(["line", "parent_group"], observed=True, sort=False)[fields].mean()
            frames.append(cell)
        if not frames:
            raise ValueError(f"{task}/{metric}: no valid observations")
        cells = pd.concat(frames).groupby(level=[0, 1], sort=False, observed=True).mean()
        reduced[metric] = cells
        lines.update(cells.index.get_level_values("line"))
        parents.update(cells.index.get_level_values("parent_group"))

    lines, parents = sorted(lines), sorted(parents)
    grid = pd.MultiIndex.from_product([lines, parents], names=["line", "parent_group"])
    shape = (len(lines), len(parents))
    mats = {}
    for metric, cells in reduced.items():
        aligned = cells.reindex(grid)
        mv = aligned["model_value"].to_numpy(dtype=float).reshape(shape)
        bv = None
        if metric in ERROR_METRICS:
            bv = aligned["baseline_value"].to_numpy(dtype=float).reshape(shape)
            if not np.array_equal(np.isfinite(mv), np.isfinite(bv)):
                raise ValueError(f"{task}/{metric}: inconsistent model/reference masks")
        mats[metric] = mv, bv
    return lines, parents, mats


def eval_from_mats(mats, task, wl, wp):
    """Return [composite, raw metrics...] for one model or one training seed."""
    raw, terms = [], []
    for metric in NAMES:
        mv, bv = mats[metric]
        counts = np.isfinite(mv) @ wp
        active = (counts > 0) & (wl > 0)
        if not active.any():
            return np.full(len(FIELDS), np.nan)
        weights = wl[active] / wl[active].sum()

        def evaluate(matrix):
            line_values = np.nansum(matrix[active] * wp, axis=1) / counts[active]
            return float(weights @ line_values)

        value = evaluate(mv)
        base = evaluate(bv) if bv is not None else None
        raw.append(value)
        terms.append(METRIC_WEIGHTS[metric][task] * metric_to_score(metric, value, base))
    return np.array([math.fsum(terms) / 100.0, *raw])


def packed(row):
    if not np.isfinite(row).all():
        return {"score": None, "metrics": None}
    return {"score": float(row[0]), "metrics": dict(zip(NAMES, map(float, row[1:])))}


def ci(values):
    return np.percentile(values, [2.5, 97.5]).tolist()


def state96():
    path = RAW / "locked_test_summary_all9.json"
    if path.is_file():
        entry = read(path).get("state_st_96k", {})
        tasks = entry.get("tasks", {})
    else:
        tasks = {}
    if not all(isinstance(tasks.get(t), dict) and tasks[t].get("score") is not None
               for t in TASKS):
        path = OLD / "Runs/Baselines_v2/state_st_full_96k/official_test_v2_native.json"
        doc = read(path)
        tasks = doc.get("state_st_96k", doc)["tasks"]
    return {"tasks": {t: {"score": float(tasks[t]["score"])} for t in TASKS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    if args.n_boot < 2:
        parser.error("--n-boot must be at least 2")
    results = {"n_boot": args.n_boot, "seed": args.seed, "training_seeds": list(TRAIN_SEEDS),
               "verification_max_abs_error": {}, "tasks": {}}
    summary = {"pertrake": {"training_seeds": list(TRAIN_SEEDS), "tasks": {}},
               **{m: {"tasks": {}} for m in OFFICIAL}, "state_st_96k": state96()}
    reports, matrices = {}, {t: {} for t in TASKS}
    for name in (*SEED_KEYS, *OFFICIAL):
        directory = OUT if name in SEED_KEYS else RAW
        tables = load_tables(name, directory / f"{name}_raw.parquet")
        path = OUT / f"{name}_verify.json" if name in SEED_KEYS else OFFICIAL[name]
        reports[name], results["verification_max_abs_error"][name] = verify(name, tables, path)
        for task in TASKS:
            if task not in NA.get(name, set()):
                matrices[task][name] = build_matrices(tables, task)
        del tables

    rng = np.random.default_rng(args.seed)
    for task, models in matrices.items():
        lines, parents, _ = models["protocol_baseline"]
        L, P = len(lines), len(parents)
        if task == "new_drug" and P != 44:
            raise ValueError(f"Expected 44 locked new_drug parents, found {P}")
        one_l, one_p = np.ones(L), np.ones(P)
        line_ids = [str(v) for v in lines]
        points, by_line, draws = {}, {}, {}
        for name, (ml, mp, mats) in models.items():
            if ml != lines or mp != parents:
                raise ValueError(f"{name}/{task}: cluster axes differ from protocol_baseline")
            rep = reports[name][task]
            points[name] = np.array([rep["score"], *[rep["metrics"][k]["model_value"]
                                                     for k in NAMES]], dtype=float)
            unit = eval_from_mats(mats, task, one_l, one_p)
            for key, a, b in zip(FIELDS, unit, points[name]):
                compare(a, b, f"unit-weight {name}/{task}/{key}")
            by_line[name] = np.stack([eval_from_mats(mats, task, w, one_p) for w in np.eye(L)])
            draws[name] = np.empty((args.n_boot, len(FIELDS)))

        for i in range(args.n_boot):
            wl = one_l if task == "new_drug" else np.bincount(
                rng.integers(L, size=L), minlength=L).astype(float)
            wp = np.bincount(rng.integers(P, size=P), minlength=P).astype(float)
            for name, (_, _, mats) in models.items():
                draws[name][i] = eval_from_mats(mats, task, wl, wp)

        # Average after scoring each training seed, keeping the draw index intact.
        points["pertrake"] = np.array([mean([points[s][j] for s in SEED_KEYS])
                                       for j in range(len(FIELDS))])
        by_line["pertrake"] = np.mean([by_line[s] for s in SEED_KEYS], axis=0)
        draws["pertrake"] = np.mean([draws[s] for s in SEED_KEYS], axis=0)
        seed_scores = {s: float(points[s][0]) for s in SEED_KEYS}
        seed_info = {"seed_scores": seed_scores, "seed_mean": float(points["pertrake"][0]),
                     "seed_sd": sd(list(seed_scores.values()))}

        def breakdown(name):
            return {line: packed(row) for line, row in zip(line_ids, by_line[name])}

        block = {"n_lines": L, "n_parents": P, "lines": line_ids, "models": {},
                 "paired_diffs": {}}
        visible = ["pertrake", *[m for m in OFFICIAL if m in models]]
        for name in visible:
            point = points[name]
            sample = draws[name]
            sample = sample[np.isfinite(sample).all(axis=1)]
            if not len(sample):
                raise ValueError(f"{name}/{task}: no estimable bootstrap draws")
            metrics = {k: {"value": float(point[j]), "ci95": ci(sample[:, j])}
                       for j, k in enumerate(NAMES, 1)}
            entry = {"score": float(point[0]), "ci95": ci(sample[:, 0]), "metrics": metrics,
                     "n_valid": len(sample), "per_line": breakdown(name)}
            summ = {"score": float(point[0]), "metrics": {
                k: {"model_value": v["value"]} for k, v in metrics.items()}}
            if name == "pertrake":
                entry.update(seed_info, per_seed_per_line={s: breakdown(s) for s in SEED_KEYS})
                summ.update(seed_info)
                for j, k in enumerate(NAMES, 1):
                    metric_sd = sd([points[s][j] for s in SEED_KEYS])
                    metrics[k]["seed_sd"] = summ["metrics"][k]["seed_sd"] = metric_sd
            block["models"][name] = entry
            summary[name]["tasks"][task] = summ

        for src in visible:
            for ref in ("protocol_baseline", "fingerprint_nn"):
                diff = draws[src][:, 0] - draws[ref][:, 0]
                diff = diff[np.isfinite(diff)]
                if not len(diff):
                    raise ValueError(f"{task}/{src}/{ref}: no common estimable draws")
                block["paired_diffs"][f"{src}_minus_{ref}"] = {
                    "diff": float(points[src][0] - points[ref][0]),
                    "ci95": ci(diff), "prob_gt_0": float(np.mean(diff > 0)),
                    "n_valid": len(diff)}
        results["tasks"][task] = block
        print(f"[bootstrap] {task} L={L} P={P} PertRake={seed_info['seed_mean']:.6f}",
              flush=True)

    for filename, payload in (("cluster_bootstrap_pertrake.json", results),
                              ("locked_test_summary_pertrake.json", summary)):
        write(OUT / filename, payload)
        print(OUT / filename)


if __name__ == "__main__":
    main()