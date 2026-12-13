#!/usr/bin/env python3
"""Cluster bootstrap (2,000 resamples) across all Tahoe-100M benchmark models and training seeds.

Resampling protocol:
- Paired two-way cluster bootstrap (resampling both cell-line and drug-parent
  clusters jointly) on ``combo``, ``new_line``, and ``double_new``.
- Paired drug-parent cluster bootstrap holding the 36 seen cell lines fixed on
  ``new_drug``.
- Protocol Baseline calibration constants are recomputed inside every bootstrap
  resample from the same resampled cluster weights.

Supports multi-seed learned models (PertRake, CellFlow, PerturbNet-Morgan, PRnet,
chemCPA, STATE-ST 6k across seeds 42, 43, 44), deterministic baselines (Protocol
Baseline, Fingerprint-NN), and optional single-seed references (STATE-ST 96k).
Outputs unified ``cluster_bootstrap_pertrake.json``, ``locked_test_summary_pertrake.json``,
and optionally ``Supplementary_Table_1_Tahoe100M_Full_Benchmark.csv``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from celldrifting.evaluation.aggregate import AXES, aggregate_scores
from celldrifting.evaluation.protocol import (
    ERROR_METRICS,
    METRIC_NAMES,
    METRIC_WEIGHTS,
    SWD_SEEDS,
    TASKS,
    metric_to_score,
)

TRAIN_SEEDS = (42, 43, 44)
MODEL_ORDER = (
    "pertrake",
    "cellflow",
    "fingerprint_nn",
    "protocol_baseline",
    "perturbnet_morgan",
    "prnet",
    "chemcpa_v2",
    "state_st_6k",
)
SUPP_MODEL_ORDER = (
    ("pertrake", "PertRake"),
    ("fingerprint_nn", "Fingerprint-NN"),
    ("cellflow", "CellFlow"),
    ("protocol_baseline", "Protocol Baseline"),
    ("perturbnet_morgan", "PerturbNet-Morgan"),
    ("prnet", "PRnet"),
    ("chemcpa_v2", "chemCPA"),
    ("state_st_6k", "STATE-ST (6k)"),
)
TASK_ORDER = ("combo", "new_line", "new_drug", "double_new")
TASK_LABELS = {
    "combo": "Combo",
    "new_line": "New line",
    "new_drug": "New drug",
    "double_new": "Double new",
}
METRIC_LABELS = (
    ("population_log1p_mae", "Population MAE"),
    ("swd", "64D PCA SWD"),
    ("deg_log1p_rmse", "DEG RMSE"),
    ("dose_delta_log1p_rmse", "Delta-Dose RMSE"),
    ("deg_sign_acc", "DEG Sign Acc"),
    ("drug_spec_pearson", "Drug Spec r"),
    ("line_spec_pearson", "Line Spec r"),
    ("drug_pds", "Drug PDS"),
)
HELDOUT4_METRICS = ("population_log1p_mae", "swd", "deg_log1p_rmse", "deg_sign_acc")
MULTI_SEED_MODELS = {"pertrake", "cellflow", "perturbnet_morgan", "prnet", "chemcpa_v2", "state_st_6k"}
NA_TASKS = {
    "perturbnet_morgan": {"new_line", "double_new"},
    "chemcpa_v2": {"new_line", "double_new"},
}
NAMES = tuple(METRIC_NAMES)
FIELDS = ("score", *NAMES)
TOL = 1e-8


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def fmean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def sample_sd(values: list[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def compare(actual: float, expected: float, where: str) -> float:
    err = abs(float(actual) - float(expected))
    if not err < TOL:
        raise ValueError(f"{where}: {actual} vs {expected}, expected abs error < {TOL}")
    return err


def load_tables(model: str, path: Path) -> dict:
    frame = pd.read_parquet(path)
    if "run" in frame:
        tags = frame["run"].dropna().unique()
        preferred = ("protocol_baseline",) if model == "protocol_baseline" else ("model", "submission", model)
        matched = next((t for t in preferred if t in tags), None)
        if matched is not None:
            frame = frame.loc[frame["run"].eq(matched)]
        elif len(tags) != 1:
            raise ValueError(f"{path}: ambiguous run column {tags}")
    frame = frame.loc[frame["task"].isin(set(TASKS) - NA_TASKS.get(model, set()))]
    tables = {seed: {} for seed in SWD_SEEDS}
    for (seed, metric), sub in frame.groupby(["seed", "metric"], sort=False, observed=True):
        if seed not in tables or metric not in NAMES:
            continue
        cols = [
            c
            for c in sub
            if c not in ("run", "seed", "metric") and (c not in AXES or sub[c].notna().any())
        ]
        tables[seed][metric] = sub[cols].reset_index(drop=True)
    return tables


def build_matrices(tables: dict, task: str):
    """Apply the official protocol hierarchy below parent and line to each SWD draw."""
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
                cur = cur.groupby(axes[i + 1 :], observed=True, sort=False, as_index=False)[fields].mean()
            frames.append(cur.groupby(["line", "parent_group"], observed=True, sort=False)[fields].mean())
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
        mats[metric] = (mv, bv)
    return lines, parents, mats


def eval_from_mats(mats: dict, task: str, wl: np.ndarray, wp: np.ndarray) -> np.ndarray:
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


def packed(row: np.ndarray) -> dict:
    if not np.isfinite(row).all():
        return {"score": None, "metrics": None}
    return {"score": float(row[0]), "metrics": dict(zip(NAMES, map(float, row[1:])))}


def ci95(values: np.ndarray) -> list[float]:
    return np.percentile(values, [2.5, 97.5]).tolist()


def discover_model_parquets(
    raw_dir: Path,
    seeds: tuple[int, ...],
    *,
    allow_partial_seeds: bool = False,
) -> dict[str, list[tuple[str, Path]]]:
    """Locate per-seed ({model}_s{seed}_raw.parquet) or single ({model}_raw.parquet) tables.

    For multi-seed models present in ``raw_dir``, all requested ``seeds`` are
    required unless ``allow_partial_seeds=True`` is explicitly set.
    """
    found: dict[str, list[tuple[str, Path]]] = {}
    for model in MODEL_ORDER:
        if model in MULTI_SEED_MODELS:
            seed_files = [(f"{model}_s{s}", raw_dir / f"{model}_s{s}_raw.parquet") for s in seeds]
            present = [(k, p) for k, p in seed_files if p.is_file()]
            missing = [p.name for _, p in seed_files if not p.is_file()]
            if present:
                if missing and not allow_partial_seeds:
                    raise FileNotFoundError(
                        f"Incomplete seed set for {model} in {raw_dir}: missing {missing}. "
                        f"Provide all seeds {list(seeds)} or pass --allow-partial-seeds."
                    )
                found[model] = present
                continue
        single = raw_dir / f"{model}_raw.parquet"
        if single.is_file():
            if model in MULTI_SEED_MODELS and len(seeds) > 1 and not allow_partial_seeds:
                raise FileNotFoundError(
                    f"Found single-run {single.name} for multi-seed model {model}; "
                    f"expected per-seed files for {list(seeds)} or pass --allow-partial-seeds."
                )
            found[model] = [(model, single)]
    if "protocol_baseline" not in found:
        raise FileNotFoundError(f"Missing protocol_baseline_raw.parquet in {raw_dir}")
    return found


def _heldout4_score(task: str, metrics_block: dict, pb_metrics: dict) -> float:
    num = 0.0
    den = 0.0
    for m in HELDOUT4_METRICS:
        w = METRIC_WEIGHTS[m][task]
        val = float(metrics_block[m]["model_value"])
        base = float(pb_metrics[m]["model_value"]) if m in ERROR_METRICS else None
        num += w * metric_to_score(m, val, base)
        den += w
    return num / den


def _fmt(val: float | None, digits: int) -> str:
    if val is None or not math.isfinite(val):
        return ""
    return f"{round(float(val), digits)}"


def write_supplementary_table1(out_csv: Path, summary: dict, bootstrap: dict) -> None:
    """Emit Supplementary_Table_1_Tahoe100M_Full_Benchmark.csv matching the released schema."""
    header = [
        "Task",
        "Model",
        "Training_Seeds",
        "Composite_Score",
        "Composite_Seed_SD",
        "Composite_CI95_Low",
        "Composite_CI95_High",
        "Delta_Minus_ProtocolBaseline",
        "Delta_CI95_Low",
        "Delta_CI95_High",
        "Heldout4_Composite",
    ]
    for _, label in METRIC_LABELS:
        header.extend([label, f"{label}_SeedSD", f"{label}_CI95_Low", f"{label}_CI95_High"])

    rows = []
    pb_tasks = summary["protocol_baseline"]["tasks"]
    for model_key, model_label in SUPP_MODEL_ORDER:
        if model_key not in summary:
            continue
        m_doc = summary[model_key]
        n_seeds = len(m_doc.get("training_seeds", []))
        for task in TASK_ORDER:
            t_doc = m_doc["tasks"].get(task)
            if t_doc is None:
                continue
            row = [
                TASK_LABELS[task],
                model_label,
                str(n_seeds),
                _fmt(t_doc["score"], 4),
                _fmt(t_doc.get("score_seed_sd"), 4),
                _fmt(t_doc["score_ci95"][0], 4),
                _fmt(t_doc["score_ci95"][1], 4),
            ]
            if model_key == "pertrake":
                pd_entry = bootstrap["tasks"][task]["paired_diffs"]["pertrake_minus_protocol_baseline"]
                row.extend([
                    _fmt(pd_entry["diff"], 4),
                    _fmt(pd_entry["ci95"][0], 4),
                    _fmt(pd_entry["ci95"][1], 4),
                ])
            else:
                row.extend(["", "", ""])
            h4 = t_doc.get("heldout4_score")
            if h4 is None:
                h4 = _heldout4_score(task, t_doc["metrics"], pb_tasks[task]["metrics"])
            row.append(_fmt(h4, 4))
            for m_key, _ in METRIC_LABELS:
                mm = t_doc["metrics"][m_key]
                row.extend([
                    _fmt(mm["model_value"], 5),
                    _fmt(mm.get("seed_sd"), 5),
                    _fmt(mm["ci95"][0], 5),
                    _fmt(mm["ci95"][1], 5),
                ])
            rows.append(row)

    if "state_st_96k" in summary:
        s96 = summary["state_st_96k"]["tasks"]
        for task in TASK_ORDER:
            if task not in s96 or s96[task] is None:
                continue
            row = [TASK_LABELS[task], "STATE-ST (96k, seed 42)", "1", _fmt(s96[task]["score"], 4)]
            row.extend([""] * (len(header) - len(row)))
            rows.append(row)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory with *_raw.parquet per-model evaluation outputs")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for cluster_bootstrap_pertrake.json and locked_test_summary_pertrake.json")
    parser.add_argument("--state96-json", type=Path, default=None, help="Optional single-seed STATE-ST 96k official JSON")
    parser.add_argument("--supp-table-csv", type=Path, default=None, help="Optional output path for Supplementary_Table_1_Tahoe100M_Full_Benchmark.csv")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(TRAIN_SEEDS))
    parser.add_argument("--allow-partial-seeds", action="store_true", help="Allow fewer than all requested seeds for multi-seed models (debugging only)")
    parser.add_argument("--allow-partial-models", action="store_true", help="Allow exporting --supp-table-csv without all 8 primary benchmark models (debugging only)")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)
    if args.n_boot < 2:
        parser.error("--n-boot must be at least 2")

    seeds = tuple(args.seeds)
    discovered = discover_model_parquets(
        args.raw_dir.resolve(),
        seeds,
        allow_partial_seeds=args.allow_partial_seeds,
    )
    if args.supp_table_csv is not None and not args.allow_partial_models:
        missing_models = [m for m in MODEL_ORDER if m not in discovered]
        if missing_models:
            raise FileNotFoundError(
                f"Cannot export complete Supplementary Table 1 from {args.raw_dir}: "
                f"missing models {missing_models}. Supply all 8 models in {list(MODEL_ORDER)} "
                "or pass --allow-partial-models."
            )
    model_seeds: dict[str, list[int]] = {}
    for m, entries in discovered.items():
        if m in MULTI_SEED_MODELS and all("_s" in k for k, _ in entries):
            model_seeds[m] = [int(k.rsplit("_s", 1)[1]) for k, _ in entries]
        else:
            model_seeds[m] = []

    results = {
        "n_boot": args.n_boot,
        "seed": args.seed,
        "training_seeds": list(seeds),
        "model_training_seeds": model_seeds,
        "resampling_design": {
            "combo": "two_way_line_x_parent",
            "new_line": "two_way_line_x_parent",
            "new_drug": "parent_clusters_fixed_seen_lines",
            "double_new": "two_way_line_x_parent",
        },
        "tasks": {},
    }
    summary = {
        m: {
            "training_seeds": model_seeds[m],
            "overall_score": None,
            "tasks": {t: None for t in TASK_ORDER},
        }
        for m in discovered
    }

    if args.state96_json is not None:
        if not args.state96_json.is_file():
            raise FileNotFoundError(f"Missing --state96-json file: {args.state96_json}")
        doc = read_json(args.state96_json)
        tasks_96 = doc.get("state_st_96k", doc)["tasks"]
        summary["state_st_96k"] = {"tasks": {t: {"score": float(tasks_96[t]["score"])} for t in TASKS}}

    reports: dict[str, dict] = {}
    matrices: dict[str, dict] = {t: {} for t in TASKS}
    for model, entries in discovered.items():
        for run_key, parquet_path in entries:
            tables = load_tables(model, parquet_path)
            reports[run_key] = aggregate_scores(tables)["tasks"]
            for task in TASKS:
                if task not in NA_TASKS.get(model, set()):
                    matrices[task][run_key] = build_matrices(tables, task)
            del tables

    rng = np.random.default_rng(args.seed)
    for task, task_mats in matrices.items():
        lines, parents, _ = task_mats["protocol_baseline"]
        L, P = len(lines), len(parents)
        one_l, one_p = np.ones(L), np.ones(P)
        line_ids = [str(v) for v in lines]
        points, by_line, draws = {}, {}, {}

        for run_key, (ml, mp, mats) in task_mats.items():
            if ml != lines or mp != parents:
                raise ValueError(f"{run_key}/{task}: cluster axes differ from protocol_baseline")
            rep = reports[run_key][task]
            points[run_key] = np.array([rep["score"], *[rep["metrics"][k]["model_value"] for k in NAMES]], dtype=float)
            unit = eval_from_mats(mats, task, one_l, one_p)
            for key, a, b in zip(FIELDS, unit, points[run_key]):
                compare(a, b, f"unit-weight {run_key}/{task}/{key}")
            by_line[run_key] = np.stack([eval_from_mats(mats, task, w, one_p) for w in np.eye(L)])
            draws[run_key] = np.empty((args.n_boot, len(FIELDS)))

        for i in range(args.n_boot):
            wl = one_l if task == "new_drug" else np.bincount(rng.integers(L, size=L), minlength=L).astype(float)
            wp = np.bincount(rng.integers(P, size=P), minlength=P).astype(float)
            for run_key, (_, _, mats) in task_mats.items():
                draws[run_key][i] = eval_from_mats(mats, task, wl, wp)

        def breakdown(arr: np.ndarray) -> dict:
            return {line: packed(row) for line, row in zip(line_ids, arr)}

        block = {"n_lines": L, "n_parents": P, "lines": line_ids, "models": {}, "paired_diffs": {}}
        visible = []
        agg_points, agg_draws = {}, {}
        for model, entries in discovered.items():
            if task in NA_TASKS.get(model, set()):
                continue
            run_keys = [k for k, _ in entries]
            visible.append(model)
            if len(run_keys) > 1:
                pt = np.array([fmean([points[k][j] for k in run_keys]) for j in range(len(FIELDS))])
                bl = np.mean([by_line[k] for k in run_keys], axis=0)
                dr = np.mean([draws[k] for k in run_keys], axis=0)
                seed_scores = {k: float(points[k][0]) for k in run_keys}
                seed_info = {
                    "seed_scores": seed_scores,
                    "seed_mean": float(pt[0]),
                    "seed_sd": sample_sd(list(seed_scores.values())),
                }
            else:
                rk = run_keys[0]
                pt, bl, dr = points[rk], by_line[rk], draws[rk]
                seed_info = None

            agg_points[model], agg_draws[model] = pt, dr
            valid_sample = dr[np.isfinite(dr).all(axis=1)]
            if not len(valid_sample):
                raise ValueError(f"{model}/{task}: no estimable bootstrap draws")
            score_ci = ci95(valid_sample[:, 0])
            metrics = {k: {"value": float(pt[j]), "ci95": ci95(valid_sample[:, j])} for j, k in enumerate(NAMES, 1)}
            entry = {
                "score": float(pt[0]),
                "ci95": score_ci,
                "metrics": metrics,
                "n_valid": len(valid_sample),
                "per_line": breakdown(bl),
            }
            summ_metrics = {}
            for j, k in enumerate(NAMES, 1):
                msd = sample_sd([points[rk][j] for rk in run_keys]) if seed_info is not None else None
                if msd is not None:
                    metrics[k]["seed_sd"] = msd
                summ_metrics[k] = {
                    "model_value": metrics[k]["value"],
                    "seed_sd": msd,
                    "ci95": metrics[k]["ci95"],
                }
            if seed_info is not None:
                entry.update(seed_info, per_seed_per_line={k: breakdown(by_line[k]) for k in run_keys})
            h4_seed_vals = []
            for rk in run_keys:
                rep_m = reports[rk][task]["metrics"]
                num = sum(METRIC_WEIGHTS[m][task] * float(rep_m[m]["score"]) for m in HELDOUT4_METRICS)
                den = sum(METRIC_WEIGHTS[m][task] for m in HELDOUT4_METRICS)
                h4_seed_vals.append(num / den)
            summ = {
                "score": float(pt[0]),
                "score_seed_sd": seed_info["seed_sd"] if seed_info is not None else None,
                "score_ci95": score_ci,
                "heldout4_score": fmean(h4_seed_vals),
                "metrics": summ_metrics,
            }
            block["models"][model] = entry
            summary[model]["tasks"][task] = summ

        for src in visible:
            for ref in ("protocol_baseline", "fingerprint_nn"):
                if ref not in agg_draws:
                    continue
                diff = agg_draws[src][:, 0] - agg_draws[ref][:, 0]
                diff = diff[np.isfinite(diff)]
                if not len(diff):
                    raise ValueError(f"{task}/{src}/{ref}: no common estimable draws")
                block["paired_diffs"][f"{src}_minus_{ref}"] = {
                    "diff": float(agg_points[src][0] - agg_points[ref][0]),
                    "ci95": ci95(diff),
                    "prob_gt_0": float(np.mean(diff > 0)),
                    "n_valid": len(diff),
                }
        results["tasks"][task] = block
        print(f"[bootstrap] {task} L={L} P={P} models={len(visible)}", flush=True)

    for model in discovered:
        task_entries = [summary[model]["tasks"][t] for t in TASK_ORDER]
        if all(e is not None for e in task_entries):
            summary[model]["overall_score"] = fmean([e["score"] for e in task_entries])
        else:
            summary[model]["overall_score"] = None

    out_dir = args.out_dir.resolve()
    write_json(out_dir / "cluster_bootstrap_pertrake.json", results)
    write_json(out_dir / "locked_test_summary_pertrake.json", summary)
    if args.supp_table_csv is not None:
        write_supplementary_table1(args.supp_table_csv.resolve(), summary, results)
    print(f"Wrote unified bootstrap and locked summary JSONs to {out_dir}")


if __name__ == "__main__":
    main()
