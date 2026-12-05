"""Use one condition-level correlation estimator for every learned model in Fig. 3c."""

import json
import numpy as np
from seed_core import pseudobulk as g
from seed_core.paths import ROOT, RUN, BASE as B3, TRAIN

MODELS = {
    "prnet": "prnet",
    "state_st_6k": "state_st_6k",
    "chemcpa_v2": "chemcpa",
    "perturbnet_morgan": "perturbnet",
}


def indexed_npz(path, ids):
    # NPZ members are not memory-mappable until unpacked. Read one matrix per model/seed.
    with np.load(path) as z:
        return g.by_ids(z["means"], z["cond_ids"], ids)


def mean_for(model, seed, task, rows):
    ids = rows.cond_id.to_numpy()
    exported = RUN / "pseudobulk" / f"{model}_{seed}_{task}.npz"
    if exported.is_file():
        return indexed_npz(exported, ids)
    if model == "cellflow":
        folder = "full_E_gene_w1024_ema" + ("" if seed == 42 else f"_s{seed}")
        return indexed_npz(
            ROOT / "Runs/Baselines_extra/cellflow" / folder / "test_locked_cp10k_means.npz", ids
        )
    if model == "pertrake":
        return g.pertrake_seed_cache(seed, task, ids)[0]
    if model in ("fingerprint_nn", "protocol_baseline"):
        return g.baseline_cache(model, task, ids, rows.local_idx.to_numpy())[0]
    prefix = MODELS[model]
    if seed == 42:
        return g.baseline_cache(model, task, ids, rows.local_idx.to_numpy())[0]
    return indexed_npz(B3 / f"{prefix}_s{seed}/test_locked_cp10k_means.npz", ids)


def main():
    data = {
        "split": "test_locked",
        "n_genes": 14000,
        "train_seeds": list(TRAIN),
        "eval_seeds": [71042, 71043, 71044],
        "tasks": {},
    }
    labels = {
        "pertrake": "PertRake",
        "cellflow": "CellFlow",
        "prnet": "PRnet",
        "state_st_6k": "STATE-ST",
        "perturbnet_morgan": "PerturbNet–Morgan",
        "chemcpa_v2": "chemCPA",
        "fingerprint_nn": "Fingerprint-NN",
        "protocol_baseline": "Protocol Baseline",
    }
    meta = g.primary_manifest()
    real = np.load(g.REF / "pert_means.npy", mmap_mode="r")
    ctrl = np.load(g.REF / "dmso_means.npy", mmap_mode="r")
    exact, pooled = g.residual_centers()
    for task in g.TASK_COUNTS:
        entry = {"models": {}}
        data["tasks"][task] = entry
        rows = meta[meta.task == task].reset_index(drop=True)
        log_ctrl = np.log1p(ctrl[rows.dmso_pool_id].astype(np.float32))
        truth = np.log1p(real[rows.local_idx].astype(np.float32)) - log_ctrl
        keys = [(r.line, str(float(r.dose))) for r in rows.itertuples()]
        centers = np.stack([exact.get(k, pooled[k[1]]) for k in keys])
        entry["n_conds"] = len(rows)
        for model in labels:
            if model in ("perturbnet_morgan", "chemcpa_v2") and task in ("new_line", "double_new"):
                continue
            all_r, resid = [], []
            seeds = (42,) if model in ("fingerprint_nn", "protocol_baseline") else TRAIN
            for seed in seeds:
                delta = np.log1p(mean_for(model, seed, task, rows)) - log_ctrl
                all_r.append(g.row_pearson(delta, truth))
                if model != "protocol_baseline":
                    resid.append(g.row_pearson(delta - centers, truth - centers))
                del delta
            item = {
                "label": labels[model],
                "all_gene_r_delta": g.stats(np.mean(all_r, axis=0)),
                "training_seeds": list(TRAIN) if len(seeds) == 3 else None,
                "seed_medians_all_gene": [float(np.median(x)) for x in all_r],
            }
            if resid:
                item["residual_r_delta"] = g.stats(np.mean(resid, axis=0))
                item["seed_medians_residual"] = [float(np.median(x)) for x in resid]
            entry["models"][model] = item
            print(task, model, item["all_gene_r_delta"]["median"], flush=True)
    data["seed_reduction"] = {
        "learned": "Within checkpoint average the three evaluation pseudobulks, compute gene-wise Pearson per condition, then average correlations across the three checkpoints.",
        "fixed": "Calculate once on the fixed baseline prediction.",
    }
    RUN.mkdir(parents=True, exist_ok=True)
    dest = RUN / "fig3c_v4_4tasks_summary.json"
    dest.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
