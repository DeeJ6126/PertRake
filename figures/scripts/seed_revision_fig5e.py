"""H4 matched-control UMAP and same-condition supplementary scores on its frozen 64D PCA input."""

import argparse
import json
from contextlib import ExitStack
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from seed_core.paths import RUN, GEN
from seed_revision_singlecell import predictor

REF = GEN / "eval_reference/test_locked"
CIDS = [10048, 10315, 10023]
MODELS = ("pertrake", "cellflow", "prnet", "state_st_6k", "fingerprint_nn")
N = 156


def model_export(model):
    from celldrifting.evaluation.metrics import normalize_predictions

    manifest = (
        pd.read_parquet(REF / "public_manifest.parquet")
        .sort_values("local_idx")
        .reset_index(drop=True)
    )
    from celldrifting.evaluation.evaluate import _Reference

    with ExitStack() as stack:
        ref = _Reference(REF, None, stack)
        center, basis, scale = (
            np.array(ref.pca[k], dtype=np.float32) for k in ("center", "basis", "scale")
        )
    for ts in (42,) if model == "fingerprint_nn" else (42, 43, 44):
        target = RUN / f"5e_{model}_{ts}_pca.npz"
        if target.exists():
            continue
        pred = predictor(model, ts, manifest)
        draws = {}
        for es in (71042, 71043, 71044):
            mats = normalize_predictions(pred(es, np.array(CIDS)), "cp10k", len(CIDS), 14000)
            pcs = []
            for cid, mat in zip(CIDS, mats):
                idx = np.random.default_rng([es, cid, 51]).choice(256, N, replace=False)
                pcs.append(((np.log1p(mat[idx]).astype(np.float32) - center) @ basis) / scale)
            draws[str(es)] = np.stack(pcs)
        np.savez(target, **draws)
        del pred


def project():
    import umap
    from seed_core.bio_reference import load_real_cells_for_conds, build_raw_dmso_pool_cache
    from celldrifting.evaluation.evaluate import _Reference

    manifest = (
        pd.read_parquet(REF / "public_manifest.parquet")
        .set_index("cond_id")
        .loc[CIDS]
        .reset_index()
    )
    real = load_real_cells_for_conds(manifest)
    pools = build_raw_dmso_pool_cache(sorted(set(manifest.dmso_pool_id)))
    with ExitStack() as stack:
        ref = _Reference(REF, None, stack)
        center, basis, scale, dirs = (
            np.array(ref.pca[k], dtype=np.float32)
            for k in ("center", "basis", "scale", "directions")
        )

    def pca(x):
        return ((np.log1p(np.maximum(x, 0)) - center) @ basis) / scale

    def split(counts, libraries, tag):
        rng = np.random.default_rng([71042, tag])
        indices = rng.permutation(counts.shape[0])[: 2 * N]
        assert len(indices) == 2 * N
        a = counts[indices].toarray().astype(np.float32)
        lib = a.sum(1) if libraries is None else libraries[indices]
        return np.split(pca(a * (10000 / np.maximum(1.0, lib[:, None]))), 2)

    ctrl = {k: split(v, None, int(k)) for k, v in pools.items()}
    treated = {k: split(*real[k], int(k)) for k in CIDS}
    reducer = umap.UMAP(
        n_neighbors=30, min_dist=0.35, metric="euclidean", random_state=42, transform_seed=42
    )
    reducer.fit(np.vstack([a for a, _ in list(ctrl.values()) + list(treated.values())]))
    ctrl_xy = {k: reducer.transform(v[1]).tolist() for k, v in ctrl.items()}
    recs = []
    panels = []
    q = np.linspace(0, 1, 129)
    for index, row in enumerate(manifest.itertuples()):
        cid, pid = int(row.cond_id), int(row.dmso_pool_id)
        cfit, ctrl_test = ctrl[pid]
        _, y = treated[cid]
        tree = cKDTree(cfit)
        cut = np.quantile(tree.query(cfit, k=2)[0][:, 1], 0.99)
        centered = lambda x: np.quantile((x - x.mean(0)) @ dirs.T, q, axis=0)
        yqs = centered(y)
        novel = float((tree.query(y)[0] > cut).mean())
        panel = dict(
            drug=str(row.drug),
            plate=str(row.plate),
            dose=float(row.dose),
            cond_id=cid,
            pool=pid,
            dmso=ctrl_xy[pid],
            real=reducer.transform(y).tolist(),
            comparators={},
        )
        for model in (*MODELS, "dmso_unchanged"):
            seeds = (42,) if model in ("dmso_unchanged", "fingerprint_nn") else (42, 43, 44)
            for ts in seeds:
                if model != "dmso_unchanged":
                    with np.load(RUN / f"5e_{model}_{ts}_pca.npz") as cache:
                        draws = {int(es): cache[es][index] for es in cache}
                else:
                    draws = {71042: ctrl_test}
                for es, pc in draws.items():
                    if model == "pertrake" and ts == 42 and es == 71042:
                        panel["pertrake"] = reducer.transform(pc).tolist()
                    if ts == 42 and es == 71042 and model not in ("pertrake", "dmso_unchanged"):
                        panel["comparators"][model] = reducer.transform(pc).tolist()
                    frac = float((tree.query(pc)[0] > cut).mean())
                    recs.append(
                        dict(
                            drug=row.drug,
                            plate=row.plate,
                            dmso_pool_id=pid,
                            model=model,
                            cond_id=cid,
                            train_seed=(
                                ts if model not in ("dmso_unchanged", "fingerprint_nn") else None
                            ),
                            eval_seed=es,
                            n_cells=N,
                            real_novel_fraction=novel,
                            predicted_novel_fraction=frac,
                            abs_novel_fraction_error=abs(frac - novel),
                            centered_swd64=float(abs(centered(pc) - yqs).mean()),
                        )
                    )
        panels.append(panel)
    records = pd.DataFrame(recs)
    records.to_csv(RUN / "fig5e_model_draws.csv", index=False)
    groups = ["drug", "plate", "dmso_pool_id", "cond_id", "model"]
    measures = [
        "real_novel_fraction",
        "predicted_novel_fraction",
        "abs_novel_fraction_error",
        "centered_swd64",
    ]
    within = records.groupby(groups + ["train_seed"], dropna=False)[measures].mean().reset_index()
    table = within.groupby(groups)[measures].agg(["mean", "std"])
    table.columns = ["_".join(pair) for pair in table.columns]
    table.join(records.groupby(groups).size().rename("n_evaluations")).reset_index().to_csv(
        RUN / "fig5e_model_comparison.csv", index=False
    )
    (RUN / "fig5e_three_drugs.json").write_text(
        json.dumps(dict(line="H4", train_seed=42, eval_seed=71042, n_cells=N, panels=panels))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=(*MODELS, "project"))
    m = p.parse_args().mode
    if m == "project":
        project()
    else:
        model_export(m)
