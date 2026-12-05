"""Re-evaluate Fig. 4c and Fig. 6b. Each output belongs to exactly one checkpoint and sampling seed."""

import argparse
import fcntl

import numpy as np
import pandas as pd

from seed_core.paths import ROOT, OLD, RUN, GEN, CC, BASE, reference_file

BASE_DIRS = {
    "prnet": "prnet_full",
    "state_st_6k": "state_st_full_6k",
    "chemcpa": "chemcpa_v2_full",
    "perturbnet": "perturbnet_full",
}


def predictor(model, seed, manifest):
    if model == "cellflow":
        folder = ROOT / "Runs/Baselines_extra/cellflow"
        from seed_core.cellflow_adapter import Predictor, restore, structures, STAGE_A_SOLVER
        from celldrifting.baselines.data_stream import open_eval_dmso_store

        suffix = "" if seed == 42 else f"_s{seed}"
        solver, _, basis = restore(folder / f"full_E_gene_w1024_ema{suffix}/last.cf")
        return Predictor(
            solver,
            manifest,
            open_eval_dmso_store(ROOT, "test_locked"),
            structures(),
            basis,
            STAGE_A_SOLVER,
        )
    if model == "fingerprint_nn":
        from seed_core.baselines import fingerprint_predictor

        return fingerprint_predictor(manifest)
    if model.startswith("pertrake"):
        from celldrifting.model.infer import (
            CellDriftingPredictor,
            _evaluation_vae,
            _load_population_ensemble,
        )

        mode = {
            "pertrake": "poisson_ipf",
            "pertrake_smooth_ipf": "smooth_ipf",
            "pertrake_no_post_ipf": "poisson",
        }[model]
        pop = _load_population_ensemble(
            OLD / f"Runs/Fig4_ablation/pop_C3_fcfp4_only_seed{seed}/best.pt", "cuda"
        )
        return CellDriftingPredictor(
            GEN,
            manifest,
            pop,
            _evaluation_vae(ROOT, "cuda"),
            device="cuda",
            split="test_locked",
            drifting=None,
            calibrate_mean=True,
            decode_batch_size=256,
            readout_mode=mode,
        )
    from celldrifting.baselines.data_stream import resolve_eval_split
    from seed_core.baselines import build_official_predictor

    ckpt = (
        OLD / "Runs/Baselines_v2" / BASE_DIRS[model] if seed == 42 else BASE / f"{model}_s{seed}"
    ) / "best.pt"
    return build_official_predictor(
        model, ckpt, manifest, resolve_eval_split("test_locked"), GEN, "cuda"
    )[0]


def evaluate(model, ts, panels, eval_seeds=(71042, 71043, 71044)):
    from celldrifting.evaluation.metrics import normalize_predictions

    manifest = (
        pd.read_parquet(GEN / "eval_reference/test_locked/public_manifest.parquet")
        .sort_values("local_idx")
        .reset_index(drop=True)
    )
    predict = predictor(model, ts, manifest)
    dest = RUN / model
    dest.mkdir(parents=True, exist_ok=True)
    real = pd.read_parquet(reference_file(CC / "real_newline_cellcycle.parquet"))
    protocol = np.load(reference_file(CC / "cc_scoring_protocol.npz"))
    phase_genes = {
        int(p): [
            protocol[k] for k in ("s_idx", "g2m_idx", f"ctrl_s_{int(p)}", f"ctrl_g2m_{int(p)}")
        ]
        for p in protocol["pool_ids"]
    }
    ids4 = manifest.loc[
        manifest.task.eq("new_drug") & ~manifest.is_supplement, "cond_id"
    ].to_numpy()
    for es in eval_seeds:
        for panel in panels:
            output = dest / (f"4c_{ts}_{es}.npz" if panel == "4c" else f"6b_{ts}_{es}.parquet")
            with output.with_suffix(".lock").open("a") as draw_lock:
                fcntl.flock(draw_lock, fcntl.LOCK_EX)
                if output.exists():
                    continue
                ids = ids4 if panel == "4c" else real.cond_id.to_numpy()
                size = 4 if model == "cellflow" else 8
                gm, gv = np.zeros(14000), np.zeros(14000)
                zeros, phases = [], []
                detect = 0.0
                for i in range(0, len(ids), size):
                    chunk = ids[i : i + size].copy()
                    raw = np.asarray(predict(es, chunk))
                    if panel == "4c":
                        values = normalize_predictions(raw, "cp10k", len(chunk), 14000)
                        zeros.append((values <= 0).mean(axis=2).astype("float32").ravel())
                        detect += (values >= 1).mean(axis=(1, 2)).sum()
                        lx = np.log1p(values)
                        gm += lx.mean(axis=1).sum(axis=0)
                        gv += lx.var(axis=1).sum(axis=0)
                    else:
                        for arr, pool in zip(raw, real.dmso_pool_id.iloc[i : i + size]):
                            # The phase classifier only uses these gene sets; the library sum still covers every gene.
                            library = arr.sum(axis=1, dtype=np.float64, keepdims=True)
                            s, g, cs, cg = [
                                np.log1p((arr[:, idx] / library) * 10000).mean(axis=1)
                                for idx in phase_genes[int(pool)]
                            ]
                            ss, gg = s - cs, g - cg
                            phases.append(
                                (((ss > 0) & (ss >= gg)).mean(), ((gg > 0) & (gg > ss)).mean())
                            )
                    if i % (size * 150) == 0:
                        print(model, ts, es, panel, i, "/", len(ids), flush=True)
                tmp = output.with_suffix(".partial")
                if panel == "4c":
                    with tmp.open("wb") as f:
                        np.savez(
                            f,
                            gene_mean=gm / len(ids),
                            gene_var=gv / len(ids),
                            zeros=np.concatenate(zeros),
                            det=detect / len(ids),
                            n=len(ids),
                        )
                else:
                    s, g = np.asarray(phases).T
                    ds = (s - real.dmso_s_frac.to_numpy()) * 100
                    dg = (g - real.dmso_g2m_frac.to_numpy()) * 100
                    df = real[
                        [
                            "cond_id",
                            "line",
                            "parent_group",
                            "drug",
                            "dose",
                            "real_delta_s_pp",
                            "real_delta_g2m_pp",
                            "real_mag_pp",
                        ]
                    ].copy()
                    df["pred_delta_s_pp"], df["pred_delta_g2m_pp"] = ds, dg
                    df["phase_mae_pp"] = (
                        abs(ds - df.real_delta_s_pp) + abs(dg - df.real_delta_g2m_pp)
                    ) / 2
                    df.to_parquet(tmp, index=False)
                tmp.replace(output)
                print("Saved", output, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("seed", type=int)
    p.add_argument("panels", nargs="+", choices=["4c", "6b"])
    p.add_argument(
        "--eval-seed",
        type=int,
        choices=(71042, 71043, 71044),
        help="Evaluate one draw on a separate device.",
    )
    args = p.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    draws = (args.eval_seed,) if args.eval_seed is not None else (71042, 71043, 71044)
    evaluate(args.model, args.seed, args.panels, draws)
