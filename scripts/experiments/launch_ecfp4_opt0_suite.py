"""Master 5-GPU runner for the 100%-Matched 3-Seed (42/43/44) PertRake (Pure RDKit ECFP4-count Option 0) Ablation Matrix.

Runs cleanly on GPUs 0-4 in parallel (~2.5h total) and aggregates ALL results into
MATCHED_ECFP4_3SEED_SUMMARY.json ONLY AFTER verifying every worker exited 0 and all
6 required matched arms have complete, finite 3-seed (42/43/44) reports:
  - main_ecfp4_opt0         (s42/43/44, reuses verified pop_C3_fcfp4_only checkpoints -> runs FIRST on GPUs 0/1/2)
  - ko_poisson_smooth       (s42/43/44, zero retrain, readout=smooth_ipf)
  - ko_post_ipf             (s42/43/44, zero retrain, readout=poisson)
  - ko_basal_gate           (s42/43/44, retrain --no-basal-gating + eval)
  - ko_no_latent_aux        (s42/43/44, retrain --lambda-latent 0.0 [removes training-time latent aux supervision] + eval)
  - ko_shuffled_ecfp4       (s42/43/44, retrain + eval with verified single-load bijective 376-drug permutation)

Historical reference arms (7-View / Drifting / B1a Pathway-FiLM) are stored in a
separate ``historical_reference_arms`` section so they are never conflated with
matched ECFP4-count Option 0 arms.

Hardening & self-test:
  python scripts/experiments/launch_ecfp4_opt0_suite.py --self-test
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("CELLDRIFTING_ROOT", Path(__file__).resolve().parents[2]))
FIG4 = ROOT / "Runs/Fig4_ablation"
B1_DIR = ROOT / "Runs/RouteB_PathwayVAE/b1_film"
OUT = ROOT / "Runs/Final_ECFP4_Opt0"
LOGS = OUT / "logs"
PY = os.environ.get("PERTRAKE_PYTHON", sys.executable)
TRAIN_POP_MOD = os.environ.get("PERTRAKE_TRAIN_POP_MOD", "training.tahoe_full_gen.celldee.train_pop")
INFER_MOD = os.environ.get("PERTRAKE_INFER_MOD", "training.tahoe_full_gen.celldee.infer_celldee")
SEEDS = (42, 43, 44)
TASKS = ("combo", "new_line", "new_drug", "double_new")
METRICS = (
    "population_log1p_mae", "swd", "deg_log1p_rmse", "dose_delta_log1p_rmse",
    "deg_sign_acc", "drug_spec_pearson", "line_spec_pearson", "drug_pds",
)
EXPECTED_FROZEN_CFG = {
    "view_dims": {"ecfp4_count": 2048},
    "normalize_drug_views": True,
    "drug_only_rank": 64,
    "interaction_dropout": 0.35,
    "use_basal_gating": True,
}


def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def pop_cmd(out_dir, seed, extra):
    return [
        PY, "-u", "-m", TRAIN_POP_MOD,
        "--root", str(ROOT), "--out-dir", str(out_dir),
        "--views", "ecfp4_count", "--model-type", "route_a",
        "--normalize-drug-views", "--drug-only-rank", "64", "--interaction-dropout", "0.35",
        "--drug-weight-decay", "0.10", "--drug-mixup-prob", "0.15", "--cell-mixup-prob", "0.10",
        "--lambda-drug-pds", "0.25", "--lambda-log1p-l1", "2.0", "--lambda-dose-delta", "1.5",
        "--deg-weight-scale", "6.0", "--ema-decay", "0.995", "--epochs", "45",
        "--seed", str(seed), *extra,
    ]


def eval_cmd(pop_ckpt, mode, out_json):
    return [
        PY, "-u", "-m", INFER_MOD,
        "--root", str(ROOT), "--split", "test_locked",
        "--pop-ckpt", str(pop_ckpt), "--dmso-shape-only",
        "--readout-mode", mode, "--batch-size", "32",
        "--out", str(out_json),
    ]


def _is_valid_report(path: Path) -> bool:
    """Return True iff path exists and contains a complete, finite v2-2a test_locked report."""
    if not path.is_file():
        return False
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("split") != "test_locked" or not math.isfinite(float(d["overall_score"])):
            return False
        for t in TASKS:
            if not math.isfinite(float(d["tasks"][t]["score"])):
                return False
            for m in METRICS:
                if not math.isfinite(float(d["tasks"][t]["metrics"][m]["model_value"])):
                    return False
        return True
    except Exception:
        return False


def build_worker_script(task_entries, cwd_str: str) -> str:
    """Generate a clean multiline Python worker script and verify it compiles."""
    payload = repr([(name, [list(c) for c in cmds]) for name, cmds in task_entries])
    runner = (
        "import subprocess, sys, time\n"
        f"cwd = {cwd_str!r}\n"
        f"tasks = {payload}\n"
        "for name, cmds in tasks:\n"
        "    print(f'[{time.strftime(\"%F %T\")}] START {name}', flush=True)\n"
        "    for cmd in cmds:\n"
        "        rc = subprocess.run(cmd, cwd=cwd).returncode\n"
        "        if rc != 0:\n"
        "            print(f'[{time.strftime(\"%F %T\")}] FAIL {name} rc={rc} cmd={cmd}', flush=True)\n"
        "            sys.exit(rc)\n"
        "    print(f'[{time.strftime(\"%F %T\")}] DONE {name}', flush=True)\n"
        "print(f'[{time.strftime(\"%F %T\")}] [GPU QUEUE COMPLETE]', flush=True)\n"
    )
    compile(runner, "<gpu_worker>", "exec")
    return runner


def preflight_verify_inputs(existing_pop):
    """Fail fast before spawning any GPU job if validation reference or reused checkpoints fail audit."""
    import torch

    val_complete = ROOT / "ProcessedData/tahoe_full_gen/eval_reference/validation/reference.complete.json"
    if not val_complete.is_file():
        raise FileNotFoundError(f"Missing validation reference (required for best.pt selection): {val_complete}")
    test_complete = ROOT / "ProcessedData/tahoe_full_gen/eval_reference/test_locked/reference.complete.json"
    if not test_complete.is_file():
        raise FileNotFoundError(f"Missing locked test reference: {test_complete}")

    for seed, ckpt_path in existing_pop.items():
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing reused seed {seed} checkpoint: {ckpt_path}")
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if state.get("model_type") != "route_a":
            raise ValueError(f"{ckpt_path}: expected model_type='route_a', got {state.get('model_type')!r}")
        cfg = state.get("config", {})
        for key, expected in EXPECTED_FROZEN_CFG.items():
            if cfg.get(key) != expected:
                raise ValueError(f"{ckpt_path}: config[{key!r}]={cfg.get(key)!r} != expected {expected!r}")
        if state.get("fast_val_score") is None or not math.isfinite(float(state["fast_val_score"])):
            raise ValueError(f"{ckpt_path}: checkpoint lacks a finite fast_val_score")
    log("Preflight OK: validation/test references and all 3 reused ECFP4-count checkpoints verified.")


def worker_queue(gpu, tasks_list):
    LOGS.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CELLDRIFTING_ROOT"] = str(ROOT)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONPATH"] = str(ROOT)
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    lf = open(LOGS / f"gpu{gpu}_matched_ecfp4.log", "w", encoding="utf-8")
    pending = []
    for name, check_file, cmds in tasks_list:
        if _is_valid_report(Path(check_file)):
            log(f"  [SKIP valid] {name} -> {check_file}")
            continue
        pending.append((name, cmds))

    runner = build_worker_script(pending, str(ROOT))
    p = subprocess.Popen(
        [PY, "-u", "-c", runner],
        cwd=str(ROOT),
        env=env,
        stdout=lf,
        stderr=subprocess.STDOUT,
    )
    log(f"Launched GPU {gpu} PID={p.pid} ({len(pending)} pending tasks: {[n for n, _ in pending]})")
    return p, lf


def _summarize_group(paths, *, require_all: bool, label: str):
    valid_paths = [p for p in paths if _is_valid_report(p)]
    if require_all and len(valid_paths) != len(paths):
        missing = [str(p) for p in paths if p not in valid_paths]
        raise RuntimeError(f"Required arm {label!r} incomplete ({len(valid_paths)}/{len(paths)} valid): {missing}")
    if not valid_paths:
        return None
    ds = [json.loads(p.read_text(encoding="utf-8")) for p in valid_paths]
    ov = [float(d["overall_score"]) for d in ds]
    rec = dict(
        n_seeds=len(ds),
        overall_mean=float(np.mean(ov)),
        overall_sd=float(np.std(ov, ddof=1)) if len(ov) > 1 else 0.0,
        overall_per_seed=ov,
        tasks={},
    )
    for t in TASKS:
        ts = [float(d["tasks"][t]["score"]) for d in ds]
        tm = {}
        for m in METRICS:
            vs = [float(d["tasks"][t]["metrics"][m]["model_value"]) for d in ds]
            tm[m] = dict(mean=float(np.mean(vs)), sd=float(np.std(vs, ddof=1)) if len(vs) > 1 else 0.0)
        rec["tasks"][t] = dict(
            score_mean=float(np.mean(ts)),
            score_sd=float(np.std(ts, ddof=1)) if len(ts) > 1 else 0.0,
            metrics=tm,
        )
    return rec


def run_self_test():
    """Verify generated worker code compiles and handles both empty queues and failing subtasks."""
    py_exe = sys.executable
    with tempfile.TemporaryDirectory() as td:
        empty_code = build_worker_script([], td)
        r_empty = subprocess.run([py_exe, "-u", "-c", empty_code], capture_output=True, text=True)
        assert r_empty.returncode == 0 and "[GPU QUEUE COMPLETE]" in r_empty.stdout, (r_empty.returncode, r_empty.stdout, r_empty.stderr)

        fail_code = build_worker_script([("intentional_fail", [[py_exe, "-c", "import sys; sys.exit(7)"]])], td)
        r_fail = subprocess.run([py_exe, "-u", "-c", fail_code], capture_output=True, text=True)
        assert r_fail.returncode == 7 and "FAIL intentional_fail rc=7" in r_fail.stdout, (r_fail.returncode, r_fail.stdout, r_fail.stderr)
    print("SELF-TEST PASSED: worker script compiles, empty queue exits 0, failing subtask propagates rc=7.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Verify worker compilation, empty queue, and failure propagation")
    args = ap.parse_args(argv)
    if args.self_test:
        run_self_test()
        return

    t0 = time.time()
    log("=== LAUNCHING 100%-MATCHED 3-SEED PERTRAKE (PURE RDKIT ECFP4-COUNT OPTION 0) ABLATION SUITE ===")
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    existing_pop = {s: FIG4 / f"pop_C3_fcfp4_only_seed{s}/best.pt" for s in SEEDS}
    preflight_verify_inputs(existing_pop)
    shuffled_script = Path(__file__).resolve().parent / "run_shuffled_ecfp4.py"
    if not shuffled_script.is_file():
        shuffled_script = OUT / "run_shuffled_ecfp4.py"
    if not shuffled_script.is_file():
        raise FileNotFoundError(f"Missing run_shuffled_ecfp4.py at {shuffled_script}")

    # Distribute 18 tasks evenly across 5 GPUs (Main Model s42/43/44 FIRST on GPUs 0/1/2)
    gpu_queues = {
        0: [
            ("main_ecfp4_opt0_s42", OUT / "test_main_ecfp4_opt0_s42.json", [eval_cmd(existing_pop[42], "poisson_ipf", OUT / "test_main_ecfp4_opt0_s42.json")]),
            ("ko_poisson_smooth_s42", OUT / "test_ko_poisson_smooth_s42.json", [eval_cmd(existing_pop[42], "smooth_ipf", OUT / "test_ko_poisson_smooth_s42.json")]),
            ("ko_post_ipf_s42", OUT / "test_ko_post_ipf_s42.json", [eval_cmd(existing_pop[42], "poisson", OUT / "test_ko_post_ipf_s42.json")]),
            ("ko_shuffled_ecfp4_s42", OUT / "test_ko_shuffled_ecfp4_s42.json", [[PY, "-u", str(shuffled_script), "--seed", "42"]]),
        ],
        1: [
            ("main_ecfp4_opt0_s43", OUT / "test_main_ecfp4_opt0_s43.json", [eval_cmd(existing_pop[43], "poisson_ipf", OUT / "test_main_ecfp4_opt0_s43.json")]),
            ("ko_poisson_smooth_s43", OUT / "test_ko_poisson_smooth_s43.json", [eval_cmd(existing_pop[43], "smooth_ipf", OUT / "test_ko_poisson_smooth_s43.json")]),
            ("ko_post_ipf_s43", OUT / "test_ko_post_ipf_s43.json", [eval_cmd(existing_pop[43], "poisson", OUT / "test_ko_post_ipf_s43.json")]),
            ("ko_shuffled_ecfp4_s43", OUT / "test_ko_shuffled_ecfp4_s43.json", [[PY, "-u", str(shuffled_script), "--seed", "43"]]),
        ],
        2: [
            ("main_ecfp4_opt0_s44", OUT / "test_main_ecfp4_opt0_s44.json", [eval_cmd(existing_pop[44], "poisson_ipf", OUT / "test_main_ecfp4_opt0_s44.json")]),
            ("ko_poisson_smooth_s44", OUT / "test_ko_poisson_smooth_s44.json", [eval_cmd(existing_pop[44], "smooth_ipf", OUT / "test_ko_poisson_smooth_s44.json")]),
            ("ko_post_ipf_s44", OUT / "test_ko_post_ipf_s44.json", [eval_cmd(existing_pop[44], "poisson", OUT / "test_ko_post_ipf_s44.json")]),
            ("ko_shuffled_ecfp4_s44", OUT / "test_ko_shuffled_ecfp4_s44.json", [[PY, "-u", str(shuffled_script), "--seed", "44"]]),
        ],
        3: [
            ("ko_basal_gate_s42", OUT / "test_ko_basal_gate_s42.json", [
                pop_cmd(OUT / "pop_ko_basal_ecfp4_s42", 42, ["--no-basal-gating"]),
                eval_cmd(OUT / "pop_ko_basal_ecfp4_s42/best.pt", "poisson_ipf", OUT / "test_ko_basal_gate_s42.json"),
            ]),
            ("ko_basal_gate_s43", OUT / "test_ko_basal_gate_s43.json", [
                pop_cmd(OUT / "pop_ko_basal_ecfp4_s43", 43, ["--no-basal-gating"]),
                eval_cmd(OUT / "pop_ko_basal_ecfp4_s43/best.pt", "poisson_ipf", OUT / "test_ko_basal_gate_s43.json"),
            ]),
            ("ko_basal_gate_s44", OUT / "test_ko_basal_gate_s44.json", [
                pop_cmd(OUT / "pop_ko_basal_ecfp4_s44", 44, ["--no-basal-gating"]),
                eval_cmd(OUT / "pop_ko_basal_ecfp4_s44/best.pt", "poisson_ipf", OUT / "test_ko_basal_gate_s44.json"),
            ]),
        ],
        4: [
            ("ko_no_latent_aux_s42", OUT / "test_ko_no_latent_aux_s42.json", [
                pop_cmd(OUT / "pop_ko_nolatent_ecfp4_s42", 42, ["--basal-gating", "--lambda-latent", "0.0"]),
                eval_cmd(OUT / "pop_ko_nolatent_ecfp4_s42/best.pt", "poisson_ipf", OUT / "test_ko_no_latent_aux_s42.json"),
            ]),
            ("ko_no_latent_aux_s43", OUT / "test_ko_no_latent_aux_s43.json", [
                pop_cmd(OUT / "pop_ko_nolatent_ecfp4_s43", 43, ["--basal-gating", "--lambda-latent", "0.0"]),
                eval_cmd(OUT / "pop_ko_nolatent_ecfp4_s43/best.pt", "poisson_ipf", OUT / "test_ko_no_latent_aux_s43.json"),
            ]),
            ("ko_no_latent_aux_s44", OUT / "test_ko_no_latent_aux_s44.json", [
                pop_cmd(OUT / "pop_ko_nolatent_ecfp4_s44", 44, ["--basal-gating", "--lambda-latent", "0.0"]),
                eval_cmd(OUT / "pop_ko_nolatent_ecfp4_s44/best.pt", "poisson_ipf", OUT / "test_ko_no_latent_aux_s44.json"),
            ]),
        ],
    }

    procs = [worker_queue(g, q) for g, q in gpu_queues.items()]
    rcs = []
    for g, (p, lf) in enumerate(procs):
        rc = p.wait()
        lf.close()
        rcs.append((g, rc))
        log(f"GPU {g} queue finished rc={rc}")

    failed = [(g, rc) for g, rc in rcs if rc != 0]
    if failed:
        log(f"ERROR: GPU worker(s) failed: {failed}. Refusing to publish completion summary.")
        sys.exit(1)

    matched_rows = {
        "main_ecfp4_opt0": [OUT / f"test_main_ecfp4_opt0_s{s}.json" for s in SEEDS],
        "ko_no_latent_aux": [OUT / f"test_ko_no_latent_aux_s{s}.json" for s in SEEDS],
        "ko_shuffled_ecfp4": [OUT / f"test_ko_shuffled_ecfp4_s{s}.json" for s in SEEDS],
        "ko_basal_gate": [OUT / f"test_ko_basal_gate_s{s}.json" for s in SEEDS],
        "ko_poisson_smooth": [OUT / f"test_ko_poisson_smooth_s{s}.json" for s in SEEDS],
        "ko_post_ipf": [OUT / f"test_ko_post_ipf_s{s}.json" for s in SEEDS],
    }
    historical_reference_rows = {
        "plus_drifting_ecfp4": [FIG4 / f"test_C3_fcfp4_only_seed{s}.json" for s in SEEDS],
        "plus_7view_opt0": [FIG4 / f"grid_2x3_seed{s}/drift_off_poisson_ipf.json" for s in SEEDS],
        "historical_7view_b1a_film": [B1_DIR / f"official_test_b1a_pathway_film_seed{s}.json" for s in SEEDS],
        "historical_7view_ko_gene_anchor_drift_pois": [FIG4 / f"grid_2x3_seed{s}/drift_on_shared_poisson.json" for s in SEEDS],
    }

    matched_summary = {}
    for name, paths in matched_rows.items():
        rec = _summarize_group(paths, require_all=True, label=name)
        matched_summary[name] = rec
        log(
            f"  [MATCHED] {name:22s} (n={rec['n_seeds']}) | Ov={rec['overall_mean']:.3f}+/-{rec['overall_sd']:.3f} | "
            f"co={rec['tasks']['combo']['score_mean']:.2f} nl={rec['tasks']['new_line']['score_mean']:.2f} "
            f"nd={rec['tasks']['new_drug']['score_mean']:.2f} dn={rec['tasks']['double_new']['score_mean']:.2f}"
        )

    historical_summary = {}
    for name, paths in historical_reference_rows.items():
        rec = _summarize_group(paths, require_all=False, label=name)
        if rec is not None:
            historical_summary[name] = rec
            log(
                f"  [REF]     {name:42s} (n={rec['n_seeds']}) | Ov={rec['overall_mean']:.3f}+/-{rec['overall_sd']:.3f}"
            )

    report = {
        "matched_ecfp4_arms": matched_summary,
        "historical_reference_arms": historical_summary,
        "worker_return_codes": dict(rcs),
    }
    (OUT / "MATCHED_ECFP4_3SEED_SUMMARY.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"=== MATCHED PERTRAKE SUITE COMPLETE in {(time.time()-t0)/60:.1f} min | rcs={rcs} ===")


if __name__ == "__main__":
    main()
