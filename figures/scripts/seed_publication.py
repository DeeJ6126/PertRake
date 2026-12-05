"""Stage recalculated summaries, render the paper panels and update their captions."""

from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys
from figure_data_paths import FIG, DATA

ROOT = FIG.parent
SCRIPT = FIG / "scripts"
SUPP = FIG / "supplementary"


def build(script):
    subprocess.run([sys.executable, "-X", "utf8", str(SCRIPT / script)], cwd=ROOT, check=True)


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def update_ledger(stage):
    p = FIG / "EXTENDED_DATA_PLAN.md"
    if not p.is_file():
        return
    lines = p.read_text(encoding="utf-8").splitlines()
    captions = {
        "comparison": {
            "Fig. 4": "Component ablations and VAE bottleneck. Fig. 4c uses 3 × 3 condition-level generation for all learned models (`fig4_pertrake_v11.png`).",
            "Fig. 6": "Cross-drug biology and sci-Plex3. The phase comparisons in 6b use matched 3 × 3 predictions, with percentile intervals across drug parents (`fig6_pertrake_bio_v14.png`).",
            "Fig. 7": "MAPK case studies. Phase panels reuse Fig. 6b outputs (`fig7_pertrake_cases_v5.png`).",
        },
        "mechanism": {
            "Fig. 5": "Raking geometry and single-cell biology. Panels a–d use 3 × 3; panel e uses one matched H4 draw at three drugs (`fig5_pertrake_raking_v6.png`)."
        },
    }[stage]
    for i, line in enumerate(lines):
        for label, note in captions.items():
            if line.startswith("- **" + label + "**"):
                lines[i] = "- **" + label + "**: " + note
        if line.startswith("- The requested 3 × 3") and stage == "comparison":
            lines[i] = (
                "- Fig. 4c, 6b and their Fig. 7 cases use the updated matched seed protocol. Fig. 5 quantitative evaluation is next."
            )
        if line.startswith("- Fig. 4c, 6b") and stage == "mechanism":
            lines[i] = (
                "- Matched comparison and mechanism panels are complete. The Fig. 5e UMAP shows 42 × 71042. Its supplementary quantitative comparison uses the full 3 × 3 for each learned model."
            )
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def compare(fetch):
    fetch("fig3c_v4_4tasks_summary.json", DATA / "pertrake_fig3")
    subprocess.run([sys.executable, "-X", "utf8", str(SCRIPT / "render_seed_figures.py"),
                    "--data", str(DATA), "2", "3"], check=True)
    fetch("fig4c_all_baselines.json", DATA)
    fetch("fig6b_seed_summary.json", DATA / "pertrake_fig5")
    fetch("fig7_seed_cases.json", DATA / "pertrake_fig6")
    fetch("fig7_cases_by_seed.csv", SUPP)
    for s in (
        "build_fig4_pertrake_v10_pptx.py",
        "build_fig6_bio_v12_pptx.py",
        "build_fig6_pertrake_pptx.py",
    ):
        build(s)
    c4 = read(DATA / "fig4c_all_baselines.json")["tasks"]["new_drug"]
    p4 = read(DATA / "pertrake_fig4c_3x3.json")["tasks"]["new_drug"]["models"]
    c6 = read(DATA / "pertrake_fig5/fig6b_seed_summary.json")["models"]
    rows = []
    for m in ("pertrake", "no_post_ipf", "perturbnet_morgan", "prnet", "chemcpa_v2", "state_st_6k"):
        v = (c4 if m in c4 else p4)[m]
        rows.append(
            f"| {m} | {v['mv']['var_r']:.4f} | {v['mv']['var_mae']:.4f} | {v['zeros']['mean']:.4f} |"
        )
    (FIG / "fig4_pertrake_v11_legend.md").write_text(
        """# Figure 4 | PertRake component analysis

**a**, Four held-out tasks. Component ablations use identical data, evaluation draws and scoring hierarchies. Points give changes in differential-expression error, dose-response error, line specificity and single-cell SWD.

**b**, Distribution error across quintiles of observed perturbation strength. Comparisons to PertRake are paired by condition. The raw-control variants use empirical DMSO expression as the starting distribution.

**c**, Gene mean–variance curves and per-cell exact-zero fractions for 5,562 new-drug conditions. Each of three checkpoints (42, 43, 44) generated 256 cells per condition in each of three draws (71042, 71043, 71044). Each draw contributed its own distribution statistics. These were averaged within checkpoint and then across checkpoints. Mean–variance diagnostics use per-condition log1p(CP10K) moments, the common observed mean >0.01 gene mask, and the original mean-expression bins.

| Model | Variance correlation | Variance MAE | Mean zero fraction |
|---|---:|---:|---:|
"""
        + "\n".join(rows)
        + """

**d**, Stage-0 pathway-masked and dense VAEs evaluated on basal and downstream expression readouts. The degree-matched random-mask analysis is retained in Extended Data.
""",
        encoding="utf-8",
    )
    c6rows = [
        f"| {m} | {v['mae_all_pp']['value']:.2f} | {v['mae_top25_pp']['value']:.2f} | {v['r_delta_s']['value']:.3f} | {v['r_delta_g2m']['value']:.3f} |"
        for m, v in c6.items()
    ]
    (FIG / "fig6_pertrake_bio_v14_legend.md").write_text(
        """# Figure 6 | Biological response and external drug generalization

**a**, Mechanism-of-action retrieval among held-out cell-line responses, including scaffold-disjoint retrieval. **b**, Cell-cycle shifts in 5,762 new-line conditions. For each model and draw, 256 predicted cells were assigned to S or G2/M using the same pool-matched gene-score protocol. Changes relative to DMSO are expressed in percentage points. Errors and correlations were calculated within each run and averaged over the three draws and three checkpoints. Fingerprint-NN uses the same three draws. Confidence intervals resample drug parents with paired bootstrap weights across models and runs.

| Model | Phase MAE, all (pp) | Phase MAE, top quartile (pp) | S shift r | G2/M shift r |
|---|---:|---:|---:|---:|
"""
        + "\n".join(c6rows)
        + """

**c**, Dose-response recovery across Hallmark programs and generalization regimes. **d**, Cross-line ranking of pathway responses. **e**, Accuracy on target-linked Reactome pathways defined from Open Targets annotations. Panels a, c, d and e use predictions from three training checkpoints for the learned comparators. **f**, Independently retrained sci-Plex3 benchmark with nine unseen drugs, three cell lines and four doses (108 conditions); intervals describe condition-level resampling and training-seed dispersion.
""",
        encoding="utf-8",
    )
    c7 = read(DATA / "pertrake_fig6/fig7_seed_cases.json")
    tram = c7["panel_6c"]["cell_cycle_trametinib"]["summary"]
    (FIG / "fig7_pertrake_cases_v5_legend.md").write_text(
        f"""# Figure 7 | MAPK and cell-cycle case studies in six unseen cell lines

**a**, Response heterogeneity across mapped drugs, with BI-3406 as a case study. **b**, Palbociclib RB–E2F expression and single-cell phase shifts under Palbociclib and Ixazomib citrate. **c**, Trametinib MAPK response genes and phase redistribution. Panels b and c reuse the exact condition-level cell-cycle predictions of Fig. 6b. Within each run, plates are averaged within cell line, drug and dose. Coordinates average the resulting shifts across three evaluation draws and three training seeds. Correlation and MAE annotations summarize the within-run metrics with the same equal weights. For Trametinib, the 5 µM ΔG1 Pearson correlation was {tram['r_dg1_5uM_pr']:.3f} and the ΔG1 MAE was {tram['mae_dg1_5uM_pr']:.2f} pp. **d**, Three drug responses across MAPK, RB–E2F and UPR programs, evaluated at three fixed doses. Per-run phase estimates for each case are in the [per-run case table](supplementary/fig7_cases_by_seed.csv).
""",
        encoding="utf-8",
    )

    from stage_figure_sources import stage

    stage(["2", "3", "4", "6", "7"])
    update_ledger("comparison")


def mechanism(fetch):
    for f in ("fig5_3x3_plotdata.json", "fig5_3x3_probe.json", "fig5e_three_drugs.json"):
        fetch(f, DATA / "pertrake_new_figs")
    for f in ("fig5_mechanism_by_seed.csv", "fig5e_model_comparison.csv", "fig5e_model_draws.csv"):
        fetch(f, SUPP)
    build("build_fig5_raking_v5_pptx.py")
    build("build_fig5e_supplement.py")
    a = read(DATA / "pertrake_new_figs/fig5_3x3_plotdata.json")["check12_dispersion_audit"]
    (FIG / "fig5_pertrake_raking_v6_legend.md").write_text(
        f"""# Figure 5 | Raking geometry and cell-to-cell responses

**a**, Marginal error during pre-Poisson IPF and end-to-end single-cell SWD as the iteration count changes. **b**, Observed and predicted dispersion shifts across 50 Hallmarks in the strongest response quintile, plus correlations across the top 200 DEGs per condition. Across checkpoints and draws the Hallmark correlation was {a['hallmark_q5_50_indep_dmso_r']:.3f}; after quadratic adjustment for mean–variance coupling it was {a['hallmark_q5_50_partial_quad_r']:.3f}. **c**, Basal G2M score and response coupling by mechanism family. Whiskers represent parent-cluster bootstrap intervals on seed-averaged condition estimates. **d**, Raking KL and the observed novel-cell fraction for 381 conditions, including HDAC inhibitor dose trajectories. Quantitative panels summarize three training seeds, each evaluated with three draws. The real-data novelty reference and the 381-condition panel are fixed across runs.

**e**, Shared UMAP of H4 at 5 µM for Trametinib and Ixazomib citrate (plate 12) and Palbociclib (plate 3). Each column uses the same matched DMSO cells in both rows. The top row overlays observed perturbed cells; the bottom row overlays PertRake cells from checkpoint 42, draw 71042. Each overlay group has 156 cells. UMAP is fitted on separate real reference cells in official DMSO-PCA space. Supplementary scores use centered SWD and the error in novel-cell fraction in 64 dimensions for the same three conditions, averaging three evaluation draws within each learned checkpoint. The table gives the mean and sample SD over three checkpoints and the [supplementary comparison table](supplementary/fig5e_model_comparison.html) shows the corresponding overlays and links to every draw. chemCPA and PerturbNet–Morgan have no unseen-line predictions under the locked protocol.
""",
        encoding="utf-8",
    )

    from stage_figure_sources import stage

    stage(["5"])
    update_ledger("mechanism")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["compare", "mechanism"])
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()

    def stage_file(name, destination):
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.results / name, destination / name)

    (compare if args.stage == "compare" else mechanism)(stage_file)
