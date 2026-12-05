# Reproducing the matched-seed figure analyses

Two entry points serve different inputs. The Windows renderer takes small figure source tables. The Linux analysis takes the locked Tahoe workspace, fitted checkpoints, and the fixed inputs listed below. Training, evaluation and UMAP seeds have distinct roles.

## 1. Render the released tables

Use Windows, desktop Microsoft PowerPoint, Python 3.13 and the packages in `render-windows.txt`. Execute from the repository root:

```powershell
python -m pip install -r figures/reproduction/render-windows.txt
python figures/scripts/render_seed_figures.py 2 3
```

Once the corresponding revised tables are present under `figures/source_data`, the same command accepts `4 6 7` and `5`. It writes editable PPTX and PNG files to `figures/`. Fig. 5 also writes a standalone supplementary HTML table using the released per-model CSV. To render separately recomputed inputs, pass `--data PATH` with the same subdirectory layout. PowerPoint and installed fonts determine final text metrics.

## 2. Set up the evaluation workspace

The recorded PyTorch environment used Linux, Python 3.12.15, PyTorch 2.7.0, CUDA 12.6 and NVIDIA A800 80 GB. CellFlow used a distinct Python 3.11.16 environment with JAX/JAXlib 0.6.2, Flax 0.10.7, Diffrax 0.7.0 and the upstream revision in `upstream-revisions.tsv`. The two Linux freeze files capture installed distribution versions. Install the matching CUDA-enabled packages for the evaluation machine and install this repository in each environment. The STATE source snapshot was matched to the upstream revision by all 80 Python files under `src/state`.

Set the following before running a scoring job. These paths are examples:

```bash
export CELLDRIFTING_ROOT=/data/tahoe-benchmark
export PERTRAKE_CHECKPOINT_ROOT=/data/tahoe-checkpoints
export PERTRAKE_RESULTS=/data/results/seed-revision
export PERTRAKE_FIGURES_DIR="$PWD/figures"
export PYTHON=/opt/envs/pertrake/bin/python
export CELLFLOW_PYTHON=/opt/envs/cellflow/bin/python
export CUDA_VISIBLE_DEVICES=0
"$PYTHON" -m pip install --no-deps -e .
"$CELLFLOW_PYTHON" -m pip install --no-deps -e .
```

The data and checkpoint roots may be the same directory. Under the data root, place each PyTorch comparator's upstream checkout at the relative path in `upstream-revisions.tsv`. Install CellFlow at the pinned revision in its JAX environment. For the actual evaluation inputs, see `input-manifest.tsv`. The fixed references distributed under `source_data/reference/` include the phase scoring protocol, real phase table, distribution targets and fixed mechanism cohort. Hallmark analysis uses the MSigDB human 2024.1 Hallmark GMT in gene-symbol format.

## 3. Run the comparison panels

```bash
B=figures/scripts/reproduce_seed_suite.sh
bash "$B" fig3c
for model in prnet chemcpa perturbnet state_st_6k pertrake pertrake_smooth_ipf pertrake_no_post_ipf cellflow; do
  for seed in 42 43 44; do bash "$B" singlecell "$model" "$seed"; done
done
bash "$B" singlecell fingerprint_nn 42
bash "$B" aggregate
```

Jobs for distinct checkpoints or draws can run independently on separate GPUs. For example, `"$PYTHON" figures/scripts/seed_revision_singlecell.py chemcpa 42 4c --eval-seed 71044` computes one Fig. 4c draw. For Fig. 5, assign distinct pairs with `"$PYTHON" figures/scripts/seed_revision_fig5.py --train-seed 42 --eval-seed 71044`. Each completed checkpoint/draw/panel is stored separately. The worker resumes from those files. Use a new results directory when changing the data or parameters. The aggregator produces the Fig. 4c and Fig. 6b summaries, the Fig. 7 case summary, and a CSV retaining all seed-level case values. The Fig. 3c output is `fig3c_v4_4tasks_summary.json`; place it under the rendering input directory's `pertrake_fig3/` when using `--data`.

On the Windows rendering machine make the results directory available locally, then run:

```powershell
python figures/scripts/seed_publication.py compare --results D:/results/seed-revision
```

This stages the summaries, builds Figs. 4, 6 and 7, writes their legends and publishes their compact source tables. Files with older figure numbers in their script names are the historical builder names; outputs follow the current figure numbering.

## 4. Run the Fig. 5 mechanism and H4 case panels

```bash
bash figures/scripts/reproduce_seed_suite.sh mechanism
```

```powershell
python figures/scripts/seed_publication.py mechanism --results D:/results/seed-revision
```

### Statistical units and reduction order

| Panel | Unit | Reduction |
|---|---|---|
| 2 | One fitted model in one held-out task | Official scorer averages each raw metric over evaluation draws 71042, 71043 and 71044, converts to task score, then averages over checkpoints 42, 43 and 44. STATE-ST 96k is a separate seed-42 sensitivity result. |
| 3c | One condition, one checkpoint | Average the three gene-expression pseudobulks in CP10K. Compute the log1p delta relative to matched DMSO, then gene-wise Pearson. Average the three checkpoint correlations before calculating condition medians and quartiles. Residual Pearson uses frozen training line/dose centers. |
| 4c | One distribution of 256 generated cells per condition and draw | Measure within-condition gene moments and per-cell zero fractions. Form each run's curve and diagnostics before averaging draws and then checkpoints. Held-out new-drug set, 5,562 conditions. |
| 6b | One drug-treated condition relative to its matched DMSO | Compute S/G2M phase shifts. Calculate phase MAE and Pearson per run. Use the same parent-cluster bootstrap draw across models and seeds for each paired estimate. Held-out new-line set, 5,762 conditions. |
| 7b/c | Line × drug × dose | Reuse Fig. 6b's per-condition exports. Within run, average duplicate plates. Average coordinates across runs. Calculate MAE and correlation within run before averaging the metrics. |
| 5a–d | The same 381 conditions for each run | Repeat the raking probe and dispersion analysis for all nine checkpoint/draw pairs. Keep per-run quantitative estimates and the training-only seed variation distinct from parent-cluster intervals. |
| 5e | Three fixed H4 conditions at 5 µM | One UMAP fit on disjoint real reference cells in the frozen PCA space. Transform held-out real and generated cells in the same coordinates. Overlay checkpoint 42/draw 71042. Report quantitative supplementary comparisons in PCA64 using all nine runs for learned models. |

The 5e columns are Trametinib (condition 10048, plate 12, DMSO pool 3), Palbociclib (10315, plate 3, pool 7) and Ixazomib citrate (10023, plate 12, pool 3). Both rows of a column use identical DMSO coordinates. Ixazomib has 312 measured H4 cells on plate 12, setting the common group size to 156: 156 real cells fit the reference embedding and a disjoint 156 are displayed. Generated groups are sampled to that same size. Fixed controls have no training-seed SD. chemCPA and PerturbNet–Morgan are evaluated on tasks with a known cell line.

### Numerical provenance

The independent GitHub checkout at `fe9e2f5d6d9a530bb3ca50ba2fe69f6ab41a13eb` reproduced the editable Fig. 2 and Fig. 3 panels in Windows PowerPoint. On the evaluation server, the same checkout recomputed the Fig. 3c all-gene and residual correlations from the frozen pseudobulk inputs. All 208 reported means, medians and quartiles matched the working results (maximum absolute difference 0).

Panels 4c and 6b call PyTorch predictors in blocks of 8 conditions and CellFlow in blocks of 4, with identical block sizes across training and evaluation seeds for each method. The earlier PRnet single-checkpoint cell-cycle export used blocks of 32. PRnet’s Gaussian sampler uses a batch offset when assigning noise, so changing that block size changes individual sampled cells. The official benchmark scores keep their original sampling configuration.

The historical STATE-ST 6k pseudobulk cache for Fig. 3c, training seed 42 on the new-line task, used BF16 autocast across all three evaluation draws. The later STATE-ST caches and the Fig. 4c/6b native single-cell reruns use FP32. The Fig. 3c estimator and seed weights are shared by all learned models.

### Release inputs

Compact figure data redraw the panels. Recomputing from checkpoints additionally requires the full-data handoff in `input-manifest.tsv`, including the raw Tahoe shards read by Fig. 5 and the split-specific preprocessed arrays. Put the heavy bundle and checkpoints in a versioned data release before public submission, and add its accession here. The upstream source revisions, preprocessing split and checkpoint paths are preserved separately from GPU choice and SSH access.
