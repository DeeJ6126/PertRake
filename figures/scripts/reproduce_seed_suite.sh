#!/usr/bin/env bash
# Run from a checkout with the locked Tahoe assets and model checkpoints.
set -euo pipefail
scripts="$(cd "$(dirname "$0")" && pwd)"
py="${PYTHON:-python}"
cf="${CELLFLOW_PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

case "${1:-help}" in
  fig3c) "$py" "$scripts/seed_revision_fig3c.py" ;;
  singlecell)
    model="${2:?supply the model and checkpoint seed}"; seed="${3:?supply 42, 43 or 44}"
    case "$model" in
      prnet|state_st_6k) panels=(4c 6b);;
      chemcpa|perturbnet) panels=(4c);;
      cellflow) panels=(6b); py="$cf";;
      pertrake|pertrake_no_post_ipf|pertrake_smooth_ipf) panels=(6b);;
      fingerprint_nn) panels=(6b); if [[ "$seed" != 42 ]]; then echo "Fingerprint-NN has no fitted checkpoint; run once with seed argument 42." >&2; exit 2; fi;;
      *) echo "Unknown model: $model" >&2; exit 2;;
    esac
    "$py" "$scripts/seed_revision_singlecell.py" "$model" "$seed" "${panels[@]}"
    ;;
  aggregate)
    "$py" "$scripts/aggregate_seed_revision.py" 4c
    "$py" "$scripts/aggregate_seed_revision.py" 6b
    "$py" "$scripts/seed_revision_records.py"
    ;;
  mechanism)
    for seed in 42 43 44; do "$py" "$scripts/seed_revision_fig5.py" --train-seed "$seed"; done
    "$py" "$scripts/seed_revision_fig5.py" --combine
    "$py" "$scripts/seed_revision_records.py" --stage mechanism
    for m in pertrake prnet state_st_6k fingerprint_nn; do "$py" "$scripts/seed_revision_fig5e.py" "$m"; done
    "$cf" "$scripts/seed_revision_fig5e.py" cellflow
    "$py" "$scripts/seed_revision_fig5e.py" project
    ;;
  *) echo "Usage: bash reproduce_seed_suite.sh {fig3c|singlecell MODEL SEED|aggregate|mechanism}" >&2; exit 2;;
esac
