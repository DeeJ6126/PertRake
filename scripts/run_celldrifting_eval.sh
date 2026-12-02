#!/usr/bin/env bash
# Evaluate the frozen simplified architecture (or optional ablated --drifting-ckpt)
# on validation or locked test split under Protocol v2-2a.
#
# Simplified default usage (NO --drifting-ckpt required; defaults to poisson_ipf):
#   export CELLDRIFTING_ROOT=/path/to/data
#   bash scripts/run_celldrifting_eval.sh \
#     --split validation \
#     --pop-ckpt "${CELLDRIFTING_ROOT}/Runs/Simplified_ECFP4_Opt0/seed42/best.pt" \
#     --out "${CELLDRIFTING_ROOT}/Runs/Simplified_ECFP4_Opt0/seed42/official_val_v2_poisson_ipf.json"
#
# Ablated v1 Drifting usage (Fig. 4 reproducibility only):
#   export CELLDRIFTING_ROOT=/path/to/data
#   bash scripts/run_celldrifting_eval.sh \
#     --split validation \
#     --pop-ckpt "${CELLDRIFTING_ROOT}/Runs/CellDrifting_RouteC/pop_C3_a_plus_basal/best.pt" \
#     --drifting-ckpt "${CELLDRIFTING_ROOT}/Runs/CellDrifting_RouteC/drifting_C_swd_transport/best.pt" \
#     --readout-mode poisson_ipf \
#     --out "${CELLDRIFTING_ROOT}/Runs/CellDrifting_RouteC/official_val_v2_single_full.json"
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${CELLDRIFTING_ROOT:-${REPO_ROOT}}"
PY="${PYTHON:-python}"
export CELLDRIFTING_ROOT="${ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

"${PY}" -u -m celldrifting.model.infer --root "${ROOT}" "$@"
