#!/usr/bin/env bash
# Evaluate CellDrifting (single model or ensemble) on validation or locked test split.
# Usage:
#   CELLDRIFTING_ROOT=/path/to/data bash scripts/run_celldrifting_eval.sh \
#     --split validation \
#     --pop-ckpt Runs/CellDrifting_RouteC/pop_C1_unified/best.pt \
#     --drifting-ckpt Runs/CellDrifting_RouteC/drifting_C_swd_transport/best.pt \
#     --out Runs/CellDrifting_RouteC/official_val_v2_single_full.json
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${CELLDRIFTING_ROOT:-${REPO_ROOT}}"
PY="${PYTHON:-python}"
export CELLDRIFTING_ROOT="${ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

"${PY}" -u -m celldrifting.model.infer --root "${ROOT}" "$@"
