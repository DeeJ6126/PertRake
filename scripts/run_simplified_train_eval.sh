#!/usr/bin/env bash
# Train and evaluate the final PertRake population anchor + Poisson-IPF readout:
#   PertRake Control-Only VAE (7.40M) + Basal-Gated Population Anchor (14.96M train / 13.35M infer) + [4, 4] Poisson-IPF
#
# Usage:
#   export CELLDRIFTING_ROOT=/path/to/tahoe_workspace
#   bash scripts/run_simplified_train_eval.sh \
#     --split validation \
#     --seed 42 \
#     --out-dir "${CELLDRIFTING_ROOT}/Runs/pertrake_anchor/seed42"
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${CELLDRIFTING_ROOT:-${REPO_ROOT}}"
PY="${PYTHON:-python}"
SPLIT="validation"
SEED="42"
DEVICE="cuda"
OUT_DIR=""
RAW_OUT=""
TRAIN_ONLY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --split) SPLIT="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --raw-out) RAW_OUT="$2"; shift 2 ;;
        --train-only) TRAIN_ONLY=1; shift ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

OUT_DIR="${OUT_DIR:-${ROOT}/Runs/pertrake_anchor/seed${SEED}}"
RAW_OUT="${RAW_OUT:-${OUT_DIR}/official_${SPLIT}_v2_poisson_ipf_raw.parquet}"
export CELLDRIFTING_ROOT="${ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

"${PY}" -u -m celldrifting.model.train_pop \
    --root "${ROOT}" \
    --model-type route_a \
    --views ecfp4_count \
    --normalize-drug-views \
    --drug-only-rank 64 \
    --interaction-dropout 0.35 \
    --basal-gating \
    --drug-weight-decay 0.10 \
    --drug-mixup-prob 0.15 \
    --cell-mixup-prob 0.10 \
    --lambda-drug-pds 0.25 \
    --lambda-log1p-l1 2.0 \
    --lambda-dose-delta 1.5 \
    --deg-weight-scale 6.0 \
    --ema-decay 0.995 \
    --epochs 45 \
    --require-val \
    --seed "${SEED}" \
    --device "${DEVICE}" \
    --out-dir "${OUT_DIR}"

if [[ "$TRAIN_ONLY" == 1 ]]; then exit 0; fi
"${PY}" -u -m celldrifting.model.infer \
    --root "${ROOT}" \
    --split "${SPLIT}" \
    --pop-ckpt "${OUT_DIR}/best.pt" \
    --readout-mode poisson_ipf \
    --device "${DEVICE}" \
    --out "${OUT_DIR}/official_${SPLIT}_v2_poisson_ipf.json" \
    --raw-out "${RAW_OUT}"
