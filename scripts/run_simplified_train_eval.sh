#!/usr/bin/env bash
# Train and evaluate the frozen simplified architecture (Pure RDKit ECFP4-count Option 0):
#   Pathway-VAE (frozen DMSO prior) + Basal-Gated Population Anchor (ecfp4_count) + Calibrated Poisson-IPF
# Matches the audited pop_C3_fcfp4_only_seed{42,43,44} configuration exactly:
#   route_a, views=ecfp4_count, normalize_drug_views=True, drug_only_rank=64,
#   interaction_dropout=0.35, basal_gating=True (14,958,292 train / 13,347,028 infer active params).
#
# Usage:
#   export CELLDRIFTING_ROOT=/path/to/tahoe_workspace
#   bash scripts/run_simplified_train_eval.sh \
#     --split validation \
#     --seed 42 \
#     --out-dir "${CELLDRIFTING_ROOT}/Runs/Simplified_ECFP4_Opt0/seed42"
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${CELLDRIFTING_ROOT:-${REPO_ROOT}}"
PY="${PYTHON:-python}"
SPLIT="validation"
SEED="42"
DEVICE="cuda"
OUT_DIR=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --split) SPLIT="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

OUT_DIR="${OUT_DIR:-${ROOT}/Runs/Simplified_ECFP4_Opt0/seed${SEED}}"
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

"${PY}" -u -m celldrifting.model.infer \
    --root "${ROOT}" \
    --split "${SPLIT}" \
    --pop-ckpt "${OUT_DIR}/best.pt" \
    --readout-mode poisson_ipf \
    --device "${DEVICE}" \
    --out "${OUT_DIR}/official_${SPLIT}_v2_poisson_ipf.json"
