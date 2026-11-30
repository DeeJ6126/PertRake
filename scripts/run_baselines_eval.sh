#!/usr/bin/env bash
# Evaluate all baseline comparators on validation or locked test split.
# Usage:
#   CELLDRIFTING_ROOT=/path/to/data bash scripts/run_baselines_eval.sh --split validation
#   CELLDRIFTING_ROOT=/path/to/data bash scripts/run_baselines_eval.sh --split test_locked
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${CELLDRIFTING_ROOT:-${REPO_ROOT}}"
PY="${PYTHON:-python}"
SPLIT="validation"
BASE_DIR="${ROOT}/Runs/Baselines_v2"
DEVICE="cuda"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --split) SPLIT="$2"; shift 2 ;;
        --base-dir) BASE_DIR="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

export CELLDRIFTING_ROOT="${ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

SUFFIX="val"
if [ "${SPLIT}" = "test_locked" ]; then
    SUFFIX="test"
fi

REF_DIR="${ROOT}/ProcessedData/tahoe_full_gen/eval_reference/${SPLIT}"
if [ ! -f "${REF_DIR}/reference.complete.json" ]; then
    "${PY}" -u -m celldrifting.evaluation.build_reference --root "${ROOT}" --split "${SPLIT}" --workers 8
fi

if [ ! -f "${REF_DIR}/baseline_selfcheck_v2.json" ]; then
    "${PY}" -u -c "import sys; from pathlib import Path; from celldrifting.evaluation.evaluate import evaluate_predictions; from celldrifting import write_json; ref=Path(sys.argv[1]); rep=evaluate_predictions(ref, score_baselines=True); write_json(ref/'baseline_selfcheck_v2.json', rep)" "${REF_DIR}"
fi

if [ "${SPLIT}" = "test_locked" ]; then
    "${PY}" -u -c "import sys; from celldrifting.baselines.data_stream import ensure_dmso_test_csr_cache; ensure_dmso_test_csr_cache(sys.argv[1])" "${ROOT}"
fi

"${PY}" -u -m celldrifting.baselines.prnet_runner eval \
    --root "${ROOT}" --split "${SPLIT}" --device "${DEVICE}" \
    --ckpt "${BASE_DIR}/prnet_full/best.pt" \
    --out-native "${BASE_DIR}/prnet_full/official_${SUFFIX}_v2_native.json" \
    --out-poisson "${BASE_DIR}/prnet_full/official_${SUFFIX}_v2_poisson_sens.json"

"${PY}" -u -m celldrifting.baselines.chemcpa_runner eval \
    --root "${ROOT}" --split "${SPLIT}" --device "${DEVICE}" \
    --ckpt "${BASE_DIR}/chemcpa_v2_full/best.pt" \
    --out-native "${BASE_DIR}/chemcpa_v2_full/official_${SUFFIX}_v2_native.json" \
    --out-poisson "${BASE_DIR}/chemcpa_v2_full/official_${SUFFIX}_v2_poisson_sens.json"

"${PY}" -u -m celldrifting.baselines.fingerprint_nn_runner eval \
    --root "${ROOT}" --split "${SPLIT}" --preset B_1nn_log1p \
    --out-native "${BASE_DIR}/fingerprint_nn_full/official_${SUFFIX}_v2_native.json"

"${PY}" -u -m celldrifting.baselines.perturbnet_runner eval \
    --root "${ROOT}" --split "${SPLIT}" --device "${DEVICE}" \
    --ckpt "${BASE_DIR}/perturbnet_full/best.pt" \
    --out-native "${BASE_DIR}/perturbnet_full/official_${SUFFIX}_v2_native.json" \
    --out-poisson "${BASE_DIR}/perturbnet_full/official_${SUFFIX}_v2_poisson.json" \
    --out-global-dmso-lib "${BASE_DIR}/perturbnet_full/official_${SUFFIX}_v2_global_dmso_lib.json"

"${PY}" -u -m celldrifting.baselines.state_st_runner eval \
    --root "${ROOT}" --split "${SPLIT}" --device "${DEVICE}" --no-bf16 \
    --ckpt "${BASE_DIR}/state_st_full_6k/best.pt" \
    --out-native "${BASE_DIR}/state_st_full_6k/official_${SUFFIX}_v2_native.json" \
    --out-poisson "${BASE_DIR}/state_st_full_6k/official_${SUFFIX}_v2_poisson.json"

"${PY}" -u -m celldrifting.baselines.state_st_runner eval \
    --root "${ROOT}" --split "${SPLIT}" --device "${DEVICE}" --no-bf16 \
    --ckpt "${BASE_DIR}/state_st_full/best.pt" \
    --out-native "${BASE_DIR}/state_st_full/official_${SUFFIX}_v2_native.json" \
    --out-poisson "${BASE_DIR}/state_st_full/official_${SUFFIX}_v2_poisson.json"
