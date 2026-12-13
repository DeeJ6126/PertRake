#!/usr/bin/env bash
# Evaluate all PyTorch and deterministic baseline comparators on validation or locked test split
# across training seeds (42, 43, 44) and emit --raw-out Parquets for cluster bootstrap.
# Usage:
#   CELLDRIFTING_ROOT=/path/to/data bash scripts/run_baselines_eval.sh --split validation
#   CELLDRIFTING_ROOT=/path/to/data bash scripts/run_baselines_eval.sh --split test_locked
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${CELLDRIFTING_ROOT:-${REPO_ROOT}}"
PY="${PYTHON:-python}"
SPLIT="validation"
BASE_DIR="${ROOT}/Runs/Baselines_3seed"
RAW_DIR="${ROOT}/Runs/benchmark_raw_parquets"
SEEDS="42 43 44"
DEVICE="cuda"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --split) SPLIT="$2"; shift 2 ;;
        --base-dir) BASE_DIR="$2"; shift 2 ;;
        --raw-dir) RAW_DIR="$2"; shift 2 ;;
        --seeds) SEEDS="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

export CELLDRIFTING_ROOT="${ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${RAW_DIR}"

SUFFIX="val"
if [ "${SPLIT}" = "test_locked" ]; then
    SUFFIX="test"
fi

REF_DIR="${ROOT}/ProcessedData/tahoe_full_gen/eval_reference/${SPLIT}"
if [ ! -f "${REF_DIR}/reference.complete.json" ]; then
    "${PY}" -u -m celldrifting.evaluation.build_reference --root "${ROOT}" --split "${SPLIT}" --workers 8
fi

"${PY}" -u -m celldrifting.evaluation.evaluate \
    --reference-dir "${REF_DIR}" \
    --score-baselines \
    --out "${REF_DIR}/baseline_selfcheck_v2.json" \
    --raw-out "${RAW_DIR}/protocol_baseline_raw.parquet"

if [ "${SPLIT}" = "test_locked" ]; then
    "${PY}" -u -c "import sys; from celldrifting.baselines.data_stream import ensure_dmso_test_csr_cache; ensure_dmso_test_csr_cache(sys.argv[1])" "${ROOT}"
fi

"${PY}" -u -m celldrifting.baselines.fingerprint_nn_runner eval \
    --root "${ROOT}" --split "${SPLIT}" --preset B_1nn_log1p \
    --out-native "${BASE_DIR}/fingerprint_nn/official_${SUFFIX}_v2_native.json" \
    --raw-out "${RAW_DIR}/fingerprint_nn_raw.parquet"

for SEED in ${SEEDS}; do
    "${PY}" -u -m celldrifting.baselines.prnet_runner eval \
        --root "${ROOT}" --split "${SPLIT}" --device "${DEVICE}" \
        --ckpt "${BASE_DIR}/prnet_s${SEED}/best.pt" \
        --out-native "${BASE_DIR}/prnet_s${SEED}/official_${SUFFIX}_v2_native.json" \
        --raw-out "${RAW_DIR}/prnet_s${SEED}_raw.parquet"

    "${PY}" -u -m celldrifting.baselines.chemcpa_runner eval \
        --root "${ROOT}" --split "${SPLIT}" --device "${DEVICE}" \
        --ckpt "${BASE_DIR}/chemcpa_s${SEED}/best.pt" \
        --out-native "${BASE_DIR}/chemcpa_s${SEED}/official_${SUFFIX}_v2_native.json" \
        --raw-out "${RAW_DIR}/chemcpa_v2_s${SEED}_raw.parquet"

    "${PY}" -u -m celldrifting.baselines.perturbnet_runner eval \
        --root "${ROOT}" --split "${SPLIT}" --device "${DEVICE}" \
        --ckpt "${BASE_DIR}/perturbnet_s${SEED}/best.pt" \
        --out-native "${BASE_DIR}/perturbnet_s${SEED}/official_${SUFFIX}_v2_native.json" \
        --raw-out "${RAW_DIR}/perturbnet_morgan_s${SEED}_raw.parquet"

    "${PY}" -u -m celldrifting.baselines.state_st_runner eval \
        --root "${ROOT}" --split "${SPLIT}" --device "${DEVICE}" --no-bf16 \
        --ckpt "${BASE_DIR}/state_st_6k_s${SEED}/best.pt" \
        --out-native "${BASE_DIR}/state_st_6k_s${SEED}/official_${SUFFIX}_v2_native.json" \
        --raw-out "${RAW_DIR}/state_st_6k_s${SEED}_raw.parquet"
done

if [ -f "${BASE_DIR}/state_st_96k_s42/best.pt" ]; then
    "${PY}" -u -m celldrifting.baselines.state_st_runner eval \
        --root "${ROOT}" --split "${SPLIT}" --device "${DEVICE}" --no-bf16 \
        --ckpt "${BASE_DIR}/state_st_96k_s42/best.pt" \
        --out-native "${BASE_DIR}/state_st_96k_s42/official_${SUFFIX}_v2_native.json"
fi
