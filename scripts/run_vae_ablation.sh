#!/usr/bin/env bash
# Portable VAE training & scoring helper for CellDrifting.
# Usage: CELLDRIFTING_ROOT=/path/to/data PYTHON=python bash scripts/run_vae_ablation.sh <arm> [--test]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${CELLDRIFTING_ROOT:-${REPO_ROOT}}"
PY="${PYTHON:-python}"
ARM="${1:-Dense2048_D512}"
shift || true

export CELLDRIFTING_ROOT="${ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

"${PY}" -u -m celldrifting.vae.train_vae --arm "${ARM}"
"${PY}" -u -m celldrifting.vae.score_vae --arm "${ARM}" "$@"
