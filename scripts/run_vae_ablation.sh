#!/usr/bin/env bash
# Portable VAE training helper for PertRake (default: 7.40M sparse PertRake VAE;
# pass --dense for the parameter-matched 7.39M dense ablation, or use legacy
# celldrifting.vae.train_vae --arm <name> for historical stage-0 archive arms).
#
# Usage:
#   CELLDRIFTING_ROOT=/path/to/workspace PYTHON=python \
#     bash scripts/run_vae_ablation.sh --seed 42 [--dense]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${CELLDRIFTING_ROOT:-${REPO_ROOT}}"
PY="${PYTHON:-python}"

export CELLDRIFTING_ROOT="${ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

"${PY}" -u "${REPO_ROOT}/scripts/train_pertrake_vae.py" --root "${ROOT}" "$@"
