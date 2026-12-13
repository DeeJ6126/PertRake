#!/usr/bin/env bash
# Download Full Tahoe-100M expression shards from a pinned immutable Hugging Face commit.
# Usage: CELLDRIFTING_ROOT=/path/to/data bash scripts/download_tahoe_full.sh [first_shard] [last_shard]
set -euo pipefail

ROOT="${CELLDRIFTING_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REVISION="${TAHOE_REVISION:-2dc57900b7981cfcf5e211527169a0b006546a95}"
if [[ ! "${REVISION}" =~ ^[0-9a-fA-F]{40}$ ]]; then
    echo "TAHOE_REVISION must be a 40-character immutable commit SHA, got: ${REVISION}" >&2
    exit 1
fi

DEST="${ROOT}/RawData/Tahoe/full_expression"
META_DEST="${ROOT}/RawData/Tahoe/metadata"
FIRST="${1:-0}"
LAST="${2:-3387}"
mkdir -p "${DEST}" "${META_DEST}"

OBS_META="${META_DEST}/obs_metadata.parquet"
if [ ! -s "${OBS_META}" ]; then
    meta_url="https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/${REVISION}/metadata/obs_metadata.parquet"
    curl -L --fail --retry 5 --retry-delay 5 -o "${OBS_META}.partial.$$" "${meta_url}"
    mv "${OBS_META}.partial.$$" "${OBS_META}"
fi

REV_FILE="${DEST}/.tahoe_revision"
if [ -f "${REV_FILE}" ]; then
    EXISTING_REV="$(tr -d '\r\n' < "${REV_FILE}")"
    if [ "${EXISTING_REV}" != "${REVISION}" ]; then
        echo "Refusing to mix revisions: ${DEST} has ${EXISTING_REV}, requested ${REVISION}" >&2
        exit 1
    fi
else
    shopt -s nullglob
    EXISTING_SHARDS=("${DEST}"/train-*.parquet)
    shopt -u nullglob
    if [ "${#EXISTING_SHARDS[@]}" -gt 0 ]; then
        echo "Refusing to stamp ${REV_FILE}: ${DEST} already contains ${#EXISTING_SHARDS[@]} unmarked shard(s) of unknown provenance. Use a clean directory or record their verified commit SHA in ${REV_FILE} first." >&2
        exit 1
    fi
    printf '%s\n' "${REVISION}" > "${REV_FILE}"
fi

for i in $(seq -f "%05g" "${FIRST}" "${LAST}"); do
    file="train-${i}-of-03388.parquet"
    target="${DEST}/${file}"
    if [ -s "${target}" ]; then
        continue
    fi
    url="https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/${REVISION}/data/${file}"
    curl -L --fail --retry 5 --retry-delay 5 -o "${target}.partial.$$" "${url}"
    mv "${target}.partial.$$" "${target}"
done
