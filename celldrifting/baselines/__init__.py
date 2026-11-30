"""Zero-hack, predecessor-standard external baseline runners for Full Tahoe-100M."""

from pathlib import Path

BASELINE_UPSTREAM_DIR = Path('baselines/upstream')
BASELINE_RUNS_DIR = Path('Runs/Baselines_v2')
NATIVE_DRUG_FEATURES_FILE = 'baseline_native_drugs.npz'
DMSO_CSR_PREFIX = 'dmso_log1p_csr_tv'
