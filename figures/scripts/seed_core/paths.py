"""Input roots for a single workspace or a separate frozen-checkpoint workspace."""

import json
import os
from pathlib import Path

CODE = Path(__file__).resolve().parents[3]
LOCAL = Path(__file__).resolve().parents[1] / "seed_paths.local.json"
site = json.loads(LOCAL.read_text()) if LOCAL.is_file() else {}
ROOT = Path(os.environ.get("CELLDRIFTING_ROOT", site.get("data_root", CODE))).expanduser().resolve()
OLD = (
    Path(os.environ.get("PERTRAKE_CHECKPOINT_ROOT", site.get("checkpoint_root", ROOT)))
    .expanduser()
    .resolve()
)
RUN = (
    Path(
        os.environ.get(
            "PERTRAKE_RESULTS", site.get("results", ROOT / "Runs/figure_seed_revision_20261205")
        )
    )
    .expanduser()
    .resolve()
)
GEN = ROOT / "ProcessedData/tahoe_full_gen"
REF = GEN / "eval_reference/test_locked"
CC = ROOT / "Runs/Fig5_pertrake/cellcycle_5b"
BASE = ROOT / "Runs/Baselines_3seed"
TRAIN = (42, 43, 44)
EVAL = (71042, 71043, 71044)

# Small frozen reference tables distributed with the plotting sources.
FIGURES = Path(os.environ.get("PERTRAKE_FIGURES_DIR", CODE / "figures")).resolve()
REFERENCE_BUNDLE = FIGURES / "source_data/reference"


def reference_file(original):
    original = Path(original)
    return original if original.is_file() else REFERENCE_BUNDLE / original.name


def pertrake_anchor_ckpt(seed: int) -> Path:
    """Resolve canonical PertRake population anchor checkpoint per input-manifest.tsv."""
    return OLD / f"Runs/pertrake_anchor/seed{int(seed)}/best.pt"


def baseline_ckpt(model: str, seed: int) -> Path:
    """Resolve canonical baseline checkpoint per input-manifest.tsv."""
    prefixes = {
        "prnet": "prnet",
        "chemcpa": "chemcpa",
        "chemcpa_v2": "chemcpa",
        "perturbnet": "perturbnet",
        "perturbnet_morgan": "perturbnet",
        "state_st_6k": "state_st_6k",
    }
    return BASE / f"{prefixes[model]}_s{int(seed)}/best.pt"
