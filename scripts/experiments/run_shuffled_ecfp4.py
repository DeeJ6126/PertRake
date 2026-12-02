"""Train and evaluate Shuffled ECFP4-count Option 0 (dmso-shape-only, poisson_ipf) on test_locked.

Loads the fixed 376-drug bijective permutation ONCE at startup, validates strict integer
bijection against the frozen drug axis, binds checkpoint provenance via shuffle_meta.json,
and applies the exact same permutation to both training and test_locked evaluation in the
same process.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("CELLDRIFTING_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))

PERM_PATH = ROOT / "Runs/Fig4_ablation/shuffled_perm_376.npy"
OUT_BASE = ROOT / "Runs/Final_ECFP4_Opt0"


def load_verified_permutation(path: Path):
    """Load permutation once and assert it is a strict 1D integer bijection of 0..N-1."""
    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    perm = np.load(path)
    if perm.ndim != 1 or perm.dtype.kind not in ("i", "u"):
        raise ValueError(f"Expected 1D integer permutation array, got shape={perm.shape} dtype={perm.dtype}")
    perm = perm.astype(np.int64, copy=False)
    n = len(perm)
    if not np.array_equal(np.sort(perm), np.arange(n, dtype=np.int64)):
        raise ValueError(f"Permutation at {path} is not a strict bijection of 0..{n - 1}")
    return perm, sha256


def install_shuffled_patch(pop_head_mod, perm_np: np.ndarray):
    orig_init = pop_head_mod._PopulationInputs.__init__

    def wrapped_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if len(perm_np) != len(self.lookup):
            raise ValueError(f"Permutation length {len(perm_np)} != frozen drug axis {len(self.lookup)}")
        perm_t = torch.as_tensor(perm_np, dtype=torch.long, device=self.device)
        self.views = {k: v[perm_t] for k, v in self.views.items()}

    pop_head_mod._PopulationInputs.__init__ = wrapped_init


def main():
    from training.tahoe_full_gen.celldee import infer_celldee, pop_head, train_pop

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()

    val_complete = ROOT / "ProcessedData/tahoe_full_gen/eval_reference/validation/reference.complete.json"
    if not val_complete.is_file():
        raise FileNotFoundError(f"Missing validation reference required for best.pt selection: {val_complete}")

    perm_np, perm_sha256 = load_verified_permutation(PERM_PATH)
    install_shuffled_patch(pop_head, perm_np)

    out_dir = OUT_BASE / f"pop_shuffled_ecfp4_s{args.seed}"
    meta_path = out_dir / "shuffle_meta.json"
    out_json = OUT_BASE / f"test_ko_shuffled_ecfp4_s{args.seed}.json"
    expected_meta = {
        "seed": args.seed,
        "views": ["ecfp4_count"],
        "model_type": "route_a",
        "perm_path": str(PERM_PATH),
        "perm_sha256": perm_sha256,
        "n_drugs": int(len(perm_np)),
    }

    can_reuse = False
    if (out_dir / "best.pt").is_file() and meta_path.is_file():
        saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved_meta == expected_meta:
            can_reuse = True
        else:
            raise RuntimeError(f"Existing checkpoint metadata mismatch in {meta_path}: {saved_meta} != {expected_meta}")
    elif (out_dir / "best.pt").is_file():
        raise RuntimeError(f"Existing {out_dir / 'best.pt'} lacks {meta_path}; refusing to reuse unverified checkpoint.")

    if not can_reuse:
        out_dir.mkdir(parents=True, exist_ok=True)
        train_pop.main([
            "--root", str(ROOT),
            "--out-dir", str(out_dir),
            "--views", "ecfp4_count",
            "--model-type", "route_a",
            "--normalize-drug-views", "--drug-only-rank", "64", "--interaction-dropout", "0.35",
            "--basal-gating",
            "--drug-weight-decay", "0.10",
            "--drug-mixup-prob", "0.15", "--cell-mixup-prob", "0.10",
            "--lambda-drug-pds", "0.25",
            "--lambda-log1p-l1", "2.0", "--lambda-dose-delta", "1.5",
            "--deg-weight-scale", "6.0", "--ema-decay", "0.995", "--epochs", "45",
            "--seed", str(args.seed),
        ])
        meta_path.write_text(json.dumps(expected_meta, indent=2) + "\n", encoding="utf-8")

    if not out_json.is_file():
        infer_celldee.main([
            "--root", str(ROOT),
            "--split", "test_locked",
            "--pop-ckpt", str(out_dir / "best.pt"),
            "--dmso-shape-only",
            "--readout-mode", "poisson_ipf",
            "--batch-size", "32",
            "--out", str(out_json),
        ])


if __name__ == "__main__":
    main()
