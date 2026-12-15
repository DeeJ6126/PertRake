"""Quickstart CLI for PertRake standalone inference from Hugging Face or a local bundle.

Examples:
  # Run the built-in held-out H4 + Trametinib 5 uM demo from Hugging Face:
  python scripts/predict_perturbation.py --model-dir DeeJ6126/PertRake --demo

  # Predict on a custom DMSO CSR .npz file and SMILES string:
  python scripts/predict_perturbation.py \
      --model-dir DeeJ6126/PertRake \
      --dmso-npz path/to/dmso_14k.npz \
      --smiles "CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC=CC(=C4)NC(=O)C)C5CC5" \
      --dose 5.0 --out pred_cells_cp10k.npy
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from celldrifting.model.standalone import PertRakePipeline, load_example_h4_dmso


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True, help="Local PertRake release directory or Hugging Face repo ID")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42], help="Anchor seed(s) to load (subset of 42 43 44)")
    ap.add_argument("--device", default=None, help="Device ('cuda' or 'cpu'; defaults to CUDA if available)")
    ap.add_argument("--demo", action="store_true", help="Run built-in H4 + Trametinib/Palbociclib/Ixazomib demo")
    ap.add_argument("--drug-name", default="Trametinib", help="Demo drug name (with --demo)")
    ap.add_argument("--dmso-npz", type=Path, help="CSR .npz file with data, indices, indptr, shape[, library_sizes]")
    ap.add_argument("--smiles", type=str, help="Compound SMILES string (required without --demo)")
    ap.add_argument("--dose", type=float, default=5.0, choices=(0.05, 0.5, 5.0), help="Concentration in uM")
    ap.add_argument("--n-cells", type=int, default=256, help="Number of single cells to generate")
    ap.add_argument("--seed", type=int, default=71042, help="Sampling random seed")
    ap.add_argument("--out", type=Path, help="Optional output .npy path for predicted (n_cells, 14000) CP10K matrix")
    args = ap.parse_args(argv)

    pipe = PertRakePipeline.from_pretrained(args.model_dir, seeds=args.seeds, device=args.device)

    if args.demo:
        root = pipe.bundle_dir.parent
        example_npz = root / "examples/sample_dmso_h4_256cells.npz"
        example_drugs = root / "examples/sample_drugs.json"
        if not example_npz.is_file():
            from huggingface_hub import hf_hub_download
            example_npz = Path(hf_hub_download(args.model_dir, "examples/sample_dmso_h4_256cells.npz"))
            example_drugs = Path(hf_hub_download(args.model_dir, "examples/sample_drugs.json"))
        dmso_csr, libs, meta = load_example_h4_dmso(example_npz)
        drugs = json.loads(example_drugs.read_text(encoding="utf-8"))
        if args.drug_name not in drugs:
            raise ValueError(f"Unknown demo drug {args.drug_name!r}; available: {sorted(drugs)}")
        smiles = drugs[args.drug_name]["smiles"]
        print(f"[Demo] Cell line: {meta['cell_line']} ({meta['plate']}), Drug: {args.drug_name}, Dose: {args.dose} uM")
    else:
        if args.dmso_npz is None or not args.smiles:
            ap.error("Provide --dmso-npz and --smiles (or pass --demo)")
        with np.load(args.dmso_npz, allow_pickle=False) as f:
            dmso_csr = sparse.csr_matrix((f["data"], f["indices"], f["indptr"]), shape=tuple(f["shape"].tolist()))
            libs = np.asarray(f["library_sizes"], dtype=np.float32) if "library_sizes" in f else None
        smiles = args.smiles

    res = pipe.predict(
        dmso_csr,
        smiles=smiles,
        dose_uM=args.dose,
        library_sizes=libs,
        n_cells=args.n_cells,
        seed=args.seed,
    )
    cells = res["cells_cp10k"]
    print(
        f"[OK] Generated cells_cp10k={cells.shape} ({cells.dtype}), "
        f"mean_row_sum={cells.sum(axis=1).mean():.2f}, "
        f"mean_L1_err={np.abs(cells.mean(axis=0) - res['target_cp10k']).sum() / 10000.0:.2e}, "
        f"raking_kl={res['raking_kl']:.4f} nats"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out, cells)
        print(f"[OK] Saved predictions to {args.out}")


if __name__ == "__main__":
    main()
