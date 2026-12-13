#!/usr/bin/env python3
"""Prepare expression matrices, train-only 2,000 HVGs, 64D PCA, and fingerprints for external benchmarks.

Supports all three external datasets evaluated in Fig. 6f:
- ``op3``: extracts train-only 2,000 HVGs into ``counts.npz`` + ``prep_ready.json``
  and fits train-only 64D eigen-PCA into ``pca.npz`` (run after ``prepare_cohort.py op3``).
- ``mixseq``: extracts train-only 2,000 HVGs into ``counts.npz`` + ``prep_ready.json``
  and fits train-only 64D eigen-PCA into ``pca.npz`` excluding drugs absent from
  ``structures.csv`` (run after ``prepare_cohort.py mixseq``).
- ``sciplex3``: builds the full chemCPA-matched sci-Plex3 cohort (A549/K562/MCF7,
  9 OOD unseen drugs, deterministic 90/10 in-distribution split, train-only 2,000 HVGs,
  top-50 DEGs, raw UMI training counts, 2,048-d log1p-count ECFP4 fingerprints, and
  64D train-only PCA) directly from ``SrivatsanTrapnell2020_sciplex3.h5ad``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from celldrifting.data.drug_features import fit_standardize

EXPRESSION_SCALE = 10000.0
SCIPLEX_LINES = ("A549", "K562", "MCF7")
SCIPLEX_OOD_DRUGS = (
    "Quisinostat",
    "Hesperadin",
    "Flavopiridol",
    "Belinostat",
    "Alvespimycin",
    "TAK-901",
    "Dacinostat",
    "Tanespimycin",
    "Givinostat",
)
DEFAULT_SCIPLEX_SMILES = Path(__file__).resolve().with_name("sciplex3_drug_smiles.csv")
DEFAULT_MIXSEQ_STRUCTURES = Path(__file__).resolve().with_name("mixseq_structures.csv")


def fit_train_pca(log_csr: sparse.csr_matrix, out_path: Path, device: torch.device) -> None:
    """Fit 64D train-only eigen-PCA on log1p(CP10K) expression and save pca.npz."""
    n_cells, n_genes = log_csr.shape
    gram = torch.zeros((n_genes, n_genes), device=device, dtype=torch.float64)
    mean = torch.as_tensor(np.asarray(log_csr.astype(np.float64).mean(axis=0)).ravel(), device=device)
    for start in range(0, n_cells, 2048):
        batch = torch.as_tensor(log_csr[start : start + 2048].toarray(), device=device, dtype=torch.float64) - mean
        gram.addmm_(batch.T, batch)
    vals, vecs = np.linalg.eigh((gram / n_cells).cpu().numpy())
    basis = vecs[:, -64:][:, ::-1].copy()
    basis *= np.sign(basis[np.abs(basis).argmax(axis=0), np.arange(64)])
    scale = np.sqrt(vals[-64:][::-1]).clip(1e-6)
    directions = np.random.default_rng(42).normal(size=(128, 50))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    np.savez(out_path, center=mean.cpu().numpy(), basis=basis, scale=scale, directions=directions)
    print(f"Saved 64D train-only PCA ({n_cells} cells) to {out_path}", flush=True)


def prepare_op3_or_mixseq(dataset: str, source: Path, out: Path, device: torch.device) -> None:
    """Extract train-only 2,000 HVGs (counts.npz, prep_ready.json) and train PCA (pca.npz)."""
    rows = pd.read_parquet(out / "rows.parquet").sort_values("raw_row").reset_index(drop=True)
    with h5py.File(source, "r") as h:
        for key in ("layers/counts", "raw/X", "X"):
            if key not in h or not isinstance(h[key], h5py.Group):
                continue
            group = h[key]
            sample = group["data"][:50000]
            if np.all(sample >= 0) and np.array_equal(sample, np.round(sample)):
                break
        else:
            raise ValueError("No raw UMI matrix found in h5ad")
        var = h["raw/var"] if key == "raw/X" else h["var"]
        print("UMI source", key, group.attrs.get("shape"), flush=True)
        if group.attrs["encoding-type"] != "csr_matrix":
            raise ValueError("Expected row-sparse UMI matrix")
        index = var.attrs["_index"]
        names = var[index].asstr()[:]
        if "gene_name" in var and str(names[0]).startswith("ENSG"):
            from anndata._io.specs import read_elem

            names = np.asarray(read_elem(var["gene_name"]))
        ptr = group["indptr"][:]

        def batches():
            for raw_start in range(0, len(ptr) - 1, 1024):
                raw_stop = min(len(ptr) - 1, raw_start + 1024)
                a, b = np.searchsorted(rows.raw_row.values, [raw_start, raw_stop])
                if a == b:
                    continue
                lo, hi = ptr[raw_start], ptr[raw_stop]
                x = sparse.csr_matrix(
                    (group["data"][lo:hi], group["indices"][lo:hi], ptr[raw_start : raw_stop + 1] - lo),
                    shape=(raw_stop - raw_start, len(names)),
                )
                yield a, b, x[rows.raw_row.values[a:b] - raw_start].astype(np.float32)

        mass = np.zeros(len(names), dtype=np.float64)
        square = mass.copy()
        n = 0
        for a, b, x in batches():
            train = x[rows.split.values[a:b] == "train"]
            if train.shape[0]:
                if np.any(train.data < 0) or not np.allclose(train.data, np.round(train.data)):
                    raise ValueError("HVG selection requires raw UMI counts")
                train = train.multiply(EXPRESSION_SCALE / np.maximum(1.0, np.asarray(train.sum(1)))).tocsr()
                mass += np.asarray(train.sum(0)).ravel()
                square += np.asarray(train.power(2).sum(0)).ravel()
                n += train.shape[0]
        mean = mass / n
        dispersion = np.log(np.maximum((square / n - mean**2) / np.maximum(mean, 1e-12), 1e-12))
        by = pd.Series(dispersion).groupby(pd.cut(np.log1p(mean), 20), observed=True)
        scores = ((dispersion - by.transform("mean")) / by.transform("std")).fillna(0).values
        scores[mean == 0] = -np.inf
        cols = np.sort(np.argsort(-scores, kind="stable")[:2000])
        counts = sparse.vstack([x[:, cols] for _, _, x in batches()], format="csr")

    sparse.save_npz(out / "counts.npz", counts)
    (out / "prep_ready.json").write_text(
        json.dumps({"canonical_hvgs": list(map(str, names[cols]))}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {out / 'counts.npz'} shape={counts.shape} nnz={counts.nnz}", flush=True)

    # Fit train-only 64D eigen-PCA on log1p(CP10K), excluding drugs lacking structures
    struct_path = out / "structures.csv"
    if not struct_path.is_file() and dataset == "mixseq":
        struct_path = DEFAULT_MIXSEQ_STRUCTURES
    absent: set[str] = set()
    if struct_path.is_file():
        s_df = pd.read_csv(struct_path)
        key_col = "drug" if dataset == "mixseq" else ("sm_name" if "sm_name" in s_df.columns else s_df.columns[0])
        valid = set(s_df[key_col].astype(str))
        cond_all = pd.read_csv(out / "conditions.csv")
        absent = set(cond_all.drug.astype(str)) - valid

    libs = np.asarray(counts.sum(axis=1)).ravel()
    cp = counts.multiply((EXPRESSION_SCALE / libs.clip(1.0))[:, None]).tocsr()
    log = cp.copy()
    np.log1p(log.data, out=log.data)
    train_mask = (rows.split.eq("train") & (~rows.drug.astype(str).isin(absent))).to_numpy()
    fit_train_pca(log[train_mask], out / "pca.npz", device)


def _top50_ttest(x_t: np.ndarray, x_c: np.ndarray) -> list[int] | None:
    n1, n0 = len(x_t), len(x_c)
    if n1 < 2 or n0 < 2:
        return None
    m1 = x_t.mean(axis=0, dtype=np.float64)
    m0 = x_c.mean(axis=0, dtype=np.float64)
    v1 = x_t.var(axis=0, ddof=1, dtype=np.float64)
    v0 = x_c.var(axis=0, ddof=1, dtype=np.float64)
    se = np.sqrt(v1 / n1 + v0 / n0 + 1e-12)
    t_stat = np.nan_to_num(np.abs(m1 - m0) / se, nan=0.0, posinf=0.0, neginf=0.0)
    return np.argsort(-t_stat, kind="mergesort")[:50].tolist()


def prepare_sciplex3(source: Path, out: Path, smiles_csv: Path, device: torch.device) -> None:
    """Prepare the full sci-Plex3 external benchmark directory from SrivatsanTrapnell2020_sciplex3.h5ad."""
    import anndata as ad
    import scanpy as sc
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    out.mkdir(parents=True, exist_ok=True)
    smiles_df = pd.read_csv(smiles_csv).sort_values("drug_name", kind="stable").reset_index(drop=True)
    smiles_df["drug_idx"] = np.arange(len(smiles_df), dtype=np.int64)
    smiles_df.to_csv(out / "sciplex3_drug_smiles.csv", index=False)

    print(f"Loading sci-Plex3 h5ad from {source}...", flush=True)
    adata = ad.read_h5ad(source)
    adata = adata[adata.obs["cell_line"].isin(SCIPLEX_LINES)].copy()
    adata.obs["drug_name"] = [
        "control" if str(p) == "control" else str(p).split(", targeting")[0].strip()
        for p in adata.obs["perturbation"].astype(str)
    ]
    allowed_drugs = set(smiles_df["drug_name"].astype(str))
    adata = adata[adata.obs["drug_name"].isin(allowed_drugs)].copy()

    ood_drugs = set(smiles_df.loc[smiles_df["is_ood"].astype(bool), "drug_name"].astype(str))
    assert len(ood_drugs) == len(SCIPLEX_OOD_DRUGS), f"Expected 9 OOD drugs, got {len(ood_drugs)}"

    raw_x = sparse.csr_matrix(adata.X, dtype=np.float32)
    adata.X = raw_x.copy()
    sc.pp.normalize_total(adata, target_sum=EXPRESSION_SCALE)
    sc.pp.log1p(adata)

    is_ood_cell = adata.obs["drug_name"].isin(ood_drugs).to_numpy()
    rng = np.random.default_rng(42)
    split = np.full(adata.n_obs, "train", dtype=object)
    split[is_ood_cell] = "ood"
    in_dist_idx = np.flatnonzero(~is_ood_cell)
    strata = pd.DataFrame({
        "idx": in_dist_idx,
        "line": adata.obs["cell_line"].astype(str).to_numpy()[in_dist_idx],
        "drug": adata.obs["drug_name"].astype(str).to_numpy()[in_dist_idx],
        "dose": adata.obs["dose_value"].astype(float).to_numpy()[in_dist_idx],
    })
    val_indices = []
    for _, grp in strata.groupby(["line", "drug", "dose"], sort=True):
        idxs = grp["idx"].to_numpy()
        if len(idxs) >= 10:
            val_indices.append(rng.choice(idxs, size=max(1, int(round(0.10 * len(idxs)))), replace=False))
    split[np.concatenate(val_indices)] = "val"
    adata.obs["split"] = split

    adata_train = adata[adata.obs["split"] == "train"].copy()
    sc.pp.highly_variable_genes(adata_train, n_top_genes=2000, flavor="seurat", subset=False)
    hvg_mask = adata_train.var["highly_variable"].to_numpy()
    assert int(hvg_mask.sum()) == 2000
    hvg_names = list(adata.var_names[hvg_mask])
    hvg_cols = np.flatnonzero(hvg_mask)

    x_hvg = sparse.csr_matrix(adata[:, hvg_cols].X, dtype=np.float32)
    sparse.save_npz(out / "X_2000hvg_csr.npz", x_hvg)
    (out / "hvg_names.json").write_text(json.dumps(hvg_names), encoding="utf-8")

    drug_to_idx = dict(zip(smiles_df["drug_name"], smiles_df["drug_idx"]))
    line_to_idx = {l: i for i, l in enumerate(SCIPLEX_LINES)}
    meta = pd.DataFrame({
        "cell_line": adata.obs["cell_line"].astype(str).to_numpy(),
        "line_idx": np.array([line_to_idx[l] for l in adata.obs["cell_line"].astype(str)], dtype=np.int64),
        "drug_name": adata.obs["drug_name"].astype(str).to_numpy(),
        "drug_idx": np.array([drug_to_idx[d] for d in adata.obs["drug_name"].astype(str)], dtype=np.int64),
        "dose_nM": adata.obs["dose_value"].astype(np.float32).to_numpy(),
        "split": split.astype(str),
    })
    meta.to_parquet(out / "obs_meta.parquet", index=False)

    # Split matrices + raw UMI train counts
    train_rows = np.flatnonzero(meta["split"].to_numpy() == "train")
    val_rows = np.flatnonzero(meta["split"].to_numpy() == "val")
    train_log = x_hvg[train_rows]
    val_log = x_hvg[val_rows]
    train_counts = raw_x[train_rows][:, hvg_cols].tocsr()
    sparse.save_npz(out / "train_log.npz", train_log, compressed=False)
    sparse.save_npz(out / "val_log.npz", val_log, compressed=False)
    sparse.save_npz(out / "train_counts.npz", train_counts, compressed=False)
    meta.iloc[train_rows].to_parquet(out / "train_meta.parquet", index=False)
    meta.iloc[val_rows].to_parquet(out / "val_meta.parquet", index=False)

    # Top-50 DEGs on 2,000 HVGs
    x_dense = x_hvg.toarray()
    lines_arr = meta["cell_line"].to_numpy()
    drugs_arr = meta["drug_name"].to_numpy()
    doses_arr = meta["dose_nM"].to_numpy()
    split_arr = meta["split"].to_numpy()
    degs = {}
    for line in SCIPLEX_LINES:
        ctrl_all = x_dense[(lines_arr == line) & (drugs_arr == "control")]
        ctrl_tv = x_dense[(lines_arr == line) & (drugs_arr == "control") & (split_arr != "ood")]
        for drug in smiles_df["drug_name"]:
            if drug == "control":
                continue
            is_ood = drug in ood_drugs
            ctrl_ref = ctrl_all if is_ood else ctrl_tv
            mask_10k = (lines_arr == line) & (drugs_arr == drug) & np.isclose(doses_arr, 10000.0)
            if not is_ood:
                mask_10k &= split_arr != "ood"
            x_t = x_dense[mask_10k]
            if len(x_t) < 5:
                mask_any = (lines_arr == line) & (drugs_arr == drug) & (doses_arr > 0)
                if not is_ood:
                    mask_any &= split_arr != "ood"
                x_t = x_dense[mask_any]
            idx50 = _top50_ttest(x_t, ctrl_ref)
            if idx50 is not None:
                degs[f"{line}__{drug}"] = idx50
    (out / "degs_50.json").write_text(json.dumps(degs), encoding="utf-8")

    # 2,048-d log1p-count ECFP4 fingerprints standardized strictly on train drugs
    train_drugs = sorted(meta.iloc[train_rows]["drug_name"].unique())
    table = smiles_df.set_index("drug_name").sort_index()
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    for stage, sub in (("train", table.loc[train_drugs]), ("eval", table)):
        raw_fp, bin_fp = [], []
        for drug, smiles in sub["smiles"].items():
            comps = []
            for part in str(smiles).split("."):
                mol = Chem.MolFromSmiles(part)
                if mol is None:
                    raise ValueError(f"Invalid SMILES for {drug}: {smiles}")
                comps.append(morgan.GetCountFingerprintAsNumPy(mol))
            mat = np.asarray(comps)
            raw_fp.append(np.log1p(mat).mean(axis=0))
            bin_fp.append(np.any(mat > 0, axis=0))
        raw_arr = np.asarray(raw_fp, dtype=np.float64)
        values, center, scale, _ = fit_standardize(raw_arr, sub.index.isin(train_drugs), drop_zero_var=False)
        np.savez(
            out / f"{stage}_ecfp4.npz",
            names=sub.index.to_numpy(dtype=str),
            values=values,
            raw=raw_arr.astype(np.float32),
            binary=np.asarray(bin_fp),
            center=center,
            scale=scale,
        )

    fit_train_pca(train_log, out / "pca.npz", device)
    (out / "prep_ready.json").write_text(
        json.dumps({"train_counts_shape": list(train_counts.shape), "canonical_hvgs": hvg_names}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"sci-Plex3 preparation complete in {out} (train={len(train_rows)}, val={len(val_rows)}, DEGs={len(degs)})", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", choices=["op3", "mixseq", "sciplex3"])
    ap.add_argument("h5ad", type=Path, help="Path to public raw .h5ad file")
    ap.add_argument("out", type=Path, help="Output prepared dataset directory")
    ap.add_argument("--smiles-csv", type=Path, default=DEFAULT_SCIPLEX_SMILES, help="Curated sci-Plex3 drug SMILES CSV")
    ap.add_argument("--gpu", default="cpu", help="CUDA device index or cpu for PCA Gram accumulation")
    args = ap.parse_args(argv)
    device = torch.device("cpu" if args.gpu == "cpu" else f"cuda:{int(args.gpu)}")
    if args.dataset == "sciplex3":
        prepare_sciplex3(args.h5ad.resolve(), args.out.resolve(), args.smiles_csv.resolve(), device)
    else:
        prepare_op3_or_mixseq(args.dataset, args.h5ad.resolve(), args.out.resolve(), device)


if __name__ == "__main__":
    main()
