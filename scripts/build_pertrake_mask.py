"""Build the 768-module Reactome + MSigDB C3 sparse decoding mask for PertRake VAE.

Greedily selects 768 low-overlap modules from human Reactome pathways and MSigDB C3
transcription factor target sets on the frozen 14,000-gene axis, and optionally
generates Maslov-Sneppen bipartite degree- and coverage-preserving Random VAE masks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


def load_gene_index(genes_csv: Path) -> dict[str, int]:
    axis = pd.read_csv(genes_csv)
    if "gene_index" in axis.columns:
        axis = axis.sort_values("gene_index")
        idx_col = "gene_index"
    elif "axis_idx" in axis.columns:
        axis = axis.sort_values("axis_idx")
        idx_col = "axis_idx"
    else:
        axis = axis.reset_index(drop=True)
        axis["gene_index"] = np.arange(len(axis), dtype=int)
        idx_col = "gene_index"
    sym_col = "gene_symbol" if "gene_symbol" in axis.columns else "symbol"
    return dict(zip(axis[sym_col].astype(str), axis[idx_col].astype(int)))


def parse_candidates(
    reactome_gmt: Path,
    msigdb_c3_gmt: Path,
    pos: dict[str, int],
    min_size: int = 5,
    max_size: int = 400,
    min_reactome_cov: float = 0.20,
) -> list[tuple[frozenset[int], dict]]:
    candidates: dict[frozenset[int], dict] = {}
    n_reactome_parsed = 0
    for ln in reactome_gmt.read_text(encoding="utf-8").splitlines():
        parts = ln.split("\t")
        if len(parts) < 3:
            continue
        name, pid, *genes = parts
        if not pid.startswith("R-HSA"):
            continue
        n_reactome_parsed += 1
        members = set(genes)
        cols = frozenset(pos[g] for g in members if g in pos)
        cov = len(cols) / max(len(members), 1)
        if min_size <= len(cols) <= max_size and cov >= min_reactome_cov:
            if cols not in candidates:
                candidates[cols] = {
                    "id": pid,
                    "name": name,
                    "source": "Reactome",
                    "size": len(cols),
                    "cov": cov,
                }
    if n_reactome_parsed == 0:
        raise ValueError(
            f"Parsed 0 R-HSA pathways from {reactome_gmt}. Supply Reactome's official ReactomePathways.gmt "
            "(tab-delimited with R-HSA-... in column 2), not MSigDB c2.cp.reactome."
        )

    for ln in msigdb_c3_gmt.read_text(encoding="utf-8").splitlines():
        parts = ln.split("\t")
        if len(parts) < 3:
            continue
        name, _url, *genes = parts
        members = set(genes)
        cols = frozenset(pos[g] for g in members if g in pos)
        if min_size <= len(cols) <= max_size:
            if cols not in candidates:
                candidates[cols] = {
                    "id": f"C3:{name}",
                    "name": name,
                    "source": "MSigDB_C3_TFT",
                    "size": len(cols),
                    "cov": len(cols) / max(len(members), 1),
                }
    return list(candidates.items())


def greedy_select_modules(
    cand_list: list[tuple[frozenset[int], dict]],
    n_genes: int,
    target_k: int = 768,
) -> tuple[np.ndarray, list[dict]]:
    if target_k <= 0:
        raise ValueError(f"target_k must be positive, got {target_k}")
    if target_k > len(cand_list):
        raise ValueError(
            f"Requested target_k={target_k} exceeds unique candidate module count ({len(cand_list)})"
        )
    cand_arrs = [np.array(sorted(cols), dtype=np.int32) for cols, _ in cand_list]
    cand_sizes = np.array([len(a) for a in cand_arrs], dtype=np.float32)

    rows_idx, cols_idx = [], []
    for i, arr in enumerate(cand_arrs):
        rows_idx.extend([i] * len(arr))
        cols_idx.extend(arr.tolist())
    c_mat = sparse.csr_matrix(
        (np.ones(len(rows_idx), dtype=np.float32), (rows_idx, cols_idx)),
        shape=(len(cand_list), n_genes),
    )

    selected: list[int] = []
    selected_mask = np.zeros(len(cand_list), dtype=bool)
    gene_cov_count = np.zeros(n_genes, dtype=np.int32)
    max_overlap = np.zeros(len(cand_list), dtype=np.float32)

    for _ in range(target_k):
        g_weight = np.where(
            gene_cov_count == 0, 1.0, np.where(gene_cov_count == 1, 0.15, 0.02)
        ).astype(np.float32)
        gains = c_mat @ g_weight
        penalty = np.where(max_overlap > 0.70, -1e6, -3.5 * (max_overlap ** 2))
        score = gains / (np.sqrt(cand_sizes) ** 0.40) + penalty
        score[selected_mask] = -1e9
        best_i = int(np.argmax(score))
        if score[best_i] < -1e5:
            score2 = gains / (np.sqrt(cand_sizes) ** 0.40) - 3.5 * (max_overlap ** 2)
            score2[selected_mask] = -1e9
            best_i = int(np.argmax(score2))

        selected.append(best_i)
        selected_mask[best_i] = True
        gene_cov_count[cand_arrs[best_i]] += 1
        inter = (c_mat @ c_mat[best_i].T).toarray().ravel()
        ov = inter / np.maximum(np.minimum(cand_sizes, cand_sizes[best_i]), 1.0)
        max_overlap = np.maximum(max_overlap, ov)

    mask = c_mat[selected].toarray().astype(np.float32)
    meta_rows = [{"pathway_index": k, **cand_list[i][1]} for k, i in enumerate(selected)]
    return mask, meta_rows


def build_maslov_sneppen_nulls(
    base_mask: np.ndarray,
    out_root: Path,
    n_masks: int = 5,
    base_seed: int = 20261208,
) -> None:
    """Generate independent bipartite degree- and coverage-preserving rewired masks."""
    out_root.mkdir(parents=True, exist_ok=True)
    n_pathways, n_genes = base_mask.shape
    rows_b, cols_b = np.nonzero(base_mask)
    n_edges = len(rows_b)
    row_deg = base_mask.sum(axis=1)
    col_deg = base_mask.sum(axis=0)

    for mid in range(n_masks):
        mdir = out_root / f"random_mask_m{mid}"
        mdir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(base_seed + mid * 1009)
        edges = list(zip(rows_b.tolist(), cols_b.tolist()))
        edge_set = set(edges)
        n_swaps_target = 10 * n_edges
        accepted = 0
        for _ in range(n_swaps_target * 2):
            if accepted >= n_swaps_target:
                break
            i = int(rng.integers(0, n_edges))
            j = int(rng.integers(0, n_edges))
            if i == j:
                continue
            p1, g1 = edges[i]
            p2, g2 = edges[j]
            if p1 == p2 or g1 == g2:
                continue
            e1, e2 = (p1, g2), (p2, g1)
            if e1 in edge_set or e2 in edge_set:
                continue
            edge_set.remove((p1, g1))
            edge_set.remove((p2, g2))
            edge_set.add(e1)
            edge_set.add(e2)
            edges[i], edges[j] = e1, e2
            accepted += 1
        arr = np.zeros((n_pathways, n_genes), dtype=np.float32)
        for p, g in edges:
            arr[p, g] = 1.0
        assert np.array_equal(arr.sum(axis=1), row_deg), "Row degree mismatch"
        assert np.array_equal(arr.sum(axis=0), col_deg), "Col degree mismatch"
        overlap = float((arr * base_mask).sum() / n_edges)
        weights = arr / np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
        sparse.save_npz(mdir / "mask.npz", sparse.csr_matrix(arr))
        sparse.save_npz(mdir / "score_weights.npz", sparse.csr_matrix(weights.astype(np.float32)))
        (mdir / "meta.json").write_text(
            json.dumps(
                {"mask_id": mid, "n_edges": n_edges, "swaps": accepted, "overlap_pct": round(100 * overlap, 2)},
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[random_mask_m{mid}] edges={n_edges}, swaps={accepted}, overlap={100 * overlap:.2f}%", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--genes-csv", type=Path, required=True, help="Frozen gene axis CSV (gene_index, gene_symbol)")
    ap.add_argument("--reactome-gmt", type=Path, required=True, help="Human Reactome pathways GMT")
    ap.add_argument("--msigdb-c3-gmt", type=Path, required=True, help="MSigDB C3 TFT target sets GMT")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for sparse mask artifacts")
    ap.add_argument("--target-k", type=int, default=768)
    ap.add_argument("--n-random-nulls", type=int, default=5, help="Number of Maslov-Sneppen degree-matched masks")
    ap.add_argument("--verify-paper-counts", action="store_true", help="Assert exact published 78 Reactome + 690 C3, 107,855 edges, 9,002 genes")
    args = ap.parse_args()

    pos = load_gene_index(args.genes_csv)
    n_genes = len(pos)
    cand_list = parse_candidates(args.reactome_gmt, args.msigdb_c3_gmt, pos)
    print(f"Unique Reactome + MSigDB C3 candidates: {len(cand_list)}", flush=True)

    mask, meta_rows = greedy_select_modules(cand_list, n_genes=n_genes, target_k=args.target_k)
    n_react = sum(1 for row in meta_rows if row["source"] == "Reactome")
    n_c3 = sum(1 for row in meta_rows if row["source"] == "MSigDB_C3_TFT")
    cov_genes = int((mask.sum(0) > 0).sum())
    n_edges = int(mask.sum())
    print(
        f"Selected {args.target_k} modules (Reactome={n_react}, C3_TFT={n_c3}, "
        f"edges={n_edges}, genes={cov_genes}/{n_genes} [{100 * cov_genes / n_genes:.1f}%])",
        flush=True,
    )
    if args.verify_paper_counts:
        if (args.target_k, n_react, n_c3, n_edges, cov_genes) != (768, 78, 690, 107855, 9002):
            raise RuntimeError(
                f"Mask counts ({args.target_k}, Reactome={n_react}, C3={n_c3}, edges={n_edges}, genes={cov_genes}) "
                "differ from published PertRake mask (768, 78, 690, 107855, 9002)."
            )

    bio_dir = args.out_dir / f"pertrake_mask_{args.target_k}"
    bio_dir.mkdir(parents=True, exist_ok=True)
    m_csr = sparse.csr_matrix(mask)
    sparse.save_npz(bio_dir / "mask.npz", m_csr)
    sparse.save_npz(
        bio_dir / "score_weights.npz",
        (sparse.diags(1.0 / np.maximum(mask.sum(1), 1.0)) @ m_csr).tocsr(),
    )
    pd.DataFrame(meta_rows).to_csv(bio_dir / "pathways.csv", index=False)

    if args.n_random_nulls > 0:
        build_maslov_sneppen_nulls(mask, args.out_dir / "random_nulls", n_masks=args.n_random_nulls)


if __name__ == "__main__":
    main()
