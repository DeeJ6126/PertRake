"""Upstream STATE-ST (Cell 2026) from-scratch trainer & official protocol v2-2a predictor.

Imports `StateTransitionPerturbationModel` directly from `baselines/upstream/STATE`
without loading any `SE-600M` or external Tahoe pretrained weights (`init_from=None`).
Conditions on pure molecular structure (`RDKit FCFP4` + `log10(dose_nM + 1)`) and
set-level matched DMSO control cells, enabling native zero-shot inference on all 4 tasks.
"""

import argparse
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from scipy import sparse

from .. import DEFAULT_ROOT, GEN_DIR, atomic_path, write_json
from ..data.raw_reader import RoleFileReader, _iter_sorted_rows
from ..evaluation.evaluate import evaluate_predictions
from ..evaluation.protocol import N_PRED_CELLS
from .data_stream import (DMSOPoolStore, build_internal_splits, build_internal_val_cache,
                          load_allowed_dmso_libraries, log1p_samples_to_cp10k,
                          open_eval_dmso_store, resolve_eval_split,
                          score_internal_cache, shard_file_ids, shared_poisson_from_intensity)
from .drug_native import NATIVE_DRUG_FILE

STATE_ST_PRESETS = {
    'A_st_h512_L4_s64': dict(
        hidden_dim=512,
        num_hidden_layers=4,
        num_attention_heads=8,
        intermediate_size=1536,
        n_encoder_layers=2,
        n_decoder_layers=2,
        cell_set_len=64,
        lr=1e-4,
        dropout=0.1,
        blur=0.05,
    ),
    'B_st_h512_L4_s128': dict(
        hidden_dim=512,
        num_hidden_layers=4,
        num_attention_heads=8,
        intermediate_size=1536,
        n_encoder_layers=2,
        n_decoder_layers=2,
        cell_set_len=128,
        lr=1e-4,
        dropout=0.1,
        blur=0.05,
    ),
    'C_st_h768_L6_s64': dict(
        hidden_dim=768,
        num_hidden_layers=6,
        num_attention_heads=12,
        intermediate_size=2304,
        n_encoder_layers=2,
        n_decoder_layers=2,
        cell_set_len=64,
        lr=1e-4,
        dropout=0.1,
        blur=0.05,
    ),
}


def load_upstream_state_transition(root=DEFAULT_ROOT):
    """Import StateTransitionPerturbationModel cleanly from upstream STATE repo."""
    state_src = Path(root) / 'baselines' / 'upstream' / 'STATE' / 'src'
    if not (state_src / 'state' / 'tx' / 'models' / 'state_transition.py').is_file():
        raise FileNotFoundError(f'Missing upstream STATE repository under {state_src}')
    src_str = str(state_src)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    from state.tx.models.state_transition import StateTransitionPerturbationModel
    return StateTransitionPerturbationModel


class NativeStateSTWrapper(nn.Module):
    """Pure-structure from-scratch wrapper around upstream StateTransitionPerturbationModel."""

    def __init__(self, fcfp4_matrix, *, x_dim=14000, preset_cfg=None, init_from=None, root=DEFAULT_ROOT):
        super().__init__()
        if init_from is not None:
            raise ValueError('SE-600M / pretrained checkpoint loading is strictly forbidden for zero-leakage STATE-ST')
        cfg = dict(STATE_ST_PRESETS['A_st_h512_L4_s64'])
        if preset_cfg:
            cfg.update(preset_cfg)

        StateTransitionPerturbationModel = load_upstream_state_transition(root)
        hidden_dim = int(cfg['hidden_dim'])
        n_heads = int(cfg['num_attention_heads'])
        head_dim = hidden_dim // n_heads
        if head_dim * n_heads != hidden_dim:
            raise ValueError(f'hidden_dim={hidden_dim} must be divisible by num_attention_heads={n_heads}')

        self.config = dict(
            x_dim=int(x_dim),
            pert_dim=int(fcfp4_matrix.shape[1]) + 1,
            hidden_dim=hidden_dim,
            num_hidden_layers=int(cfg['num_hidden_layers']),
            num_attention_heads=n_heads,
            intermediate_size=int(cfg['intermediate_size']),
            n_encoder_layers=int(cfg['n_encoder_layers']),
            n_decoder_layers=int(cfg['n_decoder_layers']),
            cell_set_len=int(cfg['cell_set_len']),
            lr=float(cfg['lr']),
            dropout=float(cfg['dropout']),
            blur=float(cfg['blur']),
            init_from=None,
        )

        backbone_kwargs = dict(
            bidirectional_attention=True,
            max_position_embeddings=max(N_PRED_CELLS, int(cfg['cell_set_len'])),
            hidden_size=hidden_dim,
            intermediate_size=int(cfg['intermediate_size']),
            num_hidden_layers=int(cfg['num_hidden_layers']),
            num_attention_heads=n_heads,
            num_key_value_heads=n_heads,
            head_dim=head_dim,
            use_cache=False,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            layer_norm_eps=1e-6,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            tie_word_embeddings=False,
            rotary_dim=0,
            use_rotary_embeddings=False,
        )

        self.st = StateTransitionPerturbationModel(
            input_dim=int(x_dim),
            hidden_dim=hidden_dim,
            output_dim=int(x_dim),
            pert_dim=self.config['pert_dim'],
            batch_dim=None,
            basal_mapping_strategy='random',
            predict_residual=True,
            distributional_loss='energy',
            transformer_backbone_key='llama',
            transformer_backbone_kwargs=backbone_kwargs,
            output_space='gene',
            gene_dim=int(x_dim),
            embed_key=None,
            cell_set_len=int(cfg['cell_set_len']),
            loss='energy',
            blur=float(cfg['blur']),
            softplus=True,
            use_basal_projection=True,
            dropout=float(cfg['dropout']),
            activation='gelu',
            n_encoder_layers=int(cfg['n_encoder_layers']),
            n_decoder_layers=int(cfg['n_decoder_layers']),
            confidence_token=False,
            batch_encoder=False,
            use_batch_token=False,
            batch_predictor=False,
            log1p_from_raw_counts=False,
            mmd_num_chunks=1,
            init_from=None,
            lr=float(cfg['lr']),
        )
        self.register_buffer('fcfp4', torch.as_tensor(fcfp4_matrix, dtype=torch.float32))

    def encode_pert_emb(self, drug_idx, dose_uM):
        """Build [..., comb_dim + 1] pure chemical structure + dose representation (0 when dose==0)."""
        dose_uM = dose_uM.float()
        dose_nm = dose_uM * 1000.0
        dose_feat = torch.log10(dose_nm.clamp_min(0.0) + 1.0)
        is_pert = (dose_uM > 0).to(self.fcfp4.dtype)
        mol = self.fcfp4[drug_idx] * is_pert.unsqueeze(-1)
        dcol = (dose_feat * is_pert).unsqueeze(-1)
        return torch.cat([mol, dcol], dim=-1)

    def forward(self, x_ctrl, drug_idx, dose_uM, *, padded=True):
        """Forward `[B, S, G]` (padded=True) or `[1, S, G]` (padded=False) returning `[B, S, G]`."""
        b_sz, set_len, g_dim = x_ctrl.shape
        if drug_idx.ndim == 1:
            d_exp = drug_idx.unsqueeze(1).expand(b_sz, set_len)
            z_exp = dose_uM.unsqueeze(1).expand(b_sz, set_len)
        else:
            d_exp, z_exp = drug_idx, dose_uM
        pert_emb = self.encode_pert_emb(d_exp.reshape(-1), z_exp.reshape(-1))
        batch_dict = dict(
            ctrl_cell_emb=x_ctrl.reshape(-1, g_dim),
            pert_emb=pert_emb,
        )
        out = self.st.forward(batch_dict, padded=padded)
        return out.reshape(b_sz, set_len, g_dim)

    def compute_loss(self, pred_sets, target_sets, *, cond_ids=None):
        """Compute exact upstream geomloss Energy Distance in FP32 with strict finiteness guard."""
        per_set = self.st._compute_distribution_loss(pred_sets.float(), target_sets.float())
        if not torch.isfinite(per_set).all():
            bad_idx = torch.nonzero(~torch.isfinite(per_set), as_tuple=False).reshape(-1).tolist()
            bad_conds = [int(cond_ids[i]) for i in bad_idx] if cond_ids is not None else bad_idx
            raise RuntimeError(f'Non-finite STATE-ST per-set Energy loss at sets/cond_ids={bad_conds}')
        return per_set.mean()

    @torch.no_grad()
    def sample_cells(self, x_ctrl_set, drug_idx, dose_uM, *, pre_sample_only=False, use_bf16=False, max_log1p=None):
        """Generate N_PRED_CELLS CP10K profiles (`log1p -> cp10k` strictly in FP32 outside autocast)."""
        squeeze = x_ctrl_set.ndim == 2
        if squeeze:
            x_ctrl_set = x_ctrl_set.unsqueeze(0)
        amp_enabled = bool(use_bf16 and x_ctrl_set.is_cuda)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=amp_enabled):
            if x_ctrl_set.shape[0] == 1:
                pred = self.forward(x_ctrl_set, drug_idx, dose_uM, padded=False)
            else:
                preds = [
                    self.forward(x_ctrl_set[i:i + 1], drug_idx[i:i + 1], dose_uM[i:i + 1], padded=False)
                    for i in range(len(x_ctrl_set))
                ]
                pred = torch.cat(preds, dim=0)
        cp = log1p_samples_to_cp10k(pred.float(), max_log1p=max_log1p)
        return cp.squeeze(0) if squeeze else cp


class ConditionSetTahoeDataset(torch.utils.data.IterableDataset):
    """Stream condition-coherent (ctrl_set, pert_set) cell sets strictly inside role=='train'.

    - Accumulates condition fragments across buffer flushes in `carry`.
    - Tracks `seen_counts[cp]` and `emitted_full_sets[cp]`: conditions with
      `seen_counts[cp] < min_cond_cells` are excluded and tallied in
      `omitted_tail_cells`; when `pad_partial_after_full=False` (default),
      conditions that already emitted `>= 1` full set also drop their trailing
      remainder (counted in `omitted_tail_cells`) instead of emitting a late block
      of padded tail sets, while conditions with `min_cond_cells <= seen < set_len`
      still emit one padded set. Setting `pad_partial_after_full=True` pads every
      eligible remainder.
    - Yields batches lazily one batch at a time without materializing full-buffer dense arrays.
    """

    def __init__(self, cohort_dir, conditions_df, drug_to_idx, *, dmso_store,
                 allowed_cond_ids=None, set_len=64, sets_per_batch=8,
                 shuffle_buffer=32768, min_cond_cells=16, pad_partial_after_full=False,
                 read_chunk=8192, seed=42, epoch=0, max_sets=None):
        super().__init__()
        self.cohort_dir = Path(cohort_dir)
        self.dmso_store = dmso_store
        self.set_len = int(set_len)
        self.sets_per_batch = int(sets_per_batch)
        self.shuffle_buffer = int(shuffle_buffer)
        self.min_cond_cells = int(min_cond_cells)
        self.pad_partial_after_full = bool(pad_partial_after_full)
        self.read_chunk = int(read_chunk)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.max_sets = max_sets
        self.last_omitted_tail_cells = 0

        train_conds = conditions_df[conditions_df.role == 'train'].sort_values('start_row').reset_index(drop=True)
        if not train_conds.start_row.is_monotonic_increasing:
            raise ValueError('Train conditions must be sorted by start_row')
        self.row_min = int(train_conds.start_row.iloc[0])
        self.row_max = int(train_conds.stop_row.iloc[-1])
        self.stop_rows = train_conds.stop_row.to_numpy(dtype=np.int64)
        self.cond_ids = train_conds.cond_id.to_numpy(dtype=np.int64)
        self.cond_doses = train_conds.dose.to_numpy(dtype=np.float32)
        self.cond_pools = train_conds.dmso_pool_id.to_numpy(dtype=np.int64)
        self.cond_drug_idx = np.fromiter((drug_to_idx[d] for d in train_conds.drug), dtype=np.int64)

        if allowed_cond_ids is None:
            self.allowed_mask = np.ones(len(train_conds), dtype=bool)
        else:
            allowed_set = set(int(x) for x in allowed_cond_ids)
            if not allowed_set.issubset(set(int(c) for c in self.cond_ids)):
                raise ValueError('ConditionSetTahoeDataset forbids non-train cond_ids')
            self.allowed_mask = np.fromiter((int(c) in allowed_set for c in self.cond_ids), dtype=bool)
        if not self.allowed_mask.any():
            raise ValueError('Empty allowed_cond_ids for ConditionSetTahoeDataset')

    def _iter_set_batches(self, ready_sparse_sets, n_genes, rng):
        if not ready_sparse_sets:
            return
        rng.shuffle(ready_sparse_sets)
        for s in range(0, len(ready_sparse_sets), self.sets_per_batch):
            grp = ready_sparse_sets[s:s + self.sets_per_batch]
            b_sz = len(grp)
            pert_arr = np.empty((b_sz, self.set_len, n_genes), dtype=np.float32)
            ctrl_arr = np.empty((b_sz, self.set_len, n_genes), dtype=np.float32)
            d_idx = np.empty(b_sz, dtype=np.int64)
            doses = np.empty(b_sz, dtype=np.float32)
            cids = np.empty(b_sz, dtype=np.int64)
            dist_sum = 0
            pad_sum = 0
            for bi, (cp, csr_chunk, pad_to_len) in enumerate(grp):
                cnt = csr_chunk.shape[0]
                dense = csr_chunk.toarray().astype(np.float32, copy=False)
                if pad_to_len > 0:
                    pad_idx = rng.choice(cnt, size=pad_to_len, replace=True)
                    dense = np.concatenate([dense, dense[pad_idx]], axis=0)
                pert_arr[bi] = dense
                ctrl_arr[bi] = self.dmso_store.sample_pool_dense(
                    int(self.cond_pools[cp]), self.set_len, rng, n_genes=n_genes
                )
                d_idx[bi] = self.cond_drug_idx[cp]
                doses[bi] = self.cond_doses[cp]
                cids[bi] = self.cond_ids[cp]
                dist_sum += int(cnt)
                pad_sum += int(pad_to_len)
            yield dict(
                x_pert=torch.from_numpy(pert_arr),
                x_ctrl=torch.from_numpy(ctrl_arr),
                drug_idx=torch.from_numpy(d_idx),
                dose=torch.from_numpy(doses),
                cond_id=torch.from_numpy(cids),
                stats_only=False,
                source_cell_draws=dist_sum,
                padded_draws=pad_sum,
            )

    def _build_sets_from_buffer(self, buf_csr, buf_meta, rng, carry=None, seen_counts=None,
                                emitted_full_sets=None, *, flush_carry=False):
        if carry is None:
            carry = {}
        if seen_counts is None:
            seen_counts = defaultdict(int)
        if emitted_full_sets is None:
            emitted_full_sets = defaultdict(int)
        ready_sparse = []
        omitted_tail = 0

        if buf_csr is not None and buf_csr.shape[0] > 0:
            n_genes = buf_csr.shape[1]
            order = np.argsort(buf_meta, kind='mergesort')
            sorted_meta = buf_meta[order]
            uniq_cpos, starts, counts = np.unique(sorted_meta, return_index=True, return_counts=True)
            for cp, st, cnt in zip(uniq_cpos, starts, counts):
                cp_i = int(cp)
                seen_counts[cp_i] = seen_counts.get(cp_i, 0) + int(cnt)
                cur_csr = buf_csr[order[st:st + cnt]]
                prev = carry.pop(cp_i, None)
                combined = sparse.vstack([prev, cur_csr], format='csr') if prev is not None else cur_csr
                total = combined.shape[0]
                if total >= self.set_len:
                    perm = rng.permutation(total)
                    n_full = total // self.set_len
                    emitted_full_sets[cp_i] = emitted_full_sets.get(cp_i, 0) + int(n_full)
                    for k in range(n_full):
                        sel = perm[k * self.set_len:(k + 1) * self.set_len]
                        ready_sparse.append((cp_i, combined[sel], 0))
                    rem = perm[n_full * self.set_len:]
                    if len(rem) > 0:
                        carry[cp_i] = combined[rem]
                else:
                    carry[cp_i] = combined
        else:
            n_genes = next(iter(carry.values())).shape[1] if carry else 0

        if flush_carry and carry:
            for cp_i, rem_csr in list(carry.items()):
                cnt = rem_csr.shape[0]
                # Exclude conditions < min_cond_cells, and drop already-covered residuals unless pad_partial_after_full.
                if seen_counts.get(cp_i, 0) < self.min_cond_cells:
                    omitted_tail += cnt
                    continue
                if emitted_full_sets.get(cp_i, 0) > 0 and not self.pad_partial_after_full:
                    omitted_tail += cnt
                    continue
                if cnt < self.set_len:
                    ready_sparse.append((cp_i, rem_csr, self.set_len - cnt))
                else:
                    ready_sparse.append((cp_i, rem_csr[:self.set_len], 0))
            carry.clear()

        self.last_omitted_tail_cells += int(omitted_tail)
        def _stream_with_stats():
            yield from self._iter_set_batches(ready_sparse, n_genes, rng)
            if omitted_tail > 0:
                yield dict(stats_only=True, omitted_tail_cells=int(omitted_tail))
        return _stream_with_stats()

    def __iter__(self):
        self.last_omitted_tail_cells = 0
        reader = RoleFileReader(self.cohort_dir, roles=('train',))
        info = torch.utils.data.get_worker_info()
        worker_id = info.id if info is not None else 0
        num_workers = info.num_workers if info is not None else 1

        worker_files = shard_file_ids(len(reader.paths), self.seed, self.epoch, worker_id, num_workers, salt=91)
        rng = np.random.default_rng([self.seed, self.epoch, worker_id, 91])
        max_per_worker = math.ceil(self.max_sets / num_workers) if self.max_sets is not None else None

        yielded = 0
        carry = {}
        seen_counts = defaultdict(int)
        emitted_full_sets = defaultdict(int)
        buf_csrs, buf_metas, buf_len = [], [], 0
        for file_id in worker_files:
            if max_per_worker is not None and yielded >= max_per_worker:
                break
            rows, destinations = reader.selection(int(file_id))
            if not len(rows):
                continue
            valid = (destinations >= self.row_min) & (destinations < self.row_max)
            if not valid.any():
                continue
            rows, destinations = rows[valid], destinations[valid]
            cpos = np.searchsorted(self.stop_rows, destinations, side='right')
            keep = self.allowed_mask[cpos]
            if not keep.any():
                continue
            rows, cpos = rows[keep], cpos[keep]

            with pq.ParquetFile(reader.paths[int(file_id)]) as parquet:
                for begin, end, counts, library in _iter_sorted_rows(
                    parquet, rows, reader.token_map, reader.n_genes, self.read_chunk
                ):
                    csr = counts.tocsr().astype(np.float32)
                    scale = 10000.0 / library.astype(np.float32)
                    csr.data = np.log1p(csr.data * np.repeat(scale, np.diff(csr.indptr)))
                    buf_csrs.append(csr)
                    buf_metas.append(cpos[begin:end])
                    buf_len += csr.shape[0]
                    if buf_len >= self.shuffle_buffer:
                        merged = sparse.vstack(buf_csrs, format='csr')
                        metas = np.concatenate(buf_metas)
                        buf_csrs.clear()
                        buf_metas.clear()
                        buf_len = 0
                        for batch in self._build_sets_from_buffer(
                            merged, metas, rng, carry=carry, seen_counts=seen_counts,
                            emitted_full_sets=emitted_full_sets, flush_carry=False,
                        ):
                            yield batch
                            if batch.get('stats_only', False):
                                continue
                            yielded += len(batch['dose'])
                            if max_per_worker is not None and yielded >= max_per_worker:
                                break
                if max_per_worker is not None and yielded >= max_per_worker:
                    break

        if max_per_worker is None or yielded < max_per_worker:
            merged = sparse.vstack(buf_csrs, format='csr') if buf_csrs else None
            metas = np.concatenate(buf_metas) if buf_metas else None
            for batch in self._build_sets_from_buffer(
                merged, metas, rng, carry=carry, seen_counts=seen_counts,
                emitted_full_sets=emitted_full_sets, flush_carry=True,
            ):
                if batch.get('stats_only', False):
                    yield batch
                    continue
                yield batch
                yielded += len(batch['dose'])
                if max_per_worker is not None and yielded >= max_per_worker:
                    break


def verify_state_st_implementation_gate(wrapper, batch, unseen_drug_idx=None, swap_drug_idx=None):
    """Verify upstream parity, permutation equivariance, finite Energy loss, grads, and drug sensitivity."""
    device = next(wrapper.parameters()).device
    was_training = wrapper.training
    wrapper.eval()

    x_ctrl = batch['x_ctrl'].to(device)
    x_pert = batch['x_pert'].to(device)
    d_idx = batch['drug_idx'].to(device)
    dose = batch['dose'].to(device)
    b_sz, set_len, g_dim = x_ctrl.shape

    with torch.no_grad():
        out_w = wrapper(x_ctrl, d_idx, dose, padded=True)
        pert_emb = wrapper.encode_pert_emb(
            d_idx.unsqueeze(1).expand(b_sz, set_len).reshape(-1),
            dose.unsqueeze(1).expand(b_sz, set_len).reshape(-1),
        )
        out_raw = wrapper.st.forward(
            dict(ctrl_cell_emb=x_ctrl.reshape(-1, g_dim), pert_emb=pert_emb),
            padded=True,
        ).reshape(b_sz, set_len, g_dim)
        parity_diff = float((out_w - out_raw).abs().max().item())
        if parity_diff > 1e-5:
            raise RuntimeError(f'STATE-ST upstream parity mismatch: {parity_diff}')
        if not torch.isfinite(out_w).all() or float(out_w.min().item()) < -1e-6:
            raise RuntimeError('Non-finite or negative outputs from STATE-ST ReLU head')

        perm = torch.randperm(set_len, device=device)
        out_perm = wrapper(x_ctrl[:, perm, :], d_idx, dose, padded=True)
        perm_diff = float((out_perm - out_w[:, perm, :]).abs().max().item())
        if perm_diff > 1e-4:
            raise RuntimeError(f'STATE-ST violated set permutation equivariance: max_diff={perm_diff}')

        if set_len >= 4:
            out_unpad = wrapper(x_ctrl[:1, :max(4, set_len // 2), :], d_idx[:1], dose[:1], padded=False)
            if not torch.isfinite(out_unpad).all():
                raise RuntimeError('STATE-ST padded=False inference non-finite')

        d_swap = d_idx.clone()
        if swap_drug_idx is not None:
            d_swap.fill_(int(swap_drug_idx))
        else:
            d_swap = (d_idx + 1) % len(wrapper.fcfp4)
        out_swap = wrapper(x_ctrl[:1], d_swap[:1], dose[:1].clamp_min(0.5), padded=False)
        out_ref = wrapper(x_ctrl[:1], d_idx[:1], dose[:1].clamp_min(0.5), padded=False)
        swap_diff = float((out_swap - out_ref).abs().mean().item())
        if swap_diff <= 1e-6:
            raise RuntimeError(f'STATE-ST showed zero drug sensitivity on swap: diff={swap_diff}')

        unseen_diff = None
        if unseen_drug_idx is not None:
            du = torch.tensor([int(unseen_drug_idx)], dtype=torch.long, device=device)
            u0 = wrapper(x_ctrl[:1], du, torch.tensor([0.05], device=device), padded=False)
            u1 = wrapper(x_ctrl[:1], du, torch.tensor([5.0], device=device), padded=False)
            unseen_diff = float((u1 - u0).abs().mean().item())
            if not (torch.isfinite(u0).all() and torch.isfinite(u1).all()) or unseen_diff <= 1e-6:
                raise RuntimeError(f'STATE-ST failed unseen-drug dose sensitivity: {unseen_diff}')

    wrapper.train()
    wrapper.zero_grad(set_to_none=True)
    pred = wrapper(x_ctrl, d_idx, dose, padded=True)
    loss = wrapper.compute_loss(pred, x_pert, cond_ids=batch.get('cond_id'))
    if not torch.isfinite(loss):
        raise RuntimeError(f'Non-finite Energy Distance loss: {loss.item()}')
    loss.backward()

    grad_norms = {}
    for name, mod in [
        ('pert_encoder', wrapper.st.pert_encoder),
        ('basal_encoder', wrapper.st.basal_encoder),
        ('transformer_backbone', wrapper.st.transformer_backbone),
        ('project_out', wrapper.st.project_out),
    ]:
        gn = float(sum(float(p.grad.norm().item()) ** 2 for p in mod.parameters() if p.grad is not None) ** 0.5)
        if gn <= 0.0:
            raise RuntimeError(f'Zero gradient norm on STATE-ST component {name}')
        grad_norms[name] = gn

    wrapper.zero_grad(set_to_none=True)
    wrapper.train(was_training)
    return dict(
        parity_diff=parity_diff,
        perm_equivariance_diff=perm_diff,
        swap_diff=swap_diff,
        unseen_dose_diff=unseen_diff,
        energy_loss=float(loss.item()),
        grad_norms=grad_norms,
    )


def _save_state_st_checkpoint(path, wrapper, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as partial:
        torch.save(dict(
            config=wrapper.config,
            fcfp4=wrapper.fcfp4.cpu().numpy(),
            model=wrapper.state_dict(),
            meta=meta,
        ), partial)


def load_state_st_checkpoint(path, device='cuda', root=DEFAULT_ROOT):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ckpt['config']
    wrapper = NativeStateSTWrapper(
        ckpt['fcfp4'],
        x_dim=cfg['x_dim'],
        preset_cfg=cfg,
        init_from=None,
        root=root,
    )
    wrapper.load_state_dict(ckpt['model'])
    return wrapper.to(device).eval().requires_grad_(False), ckpt.get('meta', {})


def _predict_manifest_cells(wrapper, manifest, dmso_store, drug_to_idx, seed, device, *,
                            batch_conds=4, pre_sample_only=False, dmso_libraries=None, use_bf16=True, max_log1p=None):
    out = np.empty((len(manifest), N_PRED_CELLS, wrapper.config['x_dim']), dtype=np.float32)
    pools = manifest.dmso_pool_id.to_numpy()
    cids = manifest.cond_id.to_numpy(dtype=np.int64)
    drug_idxs = np.fromiter((drug_to_idx[d] for d in manifest.drug), dtype=np.int64, count=len(manifest))
    doses = manifest.dose.to_numpy(dtype=np.float32)

    wrapper.eval()
    with torch.inference_mode():
        for start in range(0, len(manifest), batch_conds):
            end = min(start + batch_conds, len(manifest))
            ctrls = np.stack([
                dmso_store.sample_pool_dense(
                    int(pools[idx]), N_PRED_CELLS,
                    np.random.default_rng([int(seed), int(cids[idx]), 29]),
                    n_genes=wrapper.config['x_dim'],
                )
                for idx in range(start, end)
            ], axis=0)
            ctrl_t = torch.from_numpy(ctrls).to(device)
            d_t = torch.as_tensor(drug_idxs[start:end], dtype=torch.long, device=device)
            z_t = torch.as_tensor(doses[start:end], dtype=torch.float32, device=device)
            cp = wrapper.sample_cells(ctrl_t, d_t, z_t, pre_sample_only=True, use_bf16=use_bf16, max_log1p=max_log1p)
            out[start:end] = cp.cpu().numpy()

    if pre_sample_only and dmso_libraries is not None:
        out = shared_poisson_from_intensity(out, pools, dmso_libraries, seed, device=device, cond_ids=cids)
    return out


class StateSTOfficialPredictor:
    """Official 3-seed predictor for native STATE-ST across all 4 protocol tasks."""

    def __init__(self, wrapper, manifest, dmso_store, drug_to_idx, device,
                 *, poisson_sensitivity=False, dmso_libraries=None, cond_batch=4, use_bf16=True, max_log1p=None):
        self.wrapper = wrapper.eval()
        self.manifest = manifest.reset_index(drop=True)
        self.ids = pd.Index(self.manifest.cond_id)
        self.dmso_store = dmso_store
        self.drug_to_idx = drug_to_idx
        self.device = device
        self.poisson_sensitivity = poisson_sensitivity
        self.dmso_libraries = dmso_libraries
        self.cond_batch = cond_batch
        self.use_bf16 = use_bf16
        self.max_log1p = max_log1p

    def __call__(self, seed, cond_ids):
        rows = self.ids.get_indexer(cond_ids)
        if np.any(rows < 0):
            raise ValueError('Requested cond_id missing from validation manifest')
        sub = self.manifest.iloc[rows]
        return _predict_manifest_cells(
            self.wrapper, sub, self.dmso_store, self.drug_to_idx, seed, self.device,
            batch_conds=self.cond_batch,
            pre_sample_only=self.poisson_sensitivity,
            dmso_libraries=self.dmso_libraries if self.poisson_sensitivity else None,
            use_bf16=self.use_bf16,
            max_log1p=self.max_log1p,
        )


def train_state_st(
    root=DEFAULT_ROOT,
    out_dir=None,
    *,
    mode='full',
    preset='A_st_h512_L4_s64',
    max_steps=96000,
    scheduler_max_steps=None,
    sets_per_batch=8,
    num_workers=4,
    eval_every=4000,
    seed=42,
    use_bf16=True,
    device='cuda',
):
    if preset not in STATE_ST_PRESETS:
        raise ValueError(f'Unknown STATE-ST preset {preset!r}; expected {tuple(STATE_ST_PRESETS)}')
    sched_t_max = int(scheduler_max_steps) if scheduler_max_steps is not None else int(max_steps)
    if sched_t_max <= 0:
        raise ValueError(f'scheduler_max_steps must be > 0, got {sched_t_max}')
    root = Path(root)
    gen = root / GEN_DIR
    out_dir = Path(out_dir) if out_dir is not None else root / 'Runs' / 'Baselines_v2' / f'state_st_{mode}_{preset}'
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)

    with np.load(gen / 'drug_features' / NATIVE_DRUG_FILE) as df:
        drug_labels = df['drug_labels']
        splits = df['splits']
        fcfp4 = df['prnet_fcfp4']
    drug_to_idx = {str(lbl): i for i, lbl in enumerate(drug_labels)}

    conditions = pd.read_parquet(gen / 'cohort' / 'conditions.parquet')
    dmso_pools = pd.read_parquet(gen / 'cohort' / 'dmso_pools.parquet')
    dmso_store = DMSOPoolStore(gen / 'summaries' / 'dmso_tv_csr', dmso_pools, allowed_roles=('train',))

    internal_cache_npz = None
    internal_manifest = None
    pca = None
    allowed_cond_ids = None
    if mode == 'internal':
        split_path = out_dir.parent / 'internal_splits.parquet'
        internal_df = pd.read_parquet(split_path) if split_path.is_file() else build_internal_splits(conditions, seed=42)
        if not split_path.is_file():
            internal_df.to_parquet(split_path, index=False)
        allowed_cond_ids = internal_df[internal_df.internal_role == 'internal_train'].cond_id.to_numpy()
        cache_npz_path = out_dir.parent / 'internal_val_cache.npz'
        if not cache_npz_path.is_file():
            build_internal_val_cache(root, cache_npz_path, internal_df, dmso_store, seed=42)
        internal_cache_npz = np.load(cache_npz_path)
        internal_manifest = pd.read_parquet(cache_npz_path.with_suffix('.parquet')).sort_values('local_idx')
        with np.load(gen / 'eval_reference' / 'pca_64.npz') as arc:
            pca = {k: arc[k] for k in ('center', 'basis', 'scale', 'directions')}
        unseen_drugs = set(internal_df[internal_df.internal_role == 'internal_new_drug'].drug.unique())
        unseen_drug_idx = drug_to_idx[sorted(unseen_drugs)[0]]
    else:
        unseen_drug_idx = [i for i, s in enumerate(splits) if str(s) == 'validation'][0]

    torch.manual_seed(seed)
    preset_cfg = dict(STATE_ST_PRESETS[preset])
    wrapper = NativeStateSTWrapper(fcfp4, preset_cfg=preset_cfg, init_from=None, root=root).to(device)
    n_params = sum(p.numel() for p in wrapper.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(wrapper.parameters(), lr=wrapper.config['lr'], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=sched_t_max, eta_min=wrapper.config['lr'] * 0.05)

    t0 = time.time()
    step = 0
    cells_drawn = 0
    source_cell_draws = 0
    padded_draws = 0
    omitted_tail_cells = 0
    seen_conds = set()
    epoch = 0
    best_sel = -1e9
    saved_best_this_run = False
    if mode == 'internal':
        (out_dir / 'best.pt').unlink(missing_ok=True)
    history = []
    loss_acc = []
    gate_result = None
    set_len = int(wrapper.config['cell_set_len'])

    while step < max_steps:
        ds = ConditionSetTahoeDataset(
            gen / 'cohort', conditions, drug_to_idx, dmso_store=dmso_store,
            allowed_cond_ids=allowed_cond_ids, set_len=set_len,
            sets_per_batch=sets_per_batch, pad_partial_after_full=False,
            seed=seed, epoch=epoch,
        )
        loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=num_workers,
                                             prefetch_factor=2 if num_workers else None)
        batches_this_epoch = 0
        for batch in loader:
            if batch.get('stats_only', False):
                omitted_tail_cells += int(batch.get('omitted_tail_cells', 0))
                continue
            batches_this_epoch += 1
            if gate_result is None:
                devs = [device] if device.type == 'cuda' else []
                with torch.random.fork_rng(devices=devs):
                    gate_result = verify_state_st_implementation_gate(
                        wrapper, batch, unseen_drug_idx=unseen_drug_idx, swap_drug_idx=unseen_drug_idx,
                    )
                print(f'[STATE-ST {mode} {preset}] impl_gate PASSED: parity={gate_result["parity_diff"]:.2e} '
                      f'perm={gate_result["perm_equivariance_diff"]:.2e} swap={gate_result["swap_diff"]:.4f} '
                      f'energy={gate_result["energy_loss"]:.4f}', flush=True)

            wrapper.train()
            x_ctrl = batch['x_ctrl'].to(device, non_blocking=True)
            x_pert = batch['x_pert'].to(device, non_blocking=True)
            d_idx = batch['drug_idx'].to(device, non_blocking=True)
            dose = batch['dose'].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(use_bf16 and device.type == 'cuda')):
                pred = wrapper(x_ctrl, d_idx, dose, padded=True)
            loss = wrapper.compute_loss(pred, x_pert, cond_ids=batch.get('cond_id'))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            step += 1
            cells_drawn += int(x_pert.shape[0] * x_pert.shape[1])
            source_cell_draws += int(batch.get('source_cell_draws', x_pert.shape[0] * x_pert.shape[1]))
            padded_draws += int(batch.get('padded_draws', 0))
            omitted_tail_cells += int(batch.get('omitted_tail_cells', 0))
            if 'cond_id' in batch:
                seen_conds.update(batch['cond_id'].tolist())
            loss_acc.append(float(loss.item()))

            if step % 250 == 0 or step == max_steps:
                elapsed = time.time() - t0
                avg_l = float(np.mean(loss_acc)) if loss_acc else float('nan')
                loss_acc.clear()
                print(f'[STATE-ST {mode} {preset}] step={step}/{max_steps} epoch={epoch} '
                      f'cells={cells_drawn:,} src_draws={source_cell_draws:,} '
                      f'cps={cells_drawn/elapsed:.0f} energy={avg_l:.4f}', flush=True)

            if mode == 'internal' and (step % eval_every == 0 or step == max_steps):
                pred_cp = _predict_manifest_cells(
                    wrapper, internal_manifest, dmso_store, drug_to_idx, 71042, device, use_bf16=use_bf16
                )
                ev = score_internal_cache(internal_cache_npz, internal_manifest, pred_cp, pca)
                sel = ev['mean_selection_index']
                history.append(dict(step=step, mean_selection_index=sel, tasks=ev['tasks']))
                print(f'[STATE-ST {mode} {preset}] internal_eval step={step} sel={sel:.3f} '
                      + ' '.join(f'{k}={v["selection_index"]:.2f}' for k, v in ev['tasks'].items()), flush=True)
                if sel is not None and math.isfinite(float(sel)) and float(sel) > best_sel:
                    best_sel = float(sel)
                    saved_best_this_run = True
                    _save_state_st_checkpoint(out_dir / 'best.pt', wrapper,
                                              dict(step=step, cells_drawn=cells_drawn, best_sel=best_sel, preset=preset))

            if step >= max_steps:
                break
        if batches_this_epoch == 0:
            raise RuntimeError(f'ConditionSetTahoeDataset yielded 0 batches on epoch {epoch}')
        epoch += 1

    elapsed = time.time() - t0
    if mode == 'internal' and (not saved_best_this_run or not math.isfinite(best_sel) or not (out_dir / 'best.pt').is_file()):
        raise RuntimeError(f'STATE-ST Stage A ({preset}) produced no valid finite best.pt')
    meta = dict(
        model='STATE-ST', mode=mode, preset=preset, init_from=None, seed=int(seed),
        surrogate_objective_name='wave1_internal_fast_surrogate_index' if mode == 'internal' else None,
        steps=step, scheduler_max_steps=sched_t_max, epochs_started=epoch,
        pad_partial_after_full=False,
        min_cond_cells=16,
        saved_best_this_run=bool(saved_best_this_run) if mode == 'internal' else True,
        cells_drawn=int(cells_drawn),
        source_cell_draws=int(source_cell_draws),
        padded_draws=int(padded_draws),
        padded_draw_fraction=float(padded_draws / max(cells_drawn, 1)),
        omitted_tail_cells=int(omitted_tail_cells),
        distinct_conditions_seen=int(len(seen_conds)),
        wall_seconds=float(elapsed), gpu_hours=float(elapsed / 3600.0),
        n_trainable_params=int(n_params), best_internal_sel=float(best_sel) if mode == 'internal' else None,
        impl_gate=gate_result, history=history,
    )
    _save_state_st_checkpoint(out_dir / 'last.pt', wrapper, meta)
    if mode == 'full':
        _save_state_st_checkpoint(out_dir / 'best.pt', wrapper, meta)
    write_json(out_dir / 'train_summary.json', meta)
    return out_dir / 'best.pt'


def eval_official_state_st(root=DEFAULT_ROOT, *, ckpt, out_native, out_poisson=None, raw_out=None,
                           split='validation', device='cuda', cond_batch=4, use_bf16=True, max_log1p=None):
    spec = resolve_eval_split(split)
    root = Path(root)
    gen = root / GEN_DIR
    ref = gen / 'eval_reference' / spec['ref_name']
    manifest = pd.read_parquet(ref / 'public_manifest.parquet').sort_values('local_idx')
    dmso_pools = pd.read_parquet(gen / 'cohort' / 'dmso_pools.parquet')
    dmso_store = open_eval_dmso_store(root, split, dmso_pools)

    with np.load(gen / 'drug_features' / NATIVE_DRUG_FILE) as df:
        drug_to_idx = {str(lbl): i for i, lbl in enumerate(df['drug_labels'])}

    wrapper, meta = load_state_st_checkpoint(ckpt, device=device, root=root)
    cap_val = None if max_log1p is None else float(max_log1p)
    readout_label = ('native_log1p_relu_to_cp10k_fp32' if cap_val is None
                     else f'native_log1p_relu_to_cp10k_cap{cap_val:.2f}_sensitivity_fp32')
    predictor = StateSTOfficialPredictor(wrapper, manifest, dmso_store, drug_to_idx, torch.device(device),
                                         poisson_sensitivity=False, cond_batch=cond_batch,
                                         use_bf16=use_bf16, max_log1p=cap_val)
    report_native = evaluate_predictions(ref, predictor, scale='cp10k', batch_size=32, raw_out=raw_out)
    report_native['model_meta'] = dict(
        model='STATE-ST', split=spec['ref_name'], preset=meta.get('preset'), init_from=None, readout=readout_label,
        max_log1p=cap_val, n_params=meta.get('n_trainable_params'), gpu_hours=meta.get('gpu_hours'),
        cells_drawn=meta.get('cells_drawn'), source_cell_draws=meta.get('source_cell_draws'),
        distinct_conditions_seen=meta.get('distinct_conditions_seen'),
    )
    Path(out_native).parent.mkdir(parents=True, exist_ok=True)
    write_json(Path(out_native), report_native)

    if out_poisson is not None:
        dmso_libs, _ = load_allowed_dmso_libraries(root, allowed=spec['allowed_roles'])
        sens_pred = StateSTOfficialPredictor(wrapper, manifest, dmso_store, drug_to_idx, torch.device(device),
                                             poisson_sensitivity=True, dmso_libraries=dmso_libs,
                                             cond_batch=cond_batch, use_bf16=use_bf16, max_log1p=cap_val)
        report_pois = evaluate_predictions(ref, sens_pred, scale='cp10k', batch_size=32)
        report_pois['model_meta'] = dict(model='STATE-ST', split=spec['ref_name'], preset=meta.get('preset'),
                                         readout='shared_poisson_from_intensity', max_log1p=cap_val)
        write_json(Path(out_poisson), report_pois)
    return report_native


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    tr = sub.add_parser('train')
    tr.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    tr.add_argument('--out-dir', type=Path)
    tr.add_argument('--mode', choices=('internal', 'full'), required=True)
    tr.add_argument('--preset', default='A_st_h512_L4_s64', choices=tuple(STATE_ST_PRESETS))
    tr.add_argument('--max-steps', type=int, default=96000)
    tr.add_argument('--scheduler-max-steps', type=int, default=None)
    tr.add_argument('--sets-per-batch', type=int, default=8)
    tr.add_argument('--num-workers', type=int, default=4)
    tr.add_argument('--eval-every', type=int, default=4000)
    tr.add_argument('--seed', type=int, default=42)
    tr.add_argument('--no-bf16', action='store_true')
    tr.add_argument('--device', default='cuda')

    ev = sub.add_parser('eval')
    ev.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    ev.add_argument('--ckpt', type=Path, required=True)
    ev.add_argument('--out-native', type=Path, required=True)
    ev.add_argument('--out-poisson', type=Path)
    ev.add_argument('--raw-out', type=Path)
    ev.add_argument('--split', choices=('validation', 'test_locked'), default='validation')
    ev.add_argument('--device', default='cuda')
    ev.add_argument('--cond-batch', type=int, default=4)
    ev.add_argument('--no-bf16', action='store_true')
    ev.add_argument('--max-log1p', type=float, default=None)

    args = parser.parse_args(argv)
    if args.cmd == 'train':
        train_state_st(
            root=args.root, out_dir=args.out_dir, mode=args.mode, preset=args.preset,
            max_steps=args.max_steps, scheduler_max_steps=args.scheduler_max_steps,
            sets_per_batch=args.sets_per_batch, num_workers=args.num_workers,
            eval_every=args.eval_every, seed=args.seed, use_bf16=not args.no_bf16, device=args.device,
        )
    else:
        eval_official_state_st(
            root=args.root, ckpt=args.ckpt, out_native=args.out_native,
            out_poisson=args.out_poisson, raw_out=args.raw_out, split=args.split, device=args.device,
            cond_batch=args.cond_batch, use_bf16=not args.no_bf16, max_log1p=args.max_log1p,
        )


if __name__ == '__main__':
    main()
