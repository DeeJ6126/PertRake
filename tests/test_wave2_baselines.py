"""Expanded unit, independent-scVI, & CUDA verification tests for Wave 2 baselines."""

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from scipy import sparse

import celldrifting.baselines.chemcpa_runner as cpa_mod
import celldrifting.baselines.fingerprint_nn_runner as fnn_mod
import celldrifting.baselines.perturbnet_runner as pn_mod
import celldrifting.baselines.prnet_runner as pr_mod
import celldrifting.baselines.state_st_runner as st_mod
import celldrifting.baselines.wave2_attributions as wa_mod
from celldrifting import DEFAULT_ROOT
from celldrifting.evaluation import aggregate, metrics
from celldrifting.baselines.chemcpa_runner import mask_chemcpa_na_tasks
from celldrifting.baselines.data_stream import (
    DMSOPoolStore, StreamingTahoePertDataset, log1p_samples_to_cp10k,
    open_eval_dmso_store, resolve_eval_split, shard_file_ids)
from celldrifting.baselines.fingerprint_nn_runner import (
    FingerprintNNPredictor, compute_tanimoto_similarities)
from celldrifting.baselines.perturbnet_runner import (
    PERTURBNET_NA_TASKS, PERTURBNET_PRESETS, PERTURBNET_SUPPORTED_TASKS,
    LineConditionedSCVI, PerturbNetMorganWrapper, _predict_supported_cells,
    _save_perturbnet_checkpoint, evaluate_stage1_vae_reconstruction,
    load_perturbnet_checkpoint, mask_perturbnet_na_tasks,
    verify_perturbnet_implementation_gate)
from celldrifting.baselines.prnet_runner import NativePRnetWrapper, _save_prnet_checkpoint, load_prnet_checkpoint
from celldrifting.baselines.select_wave2 import select_stage_a_winner, verify_completed_target
from celldrifting.baselines.state_st_runner import (
    STATE_ST_PRESETS, ConditionSetTahoeDataset, NativeStateSTWrapper,
    _save_state_st_checkpoint, load_state_st_checkpoint,
    verify_state_st_implementation_gate)
from celldrifting.baselines.wave2_attributions import (
    audit_gaussian_compound_conversion, compute_gaussian_conversion_stats, load_7view_drug_matrix)
from celldrifting.evaluation.protocol import DOSES, N_PRED_CELLS, SWD_SEEDS


def _require_upstream(name):
    up = Path(DEFAULT_ROOT) / 'baselines' / 'upstream' / name
    if not up.is_dir():
        pytest.skip(f'Upstream repo {name} not present at {up}')


class _StubDMSOStore:
    def sample_pool_dense(self, pool_id, n_cells, rng, n_genes=16):
        return rng.uniform(0.0, 2.0, size=(n_cells, n_genes)).astype(np.float32)

    def sample_rows_dense(self, pool_ids, rng, n_genes=16):
        return rng.uniform(0.0, 2.0, size=(len(pool_ids), n_genes)).astype(np.float32)


class _FakeParquetFile:
    def __init__(self, path):
        self.file_id = int(Path(path).stem)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class _FakeRoleReader:
    def __init__(self, cohort_dir, roles=('train',)):
        self.paths = [Path('/tmp/0.parquet'), Path('/tmp/1.parquet')]
        self.token_map = None
        self.n_genes = 16

    def selection(self, file_id):
        if int(file_id) == 0:
            # 64 rows for cond 0 (row dests 0..63) + 6 rows for cond 1 (64..69)
            rows = np.arange(70, dtype=np.int64)
            dest = np.concatenate([np.arange(64, dtype=np.int64), np.arange(64, 70, dtype=np.int64)])
            return rows, dest
        # file 1: 6 rows for cond 2 (dests 70..75)
        return np.arange(6, dtype=np.int64), np.arange(70, 76, dtype=np.int64)


def _fake_iter_sorted_rows(parquet, rows, token_map, n_genes, read_chunk):
    fid = parquet.file_id
    rng = np.random.default_rng(1000 + fid)
    n = len(rows)
    counts = sparse.csr_matrix(rng.integers(1, 5, size=(n, n_genes), dtype=np.int32))
    libs = np.asarray(counts.sum(axis=1)).ravel()
    yield 0, n, counts, libs


def test_shared_worker_file_sharding_and_3d_cp10k_fallback():
    for salt in (17, 53, 91):
        assigned = [shard_file_ids(12, seed=42, epoch=0, worker_id=w, num_workers=4, salt=salt).tolist()
                    for w in range(4)]
        flat = [x for sub in assigned for x in sub]
        assert len(flat) == 12 and len(set(flat)) == 12 and set(flat) == set(range(12))

    a2 = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    c2 = log1p_samples_to_cp10k(a2)
    assert np.allclose(c2[0], 2500.0) and c2[1, 0] > 0.0

    a3 = np.ones((3, 5, 4), dtype=np.float32)
    a3[0, 2] = -1.0
    a3[1, 0] = 0.0
    c3 = log1p_samples_to_cp10k(a3)
    assert np.allclose(c3[0, 2], 2500.0) and np.allclose(c3[1, 0], 2500.0)
    assert np.all(c3[0, 0] > 0.0)

    with pytest.raises(ValueError, match='Non-finite'):
        log1p_samples_to_cp10k(torch.tensor([[float('nan'), 1.0]]))
    with pytest.raises(ValueError, match='Non-finite'):
        log1p_samples_to_cp10k(np.array([[float('nan'), 1.0]], dtype=np.float32))


def test_state_st_carryover_multiworker_stats_channel_and_prnet_cond_ids(monkeypatch):
    _require_upstream('STATE')
    rng = np.random.default_rng(7)
    n_genes = 16
    conds = pd.DataFrame([
        dict(cond_id=10, role='train', ls='train', ds='train', line='L0', plate='p0', drug='D0',
             parent_group='P0', dose=0.5, n_cells=96, dmso_pool_id=0, dmso_n=100, start_row=0, stop_row=96),
        dict(cond_id=11, role='train', ls='train', ds='train', line='L0', plate='p0', drug='D1',
             parent_group='P1', dose=0.5, n_cells=96, dmso_pool_id=0, dmso_n=100, start_row=96, stop_row=192),
        dict(cond_id=99, role='validation_new_drug', ls='train', ds='val', line='L0', plate='p0', drug='D2',
             parent_group='P2', dose=0.5, n_cells=50, dmso_pool_id=0, dmso_n=100, start_row=192, stop_row=242),
    ])
    d2i = {'D0': 0, 'D1': 1, 'D2': 2}
    with pytest.raises(ValueError, match='non-train'):
        ConditionSetTahoeDataset('/tmp', conds, d2i, dmso_store=_StubDMSOStore(), allowed_cond_ids=[99])

    for n_per_cond in (96, 70):
        half = n_per_cond // 2
        b1_csr = sparse.csr_matrix(rng.uniform(0.0, 2.0, size=(2 * half, n_genes)).astype(np.float32))
        b2_csr = sparse.csr_matrix(rng.uniform(0.0, 2.0, size=(2 * (n_per_cond - half), n_genes)).astype(np.float32))
        m1 = np.concatenate([np.zeros(half, dtype=np.int64), np.ones(half, dtype=np.int64)])
        m2 = np.concatenate([np.zeros(n_per_cond - half, dtype=np.int64), np.ones(n_per_cond - half, dtype=np.int64)])
        for sl in (64, 128):
            ds = ConditionSetTahoeDataset('/tmp', conds, d2i, dmso_store=_StubDMSOStore(),
                                          set_len=sl, sets_per_batch=8, min_cond_cells=16,
                                          pad_partial_after_full=True)
            carry, seen, full_cnt = {}, {}, {}
            b1 = list(ds._build_sets_from_buffer(b1_csr, m1, np.random.default_rng(1),
                                                 carry=carry, seen_counts=seen, emitted_full_sets=full_cnt, flush_carry=False))
            b2 = list(ds._build_sets_from_buffer(b2_csr, m2, np.random.default_rng(1),
                                                 carry=carry, seen_counts=seen, emitted_full_sets=full_cnt, flush_carry=True))
            all_b = [b for b in (b1 + b2) if not b.get('stats_only', False)]
            assert sum(b['source_cell_draws'] for b in all_b) == 2 * n_per_cond
            assert sum(b.get('omitted_tail_cells', 0) for b in (b1 + b2) if b.get('stats_only', False)) == 0

            ds_drop = ConditionSetTahoeDataset('/tmp', conds, d2i, dmso_store=_StubDMSOStore(),
                                               set_len=sl, sets_per_batch=8, min_cond_cells=16,
                                               pad_partial_after_full=False)
            carry2, seen2, full_cnt2 = {}, {}, {}
            d1 = list(ds_drop._build_sets_from_buffer(b1_csr, m1, np.random.default_rng(1),
                                                      carry=carry2, seen_counts=seen2, emitted_full_sets=full_cnt2, flush_carry=False))
            d2 = list(ds_drop._build_sets_from_buffer(b2_csr, m2, np.random.default_rng(1),
                                                      carry=carry2, seen_counts=seen2, emitted_full_sets=full_cnt2, flush_carry=True))
            d_all = [b for b in (d1 + d2) if not b.get('stats_only', False)]
            d_omit = sum(b.get('omitted_tail_cells', 0) for b in (d1 + d2) if b.get('stats_only', False))
            if n_per_cond == 96 and sl == 64:
                assert sum(b['source_cell_draws'] for b in d_all) == 128
                assert sum(b['padded_draws'] for b in d_all) == 0 and d_omit == 64
            elif n_per_cond == 70 and sl == 128:
                assert sum(b['source_cell_draws'] for b in d_all) == 140 and d_omit == 0

    # Multi-worker DataLoader trainer-consumer check for Astra's 64 eligible + 2x6 ineligible fixture!
    conds_om = pd.DataFrame([
        dict(cond_id=101, role='train', ls='train', ds='train', line='L0', plate='p0', drug='D0',
             parent_group='P0', dose=0.5, n_cells=64, dmso_pool_id=0, dmso_n=100, start_row=0, stop_row=64),
        dict(cond_id=102, role='train', ls='train', ds='train', line='L0', plate='p0', drug='D1',
             parent_group='P1', dose=0.5, n_cells=6, dmso_pool_id=0, dmso_n=100, start_row=64, stop_row=70),
        dict(cond_id=103, role='train', ls='train', ds='train', line='L0', plate='p0', drug='D2',
             parent_group='P2', dose=5.0, n_cells=6, dmso_pool_id=0, dmso_n=100, start_row=70, stop_row=76),
    ])
    monkeypatch.setattr(st_mod, 'RoleFileReader', _FakeRoleReader)
    monkeypatch.setattr(st_mod, '_iter_sorted_rows', _fake_iter_sorted_rows)
    monkeypatch.setattr(st_mod.pq, 'ParquetFile', _FakeParquetFile)
    for nw in (0, 2):
        ds_om = ConditionSetTahoeDataset('/tmp', conds_om, d2i, dmso_store=_StubDMSOStore(),
                                         set_len=64, sets_per_batch=8, min_cond_cells=16, shuffle_buffer=64)
        loader = torch.utils.data.DataLoader(ds_om, batch_size=None, num_workers=nw)
        opt_steps, src_draws, omitted = 0, 0, 0
        for batch in loader:
            if batch.get('stats_only', False):
                omitted += int(batch['omitted_tail_cells'])
                continue
            opt_steps += 1
            src_draws += int(batch['source_cell_draws'])
        assert opt_steps == 1 and src_draws == 64 and omitted == 12

    # StreamingTahoePertDataset PRnet branch must yield row-aligned cond_id!
    l2i = {'L0': 0}
    st_pert = StreamingTahoePertDataset('/tmp', conds, d2i, l2i, dmso_store=_StubDMSOStore(),
                                        dmso_fraction=0.0, batch_size=8)
    buf = sparse.csr_matrix(rng.uniform(0.0, 2.0, size=(12, n_genes)).astype(np.float32))
    meta = np.array([0] * 6 + [1] * 6, dtype=np.int64)
    batches = list(st_pert._yield_dense_batches(buf, meta, np.random.default_rng(3)))
    assert len(batches) == 2
    seen_cids = set()
    for b in batches:
        assert 'cond_id' in b and b['cond_id'].shape == b['dose'].shape
        for cid_v, d_v in zip(b['cond_id'].tolist(), b['drug_idx'].tolist()):
            seen_cids.add(cid_v)
            assert (cid_v == 10 and d_v == 0) or (cid_v == 11 and d_v == 1)
    assert seen_cids == {10, 11}

    fcfp = rng.integers(0, 2, size=(4, 16)).astype(np.float32)
    tiny_cfg = dict(
        hidden_dim=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, n_encoder_layers=1, n_decoder_layers=1,
        cell_set_len=8, lr=1e-3, dropout=0.0, blur=0.05,
    )
    w = NativeStateSTWrapper(fcfp, x_dim=n_genes, preset_cfg=tiny_cfg, init_from=None)
    pred = torch.rand(2, 8, n_genes)
    tgt = torch.rand(2, 8, n_genes)
    tgt[1, 0, 0] = float('nan')
    with pytest.raises(RuntimeError, match='Non-finite STATE-ST per-set Energy loss'):
        w.compute_loss(pred, tgt, cond_ids=[10, 11])
    assert torch.isfinite(w.compute_loss(pred[:1], pred[:1], cond_ids=[10]))


def test_state_st_from_scratch_256_infer_parity_and_cuda_bf16(tmp_path):
    _require_upstream('STATE')
    rng = np.random.default_rng(11)
    fcfp = rng.integers(0, 2, size=(8, 32)).astype(np.float32)
    tiny_cfg = dict(
        hidden_dim=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, n_encoder_layers=1, n_decoder_layers=1,
        cell_set_len=8, lr=1e-3, dropout=0.0, blur=0.05,
    )
    assert tuple(STATE_ST_PRESETS.keys()) == ('A_st_h512_L4_s64', 'B_st_h512_L4_s128', 'C_st_h768_L6_s64')
    with pytest.raises(ValueError, match='forbidden'):
        NativeStateSTWrapper(fcfp, x_dim=16, preset_cfg=tiny_cfg, init_from='SE-600M')

    torch.manual_seed(77)
    w_a = NativeStateSTWrapper(fcfp, x_dim=16, preset_cfg=tiny_cfg, init_from=None)
    torch.manual_seed(77)
    w_b = NativeStateSTWrapper(fcfp, x_dim=16, preset_cfg=tiny_cfg, init_from=None)
    for k in w_a.state_dict():
        assert torch.equal(w_a.state_dict()[k], w_b.state_dict()[k])

    batch = dict(
        x_ctrl=torch.rand(2, 8, 16),
        x_pert=torch.rand(2, 8, 16),
        drug_idx=torch.tensor([0, 3]),
        dose=torch.tensor([0.5, 5.0]),
        cond_id=torch.tensor([1, 2]),
    )
    gate = verify_state_st_implementation_gate(w_a, batch, unseen_drug_idx=7, swap_drug_idx=5)
    assert gate['parity_diff'] < 1e-5 and gate['perm_equivariance_diff'] < 1e-4

    with torch.no_grad():
        w_a.eval()
        o_pad = w_a(batch['x_ctrl'][:1], batch['drug_idx'][:1], batch['dose'][:1], padded=True)
        o_unpad = w_a(batch['x_ctrl'][:1], batch['drug_idx'][:1], batch['dose'][:1], padded=False)
        assert torch.allclose(o_pad, o_unpad, atol=1e-5)

    ctrl_256 = torch.rand(1, N_PRED_CELLS, 16)
    cp_256 = w_a.sample_cells(ctrl_256.squeeze(0), torch.tensor([7]), torch.tensor([0.5]))
    assert cp_256.shape == (N_PRED_CELLS, 16) and torch.isfinite(cp_256).all() and (cp_256 >= 0).all()

    if torch.cuda.is_available():
        wg = w_a.cuda().eval()
        cp_fp32 = wg.sample_cells(ctrl_256.cuda(), torch.tensor([7], device='cuda'), torch.tensor([0.5], device='cuda'), use_bf16=False)
        cp_bf16 = wg.sample_cells(ctrl_256.cuda(), torch.tensor([7], device='cuda'), torch.tensor([0.5], device='cuda'), use_bf16=True)
        assert cp_fp32.dtype == torch.float32 and cp_bf16.dtype == torch.float32
        assert float((cp_fp32 - cp_bf16).abs().mean().item()) < 0.05
        w_a.cpu()

    ckpt = tmp_path / 'st.pt'
    _save_state_st_checkpoint(ckpt, w_a, dict(preset='tiny'))
    w2, meta2 = load_state_st_checkpoint(ckpt, device='cpu')
    assert meta2['preset'] == 'tiny'
    with torch.no_grad():
        assert torch.allclose(
            w_a.eval()(batch['x_ctrl'], batch['drug_idx'], batch['dose'], padded=True),
            w2(batch['x_ctrl'], batch['drug_idx'], batch['dose'], padded=True),
            atol=1e-6,
        )


@pytest.mark.parametrize('likelihood', ['nb', 'zinb'])
def test_line_conditioned_scvi_matches_pinned_upstream_scvi_vae(tmp_path, likelihood):
    """Verify exact numerical equivalence against pinned `scvi.module.VAE` in `.scvi_ref_venv`."""
    _require_upstream('PerturbNet')
    ref_py = Path(DEFAULT_ROOT) / 'baselines' / 'upstream' / '.scvi_ref_venv' / 'bin' / 'python'
    if not ref_py.is_file():
        pytest.skip(f'Pinned scVI reference python not found at {ref_py}')

    torch.manual_seed(17)
    m = LineConditionedSCVI(x_dim=12, n_lines=3, n_latent=4, n_hidden=8, n_layers=2,
                            dropout_rate=0.0, likelihood=likelihood).eval()
    x = torch.poisson(torch.full((6, 12), 2.5))
    l_idx = torch.tensor([0, 1, 2, 0, 1, 2])
    lib = x.sum(dim=-1).clamp_min(1.0)
    with torch.no_grad():
        qm, qv, _ = m.encode(x, l_idx)
        z_fixed = torch.randn(6, 4)
        px_scale, px_rate, px_theta, px_dropout = m.decode(z_fixed, l_idx, lib)
        dist_z = torch.distributions.Normal(qm, qv.sqrt())
        prior = torch.distributions.Normal(torch.zeros_like(qm), torch.ones_like(qv))
        kl = torch.distributions.kl_divergence(dist_z, prior).sum(dim=-1)
        if likelihood == 'nb':
            dist = m._dists['NegativeBinomial'](mu=px_rate, theta=px_theta)
        else:
            dist = m._dists['ZeroInflatedNegativeBinomial'](mu=px_rate, theta=px_theta, zi_logits=px_dropout)
        recon = -dist.log_prob(x).sum(dim=-1)

    payload = dict(
        likelihood=likelihood,
        state=m.state_dict(),
        x=x, l_idx=l_idx, lib=lib, z_fixed=z_fixed,
        expected=dict(
            qm=qm, qv=qv, px_scale=px_scale, px_rate=px_rate, px_theta=px_theta,
            px_dropout=px_dropout if likelihood == 'zinb' else torch.empty(0),
            kl=kl, recon=recon,
        ),
    )
    pt_path = tmp_path / f'scvi_ref_{likelihood}.pt'
    torch.save(payload, pt_path)

    script = r'''
import sys, json, torch
from scvi.module import VAE
d = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
vae = VAE(
    n_input=12, n_batch=3, n_hidden=8, n_latent=4, n_layers=2, dropout_rate=0.0,
    gene_likelihood=d["likelihood"], dispersion="gene",
    encode_covariates=True, deeply_inject_covariates=True,
    use_observed_lib_size=True, use_batch_norm="both", use_layer_norm="none",
).eval()
sd = vae.state_dict()
src = d["state"]
with torch.no_grad():
    sd["px_r"].copy_(src["px_r"])
    for li in range(2):
        sd[f"z_encoder.encoder.fc_layers.Layer {li}.0.weight"].copy_(src[f"z_encoder_net.fc_layers.{li}.0.weight"])
        sd[f"z_encoder.encoder.fc_layers.Layer {li}.0.bias"].copy_(src[f"z_encoder_net.fc_layers.{li}.0.bias"])
        for sfx in ("weight", "bias", "running_mean", "running_var"):
            sd[f"z_encoder.encoder.fc_layers.Layer {li}.1.{sfx}"].copy_(src[f"z_encoder_net.fc_layers.{li}.1.{sfx}"])
        sd[f"decoder.px_decoder.fc_layers.Layer {li}.0.weight"].copy_(src[f"px_decoder.fc_layers.{li}.0.weight"])
        sd[f"decoder.px_decoder.fc_layers.Layer {li}.0.bias"].copy_(src[f"px_decoder.fc_layers.{li}.0.bias"])
        for sfx in ("weight", "bias", "running_mean", "running_var"):
            sd[f"decoder.px_decoder.fc_layers.Layer {li}.1.{sfx}"].copy_(src[f"px_decoder.fc_layers.{li}.1.{sfx}"])
    sd["z_encoder.mean_encoder.weight"].copy_(src["z_mean.weight"])
    sd["z_encoder.mean_encoder.bias"].copy_(src["z_mean.bias"])
    sd["z_encoder.var_encoder.weight"].copy_(src["z_logvar.weight"])
    sd["z_encoder.var_encoder.bias"].copy_(src["z_logvar.bias"])
    sd["decoder.px_scale_decoder.0.weight"].copy_(src["px_scale_head.weight"])
    sd["decoder.px_scale_decoder.0.bias"].copy_(src["px_scale_head.bias"])
    if d["likelihood"] == "zinb":
        sd["decoder.px_dropout_decoder.weight"].copy_(src["px_dropout_head.weight"])
        sd["decoder.px_dropout_decoder.bias"].copy_(src["px_dropout_head.bias"])
    inf = vae.inference(d["x"], d["l_idx"][:, None])
    gen = vae.generative(d["z_fixed"], torch.log(d["lib"][:, None]), d["l_idx"][:, None])
    loss_out = vae.loss({"X": d["x"], "batch": d["l_idx"][:, None]}, {"z": d["z_fixed"], "qz": inf["qz"], "ql": inf["ql"], "library": torch.log(d["lib"][:, None])}, gen)
    diffs = {
        "qm": float((inf["qz"].loc - d["expected"]["qm"]).abs().max()),
        "qv": float((inf["qz"].scale.pow(2) - d["expected"]["qv"]).abs().max()),
        "px_scale": float((gen["px"].mu / d["lib"][:, None] - d["expected"]["px_scale"]).abs().max()),
        "px_rate": float((gen["px"].mu - d["expected"]["px_rate"]).abs().max()),
        "px_theta": float((gen["px"].theta - d["expected"]["px_theta"]).abs().max()),
        "recon": float((loss_out.reconstruction_loss["reconstruction_loss"] - d["expected"]["recon"]).abs().max()),
        "kl": float((loss_out.kl_local["kl_divergence_z"] - d["expected"]["kl"]).abs().max()),
    }
    if d["likelihood"] == "zinb":
        diffs["px_dropout"] = float((gen["px"].zi_logits - d["expected"]["px_dropout"]).abs().max())
print(json.dumps(diffs))
'''
    proc = subprocess.run([str(ref_py), '-c', script, str(pt_path)], capture_output=True, text=True, check=True)
    diffs = json.loads(proc.stdout.strip().splitlines()[-1])
    for k, val in diffs.items():
        assert val < 1e-5, f'scvi.module.VAE mismatch on {k}: {val}'


@pytest.mark.parametrize('preset_key,likelihood', [('A_pn_z10_nb', 'nb'), ('B_pn_z10_zinb', 'zinb')])
def test_perturbnet_nb_zinb_gates_zinb_logspace_and_bitwise_invariance(tmp_path, preset_key, likelihood):
    _require_upstream('PerturbNet')
    rng = np.random.default_rng(23)
    fcfp = rng.integers(0, 2, size=(10, 32)).astype(np.float32)
    cfg = dict(
        n_latent=6, n_hidden=16, n_layers=1, dropout_rate=0.0,
        likelihood=likelihood, flow_n_flows=2, flow_hidden_dim=16,
        flow_hidden_depth=1, flow_emb_dim=8, scvi_lr=1e-3, flow_lr=1e-4,
    )
    assert preset_key in PERTURBNET_PRESETS
    torch.manual_seed(55)
    w = PerturbNetMorganWrapper(fcfp, n_lines=4, x_dim=16, preset_cfg=cfg)
    torch.manual_seed(55)
    w_dup = PerturbNetMorganWrapper(fcfp, n_lines=4, x_dim=16, preset_cfg=cfg)
    for k in w.state_dict():
        assert torch.equal(w.state_dict()[k], w_dup.state_dict()[k])

    x_counts = torch.poisson(torch.full((8, 16), 2.5))
    batch = dict(
        x_counts=x_counts,
        library=x_counts.sum(dim=-1).clamp_min(1.0),
        drug_idx=torch.tensor([0, 1, 2, 3, 4, 5, 6, 7]),
        line_idx=torch.tensor([0, 1, 2, 3, 0, 1, 2, 3]),
        dose=torch.tensor([0.05, 0.5, 5.0, 0.05, 0.5, 5.0, 0.0, 0.5]),
    )
    gate = verify_perturbnet_implementation_gate(w, batch, unseen_drug_idx=9, swap_drug_idx=8)
    assert gate['cinn_invert_max_err'] < 1e-4 and gate['shared_noise_swap_diff'] > 1e-5
    rec = evaluate_stage1_vae_reconstruction(w, [batch], torch.device('cpu'))
    assert rec['evaluation_scope'] == 'training_batches_reconstruction_diagnostic'
    assert np.isfinite(rec['recon_nll']) and np.isfinite(rec['sampled_zero_frac'])

    w.scvi.eval(); w.flow.train(); _ = w.flow_nll_step(batch['x_counts'], batch['drug_idx'], batch['dose'], batch['line_idx'])
    ckpt = tmp_path / f'{preset_key}.pt'
    _save_perturbnet_checkpoint(ckpt, w, ['L0', 'L1', 'L2', 'L3'], dict(preset=preset_key))
    w2, lines2, _ = load_perturbnet_checkpoint(ckpt, device='cpu')
    assert lines2 == ['L0', 'L1', 'L2', 'L3']

    if likelihood == 'zinb':
        with torch.no_grad():
            z = torch.zeros(2, 6)
            li = torch.tensor([0, 1])
            libs = torch.tensor([20.0, 20.0])
            w2.scvi.px_dropout_head.weight.zero_()
            for hi in (15.0, 20.0, 50.0):
                w2.scvi.px_dropout_head.bias.fill_(hi)
                exp_cp = w2.scvi.sample_from_z(z, li, libs, pre_sample_only=True)
                assert torch.isfinite(exp_cp).all() and torch.allclose(exp_cp.sum(dim=-1), torch.tensor([10000.0, 10000.0]), atol=1e-2)
            w2.scvi.px_dropout_head.bias.copy_(torch.tensor([-8.0] * 8 + [20.0] * 8))
            exp_asym = w2.scvi.sample_from_z(z, li, libs, pre_sample_only=True)
            assert exp_asym[:, :8].sum() > exp_asym[:, 8:].sum() * 1000.0
            w2.scvi.px_dropout_head.bias.fill_(20.0)
            normed, n_zero = w2.scvi.sample_from_z(z, li, libs, pre_sample_only=False, track_zero_fallbacks=True)
            assert n_zero == 2 and torch.allclose(normed.sum(dim=-1), torch.tensor([10000.0, 10000.0]), atol=1e-2)

    dmso_libs = {0: np.array([30.0, 40.0, 50.0], dtype=np.float32)}
    d2i = {f'D{i}': i for i in range(10)}
    l2i = {f'L{i}': i for i in range(4)}
    m1 = pd.DataFrame([
        dict(cond_id=201, task='new_drug', drug='D0', line='L0', dose=0.5, dmso_pool_id=0),
        dict(cond_id=202, task='combo', drug='D1', line='L1', dose=5.0, dmso_pool_id=0),
        dict(cond_id=203, task='new_line', drug='D2', line='L2', dose=0.05, dmso_pool_id=0),
        dict(cond_id=204, task='combo', drug='D3', line='L3', dose=0.5, dmso_pool_id=0),
    ])
    m2 = m1.iloc[[3, 0, 2, 1]].reset_index(drop=True)
    for pre, shared in [(False, None), (True, dmso_libs)]:
        p_bs1 = _predict_supported_cells(w2, m1, dmso_libs, d2i, l2i, 123, torch.device('cpu'),
                                         batch_conds=1, pre_sample_only=pre, shared_dmso_libs=shared)
        p_bs4 = _predict_supported_cells(w2, m1, dmso_libs, d2i, l2i, 123, torch.device('cpu'),
                                         batch_conds=4, pre_sample_only=pre, shared_dmso_libs=shared)
        p_rev = _predict_supported_cells(w2, m2, dmso_libs, d2i, l2i, 123, torch.device('cpu'),
                                         batch_conds=2, pre_sample_only=pre, shared_dmso_libs=shared)
        assert np.array_equal(p_bs1, p_bs4)
        assert np.array_equal(p_bs1[0], p_rev[1])
        assert np.array_equal(p_bs1[1], p_rev[3])
        assert np.array_equal(p_bs1[3], p_rev[0])


def test_perturbnet_na_invariance_gaussian_stats_and_prnet_7view_full_width(tmp_path):
    n_genes = 12
    rng = np.random.default_rng(123)
    tasks = ['new_drug', 'new_line', 'combo', 'double_new']
    rows = []
    cid = 0
    for ti, task in enumerate(tasks):
        for li in range(2):
            for pi in range(2):
                for dose in DOSES:
                    rows.append(dict(
                        local_idx=cid, cond_id=100 + cid, role=f'validation_{task}', task=task,
                        is_supplement=False, line=f'line_{li}', plate='plate1',
                        drug=f'drug_{pi}', parent_group=f'pg_{pi}', dose=dose,
                        n_cells=10, dmso_pool_id=0, dmso_n=20, m_swd=8,
                    ))
                    cid += 1
    manifest = pd.DataFrame(rows)
    real = rng.uniform(1.0, 10.0, size=(len(manifest), n_genes))
    dmso = rng.uniform(1.0, 10.0, size=(1, n_genes))
    baseline = rng.uniform(1.0, 10.0, size=(len(manifest), n_genes))

    def _run_score(na_fill):
        tables = {}
        gene_pat = np.linspace(0.5, 2.5, n_genes, dtype=np.float32)
        for seed in SWD_SEEDS:
            pred = np.full((len(manifest), N_PRED_CELLS, n_genes), 3.0, dtype=np.float32)
            for row in manifest.itertuples(index=False):
                if row.task not in PERTURBNET_NA_TASKS:
                    pred[row.local_idx] = gene_pat * (1.0 + 0.2 * (row.local_idx % 5)) + (row.local_idx % 3) * 0.1
            na_mask = manifest.task.isin(PERTURBNET_NA_TASKS).to_numpy()
            pred[na_mask] = na_fill
            means = pred.mean(axis=1)
            errs = {k: np.empty((len(manifest), 2)) for k in ('population_log1p_mae', 'swd', 'deg_log1p_rmse', 'deg_sign_acc')}
            for i in range(len(manifest)):
                errs['population_log1p_mae'][i] = metrics.mae(np.log1p(means[i]), np.log1p(real[i])), metrics.mae(np.log1p(baseline[i]), np.log1p(real[i]))
                errs['deg_log1p_rmse'][i] = 0.2, 0.3
                errs['deg_sign_acc'][i] = 0.75, np.nan
                errs['swd'][i] = float(np.mean(np.abs(means[i] - real[i]))), 1.0
            tbl = metrics.condition_tables(manifest, errs)
            tbl.update(metrics.group_metrics(manifest, means, real, dmso))
            tables[seed] = tbl
        return mask_perturbnet_na_tasks(aggregate.aggregate_scores(tables))

    rep_a = _run_score(3.0)
    rep_b = _run_score(999.0)
    assert rep_a['overall_score'] is None and rep_b['overall_score'] is None
    assert rep_a['tasks']['new_line'] is None and rep_a['tasks']['double_new'] is None
    for tk in PERTURBNET_SUPPORTED_TASKS:
        assert rep_a['tasks'][tk]['score'] is not None and np.isfinite(rep_a['tasks'][tk]['score'])
        assert rep_a['tasks'][tk]['score'] == pytest.approx(rep_b['tasks'][tk]['score'], abs=1e-9)

    stats = compute_gaussian_conversion_stats(np.full((4, 16), 0.2, dtype=np.float32), np.full((4, 16), 0.5, dtype=np.float32))
    assert 0.0 < stats['frac_neg_samp'] < 1.0 and stats['pre_norm_cp10k_row_sum_samp_mean'] > stats['pre_norm_cp10k_row_sum_mu_mean']

    _require_upstream('PRnet')
    feat_dir = Path(DEFAULT_ROOT) / 'ProcessedData' / 'tahoe_full_gen' / 'drug_features'
    if (feat_dir / 'rdkit_features.npz').is_file() and (feat_dir / 'pretrained_chem.npz').is_file():
        mat7, labels7 = load_7view_drug_matrix(DEFAULT_ROOT, normalize_per_view=True)
        assert mat7.shape == (376, 5986) and len(labels7) == 376 and np.isfinite(mat7).all()
        pr7 = NativePRnetWrapper(mat7, x_dim=32, hidden_layer_sizes=[256], n_dim=4, z_dimension=8, adaptor_layer_sizes=[16], comb_dimension=16)
        pr7.train()
        x_ctrl = torch.rand(4, 32)
        x_tgt = torch.rand(4, 32)
        d_idx = torch.tensor([0, 1, 2, 3])
        dose = torch.tensor([0.5, 5.0, 0.05, 0.5])
        noise = torch.randn(4, 4)
        mean, var = pr7(x_ctrl, d_idx, dose, noise=noise)
        loss = nn.GaussianNLLLoss()(mean, x_tgt, var)
        assert torch.isfinite(loss)
        loss.backward()
        p7_ckpt = tmp_path / 'pr7.pt'
        _save_prnet_checkpoint(p7_ckpt, pr7, dict(hidden_dim=256))
        pr7_re, _ = load_prnet_checkpoint(p7_ckpt, device='cpu')
        assert pr7_re.fcfp4.shape == (376, 5986)
        with torch.no_grad():
            pr7.eval()
            m1, v1 = pr7(x_ctrl, d_idx, dose, noise=noise)
            m2, v2 = pr7_re(x_ctrl, d_idx, dose, noise=noise)
            assert torch.allclose(m1, m2, atol=1e-6) and torch.allclose(v1, v2, atol=1e-6)


def test_select_wave2_stageA_winner_and_failures(tmp_path):
    st_specs = [
        ('A_st_h512_L4_s64', 55.0, 45_000_000),
        ('B_st_h512_L4_s128', 58.2, 46_000_000),
        ('C_st_h768_L6_s64', 58.2, 94_000_000),
    ]
    for preset, sel, n_p in st_specs:
        d = tmp_path / f'state_st_stageA_{preset}'
        d.mkdir(parents=True)
        (d / 'best.pt').write_bytes(b'ok')
        (d / 'train_summary.json').write_text(json.dumps(dict(
            model='STATE-ST', mode='internal', preset=preset, seed=42, steps=12000,
            surrogate_objective_name='wave1_internal_fast_surrogate_index',
            best_internal_sel=sel, n_trainable_params=n_p, gpu_hours=0.2,
        )), encoding='utf-8')
    res = select_stage_a_winner('state', tmp_path)
    # Tie on 58.2 between B (46M) and C (94M) resolves in favor of fewer params (B, bs=4).
    assert res['winner_preset'] == 'B_st_h512_L4_s128' and res['winner_sets_per_batch'] == 4
    assert (tmp_path / 'state_stageA_selection.json').is_file()

    # Reject short/smoke run or mismatched preset or mismatched seed or +inf.
    bad_dir = tmp_path / 'state_st_stageA_A_st_h512_L4_s64'
    orig_txt = (bad_dir / 'train_summary.json').read_text(encoding='utf-8')
    (bad_dir / 'train_summary.json').write_text(json.dumps(dict(
        model='STATE-ST', mode='internal', preset='A_st_h512_L4_s64', seed=42, steps=50,
        surrogate_objective_name='wave1_internal_fast_surrogate_index', best_internal_sel=99.0, n_trainable_params=100,
    )), encoding='utf-8')
    with pytest.raises(ValueError, match='steps mismatch'):
        select_stage_a_winner('state', tmp_path)

    (bad_dir / 'train_summary.json').write_text(json.dumps(dict(
        model='STATE-ST', mode='internal', preset='WRONG_PRESET', seed=42, steps=12000,
        surrogate_objective_name='wave1_internal_fast_surrogate_index', best_internal_sel=99.0, n_trainable_params=100,
    )), encoding='utf-8')
    with pytest.raises(ValueError, match='preset mismatch'):
        select_stage_a_winner('state', tmp_path)

    (bad_dir / 'train_summary.json').write_text(json.dumps(dict(
        model='STATE-ST', mode='internal', preset='A_st_h512_L4_s64', seed=7, steps=12000,
        surrogate_objective_name='wave1_internal_fast_surrogate_index', best_internal_sel=99.0, n_trainable_params=100,
    )), encoding='utf-8')
    with pytest.raises(ValueError, match='seed mismatch'):
        select_stage_a_winner('state', tmp_path)
    (bad_dir / 'train_summary.json').write_text(orig_txt, encoding='utf-8')

    # Stage B / eval config binding & incomplete gaussian audit checks.
    st_full = tmp_path / 'state_st_full'
    st_full.mkdir()
    (st_full / 'best.pt').write_bytes(b'ok')
    (st_full / 'train_summary.json').write_text(json.dumps(dict(
        model='STATE-ST', mode='full', preset='A_st_h512_L4_s64', seed=42, steps=96000,
    )), encoding='utf-8')
    with pytest.raises(ValueError, match='preset mismatch'):
        verify_completed_target('state_full', st_full, preset='B_st_h512_L4_s128', steps=96000, seed=42)
    verify_completed_target('state_full', st_full, preset='A_st_h512_L4_s64', steps=96000, seed=42)

    audit_p = tmp_path / 'ga.json'
    audit_p.write_text(json.dumps(dict(training_data_conversion_diagnostic=dict(PRnet={}))), encoding='utf-8')
    with pytest.raises(ValueError, match='Incomplete gaussian audit'):
        verify_completed_target('gaussian_audit', audit_p)

    # Corrupt PerturbNet Stage A summaries with inf / NaN or wrong steps -> must fail loudly.
    for preset, sel in [('A_pn_z10_nb', 50.0), ('B_pn_z10_zinb', float('inf')), ('C_pn_z32_nb', 49.0)]:
        d = tmp_path / f'perturbnet_stageA_{preset}'
        d.mkdir(parents=True)
        (d / 'best.pt').write_bytes(b'ok')
        (d / 'train_summary.json').write_text(json.dumps(dict(
            model='PerturbNet-Morgan', mode='internal', preset=preset, seed=42,
            scvi_steps=8000, flow_steps=12000,
            surrogate_objective_name='wave1_internal_fast_surrogate_index',
            best_internal_sel=sel, n_trainable_params=5_000_000,
        )), encoding='utf-8')
    with pytest.raises(ValueError, match='Invalid best_internal_sel'):
        select_stage_a_winner('perturbnet', tmp_path)

    with pytest.raises(FileNotFoundError, match='Missing summary'):
        select_stage_a_winner('state', tmp_path / 'nonexistent')


def test_audit_gaussian_compound_conversion_executes_both_branches_cleanly(tmp_path, monkeypatch):
    gen = tmp_path / 'ProcessedData' / 'tahoe_full_gen'
    v2 = tmp_path / 'Runs' / 'Baselines_v2'
    (gen / 'eval_reference').mkdir(parents=True)
    (gen / 'cohort').mkdir(parents=True)
    (gen / 'drug_features').mkdir(parents=True)
    (v2 / 'prnet_full').mkdir(parents=True)
    (v2 / 'chemcpa_v2_full').mkdir(parents=True)
    (v2 / 'prnet_full' / 'best.pt').write_bytes(b'ok')
    (v2 / 'chemcpa_v2_full' / 'best.pt').write_bytes(b'ok')

    np.savez(v2 / 'internal_val_cache.npz', dummy=np.zeros((1,), dtype=np.float32))
    pd.DataFrame([
        dict(local_idx=0, cond_id=100, internal_role='internal_new_drug', dmso_pool_id=0, drug='D0', line='L0', dose=0.5),
        dict(local_idx=1, cond_id=101, internal_role='internal_combo', dmso_pool_id=0, drug='D1', line='L1', dose=5.0),
    ]).to_parquet(v2 / 'internal_val_cache.parquet', index=False)
    np.savez(
        gen / 'eval_reference' / 'pca_64.npz',
        center=np.zeros((14000,), dtype=np.float32),
        basis=np.ones((14000, 4), dtype=np.float32) * 0.01,
        scale=np.ones((4,), dtype=np.float32),
        directions=np.eye(4, dtype=np.float32),
    )
    pd.DataFrame([dict(dmso_pool_id=0, role='train')]).to_parquet(gen / 'cohort' / 'dmso_pools.parquet', index=False)
    np.savez(gen / 'drug_features' / 'baseline_native_drugs.npz', drug_labels=np.array(['D0', 'D1']))

    class _DummyPoolStore:
        def __init__(self, *_a, **_kw):
            pass

        def sample_pool_dense(self, pool_id, n_cells, rng, n_genes=14000):
            return np.zeros((n_cells, n_genes), dtype=np.float32)

    class _DummyPRnet:
        config = dict(x_dim=14000, n_dim=4)

        def __call__(self, c_t, d_t, z_t, noise=None):
            m = torch.full((c_t.shape[0], 14000), 0.1, dtype=torch.float32)
            v = torch.full((c_t.shape[0], 14000), 0.2, dtype=torch.float32)
            return m, v

    class _DummyChemCPA:
        config = dict(x_dim=14000)

        def __call__(self, c_t, d_t, z_t, l_t):
            m = torch.full((c_t.shape[0], 14000), 0.1, dtype=torch.float32)
            v = torch.full((c_t.shape[0], 14000), 0.2, dtype=torch.float32)
            return m, v, None

    monkeypatch.setattr(wa_mod, 'DMSOPoolStore', _DummyPoolStore)
    monkeypatch.setattr(wa_mod, '_sample_single_cell_observed_cp10k',
                        lambda *_a, **_kw: np.full((2, N_PRED_CELLS, 14000), 10000.0 / 14000.0, dtype=np.float32))
    monkeypatch.setattr(wa_mod, 'load_prnet_checkpoint', lambda *_a, **_kw: (_DummyPRnet(), {}))
    monkeypatch.setattr(wa_mod, 'load_chemcpa_checkpoint', lambda *_a, **_kw: (_DummyChemCPA(), ['L0', 'L1'], {}))
    monkeypatch.setattr(wa_mod, 'score_internal_cache',
                        lambda _c, _m, _p, _pca, tasks=None: dict(mean_selection_index=50.0, tasks={}))

    out_json = v2 / 'gaussian_conversion_audit.json'
    res = audit_gaussian_compound_conversion(root=tmp_path, out_json=out_json, device='cpu')
    assert 'PRnet' in res['training_data_conversion_diagnostic']
    assert 'chemCPA_v2' in res['training_data_conversion_diagnostic']
    verify_completed_target('gaussian_audit', out_json)


def test_log1p_cap_and_state_scheduler_horizon_kwargs(monkeypatch):
    vals_t = torch.tensor([[0.0, 9.5, 12.0]], dtype=torch.float32)
    vals_n = vals_t.numpy().copy()
    cp_def_t = log1p_samples_to_cp10k(vals_t)
    cp_def_n = log1p_samples_to_cp10k(vals_n)
    assert torch.allclose(cp_def_t, torch.from_numpy(cp_def_n), atol=1e-3)
    assert float(cp_def_t[0, 1]) == pytest.approx(float(np.expm1(9.5)), rel=1e-4)
    assert float(cp_def_t[0, 2]) == pytest.approx(float(np.expm1(11.5)), rel=1e-4)

    cap_phys = math.log1p(10000.0)
    cp_phys_t = log1p_samples_to_cp10k(vals_t, max_log1p=cap_phys)
    cp_phys_n = log1p_samples_to_cp10k(vals_n, max_log1p=cap_phys)
    assert torch.allclose(cp_phys_t, torch.from_numpy(cp_phys_n), atol=1e-3)
    assert float(cp_phys_t[0, 1]) == pytest.approx(10000.0, abs=1e-2)
    assert float(cp_phys_t[0, 2]) == pytest.approx(10000.0, abs=1e-2)
    with pytest.raises(ValueError, match='max_log1p'):
        log1p_samples_to_cp10k(vals_t, max_log1p=0.0)

    captured = {}
    monkeypatch.setattr(st_mod, 'train_state_st', lambda **kw: captured.update(train=kw))
    monkeypatch.setattr(st_mod, 'eval_official_state_st', lambda **kw: captured.update(eval=kw))
    st_mod.main([
        'train', '--mode', 'full', '--preset', 'B_st_h512_L4_s128',
        '--max-steps', '6000', '--scheduler-max-steps', '12000',
        '--sets-per-batch', '4', '--seed', '42',
    ])
    assert captured['train']['max_steps'] == 6000
    assert captured['train']['scheduler_max_steps'] == 12000
    st_mod.main([
        'eval', '--ckpt', '/tmp/best.pt', '--out-native', '/tmp/out.json',
        '--no-bf16', '--max-log1p', str(cap_phys),
    ])
    assert captured['eval']['use_bf16'] is False
    assert captured['eval']['max_log1p'] == pytest.approx(cap_phys, rel=1e-9)


def test_fingerprint_nn_tanimoto_and_zero_leakage():
    fcfp = np.array([
        [1, 1, 0, 0],  # D0 train
        [0, 0, 1, 1],  # D1 train
        [1, 1, 1, 0],  # D2 unseen query -> T(D2,D0)=2/3, T(D2,D1)=1/4
    ], dtype=np.float32)
    sims = compute_tanimoto_similarities(fcfp[2], fcfp[:2])
    assert sims[0] == pytest.approx(2.0 / 3.0) and sims[1] == pytest.approx(1.0 / 4.0)

    conds = pd.DataFrame([
        dict(cond_id=10, role='train', line='L0', drug='D0', dose=0.5, dmso_pool_id=0),
        dict(cond_id=11, role='train', line='L0', drug='D1', dose=0.5, dmso_pool_id=0),
        dict(cond_id=99, role='validation_new_drug', line='L0', drug='D2', dose=0.5, dmso_pool_id=0),
    ])
    d2i = {'D0': 0, 'D1': 1, 'D2': 2}
    dmso_means = np.full((1, 4), 100.0, dtype=np.float32)
    train_cids = np.array([10, 11], dtype=np.int64)
    train_means = np.array([[200.0, 100.0, 100.0, 100.0], [100.0, 200.0, 100.0, 100.0]], dtype=np.float32)

    with pytest.raises(ValueError, match='non-train'):
        FingerprintNNPredictor(
            fcfp4=fcfp, drug_to_idx=d2i, drug_labels=['D0', 'D1', 'D2'],
            conditions_df=conds, train_cond_ids=train_cids, train_pert_means=train_means,
            dmso_means=dmso_means, dmso_store=_StubDMSOStore(), allowed_cond_ids=[99],
        )

    q_manifest = pd.DataFrame([dict(cond_id=99, drug='D2', line='L0', dose=0.5, dmso_pool_id=0)])
    for space in ('cp10k', 'log1p'):
        p1 = FingerprintNNPredictor(
            fcfp4=fcfp, drug_to_idx=d2i, drug_labels=['D0', 'D1', 'D2'],
            conditions_df=conds, train_cond_ids=train_cids, train_pert_means=train_means,
            dmso_means=dmso_means, dmso_store=_StubDMSOStore(), k=1, space=space,
        )
        d_vec = p1.lookup_delta('D2', 'L0', 0.5)
        assert d_vec[0] > d_vec[1]  # picked nearest D0 over D1
        cells = p1.predict_manifest(q_manifest, seed=71042)
        assert cells.shape == (1, N_PRED_CELLS, 4) and np.isfinite(cells).all() and np.all(cells >= 0.0)
        assert np.allclose(cells.sum(axis=-1), 10000.0, atol=1e-2)


def test_eval_split_switch_and_dmso_test_isolation(tmp_path, monkeypatch):
    def _write_csr_dir(d, pool_mats):
        d.mkdir(parents=True, exist_ok=True)
        pids = np.array(sorted(pool_mats), dtype=np.int64)
        ranges = np.zeros((len(pids), 2), dtype=np.int64)
        cur = 0
        blocks = []
        for idx, pid in enumerate(pids):
            m = sparse.csr_matrix(pool_mats[int(pid)].astype(np.float32))
            ranges[idx] = (cur, cur + m.shape[0])
            cur += m.shape[0]
            blocks.append(m)
        all_csr = sparse.vstack(blocks, format='csr')
        np.save(d / 'pool_ids.npy', pids)
        np.save(d / 'pool_ranges.npy', ranges)
        np.save(d / 'indptr.npy', all_csr.indptr.astype(np.int64))
        np.save(d / 'indices.npy', all_csr.indices.astype(np.int32))
        np.save(d / 'data.npy', all_csr.data.astype(np.float32))

    gen = tmp_path / 'ProcessedData' / 'tahoe_full_gen'
    (gen / 'cohort').mkdir(parents=True)
    pools_df = pd.DataFrame([
        dict(dmso_pool_id=0, ls='train', line='L0', plate='p0', dmso_n=2),
        dict(dmso_pool_id=1, ls='validation', line='L1', plate='p1', dmso_n=2),
        dict(dmso_pool_id=2, ls='test', line='L2', plate='p2', dmso_n=2),
    ])
    pools_df.to_parquet(gen / 'cohort' / 'dmso_pools.parquet', index=False)

    tv_dir = gen / 'summaries' / 'dmso_tv_csr'
    test_dir = gen / 'summaries' / 'dmso_test_csr'
    m0 = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.5, 0.0, 0.0]], dtype=np.float32)
    m1 = np.array([[0.0, 2.0, 0.0, 0.0], [0.0, 2.5, 0.0, 0.0]], dtype=np.float32)
    m2 = np.array([[0.0, 0.0, 3.0, 0.0], [0.0, 0.0, 3.5, 0.0]], dtype=np.float32)
    _write_csr_dir(tv_dir, {0: m0, 1: m1})
    _write_csr_dir(test_dir, {2: m2})

    assert resolve_eval_split('validation') == dict(
        ref_name='validation', allowed_roles=('train', 'validation'), allow_test=False)
    assert resolve_eval_split('test_locked') == dict(
        ref_name='test_locked', allowed_roles=('train', 'validation', 'test'), allow_test=True)
    with pytest.raises(ValueError, match='Unknown evaluation split'):
        resolve_eval_split('bad_split')

    with pytest.raises(ValueError, match='forbids roles'):
        DMSOPoolStore(tv_dir, pools_df, allowed_roles=('train', 'test'))

    val_store = open_eval_dmso_store(tmp_path, 'validation', pools_df)
    with pytest.raises(ValueError, match='outside allowed roles'):
        val_store.sample_pool_dense(2, 2, np.random.default_rng(7), n_genes=4)
    val_row = val_store.sample_pool_dense(0, 2, np.random.default_rng(7), n_genes=4)

    test_store = open_eval_dmso_store(tmp_path, 'test_locked', pools_df)
    same_train_row = test_store.sample_pool_dense(0, 2, np.random.default_rng(7), n_genes=4)
    assert np.array_equal(val_row, same_train_row)
    got_test = test_store.sample_pool_dense(2, 4, np.random.default_rng(11), n_genes=4)
    assert got_test.shape == (4, 4) and np.all(got_test[:, 2] >= 3.0) and np.all(got_test[:, :2] == 0.0)
    got_mixed = test_store.sample_rows_dense([0, 2, 1], np.random.default_rng(13), n_genes=4)
    assert got_mixed.shape == (3, 4) and got_mixed[0, 0] == 1.0 and got_mixed[1, 2] >= 3.0 and got_mixed[2, 1] >= 2.0

    for mask_fn in (mask_chemcpa_na_tasks, mask_perturbnet_na_tasks):
        rep = dict(
            overall_score=50.0,
            tasks=dict(new_drug={'score': 51.0}, new_line={'score': 48.0}, combo={'score': 55.0}, double_new={'score': 46.0}),
            supplements=dict(supplement_test_drug_validation_line={'metrics': {}}, supplement_validation_drug_test_line={'metrics': {}}),
        )
        masked = mask_fn(rep)
        assert masked['overall_score'] is None
        assert masked['tasks']['new_line'] is None and masked['tasks']['double_new'] is None
        assert masked['tasks']['new_drug'] == {'score': 51.0} and masked['tasks']['combo'] == {'score': 55.0}
        assert all(v is None for v in masked['supplements'].values())

    seen = {}
    for name, mod, attr, extra in [
        ('prnet', pr_mod, 'eval_official_prnet', ['--ckpt', '/tmp/a.pt', '--out-native', '/tmp/o.json']),
        ('chemcpa', cpa_mod, 'eval_official_chemcpa', ['--ckpt', '/tmp/a.pt', '--out-native', '/tmp/o.json']),
        ('perturbnet', pn_mod, 'eval_official_perturbnet', ['--ckpt', '/tmp/a.pt', '--out-native', '/tmp/o.json']),
        ('state_st', st_mod, 'eval_official_state_st', ['--ckpt', '/tmp/a.pt', '--out-native', '/tmp/o.json']),
        ('fnn', fnn_mod, 'eval_official_fingerprint_nn', ['--preset', 'B_1nn_log1p', '--out-native', '/tmp/o.json']),
    ]:
        monkeypatch.setattr(mod, attr, lambda *_a, _n=name, **kw: seen.update({_n: kw['split']}))
        mod.main(['eval', *extra])
        assert seen[name] == 'validation'
        mod.main(['eval', *extra, '--split', 'test_locked'])
        assert seen[name] == 'test_locked'
