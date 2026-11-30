"""Unit tests for Wave 1 native baseline runners (PRnet + chemCPA)."""

import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from celldrifting.evaluation import aggregate, evaluate, metrics
from celldrifting.baselines import data_stream
from celldrifting.baselines.chemcpa_runner import (
    CHEMCPA_NA_TASKS, CHEMCPA_PRESETS, CHEMCPA_SUPPORTED_TASKS, NativeChemCPAWrapper,
    _save_chemcpa_checkpoint, chemcpa_train_step, load_chemcpa_checkpoint, mask_chemcpa_na_tasks,
    verify_amortized_unseen_drug_doser, verify_chemcpa_implementation_gate)
from celldrifting.baselines.drug_native import scale_prnet_fcfp4_by_dose
from celldrifting.baselines.prnet_runner import NativePRnetWrapper
from celldrifting.evaluation.protocol import DOSES, N_PRED_CELLS, SWD_SEEDS


def _install_fake_prnet_root(tmp_path):
    """Create minimal upstream PRnet PGM & chemCPA ComPert stubs if upstream repo is remote."""
    prnet_dir = tmp_path / 'baselines' / 'upstream' / 'PRnet' / 'models'
    prnet_dir.mkdir(parents=True, exist_ok=True)
    (prnet_dir / 'PRnet.py').write_text(
        "import torch, torch.nn as nn\n"
        "class PGM(nn.Module):\n"
        "    def __init__(self, x_dim, c_dim, n_dim, hidden_layer_sizes, z_dimension, adaptor_layer_sizes, comb_adapt_dim, dr_rate):\n"
        "        super().__init__()\n"
        "        h = hidden_layer_sizes[0]\n"
        "        self.adaptor = nn.Linear(comb_adapt_dim, c_dim)\n"
        "        self.enc = nn.Linear(x_dim + c_dim, h)\n"
        "        self.dec = nn.Linear(h + c_dim + n_dim, x_dim * 2)\n"
        "    def forward(self, x, c, n):\n"
        "        ca = self.adaptor(c)\n"
        "        z = torch.relu(self.enc(torch.cat([x, ca], dim=-1)))\n"
        "        return self.dec(torch.cat([z, ca, n], dim=-1))\n",
        encoding='utf-8',
    )
    chem_dir = tmp_path / 'baselines' / 'upstream' / 'chemCPA' / 'chemCPA'
    chem_dir.mkdir(parents=True, exist_ok=True)
    (chem_dir / 'model.py').write_text(
        "import torch, torch.nn as nn, torch.nn.functional as F\n"
        "class _Dec(nn.Module):\n"
        "    def __init__(self, d, out_dim, act):\n"
        "        super().__init__()\n"
        "        self.lin = nn.Linear(d, out_dim)\n"
        "        self.act = act\n"
        "    def forward(self, z):\n"
        "        x = self.lin(z)\n"
        "        if self.act == 'ReLU':\n"
        "            dim = x.size(1) // 2\n"
        "            return torch.cat((torch.relu(x[:, :dim]), x[:, dim:]), dim=1)\n"
        "        return x\n"
        "class ComPert(nn.Module):\n"
        "    def __init__(self, num_genes, num_drugs, num_covariates, device='cpu', seed=0, doser_type='amortized', decoder_activation='linear', hparams=None, drug_embeddings=None, use_drugs_idx=True):\n"
        "        super().__init__()\n"
        "        d = hparams['dim']\n"
        "        self.num_drugs = num_drugs\n"
        "        self.num_covariates = num_covariates\n"
        "        self.device = device\n"
        "        self.encoder = nn.Linear(num_genes, d)\n"
        "        self.decoder = _Dec(d, num_genes * 2, decoder_activation)\n"
        "        self.drug_embeddings = drug_embeddings\n"
        "        self.drug_embedding_encoder = nn.Linear(drug_embeddings.embedding_dim, d)\n"
        "        self.dosers = nn.Linear(drug_embeddings.embedding_dim + 1, 1)\n"
        "        self.covariates_embeddings = nn.ModuleList([nn.Embedding(num_covariates[0], d)])\n"
        "        self.adversary_drugs = nn.Linear(d, num_drugs)\n"
        "        self.adversary_covariates = nn.ModuleList([nn.Linear(d, num_covariates[0])])\n"
        "        self.loss_adversary_drugs = nn.BCEWithLogitsLoss()\n"
        "        self.loss_adversary_covariates = nn.ModuleList([nn.CrossEntropyLoss()])\n"
        "    def compute_drug_embeddings_(self, drugs_idx=None, dosages=None):\n"
        "        emb = self.drug_embeddings.weight[drugs_idx]\n"
        "        s = torch.sigmoid(self.dosers(torch.cat([emb, dosages.unsqueeze(-1)], dim=-1)))\n"
        "        return self.drug_embedding_encoder(emb) * s\n"
        "    def predict(self, genes, drugs=None, drugs_idx=None, dosages=None, covariates=None, return_latent_basal=False):\n"
        "        lb = self.encoder(genes)\n"
        "        cov_idx = covariates[0].argmax(1)\n"
        "        lt = lb + self.compute_drug_embeddings_(drugs_idx=drugs_idx, dosages=dosages) + self.covariates_embeddings[0](cov_idx)\n"
        "        raw = self.decoder(lt)\n"
        "        dim = raw.size(1) // 2\n"
        "        out = torch.cat([raw[:, :dim], F.softplus(raw[:, dim:])], dim=1)\n"
        "        return out, lb\n",
        encoding='utf-8',
    )


def test_build_internal_splits_disjoint_and_train_only():
    rows = []
    cid = 0
    lines = [f'L{i}' for i in range(12)]
    parents = [f'P{i}' for i in range(30)]
    for li, line in enumerate(lines):
        for pi, parent in enumerate(parents):
            for dose in DOSES:
                rows.append(dict(
                    cond_id=cid, role='train', ls='train', ds='train',
                    line=line, plate='plate1', drug=f'{parent}_salt',
                    parent_group=parent, dose=dose, n_cells=100,
                    dmso_pool_id=li, dmso_n=200, start_row=cid * 100, stop_row=(cid + 1) * 100,
                ))
                cid += 1
    rows.append(dict(
        cond_id=cid, role='validation_new_drug', ls='train', ds='validation',
        line='L0', plate='plate1', drug='VALD', parent_group='VALP',
        dose=0.5, n_cells=100, dmso_pool_id=0, dmso_n=200, start_row=cid * 100, stop_row=(cid + 1) * 100,
    ))
    df = pd.DataFrame(rows)
    out = data_stream.build_internal_splits(df, seed=42, n_val_lines=2, drug_frac=0.1, combo_frac=0.1)
    assert set(out.internal_role) == {
        'internal_train', 'internal_new_drug', 'internal_new_line', 'internal_combo', 'internal_double_new'
    }
    assert (out.role == 'train').all()


def test_log1p_clamp_and_prnet_chemcpa_steps(tmp_path):
    _install_fake_prnet_root(tmp_path)
    rng = np.random.default_rng(7)
    fcfp = rng.integers(0, 2, size=(10, 32)).astype(np.float32)
    scaled = scale_prnet_fcfp4_by_dose(fcfp[:3], np.array([0.05, 0.5, 5.0]))
    assert scaled.shape == (3, 32)
    assert np.all(scaled.sum(axis=1) >= 0)

    pr = NativePRnetWrapper(fcfp, x_dim=16, hidden_layer_sizes=(8,), z_dimension=4,
                            adaptor_layer_sizes=(8,), comb_dimension=4, n_dim=2, root=tmp_path)
    x_ctrl = torch.rand(6, 16)
    d_idx = torch.tensor([0, 1, 2, 3, 4, 5])
    dose = torch.tensor([0.05, 0.5, 5.0, 0.05, 0.5, 5.0])
    mean, var = pr(x_ctrl, d_idx, dose)
    assert mean.shape == (6, 16) and (var > 0).all()
    samples = pr.sample_cells(x_ctrl, d_idx, dose)
    assert samples.shape == (6, 16) and torch.isfinite(samples).all() and (samples >= 0).all()
    assert (samples.sum(dim=-1) > 0).all()

    rdkit_m = rng.normal(size=(10, 12)).astype(np.float32)
    cpa = NativeChemCPAWrapper(rdkit_m, n_lines=4, x_dim=16, hparams=dict(dim=8, adversary_steps=2), root=tmp_path)
    verify_amortized_unseen_drug_doser(cpa, unseen_drug_idx=9, known_line_idx=0, device=torch.device('cpu'))

    opt_ae = torch.optim.Adam(
        list(cpa.compert.encoder.parameters()) + list(cpa.compert.decoder.parameters())
        + list(cpa.compert.drug_embedding_encoder.parameters()) + list(cpa.compert.covariates_embeddings.parameters()),
        lr=1e-3,
    )
    opt_d = torch.optim.Adam(cpa.compert.dosers.parameters(), lr=1e-3)
    opt_a = torch.optim.Adam(list(cpa.compert.adversary_drugs.parameters()) + list(cpa.compert.adversary_covariates.parameters()), lr=1e-3)
    batch = dict(
        x=torch.rand(8, 16),
        drug_idx=torch.tensor([0, 1, 2, 3, 4, 5, 0, 0]),
        line_idx=torch.tensor([0, 1, 2, 3, 0, 1, 2, 3]),
        dose=torch.tensor([0.5, 0.5, 5.0, 0.05, 0.5, 5.0, 0.0, 0.0]),
        is_ctrl=torch.tensor([False, False, False, False, False, False, True, True]),
    )
    crit = nn.GaussianNLLLoss()
    info0 = chemcpa_train_step(cpa, batch, (opt_ae, opt_d, opt_a), 0, crit)
    info1 = chemcpa_train_step(cpa, batch, (opt_ae, opt_d, opt_a), 1, crit)
    assert info0['mode'] == 'adv' and info1['mode'] == 'ae'
    assert np.isfinite(info0['loss']) and np.isfinite(info1['loss'])


def test_chemcpa_na_tasks_bitwise_invariant_to_placeholders(tmp_path):
    """Verify new_drug & combo scores are 100% invariant to N/A task placeholder predictions."""
    n_genes = 12
    rng = np.random.default_rng(123)
    tasks = ['new_drug', 'new_line', 'combo', 'double_new']
    rows = []
    cid = 0
    for ti, task in enumerate(tasks):
        for pi in range(2):
            for dose in DOSES:
                rows.append(dict(
                    local_idx=cid, cond_id=100 + cid, role=f'validation_{task}', task=task,
                    is_supplement=False, line=f'line_{ti % 2}', plate='plate1',
                    drug=f'drug_{pi}', parent_group=f'pg_{pi}', dose=dose,
                    n_cells=10, dmso_pool_id=0, dmso_n=20, m_swd=8,
                ))
                cid += 1
    manifest = pd.DataFrame(rows)
    n_cond = len(manifest)
    real = rng.uniform(1.0, 10.0, size=(n_cond, n_genes))
    dmso = rng.uniform(1.0, 10.0, size=(1, n_genes))
    baseline = rng.uniform(1.0, 10.0, size=(n_cond, n_genes))

    def _run_score(na_mode):
        tables = {}
        for seed in SWD_SEEDS:
            srng = np.random.default_rng(seed)
            pred = np.empty((n_cond, N_PRED_CELLS, n_genes), dtype=np.float32)
            for i, row in manifest.iterrows():
                if row.task in CHEMCPA_SUPPORTED_TASKS:
                    pred[i] = 5.0 + 0.1 * i
                else:
                    pred[i] = 1.0 if na_mode == 'const' else srng.uniform(0.1, 20.0, size=(N_PRED_CELLS, n_genes))
            means = pred.mean(axis=1)
            errs = {k: np.empty((n_cond, 2)) for k in ('population_log1p_mae', 'swd', 'deg_log1p_rmse', 'deg_sign_acc')}
            for i in range(n_cond):
                errs['population_log1p_mae'][i] = metrics.mae(np.log1p(means[i]), np.log1p(real[i])), metrics.mae(np.log1p(baseline[i]), np.log1p(real[i]))
                errs['deg_log1p_rmse'][i] = 0.2, 0.3
                errs['deg_sign_acc'][i] = 0.75, np.nan
                errs['swd'][i] = float(np.mean(np.abs(means[i] - real[i]))), 1.0
            tbl = metrics.condition_tables(manifest, errs)
            tbl.update(metrics.group_metrics(manifest, means, real, dmso))
            tables[seed] = tbl
        return mask_chemcpa_na_tasks(aggregate.aggregate_scores(tables))

    r1 = _run_score('const')
    r2 = _run_score('random')
    assert r1['overall_score'] is None
    assert r1['tasks']['new_line'] is None and r1['tasks']['double_new'] is None
    assert set(r1['supported_tasks']) == set(CHEMCPA_SUPPORTED_TASKS)
    assert set(r1['na_tasks']) == set(CHEMCPA_NA_TASKS)
    assert r1['tasks']['new_drug'] == r2['tasks']['new_drug']
    assert r1['tasks']['combo'] == r2['tasks']['combo']


def test_chemcpa_presets_gate_and_checkpoint_roundtrip(tmp_path):
    """Verify A/B/C Sci-Plex presets, implementation gate, and ReLU-mean checkpoint parity."""
    _install_fake_prnet_root(tmp_path)
    rng = np.random.default_rng(19)
    rdkit_m = rng.normal(size=(10, 12)).astype(np.float32)
    batch = dict(
        x=torch.rand(8, 16),
        drug_idx=torch.tensor([0, 1, 2, 3, 4, 5, 0, 0]),
        line_idx=torch.tensor([0, 1, 2, 3, 0, 1, 2, 3]),
        dose=torch.tensor([0.05, 0.5, 5.0, 0.05, 0.5, 5.0, 0.0, 0.0]),
        is_ctrl=torch.tensor([False, False, False, False, False, False, True, True]),
    )
    assert tuple(CHEMCPA_PRESETS.keys()) == ('A_upstream_sciplex', 'B_tahoe_bal', 'C_tahoe_drug25')

    for pname, raw_spec in CHEMCPA_PRESETS.items():
        spec = dict(raw_spec)
        dec_act = spec.pop('decoder_activation')
        w = NativeChemCPAWrapper(rdkit_m, n_lines=4, x_dim=16, decoder_activation=dec_act, hparams=spec, root=tmp_path)
        assert w.config['hparams']['dim'] == 32
        assert w.config['decoder_activation'] == 'ReLU'
        m, v, _ = w.forward(batch['x'], batch['drug_idx'], batch['dose'], batch['line_idx'])
        assert float(m.min().item()) >= 0.0
        assert torch.isfinite(v).all() and (v > 0).all()
        gate = verify_chemcpa_implementation_gate(w, batch)
        assert gate['parity_mean_diff'] < 1e-5 and gate['parity_var_diff'] < 1e-5

        ckpt_path = tmp_path / f'{pname}.pt'
        _save_chemcpa_checkpoint(ckpt_path, w, rdkit_m, ['L0', 'L1', 'L2', 'L3'], dict(preset=pname))
        w2, lines2, meta2 = load_chemcpa_checkpoint(ckpt_path, device='cpu', root=tmp_path)
        assert lines2 == ['L0', 'L1', 'L2', 'L3'] and meta2['preset'] == pname
        assert w2.config['decoder_activation'] == 'ReLU' and w2.config['hparams']['dim'] == 32
        m2, v2, _ = w2.forward(batch['x'], batch['drug_idx'], batch['dose'], batch['line_idx'])
        assert torch.equal(m, m2) and torch.equal(v, v2)
