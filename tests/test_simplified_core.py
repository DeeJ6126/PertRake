"""Tests verifying the frozen simplified architecture and its isolation from ablated modules."""

import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
from threadpoolctl import threadpool_limits

from celldrifting.data import drug_features, latent_store
from celldrifting.model.ablations import PathwayFiLMModulator
from celldrifting.model.infer import CellDriftingPredictor, main as infer
from celldrifting.model.pop_head import (
    DEFAULT_VIEWS,
    FROZEN_SIMPLIFIED_MODEL_CONFIG,
    SIMPLIFIED_VIEWS,
    StructuredPopResponseNet,
    _load_population,
)
from celldrifting.model.train_pop import train as train_pop
from tests.test_celldrifting import _MockVAE, _check_report, _prepare_fixture


def test_simplified_defaults_are_pure_rdkit_and_decoupled_from_ablations():
    assert DEFAULT_VIEWS == SIMPLIFIED_VIEWS == ('ecfp4_count',)
    assert FROZEN_SIMPLIFIED_MODEL_CONFIG == dict(
        normalize_drug_views=True,
        drug_only_rank=64,
        interaction_dropout=0.35,
        use_basal_gating=True,
    )
    # Importing core model modules in a fresh process must not pull in celldrifting.model.ablations.
    code = (
        "import sys; "
        "import celldrifting.model.pop_head, celldrifting.model.train_pop, celldrifting.model.infer; "
        "loaded = [m for m in sys.modules if m.startswith('celldrifting.model.ablations')]; "
        "assert not loaded, f'Unexpected ablated imports: {loaded}'"
    )
    res = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_frozen_simplified_anchor_exact_parameter_counts():
    # Match manuscript Table 2 & Supplementary Note 2 exact parameter counts.
    model = StructuredPopResponseNet(
        view_dims={'ecfp4_count': 2048},
        n_genes=14000,
        latent_dim=1024,
        pca_dim=64,
        **FROZEN_SIMPLIFIED_MODEL_CONFIG,
    )
    total_params = sum(p.numel() for p in model.parameters())
    latent_aux_params = sum(p.numel() for name, p in model.named_parameters() if name.startswith('latent_'))
    infer_active_params = total_params - latent_aux_params
    assert total_params == 14_958_292
    assert infer_active_params == 13_347_028


def test_pertrake_vae_dense_ablation_and_load_roundtrip(tmp_path):
    from pathlib import Path
    from scipy import sparse as sp
    from celldrifting.data.encode import load_vae
    from celldrifting.vae.base_model import MergedPathwayVAE
    from celldrifting.vae.hardmask_model import (
        HardMaskPathwayVAE,
        PERTRAKE_VAE_CONFIG,
        UnmaskedDenseVAE,
        mask_edge_sha256,
    )

    # Verify the released 768-module Reactome + MSigDB C3 sparse mask directly
    shipped_mask_dir = Path(__file__).resolve().parents[1] / 'Runs' / 'pertrake_mask_768'
    mask = sp.load_npz(shipped_mask_dir / 'mask.npz').toarray().astype(np.float32)
    assert mask.shape == (768, 14000)
    assert int(mask.sum()) == 107_855
    assert int((mask.sum(axis=0) > 0).sum()) == 9_002
    pw_df = pd.read_csv(shipped_mask_dir / 'pathways.csv')
    assert len(pw_df) == 768
    assert pw_df['source'].value_counts().to_dict() == {'MSigDB_C3_TFT': 690, 'Reactome': 78}

    # Exact 7.40M PertRake VAE (7,400,671 stored parameters)
    vae = HardMaskPathwayVAE(MergedPathwayVAE(mask, PERTRAKE_VAE_CONFIG))
    vae_params = sum(p.numel() for p in vae.parameters())
    assert vae_params == 7_400_671
    # Combined PertRake exact stored (22.36M) & inference-active (20.75M) totals
    assert vae_params + 14_958_292 == 22_358_963
    assert vae_params + 13_347_028 == 20_747_699

    # Parameter-matched UnmaskedDenseVAE ablation (7.39M, matched within 0.13%)
    dense_cfg = dict(PERTRAKE_VAE_CONFIG, arm='dense')
    dense_vae = UnmaskedDenseVAE(dense_cfg)
    assert sum(p.numel() for p in dense_vae.parameters()) == 7_391_120

    # Portable checkpoint round-trip after relocating mask + wrong-mask rejection
    orig_mask_dir = tmp_path / 'orig' / 'custom_mask'
    orig_mask_dir.mkdir(parents=True)
    tiny_mask = np.zeros((768, 32), dtype=np.float32)
    tiny_mask[np.arange(768), np.arange(768) % 32] = 1.0
    sp.save_npz(orig_mask_dir / 'mask.npz', sp.csr_matrix(tiny_mask))
    small_cfg = dict(
        PERTRAKE_VAE_CONFIG,
        genes=32,
        encoder_first_rank=16,
        encoder_hidden=[32, 16],
        residual_hidden=[16],
        mask_dir='custom_mask',
        mask_sha256=mask_edge_sha256(tiny_mask),
    )
    small_vae = HardMaskPathwayVAE(MergedPathwayVAE(tiny_mask, small_cfg)).eval()
    ckpt_path = tmp_path / 'pertrake_vae.pt'
    torch.save({'config': small_cfg, 'model': small_vae.state_dict()}, ckpt_path)

    # Relocate mask into a fresh directory and remove the original folder
    relocated_root = tmp_path / 'relocated'
    (relocated_root / 'custom_mask').mkdir(parents=True)
    sp.save_npz(relocated_root / 'custom_mask' / 'mask.npz', sp.csr_matrix(tiny_mask))
    (orig_mask_dir / 'mask.npz').unlink()
    loaded = load_vae(ckpt_path, relocated_root, torch.device('cpu'))
    assert isinstance(loaded, HardMaskPathwayVAE)
    x = torch.randint(0, 10, (4, 32)).float()
    with torch.inference_mode():
        torch.testing.assert_close(loaded(x, sample=False)['p'], small_vae(x, sample=False)['p'])

    # Equal-edge-count wrong mask must be rejected loudly via mask_sha256
    wrong_root = tmp_path / 'wrong'
    (wrong_root / 'custom_mask').mkdir(parents=True)
    wrong_mask = np.zeros((768, 32), dtype=np.float32)
    wrong_mask[np.arange(768), (np.arange(768) + 1) % 32] = 1.0
    sp.save_npz(wrong_root / 'custom_mask' / 'mask.npz', sp.csr_matrix(wrong_mask))
    with pytest.raises(ValueError, match='Mask edge fingerprint mismatch'):
        load_vae(ckpt_path, wrong_root, torch.device('cpu'))

    dense_small_cfg = dict(small_cfg, arm='dense', mask_dir=None, mask_sha256=None)
    dense_small = UnmaskedDenseVAE(dense_small_cfg).eval()
    dense_ckpt = tmp_path / 'dense_vae.pt'
    torch.save({'config': dense_small_cfg, 'model': dense_small.state_dict()}, dense_ckpt)
    loaded_dense = load_vae(dense_ckpt, tmp_path, torch.device('cpu'))
    assert isinstance(loaded_dense, UnmaskedDenseVAE)
    with torch.inference_mode():
        torch.testing.assert_close(loaded_dense(x, sample=False)['p'], dense_small(x, sample=False)['p'])


@threadpool_limits.wrap(limits=1, user_api='blas')
def test_simplified_ecfp4_basal_poisson_ipf_end_to_end_without_drifting(tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        latent_dim = 8
        directory, _, ref, width, n_drugs = _prepare_fixture(tmp_path, latent_dim)
        torch.manual_seed(101)
        vae = _MockVAE(latent_dim, width)
        out_dir = tmp_path / 'simplified_pop'
        with patch.object(drug_features, 'N_DRUGS', n_drugs):
            # Uses all simplified defaults: route_a, ecfp4_count, normalize=True, drug_only_rank=64,
            # interaction_dropout=0.35, basal_gating=True.
            history = train_pop(
                tmp_path,
                out_dir=out_dir,
                device='cpu',
                max_steps=2,
                batch_size=16,
                n_contexts=4,
                n_drugs=3,
                eval_official=True,
                require_val=True,
                vae=vae,
                model_config=dict(hidden_dim=16, view_dim=8, main_rank=6, res_rank=4, cell_rank=3),
            )
            assert history[-1]['step'] == 2
            pop_path = out_dir / 'best.pt'
            state = torch.load(pop_path, map_location='cpu', weights_only=True)
            assert state['model_type'] == 'route_a'
            assert state['selection_metric'] == 'fast_val_score'
            assert list(state['config']['view_dims']) == ['ecfp4_count']
            assert state['config']['use_basal_gating'] is True
            assert state['config']['normalize_drug_views'] is True
            assert state['config']['drug_only_rank'] == 64
            assert state['config']['interaction_dropout'] == 0.35

            model = _load_population(pop_path, torch.device('cpu'))
            assert isinstance(model, StructuredPopResponseNet)
            assert model.basal_gate is not None
            assert model.drug_only_rank == 64

            # Default CLI inference needs NO --drifting-ckpt and NO --dmso-shape-only, defaulting to poisson_ipf,
            # and must NEVER invoke the auxiliary _neural_delta_z head.
            report_path = tmp_path / 'simplified_official.json'
            with (
                patch.object(latent_store.LatentStore, 'read_condition', side_effect=AssertionError('pert read')),
                patch.object(StructuredPopResponseNet, '_neural_delta_z', side_effect=AssertionError('delta_z called')),
            ):
                infer(
                    ['--root', str(tmp_path), '--pop-ckpt', str(pop_path), '--device', 'cpu',
                     '--batch-size', '19', '--out', str(report_path)],
                    vae=vae,
                )
            _check_report(report_path)

            # Verify predict_mean matches forward()['pred_cp10k'] exactly and Option 0 skips _neural_delta_z.
            manifest = pd.read_parquet(ref / 'public_manifest.parquet').sort_values('local_idx').iloc[:4]
            with patch.object(StructuredPopResponseNet, '_neural_delta_z', side_effect=AssertionError('delta_z called')):
                pred = CellDriftingPredictor(directory, manifest, model, vae, device=torch.device('cpu'))
            assert pred.readout_mode == 'poisson_ipf' and pred.drifting is None
            batch = pred.inputs.batch(slice(0, len(manifest)))
            with torch.inference_mode():
                torch.testing.assert_close(model.predict_mean(**batch), model(**batch)['pred_cp10k'], rtol=0, atol=0)
            cells = pred(71042, manifest.cond_id.to_numpy())
            assert np.isfinite(cells).all() and (cells == 0).any()
            np.testing.assert_allclose(cells.sum(axis=-1), 10000.0, atol=2e-3)
            # Check CP10K population mean calibration tightly against anchor target.
            target_cp10k = pred.targets.numpy() * 10000.0
            np.testing.assert_allclose(cells.mean(axis=1), target_cp10k, rtol=1e-3, atol=5e-2)

            # Disabling calibration without a drifting checkpoint must raise explicitly (no silent ignore).
            with pytest.raises(ValueError, match='requires a Stage 2 drifting checkpoint'):
                CellDriftingPredictor(directory, manifest, model, vae, device=torch.device('cpu'), calibrate_mean=False)

            # require_val=True must fail cleanly if validation reference is absent.
            (ref / 'reference.complete.json').unlink()
            with pytest.raises(FileNotFoundError):
                train_pop(tmp_path, out_dir=tmp_path / 'no_val', device='cpu', max_steps=1, require_val=True)
    finally:
        torch.set_num_threads(threads)


def test_ablated_pathway_film_modulator_forward_and_config_roundtrip():
    torch.manual_seed(7)
    for rank in (0, 4):
        mod = PathwayFiLMModulator(dict(ecfp4_count=5), latent_dim=8, hidden_dim=16,
                                   drug_dim=8, drug_view_dim=4, state_rank=rank).eval()
        x0 = torch.randn(2, 6, 8)
        controls = torch.randn(2, 5, 8)
        drugs = {'ecfp4_count': torch.randn(2, 5)}
        dose = torch.zeros(2, 4)
        anchor = torch.randn(2, 8)
        out = mod(x0, controls, drugs, dose, anchor)
        assert out.shape == x0.shape and torch.isfinite(out).all()
        # Zero-initialized film_head + state_out starts at identity on x0.
        torch.testing.assert_close(out, x0, atol=1e-6, rtol=0)
        # Config round-trip must reconstruct cleanly and reproduce identical outputs.
        restored = PathwayFiLMModulator(**mod.config).eval()
        restored.load_state_dict(mod.state_dict())
        torch.testing.assert_close(restored(x0, controls, drugs, dose, anchor), out, rtol=0, atol=0)
