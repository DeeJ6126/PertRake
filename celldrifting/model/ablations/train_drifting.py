"""[ABLATED / LEGACY v1] Fit single-cell Drifting with a frozen population anchor.

Retired from the frozen simplified architecture; retained for Fig. 4 ablation
reproducibility and regression tests.
"""

import argparse
import math
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ... import DEFAULT_ROOT, GEN_DIR
from ...data.latent_store import STORE_NAME, LatentStore
from ...evaluation.evaluate import _Reference
from ...evaluation.metrics import pca_project, swd
from ...evaluation.protocol import REFERENCE_COMPLETE, SWD_SEEDS
from .. import _autocast, _save_checkpoint
from .drifting_net import TEMPERATURES, TRANSPORT_TEMPERATURES, AnchoredDriftingNet, multi_temp_drift
from ..infer import (CONTROL_CELLS, READOUT_MODES, CellDriftingPredictor, _evaluation_vae,
                     _load_standardized_slices, _pert_standardization, _validate_readout_mode, run_official)
from ..pop_head import _PopulationInputs, _load_population, population_input_kwargs
from .route_c_pop import UnifiedCellDriftingPopNet
from ..train_pop import _ModelEMA, _training_conditions

GROUPS = 16
CELLS = 64


@torch.no_grad()
def _cache_anchors(model, rows, batch_size):
    device = rows.data.device
    anchors = torch.empty((len(rows.pool_ids), model.config['latent_dim']), device=device)
    for start in range(0, len(anchors), batch_size):
        span = slice(start, start + batch_size)
        with _autocast(device):
            shift = model.predict_latent(**rows.batch(span, latent_only=True))
        anchors[span] = rows.pert_baseline(span) + shift.float()
    return anchors


class _TrainingClouds:
    def __init__(self, directory, conditions, inputs, anchors):
        self.store = LatentStore(directory / STORE_NAME)
        self.mean, self.std = _pert_standardization(self.store)
        self.ids = conditions.cond_id.to_numpy()
        self.inputs, self.anchors = inputs, anchors
        self.device = anchors.device
        roles = self.store._index('latent_index', 'cond_id').role.reindex(self.ids)
        pools = self.store._index('dmso_index', 'dmso_pool_id').ls.reindex(inputs.pool_ids)
        if not roles.eq('train').all() or not pools.eq('train').all():
            raise ValueError('Drifting training cells must come from the train and dmso_train maps')

    def draw(self, rng, generator, groups, cells, *, source_mode='noise', jitter_std=0.02):
        rows = rng.choice(len(self.ids), groups, replace=groups > len(self.ids))
        real = _load_standardized_slices(
            (self.store.read_condition(cond) for cond in self.ids[rows]), cells, rng, self.mean, self.std)
        control = _load_standardized_slices(
            (self.store.read_dmso_pool(pool) for pool in self.inputs.pool_ids[rows]), CONTROL_CELLS, rng,
            self.mean, self.std)
        real = torch.as_tensor(real, device=self.device)
        noise = torch.randn(real.shape, device=self.device, generator=generator)
        idx = torch.as_tensor(rows, device=self.device)
        anchors = self.anchors[idx]
        x0 = noise
        if source_mode == 'dmso_transport':
            sample = _load_standardized_slices(
                (self.store.read_dmso_pool(pool) for pool in self.inputs.pool_ids[rows]), cells, rng,
                self.mean, self.std)
            centered = torch.as_tensor(sample - sample.mean(axis=1, keepdims=True), device=self.device)
            x0 = centered + anchors[:, None] + jitter_std * noise
        return (real, x0, torch.as_tensor(control, device=self.device), self.inputs.drugs_at(idx),
                self.inputs.dose[idx], anchors)


def _drifting_loss(model, batch, temps, center_weight, std_weight=0.0, swd_weight=0.0,
                   swd_projections=128, *, return_swd=False):
    real, x0, controls, drugs, dose, anchors = batch
    with _autocast(real.device):
        estimate = model(x0, controls, drugs, dose, anchors).float()
    stationary = estimate.detach()
    target = stationary + multi_temp_drift(stationary, real, temps)
    drift = F.mse_loss(estimate, target)
    center = F.mse_loss(estimate.mean(dim=1), real.mean(dim=1))
    std = F.mse_loss(estimate.var(dim=1, unbiased=False).add(1e-6).sqrt(),
                     real.var(dim=1, unbiased=False).add(1e-6).sqrt())
    total = drift + center_weight * center
    if std_weight:
        total = total + std_weight * std
    swd_val = estimate.new_zeros(())
    if swd_weight > 0:
        dirs = F.normalize(torch.randn(estimate.shape[-1], swd_projections, device=estimate.device,
                                       dtype=torch.float32), dim=0)
        proj_est = (estimate @ dirs).sort(dim=1).values
        proj_real = (real.float() @ dirs).sort(dim=1).values
        swd_val = (proj_est - proj_real).abs().mean()
        total = total + swd_weight * swd_val
    losses = total, drift.detach(), center.detach(), std.detach()
    return (*losses, swd_val.detach()) if return_swd else losses


class _QuickSWD:
    """Evaluate a fixed validation panel with one official seed."""

    def __init__(self, directory, reference, population, drifting, vae, device, conditions, batch_size,
                 readout_mode='smooth_ipf'):
        self.seed = SWD_SEEDS[0]
        self.batch_size = batch_size
        rng = np.random.default_rng(self.seed)
        with ExitStack() as stack:
            ref = _Reference(reference, None, stack)
            rows = np.sort(rng.choice(len(ref.manifest), min(conditions, len(ref.manifest)), replace=False))
            manifest = ref.manifest.iloc[rows]
            self.pca = ref.pca
            with ref.panel(self.seed) as (offsets, real, _):
                self.real = [real[offsets[i]:offsets[i + 1]].copy() for i in rows]
        self.ids = manifest.cond_id.to_numpy()
        self.predict = CellDriftingPredictor(directory, manifest, population, vae, device=device, drifting=drifting,
                                        readout_mode=readout_mode)

    def __call__(self):
        errors = []
        for start in range(0, len(self.ids), self.batch_size):
            span = slice(start, start + self.batch_size)
            pred = self.predict(self.seed, self.ids[span])
            for sample, real in zip(pred, self.real[span]):
                pcs = pca_project(sample[:len(real)], self.pca).astype(np.float32)
                errors.append(swd(real, pcs, self.pca['directions']))
        return float(np.mean(errors))


def train(root=DEFAULT_ROOT, *, pop_ckpt, out_dir=None, device='cuda', max_steps=10000,
          groups=GROUPS, cells=CELLS, val_every=500, val_conditions=32, val_batch_size=8,
          anchor_batch_size=512, lr=1e-4, weight_decay=1e-4, warmup_steps=100, grad_clip=1.0,
          lambda_center=0.25, temperatures=None, seed=42, resume=False,
          model_config=None, eval_official=True, vae_ckpt=None, vae_dir=None, vae=None, readout_mode='smooth_ipf',
          source_mode='noise', jitter_std=0.02, lambda_std=0.0,
          lambda_swd_latent=0.0, swd_projections=128, ema_decay=0.0):
    """Fit grouped latent clouds and select by validation SWD when available."""
    if min(max_steps, groups, cells, val_every, val_conditions, val_batch_size, anchor_batch_size) < 1:
        raise ValueError('Step, validation and batch sizes must be positive')
    if swd_projections < 1 or not 0 <= ema_decay <= 1:
        raise ValueError('Expected positive SWD projection count and EMA decay between 0 and 1')
    if temperatures is None:
        temperatures = TRANSPORT_TEMPERATURES if source_mode == 'dmso_transport' else TEMPERATURES
    if not temperatures or min(temperatures) <= 0:
        raise ValueError('Drifting temperatures must be positive')
    _validate_readout_mode(readout_mode)
    root, device = Path(root), torch.device(device)
    directory = root / GEN_DIR
    ref = directory / 'eval_reference/validation'
    have_reference = (ref / REFERENCE_COMPLETE).is_file()
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    torch.manual_seed(seed)

    population = _load_population(pop_ckpt, device)
    input_options = population_input_kwargs(population)
    if isinstance(population, UnifiedCellDriftingPopNet):
        run = 'CellDrifting_RouteC'
    else:
        run = 'CellDrifting_RouteB' if input_options['kernel_prior_path'] is not None else 'CellDrifting_RouteA'
    out_dir = Path(out_dir) if out_dir is not None else root / 'Runs' / run / 'drifting'
    conditions = _training_conditions(directory)
    inputs = _PopulationInputs(directory, device=device, **input_options)
    rows = inputs.bind(conditions)
    anchors = _cache_anchors(population, rows, anchor_batch_size)
    data = _TrainingClouds(directory, conditions, rows, anchors)
    config = dict(view_dims=inputs.view_dims, latent_dim=anchors.shape[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_path, best_path = out_dir / 'latest.pt', out_dir / 'best.pt'
    state = None
    if resume:
        resume_path = latest_path if resume is True else Path(resume)
        state = torch.load(resume_path, map_location='cpu', weights_only=True)
        if any(state['config'][key] != value for key, value in config.items()):
            raise ValueError('Resume checkpoint disagrees with the population latent or view dimensions')
        if (state['config'].get('source_mode', 'noise') != source_mode
                or state['config'].get('jitter_std', 0.02) != jitter_std):
            raise ValueError('Resume checkpoint disagrees with the requested source mode or jitter')
    config.update(source_mode=source_mode, jitter_std=jitter_std)
    model = AnchoredDriftingNet(**(state['config'] if state else (dict(model_config or {}) | config))).to(device)
    source = dict(source_mode=model.source_mode, jitter_std=model.jitter_std)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    previous, best = 0, math.inf
    if state:
        model.load_state_dict(state.get('raw_model', state['model']))
        optimizer.load_state_dict(state['optimizer'])
        previous, best = state['step'], state['best_value']
        rng.bit_generator.state = state['numpy_rng']
        generator.set_state(state['noise_rng'])
        torch.set_rng_state(state['torch_rng'])
        if device.type == 'cuda' and 'cuda_rng' in state:
            torch.cuda.set_rng_state(state['cuda_rng'], device)
        if not best_path.exists():
            saved_best = resume_path.with_name('best.pt')
            best_state = (torch.load(saved_best, map_location='cpu', weights_only=True)
                          if saved_best.is_file() else state)
            if 'ema_model' in best_state:
                best_state = dict(best_state, model=best_state['ema_model'], raw_model=best_state['model'],
                                  used_ema=True)
                del best_state['ema_model']
            _save_checkpoint(best_path, best_state)
            best = best_state['validation_value']
        if have_reference and state.get('readout_mode', 'smooth_ipf') != readout_mode:
            best = math.inf
        ema_decay = ema_decay or state.get('ema_decay', 0.0)
    shadow = None
    if state is not None:
        shadow = state.get('ema_model', state['model'] if state.get('used_ema') else None)
    ema = _ModelEMA(model, ema_decay, shadow) if ema_decay > 0 else None
    eval_model = ema.model if ema is not None else model
    state, shadow = None, None

    validator = None
    if have_reference:
        vae = _evaluation_vae(root, device, vae=vae, vae_ckpt=vae_ckpt, vae_dir=vae_dir)
        validator = _QuickSWD(directory, ref, population, eval_model, vae, device, val_conditions, val_batch_size,
                              readout_mode=readout_mode)
    del population

    history = []
    for step in range(previous + 1, max_steps + 1):
        model.train()
        optimizer.param_groups[0]['lr'] = lr * min(1.0, step / max(1, warmup_steps))
        optimizer.zero_grad(set_to_none=True)
        batch = data.draw(rng, generator, groups, cells, **source)
        loss, drift, center, std, swd_val = _drifting_loss(
            model, batch, temperatures, lambda_center, lambda_std, lambda_swd_latent, swd_projections,
            return_swd=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
        optimizer.step()
        if ema is not None:
            ema.update(model, step)
        if step % val_every and step != max_steps:
            continue

        eval_model.eval()
        if validator is not None:
            value = validator()
        else:
            val_rng = np.random.default_rng(seed + 2)
            val_noise = torch.Generator(device=device).manual_seed(seed + 3)
            devices = [device] if device.type == 'cuda' else []
            with torch.no_grad(), torch.random.fork_rng(devices=devices, enabled=lambda_swd_latent > 0):
                if lambda_swd_latent > 0:
                    torch.random.default_generator.manual_seed(seed + 4)
                    if device.type == 'cuda':
                        with torch.cuda.device(device):
                            torch.cuda.manual_seed(seed + 4)
                val_batch = data.draw(val_rng, val_noise, groups, cells, **source)
                value = float(_drifting_loss(eval_model, val_batch, temperatures, lambda_center, lambda_std,
                                             lambda_swd_latent, swd_projections)[0])
        record = dict(step=step, loss=float(loss.detach()), drift=float(drift), center=float(center),
                      validation_value=value, validation_metric='swd' if validator else 'train_probe_loss',
                      readout_mode=readout_mode)
        if lambda_std:
            record['std_loss'] = float(std)
        if lambda_swd_latent > 0:
            record['swd_latent_loss'] = float(swd_val)
        record['used_ema'] = ema is not None
        history.append(record)
        print(f"Drifting step {step}, loss {record['loss']:.5g}, {record['validation_metric']} {value:.5g}",
              flush=True)
        improved = value < best
        best = min(value, best)
        state = dict(model=model.state_dict(), config=model.config, optimizer=optimizer.state_dict(), step=step,
                     best_value=best, validation_value=value, numpy_rng=rng.bit_generator.state,
                     noise_rng=generator.get_state(), torch_rng=torch.get_rng_state(), readout_mode=readout_mode)
        if device.type == 'cuda':
            state['cuda_rng'] = torch.cuda.get_rng_state(device)
        if ema is not None:
            state.update(ema_model=ema.shadow, ema_decay=ema_decay)
        if improved:
            best_state = state
            if ema is not None:
                best_state = dict(state, model=ema.shadow, raw_model=state['model'], used_ema=True)
                del best_state['ema_model']
            _save_checkpoint(best_path, best_state)
        _save_checkpoint(latest_path, state)

    if eval_official and have_reference:
        del model, validator, optimizer, state
        run_official(root=root, pop_ckpt=pop_ckpt, drifting_ckpt=best_path, device=device,
                     vae=vae, readout_mode=readout_mode, out=out_dir / 'official_val_score.json')
    return history


def main(argv=None, *, vae=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--pop-ckpt', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-steps', type=int, default=10000)
    parser.add_argument('--groups', type=int, default=GROUPS)
    parser.add_argument('--cells', type=int, default=CELLS)
    parser.add_argument('--val-every', type=int, default=500)
    parser.add_argument('--val-conditions', type=int, default=32)
    parser.add_argument('--val-batch-size', type=int, default=8)
    parser.add_argument('--anchor-batch-size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--warmup-steps', type=int, default=100)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--lambda-center', type=float, default=0.25)
    parser.add_argument('--lambda-std', type=float, default=0.0)
    parser.add_argument('--lambda-swd-latent', type=float, default=0.0)
    parser.add_argument('--swd-projections', type=int, default=128)
    parser.add_argument('--ema-decay', type=float, default=0.0)
    parser.add_argument('--source-mode', choices=('noise', 'dmso_transport'), default='noise')
    parser.add_argument('--jitter-std', type=float, default=0.02)
    parser.add_argument('--temperatures', nargs='+', type=float)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', nargs='?', const=True, default=False, type=Path)
    parser.add_argument('--eval-official', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--readout-mode', choices=READOUT_MODES, default='smooth_ipf')
    parser.add_argument('--vae-ckpt', type=Path)
    parser.add_argument('--vae-dir', type=Path)
    return train(**vars(parser.parse_args(argv)), vae=vae)


if __name__ == '__main__':
    main()
