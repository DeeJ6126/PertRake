"""Active core model components for PertRake.

PertRake decouples single-cell chemical perturbation prediction via an explicit
population target (22.36M stored parameters; 20.75M active at inference):
  1. Control-only Pathway and Residual VAE (``celldrifting.vae.hardmask_model``,
     frozen 7.40M PertRake VAE with 768 sparse Reactome/MSigDB C3 modules and 256 residual dims)
  2. Basal-Gated Population Anchor (``pop_head.StructuredPopResponseNet`` +
     ``AsymmetricBasalGate``, 14.96M training / 13.35M inference-active, pure RDKit ``ecfp4_count``)
  3. Calibrated ``Poisson-IPF`` Readout (``infer.py`` + ``ipf_balance``, 0 learnable parameters)

Historical exploratory modules (Stage 2 Drifting, Pathway-FiLM, Route B/C kernel
priors) are isolated in ``celldrifting.model.ablations`` for legacy checkpoint compatibility.
"""

from pathlib import Path

import torch

from .. import atomic_path
from ..data import encode
from ..data.latent_store import LATENT_DIM
from ..evaluation.protocol import DOSES as DOSE_LEVELS

N_GENES = 14000
__all__ = (
    'N_GENES', 'LATENT_DIM', 'DOSE_LEVELS', 'load_frozen_vae', 'encode_dose_features',
    'ipf_balance', 'compute_effect_cp10k',
)


def load_frozen_vae(root_or_ckpt, vae_dir=None, device='cuda'):
    """Load the audited encoder/decoder or freeze a supplied model instance."""
    if isinstance(root_or_ckpt, torch.nn.Module):
        model = root_or_ckpt.to(device)
    else:
        path = Path(root_or_ckpt)
        is_root = path.is_dir()
        root = path if is_root else Path.cwd()
        checkpoint = root / encode.CHECKPOINT if is_root else path
        model = encode.load_vae(checkpoint, vae_dir or root / encode.VAE_DIR, device)
    return model.float().eval().requires_grad_(False)


def encode_dose_features(doses):
    """Return float32 log-relative dose and one-hot features, plus long indices."""
    doses = torch.as_tensor(doses, dtype=torch.float32).reshape(-1)
    matches = doses[:, None] == doses.new_tensor(DOSE_LEVELS)
    if not matches.any(dim=-1).all():
        raise ValueError(f'Expected doses from {DOSE_LEVELS}')
    one_hot = matches.float()
    return torch.cat((torch.log10(doses[:, None] / 0.5), one_hot), dim=-1), one_hot.argmax(-1)


def ipf_balance(q, target, steps=4, eps=1e-12):
    """Alternately fit population column means and per-cell simplex rows."""
    if q.dtype in (torch.bfloat16, torch.float16):
        q = q.float()
    target = target.to(q)
    if target.ndim == q.ndim - 1:
        target = target.unsqueeze(-2)
    for step in range(steps):
        mean = q.mean(dim=-2, keepdim=True)
        q = q * (target / mean.clamp_min(eps))
        if step == 0:
            # Seed positive target columns that have no support in the decoded cells.
            q = q + torch.where(mean == 0, target, 0)
        row_sum = q.sum(dim=-1, keepdim=True)
        q = torch.where(row_sum >= eps, q / row_sum.clamp_min(eps), target)
    return q


def compute_effect_cp10k(dmso_cp10k, delta_log1p):
    """Apply a log1p effect and close each resulting library to 10,000."""
    baseline = dmso_cp10k.float().clamp_min(0)
    log_expression = (torch.log1p(baseline) + delta_log1p.float()).clamp_min(0)
    # exp(x - max(x)) * (1 - exp(-x)) is max-shifted expm1(x).
    shift = log_expression.amax(dim=-1, keepdim=True).detach()
    expression = torch.exp(log_expression - shift) * -torch.expm1(-log_expression)
    library = expression.sum(dim=-1, keepdim=True)
    baseline_library = baseline.sum(dim=-1, keepdim=True)
    fallback = torch.where(baseline_library > 0, baseline / baseline_library.clamp_min(1e-12),
                           1.0 / baseline.shape[-1])
    return 10000 * torch.where(library > 0, expression / library.clamp_min(1e-12), fallback)


def _save_checkpoint(path, state):
    with atomic_path(path) as partial:
        torch.save(state, partial)


def _autocast(device):
    return torch.amp.autocast('cuda', dtype=torch.bfloat16,
                              enabled=device.type == 'cuda' and torch.cuda.is_bf16_supported())
