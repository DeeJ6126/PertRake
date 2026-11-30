"""One raw pathway matrix with the original on/off-mask optimization semantics.

The reference implementation stays unchanged in training/model.py. The initial
two-matrix allocation is transient: only W_pathway is registered after __init__.
"""
from __future__ import annotations

import copy
import math
from collections import OrderedDict

import numpy as np
import torch
from torch import nn

from .layers import PathwayVAE


class FactoredLinear(nn.Module):
    """A rank-constrained affine layer; its two projections stay linear."""

    def __init__(self, inputs, outputs, rank):
        super().__init__()
        if not 0 < rank <= min(inputs, outputs):
            raise ValueError('First-layer rank is outside the matrix dimensions')
        self.in_features, self.out_features, self.rank = inputs, outputs, rank
        self.factor_in = nn.Linear(inputs, rank, bias=False)
        self.factor_out = nn.Linear(rank, outputs, bias=True)

    def forward(self, value):
        return self.factor_out(self.factor_in(value))

    def effective_weight(self):
        return self.factor_out.weight @ self.factor_in.weight


class UnmergedPathwayVAE(PathwayVAE):
    """Reference network with the adopted logCP10k encoder input."""

    def encode(self, counts):
        if self.config.get('encoder_input', 'logcp10k') == 'logcp10k':
            counts = counts / counts.sum(1, keepdim=True).clamp_min(1) * 10000
        return super().encode(counts)


def check_mask(mask):
    value = np.asarray(mask)
    if value.ndim != 2 or not value.size or not np.isfinite(value).all():
        raise ValueError('Pathway mask must be a finite, nonempty 2D array')
    if not np.logical_or(value == 0, value == 1).all():
        raise ValueError('Complementary pathway packing requires a binary mask')
    return value.astype(np.float32, copy=False)


def pack_legacy_state_dict(state, mask):
    """Pack active RAW parameters, leaving leak_scale explicit in decoding."""
    result = OrderedDict(state)
    if 'W_pathway' in result or 'W_on' not in result or 'W_off' not in result:
        raise ValueError('Expected an unmerged two-matrix model state')
    on = result.pop('W_on')
    off = result.pop('W_off')
    selector = torch.as_tensor(mask, device=on.device).bool()
    if on.shape != off.shape or selector.shape != on.shape:
        raise ValueError('Legacy pathway weights and mask disagree')
    result['W_pathway'] = torch.where(selector, on, off)
    return result


class MergedPathwayVAE(UnmergedPathwayVAE):
    """Identical decoder function with one raw parameter per pathway-gene pair."""

    def __init__(self, mask, config):
        mask = check_mask(mask)
        super().__init__(mask, config)
        leak = float(config['leak_scale'])
        if not math.isfinite(leak) or leak < 0:
            raise ValueError('leak_scale must be finite and nonnegative')
        packed = torch.where(self.mask.bool(), self.W_on.detach(), self.W_off.detach())
        # Preserve the logical direct-parameter order for semantic norm checks.
        self._parameters = OrderedDict(
            W_pathway=nn.Parameter(packed), bias=self.bias, log_theta=self.log_theta)
        rank = config.get('encoder_first_rank')
        if rank is not None:
            first = self.encoder[0]
            self.encoder[0] = FactoredLinear(first.in_features, first.out_features, int(rank))

    def effective_pathway_weight(self):
        scale = self.mask + self.config['leak_scale'] * self.offmask
        return self.W_pathway * scale

    def decode(self, z):
        pathway = z[:, :self.pathways] @ self.effective_pathway_weight()
        residual = self.residual_decoder(z[:, self.pathways:])
        logits = (pathway + residual + self.bias).float().clamp(-20, 20)
        proportions = torch.softmax(logits, dim=-1)
        theta = self.log_theta.float().clamp(-12, 12).exp()
        return proportions, theta, pathway.float(), residual.float()

    def regularization(self):
        off = (self.config['leak_scale'] * self.W_pathway * self.offmask).abs().sum() / self.genes
        residual = sum(x.square().sum() for x in self.residual_decoder.parameters()) / self.genes
        return self.config['offmask_l1'] * off + self.config['residual_l2'] * residual


def merged_from_reference(reference):
    """Convert weights; no training, statistics fitting, or dataset access."""
    model = MergedPathwayVAE(reference.mask.detach().cpu().numpy(), reference.config)
    model.to(device=reference.bias.device, dtype=reference.bias.dtype)
    model.load_state_dict(pack_legacy_state_dict(reference.state_dict(), reference.mask), strict=True)
    model.train(reference.training)
    return model


def pack_legacy_adamw(reference, merged, optimizer):
    """Convert active AdamW moments, group options, and scalar step counters."""
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError('Only AdamW conversion is specified')
    old = dict(reference.named_parameters())
    new = dict(merged.named_parameters())
    group_for = {}
    for i, group in enumerate(optimizer.param_groups):
        for parameter in group['params']:
            if parameter in group_for:
                raise ValueError('An optimizer parameter appears in multiple groups')
            group_for[parameter] = i
    if group_for[old['W_on']] != group_for[old['W_off']]:
        raise ValueError('On/off pathway weights must use the same AdamW group')
    groups = []
    for i, group in enumerate(optimizer.param_groups):
        options = {k: copy.deepcopy(v) for k, v in group.items()
                   if k not in ('params', 'param_names')}
        options['params'] = [p for name, p in new.items()
                             if group_for[old['W_on'] if name == 'W_pathway' else old[name]] == i]
        if options['params']:
            groups.append(options)
    result = torch.optim.AdamW(groups)
    selector = merged.mask.bool()
    for name, parameter in new.items():
        if name != 'W_pathway':
            result.state[parameter] = copy.deepcopy(optimizer.state.get(old[name], {}))
            continue
        a, b = optimizer.state.get(old['W_on'], {}), optimizer.state.get(old['W_off'], {})
        if set(a) != set(b):
            raise ValueError('On/off AdamW state keys differ')
        state = {}
        for key in a:
            x, y = a[key], b[key]
            if torch.is_tensor(x) and x.shape == old['W_on'].shape:
                state[key] = torch.where(selector, x, y).clone()
            elif torch.is_tensor(x):
                if not torch.equal(x, y):
                    raise ValueError('On/off scalar optimizer states differ: ' + key)
                state[key] = x.clone()
            else:
                if x != y:
                    raise ValueError('On/off optimizer metadata differ: ' + key)
                state[key] = copy.deepcopy(x)
        result.state[parameter] = state
    return result


@torch.no_grad()
def clip_gradients_like_legacy(model, max_norm=5.):
    """Use the original two logical pathway tensors for the clipping norm.

Packing changes floating-point reduction grouping in ordinary clip_grad_norm_.
This keeps that reduction order aligned with the reference implementation.
It does not change or rescale the raw packed gradient before norm clipping.
"""
    if not isinstance(model, MergedPathwayVAE):
        return torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm, foreach=False)
    norms = []
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        if name == 'W_pathway':
            norms.append(torch.linalg.vector_norm(parameter.grad * model.mask, 2))
            norms.append(torch.linalg.vector_norm(parameter.grad * model.offmask, 2))
        else:
            norms.append(torch.linalg.vector_norm(parameter.grad, 2))
    if not norms:
        return model.bias.new_zeros(())
    total = torch.linalg.vector_norm(torch.stack(norms), 2)
    factor = torch.clamp(max_norm / (total + 1e-6), max=1.)
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.mul_(factor)
    return total
