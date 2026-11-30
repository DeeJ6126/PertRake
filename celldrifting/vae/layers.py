"""A0: shared pathway/residual NB VAE, adapted from Reference/models_v4.py."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class EncoderResidualBlock(nn.Module):
    """Two same-width linear transforms, with a skip around both transforms."""
    def __init__(self, width, dropout):
        super().__init__()
        self.branch = nn.Sequential(nn.Linear(width,width), nn.LayerNorm(width), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(width,width), nn.LayerNorm(width))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(F.silu(x+self.branch(x)))


class PathwayVAE(nn.Module):
    def __init__(self, mask: np.ndarray, config: dict):
        super().__init__()
        self.config = config
        self.pathways, self.genes = mask.shape
        self.residual_dim = config['residual_dim']
        self.latent_dim = self.pathways + self.residual_dim
        # Static masks are shipped once alongside the run, not duplicated in every checkpoint.
        self.register_buffer('mask', torch.as_tensor(mask, dtype=torch.float32), persistent=False)
        self.register_buffer('offmask', 1.0 - self.mask, persistent=False)
        layers, previous = [], self.genes
        for hidden in config['encoder_hidden']:
            layers += [nn.Linear(previous, hidden), nn.LayerNorm(hidden),
                       nn.SiLU(), nn.Dropout(config['dropout'])]
            previous = hidden
        for _ in range(config.get('encoder_residual_blocks',0)):
            layers.append(EncoderResidualBlock(previous,config['dropout']))
        self.encoder = nn.Sequential(*layers)
        self.mu_pathway = nn.Linear(previous, self.pathways)
        self.logvar_pathway = nn.Linear(previous, self.pathways)
        self.mu_residual = nn.Linear(previous, self.residual_dim)
        self.logvar_residual = nn.Linear(previous, self.residual_dim)
        self.W_on = nn.Parameter(torch.empty(self.pathways, self.genes))
        self.W_off = nn.Parameter(torch.empty(self.pathways, self.genes))
        common_rng = (torch.Generator().manual_seed(torch.initial_seed()+314159)
                      if config.get('component_initialization_stream',False) else None)
        nn.init.xavier_uniform_(self.W_on, gain=0.5, generator=common_rng)
        nn.init.xavier_uniform_(self.W_off, gain=0.5, generator=common_rng)
        residual_layers=[]; previous=self.residual_dim
        for hidden in config.get('residual_hidden',[256]):
            residual_layers += [nn.Linear(previous,hidden),nn.LayerNorm(hidden),nn.SiLU(),
                               nn.Dropout(config['dropout'])]
            previous=hidden
        residual_layers.append(nn.Linear(previous,self.genes))
        self.residual_decoder = nn.Sequential(*residual_layers)
        self.bias = nn.Parameter(torch.zeros(self.genes))
        self.log_theta = nn.Parameter(torch.randn(self.genes,generator=common_rng))

    def encode(self, counts):
        h = self.encoder(torch.log1p(counts))
        m = torch.cat((self.mu_pathway(h), self.mu_residual(h)), dim=-1)
        v = torch.cat((self.logvar_pathway(h), self.logvar_residual(h)), dim=-1)
        return m.float(), v.float().clamp(-8, 8)

    def decode(self, z):
        effective = self.W_on * self.mask + self.config['leak_scale'] * self.W_off * self.offmask
        pathway = z[:, :self.pathways] @ effective
        residual = self.residual_decoder(z[:, self.pathways:])
        logits = (pathway + residual + self.bias).float().clamp(-20, 20)
        proportions = torch.softmax(logits, dim=-1)
        theta = self.log_theta.float().clamp(-12, 12).exp()
        return proportions, theta, pathway.float(), residual.float()

    def forward(self, counts, sample=True):
        m, v = self.encode(counts)
        z = m
        if sample:
            z = m + torch.randn_like(m) * (0.5 * v).exp()
            extra = self.config.get('extra_posterior_noise_std', 0)
            if extra:
                z = z + extra * torch.randn_like(z)
        p, theta, pathway, residual = self.decode(z)
        return dict(m=m, v=v, z=z, p=p, theta=theta, pathway=pathway, residual=residual)

    def regularization(self):
        off = (self.config['leak_scale'] * self.W_off * self.offmask).abs().sum() / self.genes
        residual = sum(x.square().sum() for x in self.residual_decoder.parameters()) / self.genes
        return self.config['offmask_l1'] * off + self.config['residual_l2'] * residual


def nb_nll(counts, mean, theta):
    """Exact NB negative log PMF, elementwise, float32; theta is inverse dispersion."""
    x, mu, t = counts.float(), mean.float().clamp_min(1e-7), theta.float().clamp_min(1e-6)
    return (torch.lgamma(t) + torch.lgamma(x + 1) - torch.lgamma(x + t)
            + t * torch.log1p(mu / t) + x * (torch.log(t + mu) - torch.log(mu)))


def kl_dimensions(mean, logvar):
    return 0.5 * (mean.square() + logvar.exp() - 1 - logvar)


def objective(model, counts, output, beta_p, beta_r, include_regularization=True):
    library = counts.sum(-1, keepdim=True)
    recon = nb_nll(counts, output['p'] * library, output['theta']).sum(-1).mean()
    kd = kl_dimensions(output['m'], output['v'])
    kp = kd[:, :model.pathways].sum(-1).mean()
    kr = kd[:, model.pathways:].sum(-1).mean()
    reg = model.regularization() if include_regularization else recon.new_zeros(())
    return recon + beta_p * kp + beta_r * kr + reg, dict(recon=recon, kl_pathway=kp, kl_residual=kr, reg=reg)
