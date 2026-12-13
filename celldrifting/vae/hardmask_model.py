"""Store only learned pathway-member edges; reconstruct the mask for dense GEMM.

The temporary dense execution matrix has exact zeros off-mask. No trainable
off-mask entries or their Adam moments are retained.
"""
from collections import OrderedDict
import hashlib
import torch
from torch import nn
from .base_model import FactoredLinear, MergedPathwayVAE


def mask_edge_sha256(indices_or_mask) -> str:
    """Deterministic SHA-256 fingerprint of ordered non-zero (pathway, gene) mask edges."""
    t = torch.as_tensor(indices_or_mask)
    if t.ndim == 2:
        t = t.reshape(-1).nonzero(as_tuple=False).flatten()
    arr = t.detach().cpu().to(torch.int64).contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()

# Default configuration of the 7.40M control-only PertRake VAE (768 sparse Reactome/MSigDB C3
# modules + 256 residual latents; 107,855 non-zero mask edges on the 14,000-gene axis).
PERTRAKE_VAE_CONFIG = {
    'pathways': 768,
    'genes': 14000,
    'residual_dim': 256,
    'encoder_first_rank': 256,
    'encoder_hidden': [1024, 512],
    'residual_hidden': [128],
    'dropout': 0.1,
    'leak_scale': 0.0,
    'offmask_l1': 0.0,
    'residual_l2': 1e-4,
    'encoder_input': 'logcp10k',
    'extra_posterior_noise_std': 0.05,
}


class HardMaskPathwayVAE(MergedPathwayVAE):
    def __init__(self, reference):
        # Reuse the identically initialized Encoder, posterior heads, residual
        # Decoder and direct parameters, without allocating a second model.
        nn.Module.__init__(self)
        self.config = reference.config
        for name in ('pathways', 'genes', 'residual_dim', 'latent_dim'):
            setattr(self, name, getattr(reference, name))
        if float(self.config['leak_scale']) != 0:
            raise ValueError('Hard-mask decoding requires leak_scale=0')
        indices = reference.mask.reshape(-1).nonzero(as_tuple=False).flatten()
        self.register_buffer('member_indices', indices, persistent=False)
        self.register_buffer('mask', reference.mask, persistent=False)
        values = reference.W_pathway.detach().reshape(-1)[indices].clone()
        self._parameters = OrderedDict(W_members=nn.Parameter(values),
                                       bias=reference.bias, log_theta=reference.log_theta)
        for name, module in reference.named_children():
            self.add_module(name, module)

    def effective_pathway_weight(self):
        # Scatter gives exact member-edge gradients and efficient dense GEMM on
        # both CPU and BF16 CUDA, without relying on sparse-autocast support.
        dense = self.W_members.new_zeros(self.pathways * self.genes)
        return dense.scatter(0, self.member_indices, self.W_members).view(self.pathways, self.genes)

    def regularization(self):
        residual = sum(x.square().sum() for x in self.residual_decoder.parameters()) / self.genes
        return self.config['residual_l2'] * residual


def clip_hardmask_gradients(model, max_norm=5.):
    return torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm, foreach=False)


class UnmaskedDenseVAE(nn.Module):
    """Parameter-matched unmasked dense control VAE ablation (~7.39M parameters)."""

    def __init__(self, config: dict):
        super().__init__()
        self.config = dict(config)
        self.genes = int(config['genes'])
        self.pathways = int(config['pathways'])
        self.residual_dim = int(config['residual_dim'])
        self.latent_dim = self.pathways + self.residual_dim

        enc_hidden = list(config['encoder_hidden'])
        rank = config.get('encoder_first_rank')
        dropout = float(config['dropout'])
        layers = []
        if rank is not None:
            layers += [
                FactoredLinear(self.genes, enc_hidden[0], int(rank)),
                nn.LayerNorm(enc_hidden[0]),
                nn.SiLU(),
                nn.Dropout(dropout),
            ]
        else:
            layers += [
                nn.Linear(self.genes, enc_hidden[0]),
                nn.LayerNorm(enc_hidden[0]),
                nn.SiLU(),
                nn.Dropout(dropout),
            ]
        prev = enc_hidden[0]
        for width in enc_hidden[1:]:
            layers += [nn.Linear(prev, width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(dropout)]
            prev = width
        self.encoder = nn.Sequential(*layers)
        self.mu_head = nn.Linear(prev, self.latent_dim)
        self.logvar_head = nn.Linear(prev, self.latent_dim)

        dec_layers = []
        prev = self.latent_dim
        for width in config['residual_hidden']:
            dec_layers += [nn.Linear(prev, width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(dropout)]
            prev = width
        dec_layers.append(nn.Linear(prev, self.genes))
        self.residual_decoder = nn.Sequential(*dec_layers)
        self.bias = nn.Parameter(torch.zeros(self.genes))
        rng = torch.Generator().manual_seed(torch.initial_seed() + 314159)
        self.log_theta = nn.Parameter(torch.randn(self.genes, generator=rng))

    def encode(self, counts):
        counts = counts / counts.sum(1, keepdim=True).clamp_min(1.0) * 10000.0
        h = self.encoder(torch.log1p(counts))
        return self.mu_head(h).float(), self.logvar_head(h).float().clamp(-8.0, 8.0)

    def decode(self, z):
        residual = self.residual_decoder(z)
        logits = (residual + self.bias).float().clamp(-20.0, 20.0)
        proportions = torch.softmax(logits, dim=-1)
        theta = self.log_theta.float().clamp(-12.0, 12.0).exp()
        return proportions, theta, residual.new_zeros((z.shape[0], self.genes)), residual.float()

    def forward(self, counts, sample=True):
        m, v = self.encode(counts)
        z = m
        if sample:
            z = m + torch.randn_like(m) * (0.5 * v).exp()
            extra = float(self.config.get('extra_posterior_noise_std', 0.0))
            if extra > 0:
                z = z + extra * torch.randn_like(z)
        p, theta, pathway, residual = self.decode(z)
        return dict(m=m, v=v, z=z, p=p, theta=theta, pathway=pathway, residual=residual)

    def regularization(self):
        residual = sum(x.square().sum() for x in self.residual_decoder.parameters()) / self.genes
        return float(self.config['residual_l2']) * residual


UnmaskedDenseTinyVAE = UnmaskedDenseVAE
