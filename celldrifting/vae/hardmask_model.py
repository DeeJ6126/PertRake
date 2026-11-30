"""Store only learned pathway-member edges; reconstruct the mask for dense GEMM.

The temporary dense execution matrix has exact zeros off-mask. No trainable
off-mask entries or their Adam moments are retained.
"""
from collections import OrderedDict
import torch
from torch import nn
from .base_model import MergedPathwayVAE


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
