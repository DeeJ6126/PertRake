"""Ablated and superseded v1 modules retained solely for Fig. 4 reproducibility & legacy checkpoints.

The active frozen simplified architecture lives directly in ``celldrifting.model``
(``pop_head``, ``train_pop``, ``infer``) and does NOT import any module from this
subpackage during default training or inference.
"""

from .drifting_net import TEMPERATURES, TRANSPORT_TEMPERATURES, AnchoredDriftingNet, multi_temp_drift
from .pathway_film import PathwayFiLMModulator
from .route_b_pop import KernelHybridPopNet
from .route_c_pop import UnifiedCellDriftingPopNet

__all__ = (
    'AnchoredDriftingNet',
    'KernelHybridPopNet',
    'PathwayFiLMModulator',
    'TEMPERATURES',
    'TRANSPORT_TEMPERATURES',
    'UnifiedCellDriftingPopNet',
    'multi_temp_drift',
)
