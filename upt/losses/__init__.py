"""
Loss functions for UPT-Frame.
"""

from upt.losses.base import BaseLoss
from upt.losses.sft_loss import SFTLoss
from upt.losses.ppo_loss import PPOLoss
from upt.losses.hybrid_loss import HybridLoss

__all__ = [
    'BaseLoss',
    'SFTLoss',
    'PPOLoss',
    'HybridLoss',
]

