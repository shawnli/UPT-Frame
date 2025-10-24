"""
Hybrid Loss combining SFT and PPO for on/off-policy data.
"""

from typing import Dict, Optional
import torch

from upt.losses.base import BaseLoss
from upt.losses.sft_loss import SFTLoss
from upt.losses.ppo_loss import PPOLoss
from upt.utils.torch_utils import masked_mean


class HybridLoss(BaseLoss):
    """
    Hybrid loss that combines SFT (for off-policy data) and PPO (for on-policy data).
    
    This implements the core idea from the HPT paper: dynamically mixing
    supervised and reinforcement learning signals based on data source.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize Hybrid loss.
        
        Args:
            config: Configuration dictionary. Supported keys:
                - 'sft_loss_coef': Coefficient for SFT loss (default: 1.0).
                - 'ppo_config': Configuration for PPO loss.
                - 'sft_config': Configuration for SFT loss.
        """
        super().__init__(config)
        self.sft_loss_coef = self.config.get('sft_loss_coef', 1.0)
        
        # Initialize sub-losses
        ppo_config = self.config.get('ppo_config', {})
        sft_config = self.config.get('sft_config', {})
        
        self.ppo_loss = PPOLoss(ppo_config)
        self.sft_loss = SFTLoss(sft_config)
        
    def compute(
        self,
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        mask: torch.Tensor,
        on_policy_mask: torch.Tensor,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        Compute the hybrid loss.
        
        Args:
            log_probs: Log probabilities, shape (batch_size, seq_len).
            old_log_probs: Old log probabilities, shape (batch_size, seq_len).
            advantages: Advantages, shape (batch_size, seq_len).
            mask: Attention mask, shape (batch_size, seq_len).
            on_policy_mask: Boolean mask indicating on-policy samples, shape (batch_size,).
            **kwargs: Additional arguments (e.g., values, returns, entropy).
            
        Returns:
            Dictionary with combined loss and metrics from both SFT and PPO.
        """
        # Separate on-policy and off-policy data
        off_policy_mask = ~on_policy_mask
        
        # Initialize losses
        total_loss = torch.tensor(0.0, device=log_probs.device)
        metrics = {}
        
        # Compute PPO loss for on-policy data
        if on_policy_mask.any():
            on_log_probs = log_probs[on_policy_mask]
            on_old_log_probs = old_log_probs[on_policy_mask]
            on_advantages = advantages[on_policy_mask]
            on_mask = mask[on_policy_mask]
            
            # Extract optional arguments
            on_values = kwargs.get('values', None)
            if on_values is not None:
                on_values = on_values[on_policy_mask]
            on_returns = kwargs.get('returns', None)
            if on_returns is not None:
                on_returns = on_returns[on_policy_mask]
            on_entropy = kwargs.get('entropy', None)
            if on_entropy is not None:
                on_entropy = on_entropy[on_policy_mask]
            
            ppo_result = self.ppo_loss.compute(
                log_probs=on_log_probs,
                old_log_probs=on_old_log_probs,
                advantages=on_advantages,
                mask=on_mask,
                values=on_values,
                returns=on_returns,
                entropy=on_entropy
            )
            
            total_loss = total_loss + ppo_result['loss']
            metrics.update({f'on_policy/{k}': v for k, v in ppo_result.items()})
        
        # Compute SFT loss for off-policy data
        if off_policy_mask.any():
            off_log_probs = log_probs[off_policy_mask]
            off_mask = mask[off_policy_mask]
            
            sft_result = self.sft_loss.compute(
                log_probs=off_log_probs,
                mask=off_mask
            )
            
            total_loss = total_loss + self.sft_loss_coef * sft_result['loss']
            metrics.update({f'off_policy/{k}': v for k, v in sft_result.items()})
        
        # Compute data distribution statistics
        with torch.no_grad():
            on_policy_ratio = on_policy_mask.float().mean()
            metrics['data/on_policy_ratio'] = on_policy_ratio
            metrics['data/off_policy_ratio'] = 1.0 - on_policy_ratio
        
        metrics['loss'] = total_loss
        return metrics

