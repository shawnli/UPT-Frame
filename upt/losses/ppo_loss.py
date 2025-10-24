"""
Proximal Policy Optimization (PPO) Loss Implementation.
"""

from typing import Dict, Optional
import torch

from upt.losses.base import BaseLoss
from upt.utils.torch_utils import masked_mean


class PPOLoss(BaseLoss):
    """
    PPO loss with clipped surrogate objective.
    
    Reference: https://arxiv.org/abs/1707.06347
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize PPO loss.
        
        Args:
            config: Configuration dictionary. Supported keys:
                - 'clip_ratio': Clipping range for PPO (default: 0.2).
                - 'clip_upper_bound': Upper bound for clipping (default: None).
                - 'value_loss_coef': Coefficient for value loss (default: 0.5).
                - 'entropy_coef': Coefficient for entropy bonus (default: 0.01).
        """
        super().__init__(config)
        self.clip_ratio = self.config.get('clip_ratio', 0.2)
        self.clip_upper_bound = self.config.get('clip_upper_bound', None)
        self.value_loss_coef = self.config.get('value_loss_coef', 0.5)
        self.entropy_coef = self.config.get('entropy_coef', 0.01)
        
    def compute(
        self,
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        values: Optional[torch.Tensor] = None,
        returns: Optional[torch.Tensor] = None,
        entropy: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        Compute the PPO loss.
        
        Args:
            log_probs: Log probabilities from current policy, shape (batch_size, seq_len).
            old_log_probs: Log probabilities from old policy, shape (batch_size, seq_len).
            advantages: Advantage estimates, shape (batch_size, seq_len).
            mask: Attention mask, shape (batch_size, seq_len).
            values: Value estimates (for value loss), shape (batch_size, seq_len).
            returns: Target returns (for value loss), shape (batch_size, seq_len).
            entropy: Entropy of the policy (for entropy bonus), shape (batch_size, seq_len).
            
        Returns:
            Dictionary with 'loss', 'policy_loss', 'value_loss', 'entropy', 'clipfrac', 'approx_kl'.
        """
        # Compute probability ratio
        ratio = torch.exp(log_probs - old_log_probs)
        
        # Compute surrogate losses
        surr1 = advantages * ratio
        
        # Determine clipping bounds
        lower_bound = 1.0 - self.clip_ratio
        if self.clip_upper_bound is not None:
            upper_bound = max(self.clip_upper_bound, 1.0 + self.clip_ratio)
        else:
            upper_bound = 1.0 + self.clip_ratio
            
        surr2 = advantages * torch.clamp(ratio, lower_bound, upper_bound)
        
        # Policy loss (negative because we want to maximize)
        policy_loss_per_token = -torch.min(surr1, surr2)
        
        if mask is not None:
            policy_loss = masked_mean(policy_loss_per_token, mask)
        else:
            policy_loss = policy_loss_per_token.mean()
        
        # Value loss (if values and returns are provided)
        value_loss = torch.tensor(0.0, device=log_probs.device)
        if values is not None and returns is not None:
            value_loss_per_token = (values - returns) ** 2
            if mask is not None:
                value_loss = masked_mean(value_loss_per_token, mask)
            else:
                value_loss = value_loss_per_token.mean()
        
        # Entropy bonus (if entropy is provided)
        entropy_loss = torch.tensor(0.0, device=log_probs.device)
        if entropy is not None:
            if mask is not None:
                entropy_loss = -masked_mean(entropy, mask)
            else:
                entropy_loss = -entropy.mean()
        
        # Total loss
        total_loss = (
            policy_loss 
            + self.value_loss_coef * value_loss 
            + self.entropy_coef * entropy_loss
        )
        
        # Compute metrics
        with torch.no_grad():
            # Clip fraction
            if mask is not None:
                clipfrac = masked_mean((torch.abs(ratio - 1.0) > self.clip_ratio).float(), mask)
            else:
                clipfrac = (torch.abs(ratio - 1.0) > self.clip_ratio).float().mean()
            
            # Approximate KL divergence
            approx_kl = masked_mean(old_log_probs - log_probs, mask) if mask is not None else (old_log_probs - log_probs).mean()
        
        return {
            'loss': total_loss,
            'policy_loss': policy_loss,
            'value_loss': value_loss,
            'entropy_loss': entropy_loss,
            'clipfrac': clipfrac,
            'approx_kl': approx_kl,
            'ratio_mean': ratio.mean(),
            'ratio_std': ratio.std()
        }

