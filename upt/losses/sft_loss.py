"""
Supervised Fine-Tuning (SFT) Loss Implementation.
"""

from typing import Dict, Optional
import torch

from upt.losses.base import BaseLoss
from upt.utils.torch_utils import masked_mean


class SFTLoss(BaseLoss):
    """
    Standard Supervised Fine-Tuning loss using negative log-likelihood.
    
    This loss is equivalent to the cross-entropy loss for language modeling,
    computed as -E[log π_θ(a|s)] over the dataset.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize SFT loss.
        
        Args:
            config: Configuration dictionary. Supported keys:
                - 'label_smoothing': Label smoothing factor (default: 0.0).
                - 'reduction': Reduction method ('mean' or 'sum', default: 'mean').
        """
        super().__init__(config)
        self.label_smoothing = self.config.get('label_smoothing', 0.0)
        self.reduction = self.config.get('reduction', 'mean')
        
    def compute(
        self,
        log_probs: torch.Tensor,
        old_log_probs: Optional[torch.Tensor] = None,
        advantages: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        Compute the SFT loss.
        
        Args:
            log_probs: Log probabilities, shape (batch_size, seq_len).
            mask: Attention mask, shape (batch_size, seq_len).
            
        Returns:
            Dictionary with 'loss' and 'perplexity'.
        """
        # Compute negative log-likelihood
        nll_loss = -log_probs
        
        # Apply mask if provided
        if mask is not None:
            if self.reduction == 'mean':
                loss = masked_mean(nll_loss, mask)
            elif self.reduction == 'sum':
                loss = (nll_loss * mask).sum()
            else:
                raise ValueError(f"Unsupported reduction: {self.reduction}")
        else:
            if self.reduction == 'mean':
                loss = nll_loss.mean()
            elif self.reduction == 'sum':
                loss = nll_loss.sum()
            else:
                raise ValueError(f"Unsupported reduction: {self.reduction}")
        
        # Compute perplexity
        with torch.no_grad():
            if mask is not None:
                avg_nll = masked_mean(nll_loss, mask)
            else:
                avg_nll = nll_loss.mean()
            perplexity = torch.exp(avg_nll)
        
        return {
            'loss': loss,
            'perplexity': perplexity,
            'avg_nll': avg_nll
        }

