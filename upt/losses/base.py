"""
Base classes for loss functions in UPT-Frame.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import torch
import torch.nn as nn


class BaseLoss(ABC, nn.Module):
    """
    Abstract base class for all loss functions.
    
    All loss implementations should inherit from this class and implement
    the `compute` method.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the loss function.
        
        Args:
            config: Configuration dictionary for the loss function.
        """
        super().__init__()
        self.config = config or {}
        self.name = self.__class__.__name__
        
    @abstractmethod
    def compute(
        self,
        log_probs: torch.Tensor,
        old_log_probs: Optional[torch.Tensor] = None,
        advantages: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        Compute the loss and related metrics.
        
        Args:
            log_probs: Log probabilities from the current policy, shape (batch_size, seq_len).
            old_log_probs: Log probabilities from the old policy (for on-policy methods).
            advantages: Advantage estimates, shape (batch_size, seq_len).
            mask: Attention mask, shape (batch_size, seq_len).
            **kwargs: Additional arguments specific to the loss function.
            
        Returns:
            A dictionary containing:
                - 'loss': The computed loss (scalar tensor).
                - Additional metrics (e.g., 'clipfrac', 'kl', etc.).
        """
        raise NotImplementedError
        
    def forward(self, *args, **kwargs) -> Dict[str, torch.Tensor]:
        """
        Forward pass. Calls the `compute` method.
        """
        return self.compute(*args, **kwargs)
        
    def __repr__(self) -> str:
        return f"{self.name}(config={self.config})"

