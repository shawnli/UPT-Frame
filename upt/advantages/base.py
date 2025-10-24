"""
Base classes for advantage estimation in UPT-Frame.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple
import torch


class BaseAdvantage(ABC):
    """
    Abstract base class for advantage estimation algorithms.
    
    All advantage estimators should inherit from this class and implement
    the `compute` method.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the advantage estimator.
        
        Args:
            config: Configuration dictionary for the estimator.
        """
        self.config = config or {}
        self.name = self.__class__.__name__
        
    @abstractmethod
    def compute(
        self,
        rewards: torch.Tensor,
        mask: torch.Tensor,
        values: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute advantages and returns.
        
        Args:
            rewards: Token-level rewards, shape (batch_size, seq_len).
            mask: Attention mask, shape (batch_size, seq_len).
            values: Value estimates (for GAE), shape (batch_size, seq_len).
            **kwargs: Additional arguments specific to the estimator.
            
        Returns:
            A tuple of (advantages, returns), both with shape (batch_size, seq_len).
        """
        raise NotImplementedError
        
    def __call__(self, *args, **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Call the compute method.
        """
        return self.compute(*args, **kwargs)
        
    def __repr__(self) -> str:
        return f"{self.name}(config={self.config})"

