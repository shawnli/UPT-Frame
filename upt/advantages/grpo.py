"""
Group Relative Policy Optimization (GRPO) Advantage Estimation.

This is a vectorized implementation that avoids Python loops for efficiency.
"""

from typing import Tuple, Optional
import torch

from upt.advantages.base import BaseAdvantage


class GRPO(BaseAdvantage):
    """
    GRPO advantage estimator.
    
    Computes advantages by normalizing rewards within groups (e.g., multiple
    responses to the same prompt) using group-wise mean and standard deviation.
    
    This implementation is fully vectorized for efficiency.
    """
    
    def __init__(self, config: Optional[dict] = None):
        """
        Initialize GRPO estimator.
        
        Args:
            config: Configuration dictionary. Supported keys:
                - 'use_std': Whether to normalize by standard deviation (default: True).
                - 'epsilon': Small constant for numerical stability (default: 1e-6).
                - 'min_group_size': Minimum group size for normalization (default: 2).
        """
        super().__init__(config)
        self.use_std = self.config.get('use_std', True)
        self.epsilon = self.config.get('epsilon', 1e-6)
        self.min_group_size = self.config.get('min_group_size', 2)
        
    def compute(
        self,
        rewards: torch.Tensor,
        mask: torch.Tensor,
        values: Optional[torch.Tensor] = None,
        group_ids: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute GRPO advantages.
        
        Args:
            rewards: Token-level rewards, shape (batch_size, seq_len).
            mask: Attention mask, shape (batch_size, seq_len).
            group_ids: Group IDs for each sample, shape (batch_size,).
                       Samples with the same ID are in the same group.
            
        Returns:
            Tuple of (advantages, returns), both with shape (batch_size, seq_len).
        """
        batch_size, seq_len = rewards.shape
        
        # Compute sequence-level scores (sum of token rewards)
        # Only sum over non-zero rewards (masked by rewards != 0)
        non_zero_mask = (rewards != 0).float()
        scores = (rewards * non_zero_mask).sum(dim=-1)  # (batch_size,)
        
        if group_ids is None:
            # If no group IDs provided, treat each sample as its own group
            # In this case, advantages are just centered scores
            advantages_seq = scores - scores.mean()
            if self.use_std:
                std = scores.std()
                if std > self.epsilon:
                    advantages_seq = advantages_seq / (std + self.epsilon)
        else:
            # Vectorized group-wise normalization
            advantages_seq = self._vectorized_group_normalize(scores, group_ids)
        
        # Broadcast sequence-level advantages to token-level
        # Shape: (batch_size, 1) -> (batch_size, seq_len)
        advantages = advantages_seq.unsqueeze(-1).expand(-1, seq_len) * mask
        
        # For GRPO, returns are the same as advantages
        returns = advantages.clone()
        
        return advantages, returns
    
    def _vectorized_group_normalize(
        self, 
        scores: torch.Tensor, 
        group_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Vectorized group-wise normalization.
        
        Args:
            scores: Sequence-level scores, shape (batch_size,).
            group_ids: Group IDs, shape (batch_size,).
            
        Returns:
            Normalized scores, shape (batch_size,).
        """
        device = scores.device
        batch_size = scores.shape[0]
        
        # Get unique group IDs
        unique_groups = torch.unique(group_ids)
        num_groups = unique_groups.shape[0]
        
        # Create a mapping from group_id to index
        # This allows us to use scatter operations
        group_to_idx = {gid.item(): idx for idx, gid in enumerate(unique_groups)}
        group_indices = torch.tensor(
            [group_to_idx[gid.item()] for gid in group_ids],
            device=device,
            dtype=torch.long
        )
        
        # Compute group sizes
        group_sizes = torch.zeros(num_groups, device=device, dtype=torch.long)
        group_sizes.scatter_add_(0, group_indices, torch.ones_like(group_indices))
        
        # Compute group sums
        group_sums = torch.zeros(num_groups, device=device, dtype=scores.dtype)
        group_sums.scatter_add_(0, group_indices, scores)
        
        # Compute group means
        group_means = group_sums / group_sizes.float().clamp(min=1)
        
        # Compute group standard deviations if needed
        if self.use_std:
            # Compute squared deviations
            means_expanded = group_means[group_indices]
            sq_deviations = (scores - means_expanded) ** 2
            
            # Sum squared deviations per group
            group_sq_sums = torch.zeros(num_groups, device=device, dtype=scores.dtype)
            group_sq_sums.scatter_add_(0, group_indices, sq_deviations)
            
            # Compute standard deviations
            group_stds = torch.sqrt(group_sq_sums / group_sizes.float().clamp(min=1))
            
            # For groups with size < min_group_size or std = 0, set std to 1
            invalid_mask = (group_sizes < self.min_group_size) | (group_stds < self.epsilon)
            group_stds = torch.where(invalid_mask, torch.ones_like(group_stds), group_stds)
            
            # Normalize
            stds_expanded = group_stds[group_indices]
            normalized_scores = (scores - means_expanded) / (stds_expanded + self.epsilon)
        else:
            # Just center by mean
            means_expanded = group_means[group_indices]
            normalized_scores = scores - means_expanded
        
        # For groups with size < min_group_size, set advantages to 0
        small_group_mask = group_sizes[group_indices] < self.min_group_size
        normalized_scores = torch.where(small_group_mask, torch.zeros_like(normalized_scores), normalized_scores)
        
        return normalized_scores

