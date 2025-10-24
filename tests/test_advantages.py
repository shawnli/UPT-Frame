"""
Unit tests for advantage estimation algorithms.
"""

import pytest
import torch

from upt.advantages import GRPO


class TestGRPO:
    """Tests for GRPO advantage estimator."""
    
    def test_grpo_basic(self):
        """Test basic GRPO computation."""
        estimator = GRPO(config={'use_std': True})
        
        batch_size, seq_len = 8, 10
        rewards = torch.randn(batch_size, seq_len)
        mask = torch.ones(batch_size, seq_len)
        
        # Create group IDs: 4 groups with 2 samples each
        group_ids = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        
        advantages, returns = estimator.compute(
            rewards=rewards,
            mask=mask,
            group_ids=group_ids
        )
        
        assert advantages.shape == (batch_size, seq_len)
        assert returns.shape == (batch_size, seq_len)
        
    def test_grpo_normalization(self):
        """Test that GRPO normalizes within groups."""
        estimator = GRPO(config={'use_std': True})
        
        batch_size, seq_len = 4, 10
        
        # Create rewards where each token has value 1
        rewards = torch.ones(batch_size, seq_len)
        mask = torch.ones(batch_size, seq_len)
        
        # Two groups
        group_ids = torch.tensor([0, 0, 1, 1])
        
        advantages, _ = estimator.compute(
            rewards=rewards,
            mask=mask,
            group_ids=group_ids
        )
        
        # Within each group, advantages should sum to 0 (approximately)
        group_0_adv = advantages[:2].sum()
        group_1_adv = advantages[2:].sum()
        
        assert group_0_adv.item() == pytest.approx(0.0, abs=1e-5)
        assert group_1_adv.item() == pytest.approx(0.0, abs=1e-5)
        
    def test_grpo_without_std(self):
        """Test GRPO without standard deviation normalization."""
        estimator = GRPO(config={'use_std': False})
        
        batch_size, seq_len = 4, 10
        rewards = torch.randn(batch_size, seq_len)
        mask = torch.ones(batch_size, seq_len)
        group_ids = torch.tensor([0, 0, 1, 1])
        
        advantages, _ = estimator.compute(
            rewards=rewards,
            mask=mask,
            group_ids=group_ids
        )
        
        assert advantages.shape == (batch_size, seq_len)
        
    def test_grpo_single_group(self):
        """Test GRPO with a single sample per group."""
        estimator = GRPO(config={'use_std': True, 'min_group_size': 2})
        
        batch_size, seq_len = 4, 10
        rewards = torch.randn(batch_size, seq_len)
        mask = torch.ones(batch_size, seq_len)
        
        # Each sample is its own group
        group_ids = torch.tensor([0, 1, 2, 3])
        
        advantages, _ = estimator.compute(
            rewards=rewards,
            mask=mask,
            group_ids=group_ids
        )
        
        # All advantages should be 0 because group size < min_group_size
        assert torch.allclose(advantages, torch.zeros_like(advantages))
        
    def test_grpo_vectorization_correctness(self):
        """Test that vectorized implementation matches naive implementation."""
        estimator = GRPO(config={'use_std': True})
        
        batch_size, seq_len = 8, 10
        rewards = torch.randn(batch_size, seq_len)
        mask = torch.ones(batch_size, seq_len)
        group_ids = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        
        # Compute using vectorized method
        advantages_vec, _ = estimator.compute(
            rewards=rewards,
            mask=mask,
            group_ids=group_ids
        )
        
        # Compute using naive method (for verification)
        scores = (rewards * (rewards != 0).float()).sum(dim=-1)
        advantages_naive = torch.zeros_like(scores)
        
        for gid in group_ids.unique():
            group_mask = group_ids == gid
            group_scores = scores[group_mask]
            if group_mask.sum() >= 2:
                mean = group_scores.mean()
                # Use unbiased=False to match PyTorch's default behavior in scatter operations
                std = group_scores.std(unbiased=False)
                advantages_naive[group_mask] = (group_scores - mean) / (std + 1e-6)
        
        advantages_naive = advantages_naive.unsqueeze(-1).expand(-1, seq_len) * mask
        
        # Should be very close
        assert torch.allclose(advantages_vec, advantages_naive, atol=1e-5)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

