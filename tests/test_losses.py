"""
Unit tests for loss functions.
"""

import pytest
import torch

from upt.losses import SFTLoss, PPOLoss, HybridLoss


class TestSFTLoss:
    """Tests for SFT loss."""
    
    def test_sft_loss_basic(self):
        """Test basic SFT loss computation."""
        loss_fn = SFTLoss()
        
        batch_size, seq_len = 4, 10
        # Use negative log probs to ensure positive loss
        log_probs = -torch.abs(torch.randn(batch_size, seq_len))
        mask = torch.ones(batch_size, seq_len)
        
        result = loss_fn.compute(log_probs=log_probs, mask=mask)
        
        assert 'loss' in result
        assert 'perplexity' in result
        assert result['loss'].shape == torch.Size([])
        assert result['loss'] > 0
        
    def test_sft_loss_with_mask(self):
        """Test SFT loss with partial masking."""
        loss_fn = SFTLoss()
        
        batch_size, seq_len = 4, 10
        # Use negative log probs to ensure positive loss
        log_probs = -torch.abs(torch.randn(batch_size, seq_len))
        mask = torch.zeros(batch_size, seq_len)
        mask[:, :5] = 1  # Only first 5 tokens are valid
        
        result = loss_fn.compute(log_probs=log_probs, mask=mask)
        
        assert 'loss' in result
        assert result['loss'] > 0


class TestPPOLoss:
    """Tests for PPO loss."""
    
    def test_ppo_loss_basic(self):
        """Test basic PPO loss computation."""
        loss_fn = PPOLoss(config={'clip_ratio': 0.2})
        
        batch_size, seq_len = 4, 10
        log_probs = torch.randn(batch_size, seq_len)
        old_log_probs = torch.randn(batch_size, seq_len)
        advantages = torch.randn(batch_size, seq_len)
        mask = torch.ones(batch_size, seq_len)
        
        result = loss_fn.compute(
            log_probs=log_probs,
            old_log_probs=old_log_probs,
            advantages=advantages,
            mask=mask
        )
        
        assert 'loss' in result
        assert 'policy_loss' in result
        assert 'clipfrac' in result
        assert 'approx_kl' in result
        assert result['loss'].shape == torch.Size([])
        
    def test_ppo_loss_clipping(self):
        """Test that PPO loss clips large ratios."""
        loss_fn = PPOLoss(config={'clip_ratio': 0.2})
        
        batch_size, seq_len = 4, 10
        # Create large difference in log probs to trigger clipping
        log_probs = torch.ones(batch_size, seq_len) * 2.0
        old_log_probs = torch.zeros(batch_size, seq_len)
        advantages = torch.ones(batch_size, seq_len)
        mask = torch.ones(batch_size, seq_len)
        
        result = loss_fn.compute(
            log_probs=log_probs,
            old_log_probs=old_log_probs,
            advantages=advantages,
            mask=mask
        )
        
        # Should have some clipping
        assert result['clipfrac'] > 0


class TestHybridLoss:
    """Tests for Hybrid loss."""
    
    def test_hybrid_loss_basic(self):
        """Test basic Hybrid loss computation."""
        loss_fn = HybridLoss(config={'sft_loss_coef': 1.0})
        
        batch_size, seq_len = 8, 10
        log_probs = torch.randn(batch_size, seq_len)
        old_log_probs = torch.randn(batch_size, seq_len)
        advantages = torch.randn(batch_size, seq_len)
        mask = torch.ones(batch_size, seq_len)
        
        # Half on-policy, half off-policy
        on_policy_mask = torch.zeros(batch_size, dtype=torch.bool)
        on_policy_mask[:batch_size//2] = True
        
        result = loss_fn.compute(
            log_probs=log_probs,
            old_log_probs=old_log_probs,
            advantages=advantages,
            mask=mask,
            on_policy_mask=on_policy_mask
        )
        
        assert 'loss' in result
        assert 'data/on_policy_ratio' in result
        assert 'data/off_policy_ratio' in result
        assert result['data/on_policy_ratio'].item() == pytest.approx(0.5, abs=0.01)
        
    def test_hybrid_loss_only_on_policy(self):
        """Test Hybrid loss with only on-policy data."""
        loss_fn = HybridLoss()
        
        batch_size, seq_len = 4, 10
        log_probs = torch.randn(batch_size, seq_len)
        old_log_probs = torch.randn(batch_size, seq_len)
        advantages = torch.randn(batch_size, seq_len)
        mask = torch.ones(batch_size, seq_len)
        on_policy_mask = torch.ones(batch_size, dtype=torch.bool)
        
        result = loss_fn.compute(
            log_probs=log_probs,
            old_log_probs=old_log_probs,
            advantages=advantages,
            mask=mask,
            on_policy_mask=on_policy_mask
        )
        
        assert 'loss' in result
        assert result['data/on_policy_ratio'].item() == 1.0
        
    def test_hybrid_loss_only_off_policy(self):
        """Test Hybrid loss with only off-policy data."""
        loss_fn = HybridLoss()
        
        batch_size, seq_len = 4, 10
        log_probs = torch.randn(batch_size, seq_len)
        old_log_probs = torch.randn(batch_size, seq_len)
        advantages = torch.randn(batch_size, seq_len)
        mask = torch.ones(batch_size, seq_len)
        on_policy_mask = torch.zeros(batch_size, dtype=torch.bool)
        
        result = loss_fn.compute(
            log_probs=log_probs,
            old_log_probs=old_log_probs,
            advantages=advantages,
            mask=mask,
            on_policy_mask=on_policy_mask
        )
        
        assert 'loss' in result
        assert result['data/on_policy_ratio'].item() == 0.0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

