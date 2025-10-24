"""
PyTorch utility functions for UPT-Frame.
"""

import torch
from typing import Optional


def masked_mean(
    tensor: torch.Tensor, 
    mask: torch.Tensor, 
    dim: Optional[int] = None,
    keepdim: bool = False
) -> torch.Tensor:
    """
    Compute the mean of a tensor with a mask.
    
    Args:
        tensor: Input tensor, shape (batch_size, seq_len) or any shape.
        mask: Boolean or binary mask, same shape as tensor.
        dim: Dimension along which to compute mean. If None, compute over all dimensions.
        keepdim: Whether to keep the reduced dimension.
        
    Returns:
        Masked mean tensor.
    """
    mask = mask.float()
    masked_tensor = tensor * mask
    
    if dim is None:
        # Compute mean over all dimensions
        sum_val = masked_tensor.sum()
        count = mask.sum().clamp(min=1e-9)
        return sum_val / count
    else:
        # Compute mean along specific dimension
        sum_val = masked_tensor.sum(dim=dim, keepdim=keepdim)
        count = mask.sum(dim=dim, keepdim=keepdim).clamp(min=1e-9)
        return sum_val / count


def masked_sum(
    tensor: torch.Tensor, 
    mask: torch.Tensor, 
    dim: Optional[int] = None,
    keepdim: bool = False
) -> torch.Tensor:
    """
    Compute the sum of a tensor with a mask.
    
    Args:
        tensor: Input tensor.
        mask: Boolean or binary mask, same shape as tensor.
        dim: Dimension along which to compute sum. If None, compute over all dimensions.
        keepdim: Whether to keep the reduced dimension.
        
    Returns:
        Masked sum tensor.
    """
    mask = mask.float()
    masked_tensor = tensor * mask
    
    if dim is None:
        return masked_tensor.sum()
    else:
        return masked_tensor.sum(dim=dim, keepdim=keepdim)


def masked_std(
    tensor: torch.Tensor, 
    mask: torch.Tensor, 
    dim: Optional[int] = None,
    keepdim: bool = False,
    unbiased: bool = True
) -> torch.Tensor:
    """
    Compute the standard deviation of a tensor with a mask.
    
    Args:
        tensor: Input tensor.
        mask: Boolean or binary mask, same shape as tensor.
        dim: Dimension along which to compute std. If None, compute over all dimensions.
        keepdim: Whether to keep the reduced dimension.
        unbiased: Whether to use unbiased estimation (Bessel's correction).
        
    Returns:
        Masked standard deviation tensor.
    """
    mask = mask.float()
    mean = masked_mean(tensor, mask, dim=dim, keepdim=True)
    
    squared_diff = (tensor - mean) ** 2
    masked_squared_diff = squared_diff * mask
    
    if dim is None:
        sum_squared_diff = masked_squared_diff.sum()
        count = mask.sum().clamp(min=1e-9)
    else:
        sum_squared_diff = masked_squared_diff.sum(dim=dim, keepdim=keepdim)
        count = mask.sum(dim=dim, keepdim=keepdim).clamp(min=1e-9)
    
    if unbiased:
        count = (count - 1).clamp(min=1e-9)
    
    variance = sum_squared_diff / count
    return torch.sqrt(variance)


def safe_log(tensor: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """
    Compute log with numerical stability.
    
    Args:
        tensor: Input tensor.
        eps: Small constant to add for stability.
        
    Returns:
        Log of tensor.
    """
    return torch.log(tensor.clamp(min=eps))


def safe_exp(tensor: torch.Tensor, max_val: float = 20.0) -> torch.Tensor:
    """
    Compute exp with clipping to prevent overflow.
    
    Args:
        tensor: Input tensor.
        max_val: Maximum value before exp.
        
    Returns:
        Exp of tensor.
    """
    return torch.exp(tensor.clamp(max=max_val))


def check_nan_inf(tensor: torch.Tensor, name: str = "tensor") -> bool:
    """
    Check if a tensor contains NaN or Inf values.
    
    Args:
        tensor: Input tensor.
        name: Name of the tensor for error message.
        
    Returns:
        True if NaN or Inf is found, False otherwise.
    """
    has_nan = torch.isnan(tensor).any().item()
    has_inf = torch.isinf(tensor).any().item()
    
    if has_nan:
        print(f"Warning: {name} contains NaN values")
    if has_inf:
        print(f"Warning: {name} contains Inf values")
    
    return has_nan or has_inf

