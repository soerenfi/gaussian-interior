"""Regularization losses."""

import torch
import torch.nn as nn

class RegularizationLoss(nn.Module):
    """Regularization on Gaussian parameters."""
    
    def __init__(self):
        super().__init__()
    
    def forward(self, scales, opacities):
        """Compute regularization loss."""
        # TODO: Implement depth smoothness, scale reg, etc.
        scale_reg = scales.mean()
        return scale_reg
