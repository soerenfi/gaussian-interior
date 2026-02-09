"""Losses: photometric and regularization."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class PhotometricLoss(nn.Module):
    """L1 + SSIM loss for rendering."""
    
    def __init__(self, l1_weight=0.8, ssim_weight=0.2):
        super().__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
    
    def forward(self, rendered, target):
        """Compute loss."""
        # TODO: Implement L1 + SSIM
        l1 = F.l1_loss(rendered, target)
        # ssim = ... (use pytorch-msssim)
        return l1
