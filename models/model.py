"""Core model architecture."""

import torch
import torch.nn as nn
from typing import Dict

# These will be sketched in for now
class GaussianSplatWorldModel(nn.Module):
    """Full model: encoders → fusion → decoder → renderer."""
    
    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        # TODO: Implement full model assembly
        pass
    
    def forward(self, batch: Dict) -> Dict:
        """Forward pass."""
        # TODO
        pass
