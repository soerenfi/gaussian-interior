"""DINOv2 Vision Transformer Encoder (frozen)"""

import torch
import torch.nn as nn
from typing import Tuple


class DINOv2Encoder(nn.Module):
    """Wrapper around DINOv2-ViT-B/14 for geometry feature extraction."""
    
    def __init__(self, model_name: str = "dinov2_vitb14", freeze: bool = True):
        """
        Args:
            model_name: DINOv2 model variant
            freeze: Whether to freeze all parameters
        """
        super().__init__()
        
        # Load pretrained DINOv2
        self.model = torch.hub.load(
            'facebookresearch/dinov2',
            model_name,
        )
        
        self.freeze = freeze
        if freeze:
            self._freeze_params()
        
        # Get output dimension from model
        self.output_dim = self.model.embed_dim  # 768 for ViT-B
        self.patch_size = 14  # ViT-B/14
        
    def _freeze_params(self):
        """Freeze all model parameters."""
        for param in self.model.parameters():
            param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract patch tokens (features).
        
        Args:
            x: Input images [B, 3, H, W], H and W should be multiples of 14
            
        Returns:
            Patch features [B, N_patches, 768] where N_patches = (H/14) * (W/14)
        """
        if self.freeze:
            self.model.eval()
            with torch.no_grad():
                # Get the last layer output which has all patch embeddings
                # Use __call__ which returns just the patch features without CLS
                # dinov2 models return a dict when using forward_features
                features = self.model.forward_features(x)
        else:
            features = self.model.forward_features(x)
        
        # The returned dict should have various keys
        # Try multiple keys to find the right tensor
        if isinstance(features, dict):
            # Try 'x' first (most common)
            if 'x' in features:
                all_tokens = features['x']  # [B, 257, 768] for 224x224 input (256 patches + 1 CLS)
            elif 'tokens' in features:
                all_tokens = features['tokens']
            else:
                # Fallback: get largest tensor
                tensors = [v for v in features.values() if isinstance(v, torch.Tensor)]
                all_tokens = sorted(tensors, key=lambda t: t.numel(), reverse=True)[0]
        else:
            all_tokens = features
        
        # Remove CLS token if it exists (it's the first token)
        if all_tokens.ndim == 3 and all_tokens.shape[1] > 256:
            patch_tokens = all_tokens[:, 1:, :]  # Skip CLS token
        else:
            patch_tokens = all_tokens
        
        return patch_tokens
    
    def forward_with_cls(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get both patch tokens and CLS token.
        
        Returns:
            (patch_tokens [B, N_patches, 768], cls_token [B, 768])
        """
        if self.freeze:
            with torch.no_grad():
                features = self.model.forward_features(x)
                tokens = features['x']
        else:
            features = self.model.forward_features(x)
            tokens = features['x']
        
        cls_token = tokens[:, 0, :]
        patch_tokens = tokens[:, 1:, :]
        
        return patch_tokens, cls_token
    
    def get_spatial_shape(self, input_h: int, input_w: int) -> Tuple[int, int]:
        """Get output spatial dimensions for given input size."""
        out_h = input_h // self.patch_size
        out_w = input_w // self.patch_size
        return out_h, out_w


if __name__ == "__main__":
    # Test
    encoder = DINOv2Encoder(freeze=True)
    x = torch.randn(2, 3, 224, 224)
    features = encoder(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {features.shape}")
    print(f"Expected: [2, 256, 768] (2 imgs, 16x16 patches, 768-dim)")
