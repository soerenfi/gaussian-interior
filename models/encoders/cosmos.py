"""Cosmos Tokenizer CI8x8 Encoder (frozen) for appearance features."""

import torch
import torch.nn as nn
from typing import Tuple, Optional


class CosmosAppearanceEncoder(nn.Module):
    """Wrapper around Cosmos-CI8x8 tokenizer for appearance/texture features."""
    
    def __init__(self, model_name: str = "nvidia/Cosmos-0.1-Tokenizer-CI8x8", freeze: bool = True):
        """
        Args:
            model_name: Cosmos model identifier
            freeze: Whether to freeze all parameters
        """
        super().__init__()
        
        self.freeze = freeze
        self.model_name = model_name
        self.output_dim = 16  # Cosmos CI8x8 default
        self.stride = 8  # Output stride
        
        # Lazy initialization - model loads on first forward pass
        self._model = None
        self._initialized = False
        
    def _initialize_model(self):
        """Lazy initialization of Cosmos model."""
        if self._initialized:
            return
        
        try:
            # Try importing and loading Cosmos
            from cosmos_tokenizer.cosmos_tokenizer import Cosmos1InferenceTokenizer
            
            self._model = Cosmos1InferenceTokenizer.from_pretrained(
                self.model_name,
                cache_dir="./models/cosmos_cache",
            )
            
            if self.freeze:
                for param in self._model.parameters():
                    param.requires_grad = False
            
            self._initialized = True
            
        except ImportError:
            raise ImportError(
                "Cosmos tokenizer not installed. "
                "Install with: pip install cosmos-tokenizer"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load Cosmos model: {e}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract appearance features.
        
        Args:
            x: Input images [B, 3, H, W], H and W should be multiples of 8
               Values should be in [0, 1] range
               
        Returns:
            Continuous appearance latents [B, 16, H/8, W/8]
        """
        self._initialize_model()
        
        # Cosmos expects images in specific format
        # Normalize to [-1, 1] if needed
        if x.max() > 1.0:
            x = x / 255.0
        
        x = x * 2.0 - 1.0  # [0, 1] -> [-1, 1]
        
        if self.freeze:
            with torch.no_grad():
                # Depending on Cosmos version, the method name might vary
                if hasattr(self._model, 'encode'):
                    latents = self._model.encode(x)
                elif hasattr(self._model, 'forward'):
                    latents = self._model.forward(x)
                else:
                    raise NotImplementedError(f"Unknown Cosmos forward method")
        else:
            if hasattr(self._model, 'encode'):
                latents = self._model.encode(x)
            elif hasattr(self._model, 'forward'):
                latents = self._model.forward(x)
            else:
                raise NotImplementedError(f"Unknown Cosmos forward method")
        
        # Ensure output is [B, C, H/8, W/8]
        if latents.dim() == 4:
            return latents
        else:
            raise RuntimeError(f"Unexpected latent shape: {latents.shape}")
    
    def get_spatial_shape(self, input_h: int, input_w: int) -> Tuple[int, int]:
        """Get output spatial dimensions for given input size."""
        out_h = input_h // self.stride
        out_w = input_w // self.stride
        return out_h, out_w


class MockCosmosEncoder(nn.Module):
    """Mock Cosmos encoder for testing when cosmos-tokenizer is not available."""
    
    def __init__(self):
        super().__init__()
        self.output_dim = 16
        self.stride = 8
        # Simple projection network
        self.proj = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 16, kernel_size=4, stride=2, padding=1),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mock forward pass with ~1/8 stride."""
        # x is [B, 3, H, W]
        # Output should be [B, 16, H/8, W/8]
        return self.proj(x)
    
    def get_spatial_shape(self, input_h: int, input_w: int) -> Tuple[int, int]:
        out_h = input_h // self.stride
        out_w = input_w // self.stride
        return out_h, out_w


if __name__ == "__main__":
    # Test with mock encoder (Cosmos not installed)
    print("Testing with mock Cosmos encoder...")
    encoder = MockCosmosEncoder()
    
    x = torch.randn(2, 3, 256, 448)
    latents = encoder(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {latents.shape}")
    print(f"Expected: [2, 16, 32, 56]")
    
    h_out, w_out = encoder.get_spatial_shape(256, 448)
    print(f"Spatial shape: {h_out}x{w_out}")
