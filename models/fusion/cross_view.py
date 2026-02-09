"""Cross-view fusion module for multi-camera feature aggregation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from einops import rearrange


class PositionalEncoding(nn.Module):
    """Positional encoding for camera poses."""
    
    def __init__(self, d_model: int = 256):
        super().__init__()
        self.d_model = d_model
        self.fc = nn.Linear(16, d_model)  # 4×4 pose matrix flattened
    
    def forward(self, extrinsics: torch.Tensor) -> torch.Tensor:
        """Encode camera extrinsics to position embedding.
        
        Args:
            extrinsics: [B, V, 4, 4] camera-to-ego matrices
            
        Returns:
            Position embeddings [B, V, d_model]
        """
        b, v = extrinsics.shape[:2]
        # Flatten to [B*V, 16]
        flat_ext = extrinsics.reshape(b*v, 16)
        pos_emb = self.fc(flat_ext)  # [B*V, d_model]
        pos_emb = pos_emb.reshape(b, v, -1)  # [B, V, d_model]
        return pos_emb


class MultiViewTransformer(nn.Module):
    """Transformer for cross-view feature fusion.
    
    Architecture:
    - Within-view self-attention (spatial)
    - Cross-view attention (multi-camera reasoning)
    - FFN projection
    """
    
    def __init__(
        self,
        input_dim: int = 784,  # 768 (DINOv2) + 16 (Cosmos) concatenated
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Project concatenated features to hidden dim
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Positional encoding for camera poses
        self.pos_enc = PositionalEncoding(hidden_dim)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            CrossViewTransformerLayer(
                hidden_dim,
                num_heads,
                dropout,
            )
            for _ in range(num_layers)
        ])
        
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
    
    def forward(
        self,
        features: torch.Tensor,
        extrinsics: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """Fuse multi-view features.
        
        Args:
            features: [B, V, C, H, W] concatenated DINOv2 + Cosmos
            extrinsics: [B, V, 4, 4] camera-to-ego transforms
            
        Returns:
            Fused features [B, V, C_fused, H, W]
        """
        b, v, c, h, w = features.shape
        
        # Flatten spatial dims: [B, V, C, H*W] -> [B, V, H*W, C]
        features = rearrange(features, "b v c h w -> b v (h w) c")
        
        # Project to hidden dim: [B, V, N, hidden_dim]
        x = self.input_proj(features)
        
        # Add positional encodings: [B, V, hidden_dim]
        pos_emb = self.pos_enc(extrinsics)
        x = x + pos_emb.unsqueeze(2)  # Broadcast to [B, V, 1, hidden_dim]
        
        # Transformer layers
        for layer in self.layers:
            x = layer(x)  # [B, V, N, hidden_dim]
        
        # Project back: [B, V, N, hidden_dim]
        x = self.output_proj(x)
        
        # Reshape back to spatial: [B, V, C_fused, H, W]
        x = rearrange(x, "b v (h w) c -> b v c h w", h=h, w=w)
        
        return x


class CrossViewTransformerLayer(nn.Module):
    """Single transformer layer with within-view and cross-view attention."""
    
    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
        ffn_ratio: float = 4.0,
    ):
        super().__init__()
        
        # Within-view self-attention (spatial tokens attend to each other)
        self.spatial_attn = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        
        # Cross-view attention (camera tokens attend to each other)
        # This is a lightweight global attention across camera tokens
        self.cross_view_attn = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        
        # Layer norms and FFN
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        
        ffn_dim = int(hidden_dim * ffn_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: [B, V, N, C] where B=batch, V=cameras, N=spatial tokens, C=hidden_dim
            
        Returns:
            [B, V, N, C]
        """
        b, v, n, c = x.shape
        
        # 1. Within-view self-attention (spatial)
        # Flatten batch and camera dims: [B*V, N, C]
        x_spatial = rearrange(x, "b v n c -> (b v) n c")
        
        x_spatial_attn, _ = self.spatial_attn(x_spatial, x_spatial, x_spatial)
        x_spatial = self.norm1(x_spatial + x_spatial_attn)
        
        # 2. Cross-view attention
        # Average over spatial tokens to get camera-level features: [B, V, C]
        x_camera = x_spatial.reshape(b, v, n, c).mean(dim=2)
        
        x_camera_attn, _ = self.cross_view_attn(
            x_camera, x_camera, x_camera
        )
        x_camera = self.norm2(x_camera + x_camera_attn)  # [B, V, C]
        
        # Broadcast back to spatial tokens and combine
        x_spatial = x_spatial.reshape(b, v, n, c)
        x_spatial = x_spatial + x_camera.unsqueeze(2)  # [B, V, N, C]
        
        # 3. FFN
        x_ffn = self.ffn(x_spatial)
        x = self.norm3(x_spatial + x_ffn)
        
        return x


if __name__ == "__main__":
    # Test
    b, v, c_in, h, w = 1, 9, 784, 32, 56
    features = torch.randn(b, v, c_in, h, w)
    extrinsics = torch.eye(4).unsqueeze(0).unsqueeze(0).repeat(b, v, 1, 1)
    
    fusion = MultiViewTransformer(input_dim=c_in, hidden_dim=256, num_layers=2)
    output = fusion(features, extrinsics)
    
    print(f"Input:  {features.shape}")
    print(f"Output: {output.shape}")
    print(f"Expected: [{b}, {v}, 256, {h}, {w}]")
