"""Gaussian splat decoder head.

Predicts per-pixel 3D Gaussian parameters:
- depth
- 2D offset (sub-pixel within ray)
- rotation (quaternion)
- scale (3D extent)
- opacity
- color (SH coefficients)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class GaussianParameterHead(nn.Module):
    """Predicts per-pixel Gaussian parameters."""
    
    def __init__(
        self,
        input_dim: int = 256,
        output_resolution: Tuple[int, int] = (256, 448),
        hidden_dim: int = 128,
        num_upsampling_stages: int = 2,
        sh_order: int = 0,  # 0 = RGB only, 1 = 16 coeffs, etc.
    ):
        """
        Args:
            input_dim: Input feature dimension
            output_resolution: (H, W) target output resolution
            hidden_dim: Hidden channel dimension
            num_upsampling_stages: Number of upsampling stages
            sh_order: Spherical harmonic order (0=RGB, 1=4 RGB-SH, etc)
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_h, self.output_w = output_resolution
        self.sh_order = sh_order
        
        # SH coefficient count per color channel
        if sh_order == 0:
            sh_coeffs = 1  # RGB only
        else:
            sh_coeffs = (sh_order + 1) ** 2
        
        # Total output channels:
        # 1 (depth) + 2 (offset_xy) + 4 (quat) + 3 (scale) + 1 (opacity) + 3*sh_coeffs (color)
        self.num_gaussian_params = 1 + 2 + 4 + 3 + 1 + 3 * sh_coeffs
        
        # Upsampling stages
        self.upsampling_layers = self._build_upsampling_stages(
            input_dim, hidden_dim, num_upsampling_stages
        )
        
        # Final prediction head
        self.param_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, self.num_gaussian_params, 1),
        )
    
    def _build_upsampling_stages(
        self,
        input_dim: int,
        hidden_dim: int,
        num_stages: int,
    ) -> nn.Module:
        """Build upsampling decoder."""
        stages = []
        
        in_channels = input_dim
        for i in range(num_stages):
            # Transposed convolution or PixelShuffle
            stage = nn.Sequential(
                nn.ConvTranspose2d(
                    in_channels,
                    hidden_dim,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                ),
                nn.ReLU(),
                nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
                nn.ReLU(),
            )
            stages.append(stage)
            in_channels = hidden_dim
        
        return nn.Sequential(*stages)
    
    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Predict Gaussian parameters from fused features.
        
        Args:
            features: [B, V, C_fused, H_in, W_in]
            
        Returns:
            Dict with predicted parameters, one per camera:
            - depth: [B, V, H_out, W_out]
            - offset: [B, V, 2, H_out, W_out]
            - rotation: [B, V, 4, H_out, W_out]  (quaternion)
            - scale: [B, V, 3, H_out, W_out]
            - opacity: [B, V, H_out, W_out]
            - color: [B, V, 3, H_out, W_out] or SH coeffs
        """
        b, v, c, h_in, w_in = features.shape
        
        # Flatten batch and camera dims for processing
        features = rearrange(features, "b v c h w -> (b v) c h w")
        
        # Upsample to target resolution
        features = self.upsampling_layers(features)
        
        # Predict all parameters
        params = self.param_head(features)  # [(B*V), num_params, H_out, W_out]
        
        # Unflatten batch and camera
        params = params.reshape(b, v, self.num_gaussian_params, self.output_h, self.output_w)
        
        # Split into individual parameters
        offset = 0
        
        # Depth: 1 channel
        # Interior scenes typically have objects 2-20m away.
        # Use log-depth parameterisation centred around ~10m so the network
        # starts with a reasonable distribution instead of a flat plane at 0.8m.
        depth_raw = params[:, :, offset:offset+1, :, :]
        depth = torch.exp(depth_raw + 2.3)  # exp(0 + 2.3) ≈ 10m at init
        depth = depth.clamp(min=0.1, max=100.0)
        offset += 1
        
        # 2D offset: 2 channels
        offset_xy_raw = params[:, :, offset:offset+2, :, :]
        offset_xy = 0.5 * torch.tanh(offset_xy_raw)  # [-0.5, 0.5]
        offset += 2
        
        # Rotation (quaternion): 4 channels
        rotation_raw = params[:, :, offset:offset+4, :, :]
        rotation = F.normalize(rotation_raw, dim=2)  # Normalize to unit quaternion
        offset += 4
        
        # Scale: 3 channels
        # In log-space; needs to be large enough to cover scene geometry.
        # For a ~10m scene, reasonable Gaussian radii are 0.01 to 2.0m.
        scale_raw = params[:, :, offset:offset+3, :, :]
        scale = torch.exp(scale_raw - 2.0)  # exp(0 - 2) ≈ 0.135m at init
        scale = scale.clamp(min=1e-4, max=5.0)
        offset += 3
        
        # Opacity: 1 channel
        opacity_raw = params[:, :, offset:offset+1, :, :]
        opacity = torch.sigmoid(opacity_raw)
        offset += 1
        
        # Color/SH: remaining channels (3 per SH coefficient group)
        num_sh_channels = self.num_gaussian_params - offset
        color_raw = params[:, :, offset:, :, :]  # [B, V, num_sh_channels, H, W]
        
        # Apply sigmoid to map colors to [0, 1] range
        color = torch.sigmoid(color_raw)
        
        return {
            "depth": depth,           # [B, V, 1, H, W]
            "offset_xy": offset_xy,   # [B, V, 2, H, W]
            "rotation": rotation,     # [B, V, 4, H, W] (quaternion)
            "scale": scale,           # [B, V, 3, H, W]
            "opacity": opacity,       # [B, V, 1, H, W]
            "color": color,           # [B, V, 3, H, W] RGB in [0, 1]
        }


class DepthToPosition:
    """Convert per-pixel depth to 3D positions using camera intrinsics."""
    
    @staticmethod
    def depth_to_positions(
        depth: torch.Tensor,
        intrinsics: torch.Tensor,
        extrinsics: torch.Tensor,
        offset_xy: torch.Tensor = None,
    ) -> torch.Tensor:
        """Convert depth maps to 3D positions in ego frame.
        
        Args:
            depth: [B, V, 1, H, W] depth per pixel
            intrinsics: [B, V, 3, 3] camera intrinsic matrices
            extrinsics: [B, V, 4, 4] camera-to-ego transforms
            offset_xy: [B, V, 2, H, W] optional sub-pixel offset
            
        Returns:
            positions: [B, V, 3, H, W] 3D points in ego frame
        """
        b, v, _, h, w = depth.shape
        
        device = depth.device
        
        # Create ray directions for each pixel
        # Image coordinates: (x, y) in [0, W-1] × [0, H-1]
        y_coords = torch.arange(h, dtype=torch.float32, device=device)
        x_coords = torch.arange(w, dtype=torch.float32, device=device)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        # Add sub-pixel offset if provided
        if offset_xy is not None:
            offset_xy_squeezed = offset_xy.reshape(b, v, 2, h, w)
            xx = xx + offset_xy_squeezed[:, :, 0, :, :]
            yy = yy + offset_xy_squeezed[:, :, 1, :, :]
        
        # Normalize by intrinsics to get ray directions
        # For camera frame: [x, y, 1]^T at depth d gives 3D point [d*x/fx - d*cx/fx, ...]
        
        fx = intrinsics[..., 0, 0].view(b, v, 1, 1)
        fy = intrinsics[..., 1, 1].view(b, v, 1, 1)
        cx = intrinsics[..., 0, 2].view(b, v, 1, 1)
        cy = intrinsics[..., 1, 2].view(b, v, 1, 1)
        
        # Compute points in camera frame
        x_cam = depth.squeeze(2) * (xx - cx) / fx
        y_cam = depth.squeeze(2) * (yy - cy) / fy
        z_cam = depth.squeeze(2)
        
        # Stack to [B, V, 3, H, W]
        positions_cam = torch.stack([x_cam, y_cam, z_cam], dim=2)
        
        # Transform to world frame.
        # Extrinsics are world-to-camera: p_cam = R @ p_world + t
        # Invert to get camera-to-world: p_world = R^T @ p_cam - R^T @ t
        R_w2c = extrinsics[:, :, :3, :3]  # [B, V, 3, 3]
        t_w2c = extrinsics[:, :, :3, 3]   # [B, V, 3]
        
        R_inv = R_w2c.transpose(-2, -1)   # [B, V, 3, 3]  (R^T)
        t_inv = -torch.matmul(R_inv, t_w2c.unsqueeze(-1)).squeeze(-1)  # [B, V, 3]
        
        # Reshape for batch matrix multiplication
        positions_cam_flat = positions_cam.reshape(b, v, 3, -1)  # [B, V, 3, H*W]
        
        # p_world = R^T @ p_cam + (-R^T @ t)
        positions_ego_flat = torch.matmul(R_inv, positions_cam_flat)
        positions_ego_flat = positions_ego_flat + t_inv.unsqueeze(-1)
        
        # Reshape back
        positions_ego = positions_ego_flat.reshape(b, v, 3, h, w)
        
        return positions_ego


# Utility for easier imports
def rearrange(x, pattern):
    """Simple rearrange utility (would use einops in practice)."""
    from einops import rearrange as einops_rearrange
    return einops_rearrange(x, pattern)


if __name__ == "__main__":
    # Test
    b, v, c_fused, h_in, w_in = 1, 9, 256, 32, 56
    features = torch.randn(b, v, c_fused, h_in, w_in)
    
    decoder = GaussianParameterHead(
        input_dim=c_fused,
        output_resolution=(256, 448),
        sh_order=0,
    )
    
    params = decoder(features)
    
    print("Parameter shapes:")
    for key, val in params.items():
        print(f"  {key}: {val.shape}")
    
    print(f"\nExpected:")
    print(f"  depth: [1, 9, 1, 256, 448]")
    print(f"  offset_xy: [1, 9, 2, 256, 448]")
    print(f"  rotation: [1, 9, 4, 256, 448]")
    print(f"  scale: [1, 9, 3, 256, 448]")
    print(f"  opacity: [1, 9, 1, 256, 448]")
    print(f"  color: [1, 9, 3, 256, 448]")
