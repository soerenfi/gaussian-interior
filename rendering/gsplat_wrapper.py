"""Rendering using gsplat.

Requires:
  - Python 3.10
  - torch 2.4.1+cu124
  - gsplat 1.5.3+pt24cu124 (pre-compiled wheel)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)


class GsplatRenderer(nn.Module):
    """Differentiable Gaussian splatting renderer using gsplat.

    This renderer uses gsplat's CUDA-accelerated rasterization exclusively.
    No fallback renderer is provided — if gsplat fails, training should stop
    and the environment must be fixed.
    """

    def __init__(self):
        super().__init__()
        from gsplat import rasterization
        self._rasterization = rasterization

        # Verify CUDA is available
        if not torch.cuda.is_available():
            raise RuntimeError(
                "gsplat requires CUDA but torch.cuda.is_available() is False. "
                "Install the correct PyTorch CUDA build."
            )

        # Quick sanity check that gsplat's compiled backend loads
        try:
            from gsplat.cuda._backend import _C  # noqa: F401
            logger.info("[OK] gsplat CUDA backend loaded (pre-compiled)")
        except ImportError:
            logger.warning(
                "gsplat CUDA backend not pre-compiled — will JIT compile on first render. "
                "For best results use a pre-compiled wheel: "
                "pip install gsplat --index-url https://docs.gsplat.studio/whl/pt24cu124"
            )

    def render(
        self,
        means: torch.Tensor,          # [N, 3] world-space positions
        quats: torch.Tensor,           # [N, 4] rotation quaternions (w,x,y,z)
        scales: torch.Tensor,          # [N, 3] LINEAR scale (not log!)
        colors: torch.Tensor,          # [N, 3] RGB in [0,1]
        opacities: torch.Tensor,       # [N] opacity in [0,1]
        viewmats: torch.Tensor,        # [C, 4, 4] world-to-camera
        Ks: torch.Tensor,              # [C, 3, 3] intrinsic matrices
        image_size: Tuple[int, int],   # (H, W)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Render 3D Gaussians to images via gsplat CUDA rasterization.

        Returns:
            rendered: [C, H, W, 3]
            alphas:   [C, H, W, 1]
        """
        h, w = image_size
        rendered, alphas, _meta = self._rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmats,
            Ks=Ks,
            width=w,
            height=h,
        )
        return rendered, alphas  # [C, H, W, 3], [C, H, W, 1]


def per_pixel_to_world_gaussians(
    depth: torch.Tensor,  # [B, V, H, W]
    rotation: torch.Tensor,  # [B, V, 4, H, W] quaternion
    scale: torch.Tensor,  # [B, V, 3, H, W]
    color: torch.Tensor,  # [B, V, 3, H, W]
    opacity: torch.Tensor,  # [B, V, H, W]
    intrinsics: torch.Tensor,  # [B, V, 3, 3] or [V, 3, 3]
    extrinsics: torch.Tensor,  # [B, V, 4, 4] or [V, 4, 4] world-to-camera
    offset_xy: Optional[torch.Tensor] = None,  # [B, V, 2, H, W] sub-pixel offset
) -> Dict[str, torch.Tensor]:
    """Convert per-pixel Gaussian predictions to 3D Gaussians in world space.
    
    Args:
        depth: Predicted depth at each pixel
        rotation: Quaternion rotation at each pixel
        scale: Scale (extent) at each pixel
        color: RGB color at each pixel
        opacity: Opacity at each pixel
        intrinsics: Camera intrinsic matrices [K matrix]
        extrinsics: World-to-camera transform
        offset_xy: Optional sub-pixel offset [-0.5, 0.5]
        
    Returns:
        Dict with:
        - means_3d: [B, V, H*W, 3] 3D positions in world space
        - covars_3d: [B, V, H*W, 3, 3] 3D covariances
        - colors: [B, V, H*W, 3] colors
        - opacities: [B, V, H*W] opacities
    """
    # Handle decoder output which has channel dimension
    # depth: [B, V, 1, H, W] -> squeeze to [B, V, H, W]
    # opacity: [B, V, 1, H, W] -> squeeze to [B, V, H, W]
    if depth.ndim == 5 and depth.shape[2] == 1:
        depth = depth.squeeze(2)
    if opacity.ndim == 5 and opacity.shape[2] == 1:
        opacity = opacity.squeeze(2)
    
    b, v, h, w = depth.shape
    device = depth.device
    
    # Ensure intrinsics have batch dimension
    if intrinsics.dim() == 2:
        intrinsics = intrinsics.unsqueeze(0).unsqueeze(0).expand(b, v, 3, 3)
    elif intrinsics.dim() == 3:
        intrinsics = intrinsics.unsqueeze(0).expand(b, v, 3, 3)
    
    # Ensure extrinsics have batch dimension
    if extrinsics.dim() == 2:
        extrinsics = extrinsics.unsqueeze(0).unsqueeze(0).expand(b, v, 4, 4)
    elif extrinsics.dim() == 3:
        extrinsics = extrinsics.unsqueeze(0).expand(b, v, 4, 4)
    
    # Create pixel coordinates grid
    y_coords, x_coords = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing='ij'
    )
    
    # Add sub-pixel offset if provided
    if offset_xy is not None:
        x_coords = x_coords.unsqueeze(0).unsqueeze(0) + offset_xy[:, :, 0, :, :]
        y_coords = y_coords.unsqueeze(0).unsqueeze(0) + offset_xy[:, :, 1, :, :]
    else:
        x_coords = x_coords.unsqueeze(0).unsqueeze(0)
        y_coords = y_coords.unsqueeze(0).unsqueeze(0)
    
    # Unproject to 3D camera space
    # [u, v, 1]^T * depth -> [X, Y, Z]^T in camera space
    fx = intrinsics[:, :, 0, 0]  # [B, V]
    fy = intrinsics[:, :, 1, 1]  # [B, V]
    cx = intrinsics[:, :, 0, 2]  # [B, V]
    cy = intrinsics[:, :, 1, 2]  # [B, V]
    
    # Reshape for broadcasting
    fx = fx.view(b, v, 1, 1)
    fy = fy.view(b, v, 1, 1)
    cx = cx.view(b, v, 1, 1)
    cy = cy.view(b, v, 1, 1)
    
    # Unproject
    X_cam = (x_coords - cx) * depth / fx
    Y_cam = (y_coords - cy) * depth / fy
    Z_cam = depth
    
    # Stack to [B, V, H, W, 3]
    points_cam = torch.stack([X_cam, Y_cam, Z_cam], dim=-1)
    
    # Transform to world space
    # p_world = R^T * (p_cam - t) where extrinsic = [R | t] in world-to-camera
    # Or: p_world = R_inv @ (p_cam - t) = R^T @ (p_cam - t) for orthogonal R
    
    R = extrinsics[:, :, :3, :3]  # [B, V, 3, 3]
    t = extrinsics[:, :, :3, 3]  # [B, V, 3]
    
    # Inverse transform: world = R^T @ (cam - t) = R^T @ cam - R^T @ t
    # But we need the inverse: cam -> world
    # If W2C = [R | t], then C2W = [R^T | -R^T @ t]
    # p_world = R^T @ p_cam - R^T @ t
    
    R_inv = R.transpose(-2, -1)  # [B, V, 3, 3]
    t_inv = -torch.bmm(R_inv.view(b*v, 3, 3), t.view(b*v, 3, 1)).view(b, v, 3)
    
    # Reshape for batch matrix multiplication
    points_cam_flat = points_cam.view(b, v, h*w, 3, 1)  # [B, V, HW, 3, 1]
    
    # p_world = R_inv @ p_cam + t_inv
    means_3d = torch.matmul(R_inv.unsqueeze(2), points_cam_flat).squeeze(-1)  # [B, V, HW, 3]
    means_3d = means_3d + t_inv.unsqueeze(2)  # [B, V, HW, 3]
    
    # Flatten spatial dimensions
    color_flat = color.view(b, v, 3, h*w).permute(0, 1, 3, 2)  # [B, V, HW, 3]
    opacity_flat = opacity.view(b, v, h*w)  # [B, V, HW]
    
    # For covariance: transform from camera to world space
    # C_world = R_inv @ C_cam @ R_inv^T
    # For simplicity, use scale as a proxy (would need full 3x3 covariance for proper transform)
    scale_flat = scale.view(b, v, 3, h*w).permute(0, 1, 3, 2)  # [B, V, HW, 3]
    
    # Optional: use rotation to build proper 3D covariance
    # rotation_flat = rotation.view(b, v, 4, h*w).permute(0, 1, 3, 2)  # [B, V, HW, 4]
    # For now, just use diagonal covariance
    covars_3d = torch.diag_embed(scale_flat ** 2)  # [B, V, HW, 3, 3]
    
    return {
        'means_3d': means_3d,  # [B, V, HW, 3]
        'covars_3d': covars_3d,  # [B, V, HW, 3, 3]
        'colors': color_flat,  # [B, V, HW, 3]
        'opacities': opacity_flat,  # [B, V, HW]
        'quats': rotation.view(b, v, 4, h*w).permute(0, 1, 3, 2),  # [B, V, HW, 4]
        'scales': scale_flat,  # [B, V, HW, 3]
    }
