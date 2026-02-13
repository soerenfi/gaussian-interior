#!/usr/bin/env python3
"""
Training script for Gaussian Splatting interior reconstruction.

Optimizes the decoder to minimize photometric loss between rendered and ground truth images.

Usage:
    python train.py --video-path data/youtube_cache/8jsXi_51B40.mp4 --start-time 15 --duration 30 --epochs 100 --lr 1e-3
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import argparse
import logging
from pathlib import Path
from typing import Dict, Tuple
import math

# Create logs directory
Path("logs").mkdir(exist_ok=True)

# Configure logging to both file and console
log_file = Path("logs") / "training.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)
logger.info(f"Training logs: {log_file}")


def ssim(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Compute SSIM loss between two images.
    
    Args:
        img1: [H, W, 3] or [B, H, W, 3]
        img2: [H, W, 3] or [B, H, W, 3]
        
    Returns:
        SSIM loss (1 - SSIM), scalar
    """
    if img1.dim() == 3:
        img1 = img1.unsqueeze(0)
        img2 = img2.unsqueeze(0)
    
    # Ensure images are in [0, 1]
    img1 = torch.clamp(img1, 0, 1)
    img2 = torch.clamp(img2, 0, 1)
    
    # Simple SSIM implementation
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    
    mean1 = F.avg_pool2d(img1.permute(0, 3, 1, 2), window_size, stride=1, padding=window_size//2)
    mean2 = F.avg_pool2d(img2.permute(0, 3, 1, 2), window_size, stride=1, padding=window_size//2)
    
    sq1 = F.avg_pool2d(img1.permute(0, 3, 1, 2) ** 2, window_size, stride=1, padding=window_size//2)
    sq2 = F.avg_pool2d(img2.permute(0, 3, 1, 2) ** 2, window_size, stride=1, padding=window_size//2)
    
    var1 = sq1 - mean1 ** 2
    var2 = sq2 - mean2 ** 2
    cov = F.avg_pool2d(
        (img1.permute(0, 3, 1, 2) * img2.permute(0, 3, 1, 2)),
        window_size, stride=1, padding=window_size//2
    ) - mean1 * mean2
    
    ssim_map = ((2 * mean1 * mean2 + c1) * (2 * cov + c2)) / (
        (mean1 ** 2 + mean2 ** 2 + c1) * (var1 + var2 + c2)
    )
    
    return 1.0 - ssim_map.mean()


def render_gaussians_simple(
    means_3d: torch.Tensor,  # [N, 3]
    colors: torch.Tensor,    # [N, 3]
    opacities: torch.Tensor, # [N]
    image_size: Tuple[int, int] = (256, 448),
) -> torch.Tensor:
    """Simple max-blending renderer for Gaussians.
    
    For now, just return the average color weighted by opacity as a placeholder.
    Full gsplat rendering would go here.
    
    Args:
        means_3d: 3D positions
        colors: RGB colors
        opacities: Opacity values
        image_size: (H, W)
        
    Returns:
        Rendered image [H, W, 3]
    """
    h, w = image_size
    device = means_3d.device
    
    # Simple rendering: weighted average color
    # In production, use actual rasterization
    weighted_colors = colors * opacities.unsqueeze(-1)
    avg_color = weighted_colors.mean(dim=0)  # [3]
    
    # Create image filled with average color (replicate across spatial dims)
    rendered = avg_color.unsqueeze(0).unsqueeze(0).expand(h, w, 3).clone()
    
    return rendered


def main():
    parser = argparse.ArgumentParser(description="Train Gaussian Splatting model")
    parser.add_argument("--video-path", type=str, default="data/sample_video.mp4")
    parser.add_argument("--start-time", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda-l1", type=float, default=0.8)
    parser.add_argument("--lambda-ssim", type=float, default=0.2)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=50)
    parser.add_argument("--colmap-cameras-json", type=str, default=None,
                        help="Path to cameras.json from COLMAP (uses FOV estimation if None)")
    
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    logger.info("\n" + "=" * 70)
    logger.info("TRAINING: Gaussian Splatting Interior Reconstruction")
    logger.info("=" * 70 + "\n")
    
    # ======= LOAD DATA =======
    logger.info("Loading dataset...")
    from data.youtube_dataset import YouTubeInteriorDataset
    
    dataset = YouTubeInteriorDataset(
        args.video_path,
        target_size=(256, 448),
        num_views=9,
        num_samples=10,
        stride=5,
        start_time=args.start_time,
        duration=args.duration,
        colmap_cameras_json=args.colmap_cameras_json,
    )
    logger.info(f"[OK] Dataset loaded: {len(dataset)} samples")
    
    # ======= SETUP MODELS =======
    logger.info("Setting up models...")
    from models.encoders import DINOv2Encoder, MockCosmosEncoder
    from models.decoder import GaussianParameterHead
    from rendering.gsplat_wrapper import per_pixel_to_world_gaussians
    
    # Frozen encoders
    dino = DINOv2Encoder(freeze=True).to(device)
    cosmos = MockCosmosEncoder().to(device)
    
    # Trainable decoder
    decoder = GaussianParameterHead(
        input_dim=784,
        output_resolution=(256, 448),
        hidden_dim=128,
        num_upsampling_stages=3,
        sh_order=0,
    ).to(device)
    
    # Optimizer (only decoder parameters)
    optimizer = Adam(decoder.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    logger.info(f"[OK] Models ready")
    logger.info(f"  DINOv2: frozen")
    logger.info(f"  Cosmos: frozen")
    logger.info(f"  Decoder: {sum(p.numel() for p in decoder.parameters())} parameters")
    logger.info(f"  Optimizer: Adam(lr={args.lr})")
    
    # ======= TRAINING LOOP =======
    logger.info(f"\nStarting training for {args.epochs} epochs...")
    logger.info(f"  Lambda L1: {args.lambda_l1}")
    logger.info(f"  Lambda SSIM: {args.lambda_ssim}\n")
    
    best_loss = float('inf')
    
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        epoch_l1_loss = 0.0
        epoch_ssim_loss = 0.0
        num_batches = 0
        
        for batch_idx, sample in enumerate(dataset):
            # Load sample
            images = sample['images'].unsqueeze(0).to(device)  # [1, 9, 3, 256, 448]
            intrinsics = sample['intrinsics'].unsqueeze(0).to(device)  # [1, 9, 3, 3]
            extrinsics = sample['extrinsics'].unsqueeze(0).to(device)  # [1, 9, 4, 4]
            
            # Encode features
            with torch.no_grad():
                # Resize for DINOv2
                images_224 = F.interpolate(
                    images.reshape(-1, 3, 256, 448),
                    size=(224, 224),
                    mode='bilinear',
                    align_corners=False,
                )
                
                # DINOv2
                dino_features = dino(images_224)
                num_patches = dino_features.shape[1]
                spatial_size = int(num_patches ** 0.5)
                dino_spatial = dino_features.reshape(9, spatial_size, spatial_size, 768).permute(0, 3, 1, 2).unsqueeze(0)
                
                # Cosmos
                cosmos_features = cosmos(images.reshape(-1, 3, 256, 448)).view(1, 9, 16, 32, 56)
                
                # Upsample DINOv2 to match Cosmos
                dino_spatial = F.interpolate(
                    dino_spatial.reshape(1, 9*768, 16, 16),
                    size=(32, 56),
                    mode='bilinear',
                    align_corners=False,
                ).reshape(1, 9, 768, 32, 56)
                
                # Concatenate
                combined_features = torch.cat([dino_spatial, cosmos_features], dim=2)  # [1, 9, 784, 32, 56]
            
            # Decode Gaussians
            decoder_out = decoder(combined_features)
            
            # Transform to 3D
            gaussians = per_pixel_to_world_gaussians(
                depth=decoder_out['depth'],
                rotation=decoder_out['rotation'],
                scale=decoder_out['scale'],
                color=decoder_out['color'],
                opacity=decoder_out['opacity'],
                intrinsics=intrinsics,
                extrinsics=extrinsics,
                offset_xy=decoder_out.get('offset_xy', None),
            )
            
            # Compute loss over all 9 views
            batch_loss = 0.0
            batch_l1 = 0.0
            batch_ssim = 0.0
            num_views = images.shape[1]
            
            for view_idx in range(num_views):
                # Ground truth image
                gt_image = images[0, view_idx].permute(1, 2, 0)  # [H, W, 3]
                
                # Simple rendering for now (placeholder)
                rendered = render_gaussians_simple(
                    means_3d=gaussians['means_3d'][0, view_idx],
                    colors=gaussians['colors'][0, view_idx],
                    opacities=gaussians['opacities'][0, view_idx],
                    image_size=(256, 448),
                )
                
                # L1 loss
                l1_loss = F.l1_loss(rendered, gt_image)
                
                # SSIM loss
                ssim_loss = ssim(rendered.unsqueeze(0), gt_image.unsqueeze(0))
                
                # Combined loss
                view_loss = args.lambda_l1 * l1_loss + args.lambda_ssim * ssim_loss
                
                batch_loss += view_loss
                batch_l1 += l1_loss.item()
                batch_ssim += ssim_loss.item()
            
            # Average over views
            batch_loss = batch_loss / num_views
            batch_l1 = batch_l1 / num_views
            batch_ssim = batch_ssim / num_views
            
            # Backward pass
            optimizer.zero_grad()
            batch_loss.backward()
            
            # Gradient clipping to prevent explosion
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # Accumulate epoch stats
            epoch_loss += batch_loss.item()
            epoch_l1_loss += batch_l1
            epoch_ssim_loss += batch_ssim
            num_batches += 1
        
        # End of epoch
        scheduler.step()
        avg_loss = epoch_loss / num_batches
        avg_l1 = epoch_l1_loss / num_batches
        avg_ssim = epoch_ssim_loss / num_batches
        
        # Logging
        if (epoch + 1) % args.log_interval == 0:
            logger.info(f"Epoch {epoch+1}/{args.epochs}")
            logger.info(f"  Loss: {avg_loss:.6f} (L1: {avg_l1:.6f}, SSIM: {avg_ssim:.6f})")
            logger.info(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Checkpointing
        if avg_loss < best_loss:
            best_loss = avg_loss
            checkpoint_path = Path("checkpoints") / f"best_model.pth"
            checkpoint_path.parent.mkdir(exist_ok=True)
            torch.save(decoder.state_dict(), checkpoint_path)
            logger.info(f"  [NEW BEST] Saved to {checkpoint_path}")
        
        if (epoch + 1) % args.save_interval == 0:
            checkpoint_path = Path("checkpoints") / f"epoch_{epoch+1}.pth"
            checkpoint_path.parent.mkdir(exist_ok=True)
            torch.save(decoder.state_dict(), checkpoint_path)
            logger.info(f"  Saved checkpoint to {checkpoint_path}")
    
    logger.info("\n" + "=" * 70)
    logger.info("[OK] TRAINING COMPLETED")
    logger.info(f"Best loss: {best_loss:.6f}")
    logger.info("=" * 70 + "\n")


if __name__ == "__main__":
    main()
