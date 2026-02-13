#!/usr/bin/env python3
"""
Training script with real-time Viser visualization.

Shows loss curves, rendered outputs, and Gaussians during training.

Usage:
    python train_with_viz.py --video-path data/youtube_cache/8jsXi_51B40.mp4 --start-time 15 --duration 30 --epochs 100
"""

import os
# Ensure CUDA_HOME is set for gsplat JIT compilation (must happen before torch imports)
if not os.environ.get("CUDA_HOME"):
    for _candidate in [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8",
    ]:
        if os.path.isdir(_candidate):
            os.environ["CUDA_HOME"] = _candidate
            break

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import argparse
import logging
from pathlib import Path
from typing import Dict, Tuple, List
import numpy as np
from PIL import Image
import json
from datetime import datetime

# Create logs directory
Path("logs").mkdir(exist_ok=True)

# Configure logging
log_file = Path("logs") / "training_viz.log"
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
    """Compute SSIM loss between two images."""
    if img1.dim() == 3:
        img1 = img1.unsqueeze(0)
        img2 = img2.unsqueeze(0)
    
    img1 = torch.clamp(img1, 0, 1)
    img2 = torch.clamp(img2, 0, 1)
    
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
    means_3d: torch.Tensor,
    colors: torch.Tensor,
    opacities: torch.Tensor,
    image_size: Tuple[int, int] = (256, 448),
) -> torch.Tensor:
    """Simple rendering: weighted average color (legacy fallback)."""
    h, w = image_size
    colors_flat = colors.reshape(-1, 3)
    opacities_flat = opacities.reshape(-1)
    weighted_colors = colors_flat * opacities_flat.unsqueeze(-1)
    rendered = weighted_colors.reshape(h, w, 3)
    return rendered


def save_rendered_image(rendered: torch.Tensor, epoch: int, view_idx: int, output_dir: str = "outputs/rendered") -> None:
    """Save rendered image to file.
    
    Args:
        rendered: [H, W, 3] tensor in [0, 1]
        epoch: Epoch number
        view_idx: View index
        output_dir: Output directory
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Convert to numpy and scale to 0-255
    img = (rendered.clamp(0, 1).cpu().detach().numpy() * 255).astype(np.uint8)
    
    # Save as PNG
    filepath = Path(output_dir) / f"epoch_{epoch:03d}_view_{view_idx:02d}.png"
    Image.fromarray(img).save(filepath)
    logger.debug(f"Saved rendered image to {filepath}")


def save_comparison_image(
    gt: torch.Tensor,
    rendered: torch.Tensor,
    epoch: int,
    view_idx: int,
    output_dir: str = "outputs/comparisons",
) -> None:
    """Save side-by-side GT | Rendered comparison image.

    Args:
        gt: [H, W, 3] ground-truth tensor in [0, 1]
        rendered: [H, W, 3] rendered tensor in [0, 1]
        epoch: Epoch number
        view_idx: View index
        output_dir: Output directory
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    gt_np = (gt.clamp(0, 1).cpu().detach().numpy() * 255).astype(np.uint8)
    rd_np = (rendered.clamp(0, 1).cpu().detach().numpy() * 255).astype(np.uint8)

    # 2-pixel white separator
    sep = np.full((gt_np.shape[0], 2, 3), 255, dtype=np.uint8)
    combined = np.concatenate([gt_np, sep, rd_np], axis=1)

    filepath = Path(output_dir) / f"epoch_{epoch:04d}_view_{view_idx:02d}.png"
    Image.fromarray(combined).save(filepath)
    logger.debug(f"Saved comparison image to {filepath}")


def should_save_comparison(epoch: int) -> bool:
    """Adaptive save frequency: dense early, sparse later."""
    if epoch <= 20:
        return True                   # every epoch for first 20
    elif epoch <= 100:
        return epoch % 10 == 0         # every 10 for 21-100
    else:
        return epoch % 25 == 0         # every 25 after that


def save_gsplat_results(
    epoch: int,
    means_3d: torch.Tensor,
    colors: torch.Tensor,
    opacities: torch.Tensor,
    loss: float,
    output_dir: str = "gsplat_results"
):
    """Save gsplat parameters to file for analysis."""
    Path(output_dir).mkdir(exist_ok=True)
    
    means_np = means_3d.cpu().detach().numpy()
    colors_np = colors.cpu().detach().numpy()
    opacities_np = opacities.cpu().detach().numpy()
    
    # Sample every 100th point to keep file size manageable
    stride = max(1, len(means_np) // 1000)
    sampled_idx = np.arange(0, len(means_np), stride)
    
    result = {
        'epoch': epoch,
        'loss': float(loss),
        'timestamp': datetime.now().isoformat(),
        'num_points': len(means_np),
        'stats': {
            'means_min': means_np.min(axis=0).tolist(),
            'means_max': means_np.max(axis=0).tolist(),
            'means_mean': means_np.mean(axis=0).tolist(),
            'colors_min': colors_np.min(axis=0).tolist(),
            'colors_max': colors_np.max(axis=0).tolist(),
            'colors_mean': colors_np.mean(axis=0).tolist(),
            'opacities_min': float(opacities_np.min()),
            'opacities_max': float(opacities_np.max()),
            'opacities_mean': float(opacities_np.mean()),
        },
        'sample': {
            'means': means_np[sampled_idx].tolist(),
            'colors': colors_np[sampled_idx].tolist(),
            'opacities': opacities_np[sampled_idx].tolist(),
        }
    }
    
    with open(Path(output_dir) / f"epoch_{epoch:03d}.json", 'w') as f:
        json.dump(result, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Train with Viser visualization")
    parser.add_argument("--video-path", type=str, default=None,
                        help="Path to video (not needed when using COLMAP frames)")
    parser.add_argument("--start-time", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda-l1", type=float, default=0.8)
    parser.add_argument("--lambda-ssim", type=float, default=0.2)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--viser-port", type=int, default=8080)
    parser.add_argument("--colmap-cameras-json", type=str, default=None,
                        help="Path to cameras.json from COLMAP (uses FOV estimation if None)")
    parser.add_argument("--use-colmap-frames", action="store_true", default=True,
                        help="Load actual COLMAP frames with calibrated poses (default: True)")
    parser.add_argument("--num-views", type=int, default=9,
                        help="Number of views per sample (may be clamped to available COLMAP frames)")
    parser.add_argument("--target-h", type=int, default=256, help="Target image height")
    parser.add_argument("--target-w", type=int, default=448, help="Target image width")
    
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    # Setup Viser server
    logger.info("Starting Viser server...")
    import viser
    server = viser.ViserServer(port=args.viser_port)
    server.gui.configure_theme(dark_mode=True)
    logger.info(f"Viser viewer at http://localhost:{args.viser_port} (dark mode enabled)")
    
    # ======= LOAD DATA =======
    logger.info("Loading dataset...")
    from data.youtube_dataset import YouTubeInteriorDataset
    
    target_size = (args.target_h, args.target_w)
    
    dataset = YouTubeInteriorDataset(
        video_path=args.video_path,  # None is OK when COLMAP frames exist
        target_size=target_size,
        num_views=args.num_views,
        num_samples=10,
        stride=5,
        start_time=args.start_time,
        duration=args.duration,
        colmap_cameras_json=args.colmap_cameras_json,
        use_colmap_frames=args.use_colmap_frames,
    )
    logger.info(f"[OK] Dataset: {len(dataset)} samples")
    
    # Get first sample to determine actual num_views
    sample = dataset[0]
    num_views = sample['images'].shape[0]
    images = sample['images'].unsqueeze(0).to(device)
    intrinsics = sample['intrinsics'].unsqueeze(0).to(device)
    extrinsics = sample['extrinsics'].unsqueeze(0).to(device)
    
    logger.info(f"  Images: {images.shape}")
    logger.info(f"  Intrinsics: {intrinsics.shape} (COLMAP: {dataset.use_colmap})")
    logger.info(f"  Extrinsics: {extrinsics.shape}")
    if dataset.use_colmap:
        # Sanity check: cx must be < image width, cy < image height
        K0 = intrinsics[0, 0]
        assert K0[0, 2] < target_size[1], (
            f"INTRINSICS BUG: cx={K0[0,2]:.1f} >= width={target_size[1]}. "
            "Intrinsics were NOT rescaled from COLMAP resolution to target resolution!"
        )
        assert K0[1, 2] < target_size[0], (
            f"INTRINSICS BUG: cy={K0[1,2]:.1f} >= height={target_size[0]}."
        )
        logger.info(f"  Intrinsics K[0]:\n{K0}")
    
    # ======= SETUP MODELS =======
    logger.info("Setting up models...")
    from models.encoders import DINOv2Encoder, MockCosmosEncoder
    from models.decoder import GaussianParameterHead
    from rendering.gsplat_wrapper import per_pixel_to_world_gaussians, GsplatRenderer
    
    dino = DINOv2Encoder(freeze=True).to(device)
    cosmos = MockCosmosEncoder().to(device)
    decoder = GaussianParameterHead(
        input_dim=784,
        output_resolution=target_size,
        hidden_dim=128,
        num_upsampling_stages=3,
        sh_order=0,
    ).to(device)
    renderer = GsplatRenderer().to(device)
    logger.info("  Renderer backend: gsplat (CUDA)")
    
    optimizer = Adam(decoder.parameters(), lr=args.lr)
    # Warmup (5% of epochs) + cosine decay to eta_min (never fully reaches 0)
    warmup_epochs = max(1, args.epochs // 20)
    eta_min = args.lr * 0.01   # 1% of peak LR
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs - warmup_epochs, eta_min=eta_min
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs]
    )
    
    logger.info(f"[OK] Models ready, decoder: {sum(p.numel() for p in decoder.parameters())} params")
    
    # Helper: encode a batch of views through DINOv2 + Cosmos
    def encode_views(images_batch: torch.Tensor) -> torch.Tensor:
        """Encode multi-view images into fused features.
        
        Args:
            images_batch: [1, V, 3, H, W] tensor
            
        Returns:
            combined_features: [1, V, C_fused, 32, 56] where C_fused = 768 + 16 = 784
        """
        v = images_batch.shape[1]
        h, w = images_batch.shape[3], images_batch.shape[4]
        
        with torch.no_grad():
            # DINOv2: requires 224x224 input
            images_224 = F.interpolate(
                images_batch.reshape(-1, 3, h, w),
                size=(224, 224),
                mode='bilinear',
                align_corners=False,
            )
            dino_features = dino(images_224)
            n_patches = dino_features.shape[1]
            spatial_dim = int(n_patches ** 0.5)
            dino_spatial = dino_features.reshape(
                v, spatial_dim, spatial_dim, 768
            ).permute(0, 3, 1, 2).unsqueeze(0)  # [1, V, 768, S, S]
            
            # Cosmos: takes full-resolution input
            cosmos_features = cosmos(
                images_batch.reshape(-1, 3, h, w)
            ).view(1, v, 16, 32, 56)  # [1, V, 16, 32, 56]
            
            # Align DINOv2 spatial dims to Cosmos dims (32x56)
            dino_spatial = F.interpolate(
                dino_spatial.reshape(1, v * 768, spatial_dim, spatial_dim),
                size=(32, 56),
                mode='bilinear',
                align_corners=False,
            ).reshape(1, v, 768, 32, 56)
            
            # Concatenate: [1, V, 784, 32, 56]
            combined = torch.cat([dino_spatial, cosmos_features], dim=2)
        
        return combined
    
    # ======= SETUP VISER UI =======
    from visualization.viser_viewer import ViserViewer
    viewer = ViserViewer(server)
    viewer.add_gui_controls()
    
    # Load COLMAP sparse point cloud (if available) into the same Viser scene
    colmap_dir = Path("colmap_results")
    points3d_path = colmap_dir / "text" / "points3D.txt"
    if points3d_path.exists():
        from data.colmap_loader import COLMAPCameraLoader
        try:
            pts_pos, pts_col = COLMAPCameraLoader.load_sparse_points(str(points3d_path))
            viewer.add_colmap_pointcloud(pts_pos, pts_col)
            logger.info(f"[OK] COLMAP sparse cloud added to Viser ({len(pts_pos)} points)")
        except Exception as e:
            logger.warning(f"Could not load COLMAP points: {e}")
    else:
        logger.info("No COLMAP points3D.txt found – skipping sparse cloud")
    
    # Add ALL COLMAP camera frustums (using rescaled intrinsics)
    try:
        all_K = intrinsics[0].cpu().numpy()   # [V, 3, 3]
        all_E = extrinsics[0].cpu().numpy()   # [V, 4, 4]
        viewer.add_colmap_cameras(
            extrinsics=all_E,
            intrinsics=all_K,
            image_size=target_size,
            scale=0.3,
        )
        # Position viewer behind the first camera (like visualize_colmap_live.py)
        viewer.set_initial_camera_pose(all_E)
    except Exception as e:
        logger.debug(f"Could not add COLMAP cameras to Viser: {e}")
    
    # ---- Optional: COLMAP depth prior ----
    # Compute median depth from COLMAP sparse points for each camera
    # to give a soft regularization signal.
    colmap_median_depths = None
    if points3d_path.exists():
        try:
            from data.colmap_loader import COLMAPCameraLoader
            pts_pos_t = torch.from_numpy(
                COLMAPCameraLoader.load_sparse_points(str(points3d_path))[0]
            ).float().to(device)  # [P, 3]
            # per-camera median depth (distance along camera Z-axis)
            med_depths = []
            for vi in range(extrinsics.shape[1]):
                R_w2c = extrinsics[0, vi, :3, :3]  # [3,3]
                t_w2c = extrinsics[0, vi, :3, 3]   # [3]
                pts_cam = pts_pos_t @ R_w2c.T + t_w2c.unsqueeze(0)
                z_vals = pts_cam[:, 2]
                z_vals = z_vals[z_vals > 0.1]
                if len(z_vals) > 0:
                    med_depths.append(z_vals.median().item())
                else:
                    med_depths.append(10.0)
            colmap_median_depths = torch.tensor(med_depths, device=device)  # [V]
            logger.info(f"[OK] COLMAP median depths per camera: {colmap_median_depths.cpu().numpy().round(2)}")
        except Exception as e:
            logger.warning(f"Could not compute COLMAP depth prior: {e}")

    # Track losses for plotting
    loss_history = []
    l1_history = []
    ssim_history = []
    
    # ======= TRAINING LOOP =======
    logger.info(f"\nStarting training for {args.epochs} epochs...")
    best_loss = float('inf')
    
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        epoch_l1 = 0.0
        epoch_ssim = 0.0
        num_batches = 0
        
        for batch_idx, sample in enumerate(dataset):
            images_batch = sample['images'].unsqueeze(0).to(device)
            intrinsics_batch = sample['intrinsics'].unsqueeze(0).to(device)
            extrinsics_batch = sample['extrinsics'].unsqueeze(0).to(device)
            
            # Encode
            combined_features = encode_views(images_batch)
            
            # Decode
            decoder_out = decoder(combined_features)
            
            # Transform to 3D
            gaussians = per_pixel_to_world_gaussians(
                depth=decoder_out['depth'],
                rotation=decoder_out['rotation'],
                scale=decoder_out['scale'],
                color=decoder_out['color'],
                opacity=decoder_out['opacity'],
                intrinsics=intrinsics_batch,
                extrinsics=extrinsics_batch,
                offset_xy=decoder_out.get('offset_xy', None),
            )
            
            # Compute loss
            batch_loss = 0.0
            batch_l1 = 0.0
            batch_ssim = 0.0
            n_views = images_batch.shape[1]
            img_h, img_w = images_batch.shape[3], images_batch.shape[4]
            
            # ---- Cross-view rendering ----
            # Merge Gaussians from ALL views into a single set so that
            # each rendered image sees geometry from every camera, not just
            # its own.  This forces the network to predict consistent 3D.
            all_means = gaussians['means_3d'][0].reshape(-1, 3)        # [V*HW, 3]
            all_quats = gaussians['quats'][0].reshape(-1, 4)           # [V*HW, 4]
            all_scales = gaussians['scales'][0].reshape(-1, 3)         # [V*HW, 3]
            all_colors = gaussians['colors'][0].reshape(-1, 3)         # [V*HW, 3]
            all_opacities = gaussians['opacities'][0].reshape(-1)      # [V*HW]
            
            # Batch-render ALL Gaussians through ALL cameras in one gsplat call
            rendered_all, _ = renderer.render(
                means=all_means,
                quats=all_quats,
                scales=all_scales,
                colors=all_colors,
                opacities=all_opacities,
                viewmats=extrinsics_batch[0],   # [V, 4, 4]
                Ks=intrinsics_batch[0],          # [V, 3, 3]
                image_size=(img_h, img_w),
            )
            # rendered_all: [V, H, W, 3]
            
            for view_idx in range(n_views):
                gt_image = images_batch[0, view_idx].permute(1, 2, 0)  # [H, W, 3]
                rendered = rendered_all[view_idx]  # [H, W, 3]
                
                # Save GT vs rendered comparison (adaptive frequency)
                if should_save_comparison(epoch + 1) and view_idx < 3:
                    save_comparison_image(gt_image, rendered, epoch + 1, view_idx)
                
                l1_loss = F.l1_loss(rendered, gt_image)
                ssim_loss = ssim(rendered.unsqueeze(0), gt_image.unsqueeze(0))
                
                view_loss = args.lambda_l1 * l1_loss + args.lambda_ssim * ssim_loss
                
                batch_loss += view_loss
                batch_l1 += l1_loss.item()
                batch_ssim += ssim_loss.item()
            
            batch_loss = batch_loss / n_views
            batch_l1 = batch_l1 / n_views
            batch_ssim = batch_ssim / n_views
            
            # Depth regularization: encourage predicted depths to match
            # COLMAP-informed median depths (soft prior, not hard constraint)
            if colmap_median_depths is not None:
                pred_depth = decoder_out['depth'][0]  # [V, 1, H, W]
                pred_median = pred_depth.reshape(n_views, -1).median(dim=1).values  # [V]
                depth_reg = F.l1_loss(pred_median, colmap_median_depths[:n_views])
                # Also softly penalize depths exceeding COLMAP range
                depth_max = colmap_median_depths[:n_views].max() * 2.0
                pred_all_depth = pred_depth.reshape(-1)
                excess = F.relu(pred_all_depth - depth_max).mean()
                batch_loss = batch_loss + 0.05 * depth_reg + 0.02 * excess
            
            # Backward
            optimizer.zero_grad()
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += batch_loss.item()
            epoch_l1 += batch_l1
            epoch_ssim += batch_ssim
            num_batches += 1
        
        # End of epoch
        scheduler.step()
        avg_loss = epoch_loss / num_batches
        avg_l1 = epoch_l1 / num_batches
        avg_ssim = epoch_ssim / num_batches
        
        loss_history.append(avg_loss)
        l1_history.append(avg_l1)
        ssim_history.append(avg_ssim)
        
        # Logging
        if (epoch + 1) % args.log_interval == 0 or epoch == 0:
            logger.info(f"Epoch {epoch+1}/{args.epochs} | Loss: {avg_loss:.6f} (L1: {avg_l1:.6f}, SSIM: {avg_ssim:.6f}) | LR: {optimizer.param_groups[0]['lr']:.6e}")
        
        # Save gsplat results every epoch
        try:
            with torch.no_grad():
                combined_features = encode_views(images_batch)
                decoder_out = decoder(combined_features)
                gaussians = per_pixel_to_world_gaussians(
                    depth=decoder_out['depth'],
                    rotation=decoder_out['rotation'],
                    scale=decoder_out['scale'],
                    color=decoder_out['color'],
                    opacity=decoder_out['opacity'],
                    intrinsics=intrinsics_batch,
                    extrinsics=extrinsics_batch,
                    offset_xy=decoder_out.get('offset_xy', None),
                )
                # Merge all views for saving
                all_means_save = gaussians['means_3d'][0].reshape(-1, 3)
                all_colors_save = gaussians['colors'][0].reshape(-1, 3)
                all_opacities_save = gaussians['opacities'][0].reshape(-1)
                save_gsplat_results(
                    epoch=epoch+1,
                    means_3d=all_means_save,
                    colors=all_colors_save,
                    opacities=all_opacities_save,
                    loss=avg_loss
                )
        except Exception as e:
            logger.debug(f"Could not save gsplat results: {e}")
        
        # Visualization every 5 epochs – show ALL views' merged Gaussians
        if (epoch + 1) % 5 == 0 or epoch == 0:
            try:
                with torch.no_grad():
                    combined_features = encode_views(images_batch)
                    decoder_out = decoder(combined_features)
                    gaussians = per_pixel_to_world_gaussians(
                        depth=decoder_out['depth'],
                        rotation=decoder_out['rotation'],
                        scale=decoder_out['scale'],
                        color=decoder_out['color'],
                        opacity=decoder_out['opacity'],
                        intrinsics=intrinsics_batch,
                        extrinsics=extrinsics_batch,
                        offset_xy=decoder_out.get('offset_xy', None),
                    )
                    
                    # Merge ALL views into one cloud
                    viewer.clear_gaussians()
                    means = gaussians['means_3d'][0].reshape(-1, 3).cpu().numpy()
                    colors_np = gaussians['colors'][0].reshape(-1, 3).cpu().numpy()
                    opacities_np = gaussians['opacities'][0].reshape(-1).cpu().numpy()
                    scales_np = gaussians['scales'][0].reshape(-1, 3).cpu().numpy()
                    quats_np = gaussians['quats'][0].reshape(-1, 4).cpu().numpy()
                    
                    # Subsample for visualization (V*H*W can be huge)
                    n_pts = means.shape[0]
                    max_viz = 100_000
                    if n_pts > max_viz:
                        idx = np.random.choice(n_pts, max_viz, replace=False)
                        means = means[idx]
                        colors_np = colors_np[idx]
                        opacities_np = opacities_np[idx]
                        scales_np = scales_np[idx]
                        quats_np = quats_np[idx]
                    
                    viewer.update_gaussians(
                        means, colors_np, opacities_np,
                        scales=scales_np, quats=quats_np,
                    )
                    
                    # Log depth stats
                    pred_d = decoder_out['depth'][0].reshape(-1)
                    logger.info(
                        f"  [OK] Updated training viz (Epoch {epoch+1}) | "
                        f"depth: median={pred_d.median():.2f} range=[{pred_d.min():.2f}, {pred_d.max():.2f}] | "
                        f"{n_pts} total Gaussians ({min(n_pts, max_viz)} shown)"
                    )
            except Exception as e:
                logger.debug(f"Could not update Viser visualization: {e}")
        
        # Checkpointing
        if avg_loss < best_loss:
            best_loss = avg_loss
            checkpoint_path = Path("checkpoints") / f"best_model.pth"
            checkpoint_path.parent.mkdir(exist_ok=True)
            torch.save(decoder.state_dict(), checkpoint_path)
        
        if (epoch + 1) % 25 == 0:
            checkpoint_path = Path("checkpoints") / f"epoch_{epoch+1}.pth"
            checkpoint_path.parent.mkdir(exist_ok=True)
            torch.save(decoder.state_dict(), checkpoint_path)
    
    logger.info("\n[OK] TRAINING COMPLETED")
    logger.info(f"Best loss: {best_loss:.6f}")
    logger.info(f"Final loss: {loss_history[-1]:.6f}")
    logger.info(f"Loss improvement: {((loss_history[0] - loss_history[-1]) / loss_history[0] * 100):.1f}%")
    logger.info(f"\nInitial L1: {l1_history[0]:.6f} -> Final L1: {l1_history[-1]:.6f}")
    logger.info(f"Initial SSIM: {ssim_history[0]:.6f} -> Final SSIM: {ssim_history[-1]:.6f}")
    
    # Keep server running
    try:
        import time
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("\n[OK] Shutting down")


if __name__ == "__main__":
    main()
