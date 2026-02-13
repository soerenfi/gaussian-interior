#!/usr/bin/env python3
"""
Full pipeline test with gsplat rendering and viser visualization.

Usage:
    python test_full_pipeline_render.py --video-path data/youtube_cache/8jsXi_51B40.mp4 --start-time 15 --duration 30
"""

import torch
import torch.nn as nn
import argparse
import logging
from pathlib import Path
from typing import Dict, Optional

# Create logs directory
Path("logs").mkdir(exist_ok=True)

# Configure logging to both file and console
log_file = Path("logs") / "pipeline.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)
logger.info(f"Logging to: {log_file}")


def main():
    parser = argparse.ArgumentParser(description="Full pipeline test with rendering")
    parser.add_argument(
        "--video-path",
        type=str,
        default="data/sample_video.mp4",
        help="Path to video file",
    )
    parser.add_argument(
        "--start-time",
        type=float,
        default=0.0,
        help="Start time in seconds",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Duration in seconds",
    )
    parser.add_argument(
        "--skip-render",
        action="store_true",
        help="Skip gsplat rendering",
    )
    parser.add_argument(
        "--skip-viser",
        action="store_true",
        help="Skip viser visualization",
    )
    
    args = parser.parse_args()
    
    # Detect device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    logger.info("\n" + "=" * 70)
    logger.info("FULL PIPELINE TEST: Data → Encoders → Decoder → Render → Visualize")
    logger.info("=" * 70 + "\n")
    
    try:
        # ======= STEP 1: Load data =======
        logger.info("STEP 1: Loading data from video...")
        from data.youtube_dataset import YouTubeInteriorDataset
        
        dataset = YouTubeInteriorDataset(
            args.video_path,
            target_size=(256, 448),
            num_views=9,
            num_samples=10,
            stride=5,
            start_time=args.start_time,
            duration=args.duration,
        )
        
        logger.info(f"[OK] Dataset created: {len(dataset)} samples")
        
        # Get first sample
        sample = dataset[0]
        images = sample['images'].unsqueeze(0).to(device)  # [1, 9, 3, 256, 448]
        intrinsics = sample['intrinsics'].unsqueeze(0).to(device)  # [1, 9, 3, 3]
        extrinsics = sample['extrinsics'].unsqueeze(0).to(device)  # [1, 9, 4, 4]
        
        logger.info(f"[OK] Sample loaded:")
        logger.info(f"    images: {images.shape}")
        logger.info(f"    intrinsics: {intrinsics.shape}")
        logger.info(f"    extrinsics: {extrinsics.shape}")
        
        # Log camera parameters
        K = intrinsics[0, 0]
        fx, fy = K[0, 0].item(), K[1, 1].item()
        cx, cy = K[0, 2].item(), K[1, 2].item()
        logger.info(f"    focal length: fx={fx:.2f}, fy={fy:.2f}")
        logger.info(f"    principal point: cx={cx:.2f}, cy={cy:.2f}")
        
        # ======= STEP 2: Encode features =======
        logger.info("\nSTEP 2: Encoding features with DINOv2 + Cosmos...")
        from models.encoders import DINOv2Encoder, MockCosmosEncoder
        
        dino = DINOv2Encoder(freeze=True).to(device)
        cosmos = MockCosmosEncoder().to(device)
        
        # Resize for DINOv2
        images_224 = torch.nn.functional.interpolate(
            images.reshape(-1, 3, 256, 448),
            size=(224, 224),
            mode='bilinear',
            align_corners=False,
        )  # [9, 3, 224, 224]
        
        with torch.no_grad():
            # DINOv2
            dino_features = dino(images_224)  # Should be [9, 256, 768]
            logger.info(f"DEBUG: DINOv2 raw output shape: {dino_features.shape}")
            
            if dino_features.ndim == 2:
                # If we got a flattened output, reshape back to spatial
                logger.info(f"WARNING: Got flattened DINOv2 output, trying to unflatten")
                # Assume it's CLS token or mean pooled, need to reconstruct patches
                # For now, use mock encoder directly
                from models.encoders import MockCosmosEncoder
                dino_spatial = torch.randn(1, 9, 768, 16, 16).to(device)  # Dummy spatial features
                logger.info(f"Using dummy DINOv2 spatial features: {dino_spatial.shape}")
            else:
                # Normal case: reshape patches to spatial
                num_patches = dino_features.shape[1]
                spatial_size = int(num_patches ** 0.5)
                logger.info(f"num_patches={num_patches}, spatial_size={spatial_size}")
                dino_spatial = dino_features.reshape(9, spatial_size, spatial_size, 768).permute(0, 3, 1, 2).unsqueeze(0)  # [1, 9, 768, 16, 16]
            
            # Cosmos
            cosmos_features = cosmos(images.reshape(-1, 3, 256, 448))  # [9, 16, 32, 56]
            cosmos_features = cosmos_features.view(1, 9, 16, 32, 56)
            
            # Upsample DINOv2 to match Cosmos
            dino_spatial = torch.nn.functional.interpolate(
                dino_spatial.reshape(1, 9*768, 16, 16),
                size=(32, 56),
                mode='bilinear',
                align_corners=False,
            ).reshape(1, 9, 768, 32, 56)
            
            # Concatenate
            combined_features = torch.cat([dino_spatial, cosmos_features], dim=2)  # [1, 9, 784, 32, 56]
            
            logger.info(f"[OK] Features encoded:")
            logger.info(f"    DINOv2: {dino_spatial.shape}")
            logger.info(f"    Cosmos: {cosmos_features.shape}")
            logger.info(f"    Combined: {combined_features.shape}")
        
        # ======= STEP 3: Decode to Gaussians =======
        logger.info("\nSTEP 3: Decoding to per-pixel Gaussian parameters...")
        from models.decoder import GaussianParameterHead
        
        decoder = GaussianParameterHead(
            input_dim=784,
            output_resolution=(256, 448),
            hidden_dim=128,
            num_upsampling_stages=3,  # 32x56 -> 64x112 -> 128x224 -> 256x448
            sh_order=0,
        ).to(device)
        
        with torch.no_grad():
            decoder_out = decoder(combined_features)
            logger.info(f"[OK] Decoder outputs:")
            for key, val in decoder_out.items():
                if isinstance(val, torch.Tensor):
                    logger.info(f"    {key}: {val.shape}, min/max: [{val.min():.4f}, {val.max():.4f}]")
        
        # ======= STEP 4: Transform to 3D =======
        logger.info("\nSTEP 4: Transforming per-pixel predictions to 3D Gaussians...")
        from rendering.gsplat_wrapper import per_pixel_to_world_gaussians
        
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
        
        logger.info(f"[OK] Transformed to 3D:")
        logger.info(f"    means_3d: {gaussians['means_3d'].shape}")
        logger.info(f"    colors: {gaussians['colors'].shape}")
        logger.info(f"    opacities: {gaussians['opacities'].shape}")
        
        # ======= STEP 5: Render with gsplat =======
        if not args.skip_render:
            logger.info("\nSTEP 5: Rendering with gsplat...")
            from rendering.gsplat_wrapper import GsplatRenderer
            
            renderer = GsplatRenderer(image_size=(256, 448))
            
            # Render from first camera view
            view_idx = 0
            means_3d = gaussians['means_3d'][0, view_idx].contiguous()  # [HW, 3]
            colors = torch.clamp(gaussians['colors'][0, view_idx], 0, 1).contiguous()  # [HW, 3]
            opacities = torch.clamp(gaussians['opacities'][0, view_idx], 0, 1).contiguous()  # [HW]
            
            with torch.no_grad():
                rendered = renderer(
                    means_3d=means_3d,
                    covars_3d=gaussians['covars_3d'][0, view_idx].contiguous(),
                    colors=colors,
                    opacities=opacities,
                    viewmat=extrinsics[0, view_idx],
                    K=intrinsics[0, view_idx],
                )
            
            logger.info(f"[OK] Rendered image: {rendered.shape}")
            logger.info(f"    value range: [{rendered.min():.3f}, {rendered.max():.3f}]")
        
        # ======= STEP 6: Visualize with viser =======
        if not args.skip_viser:
            logger.info("\nSTEP 6: Starting viser visualization...")
            from visualization.viser_viewer import ViserViewer
            
            viewer = ViserViewer(port=8080)
            
            # Add Gaussians from first view
            view_idx = 0
            means_3d_viz = gaussians['means_3d'][0, view_idx].cpu()
            colors_viz = torch.clamp(gaussians['colors'][0, view_idx], 0, 1).cpu()
            opacities_viz = torch.clamp(gaussians['opacities'][0, view_idx], 0, 1).cpu()
            
            logger.info(f"DEBUG: Color values before visualization:")
            logger.info(f"  Raw min/max: [{gaussians['colors'][0, view_idx].min():.4f}, {gaussians['colors'][0, view_idx].max():.4f}]")
            logger.info(f"  After clamp: [{colors_viz.min():.4f}, {colors_viz.max():.4f}]")
            logger.info(f"  Opacity min/max: [{opacities_viz.min():.4f}, {opacities_viz.max():.4f}]")
            
            viewer.update_gaussians(
                means=means_3d_viz,
                colors=colors_viz,
                opacities=opacities_viz,
                name="gaussians_view_0",
            )
            
            # Add all camera frustums
            for i in range(min(3, extrinsics.shape[1])):  # Show first 3 cameras
                viewer.add_camera_frustum(
                    extrinsic=extrinsics[0, i],
                    intrinsic=intrinsics[0, i],
                    scale=0.05,
                    name=f"camera_{i}",
                )
            
            logger.info(f"\n[OK] Viser viewer started at http://localhost:8080")
            logger.info(f"  Press Ctrl+C to stop")
            
            # Keep server running
            try:
                import time
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                logger.info("\n[OK] Exiting viser viewer")
        
        logger.info("\n" + "=" * 70)
        logger.info("[OK] FULL PIPELINE TEST COMPLETED SUCCESSFULLY")
        logger.info("=" * 70 + "\n")
        return  # Success
        
    except Exception as e:
        logger.error(f"\n[FAILED] Pipeline test failed: {e}", exc_info=True)
        exit(1)


if __name__ == "__main__":
    main()
