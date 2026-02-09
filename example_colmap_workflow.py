#!/usr/bin/env python3
"""
Complete example: Run COLMAP and train on a video.

This script demonstrates the full workflow:
1. Run COLMAP on video frames
2. Visualize COLMAP reconstruction in viser
3. Train the model using COLMAP-derived camera parameters

Usage:
    python example_colmap_workflow.py \
        --video-path data/youtube_cache/8jsXi_51B40.mp4 \
        --start-time 15 \
        --duration 30 \
        --output colmap_results
"""

import subprocess
import sys
import argparse
import logging
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_colmap(video_path: str, output_dir: str, start_time: float, duration: float, num_frames: int = None):
    """Step 1: Run COLMAP reconstruction."""
    logger.info("\n" + "="*70)
    logger.info("STEP 1: COLMAP Reconstruction")
    logger.info("="*70)
    
    cmd = [
        "python", "run_colmap.py",
        "--video-path", video_path,
        "--output", output_dir,
        "--start-time", str(start_time),
        "--duration", str(duration),
    ]
    
    if num_frames:
        cmd.extend(["--num-frames", str(num_frames)])
    
    logger.info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=True)
    
    cameras_json = Path(output_dir) / "cameras.json"
    assert cameras_json.exists(), f"COLMAP failed: {cameras_json} not found"
    
    logger.info(f"✓ COLMAP complete. Results in: {output_dir}")
    logger.info(f"✓ Camera parameters saved to: {cameras_json}")
    
    return str(cameras_json)


def visualize_colmap(cameras_json: str, port: int = 8080):
    """Step 2: Visualize COLMAP results (in background)."""
    logger.info("\n" + "="*70)
    logger.info("STEP 2: Visualizing COLMAP Reconstruction")
    logger.info("="*70)
    
    cmd = [
        "python", "visualize_colmap.py",
        "--cameras-json", cameras_json,
        "--port", str(port),
    ]
    
    logger.info(f"Starting viser server on port {port}...")
    logger.info(f"View reconstruction at http://localhost:{port}")
    
    # Start in background
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    
    logger.info("✓ Viser server started (press Ctrl+C to stop visualization)")
    
    return process


def train_with_colmap(
    video_path: str,
    cameras_json: str,
    start_time: float,
    duration: float,
    epochs: int = 100,
    lr: float = 1e-3,
    viser_port: int = 8081,
    viz_colmap_port: int = 8080,
):
    """Step 3: Train with COLMAP cameras."""
    logger.info("\n" + "="*70)
    logger.info("STEP 3: Training with COLMAP Cameras")
    logger.info("="*70)
    
    cmd = [
        "python", "train_with_viz.py",
        "--video-path", video_path,
        "--colmap-cameras-json", cameras_json,
        "--start-time", str(start_time),
        "--duration", str(duration),
        "--epochs", str(epochs),
        "--lr", str(lr),
        "--viser-port", str(viser_port),
    ]
    
    logger.info(f"Running: {' '.join(cmd)}")
    logger.info(f"\nTraining visualization at http://localhost:{viser_port}")
    logger.info(f"COLMAP visualization at http://localhost:{viz_colmap_port}")
    
    result = subprocess.run(cmd, check=True)
    
    logger.info("✓ Training complete")


def main():
    parser = argparse.ArgumentParser(
        description="Complete COLMAP + Training pipeline"
    )
    parser.add_argument("--video-path", type=str, required=True,
                        help="Path to video file")
    parser.add_argument("--start-time", type=float, default=0.0,
                        help="Start time in seconds")
    parser.add_argument("--duration", type=float, default=30,
                        help="Duration in seconds")
    parser.add_argument("--output", type=str, default="colmap_results",
                        help="Output directory for COLMAP results")
    parser.add_argument("--num-frames", type=int, default=None,
                        help="Limit number of frames for COLMAP")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate")
    parser.add_argument("--colmap-port", type=int, default=8080,
                        help="Port for COLMAP visualization")
    parser.add_argument("--train-port", type=int, default=8081,
                        help="Port for training visualization")
    parser.add_argument("--skip-viz", action="store_true",
                        help="Skip COLMAP visualization")
    parser.add_argument("--skip-colmap", action="store_true",
                        help="Skip COLMAP (use existing results)")
    
    args = parser.parse_args()
    
    logger.info("\n" + "="*70)
    logger.info("GAUSSIAN SPLATTING INTERIOR RECONSTRUCTION")
    logger.info("COLMAP + Training Pipeline")
    logger.info("="*70)
    
    viz_process = None
    
    try:
        # Step 1: Run COLMAP
        if not args.skip_colmap:
            cameras_json = run_colmap(
                args.video_path,
                args.output,
                args.start_time,
                args.duration,
                args.num_frames,
            )
        else:
            cameras_json = Path(args.output) / "cameras.json"
            assert cameras_json.exists(), f"COLMAP results not found: {cameras_json}"
            logger.info(f"Using existing COLMAP results: {cameras_json}")
        
        # Step 2: Visualize (optional)
        if not args.skip_viz:
            viz_process = visualize_colmap(str(cameras_json), args.colmap_port)
            time.sleep(2)  # Give viser time to start
        
        # Step 3: Train
        train_with_colmap(
            args.video_path,
            str(cameras_json),
            args.start_time,
            args.duration,
            epochs=args.epochs,
            lr=args.lr,
            viser_port=args.train_port,
            viz_colmap_port=args.colmap_port,
        )
        
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user")
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)
    finally:
        if viz_process:
            logger.info("Stopping COLMAP visualization...")
            viz_process.terminate()
            viz_process.wait(timeout=5)
    
    logger.info("\n" + "="*70)
    logger.info("Pipeline complete!")
    logger.info("="*70)


if __name__ == "__main__":
    main()
