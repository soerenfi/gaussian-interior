#!/usr/bin/env python3
"""
Run COLMAP reconstruction independently and extract camera parameters.

Usage:
    python run_colmap.py --video-path data/youtube_cache/VIDEO.mp4 --output colmap_results
    python run_colmap.py --image-dir frames --output colmap_results --visualize
"""

import os
import sys
import json
import subprocess
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Tuple, Optional
import argparse
import sqlite3
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@dataclass
class CameraIntrinsics:
    """Camera intrinsic parameters."""
    model: str  # "PINHOLE", "OPENCV", etc.
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    
    def to_matrix(self) -> np.ndarray:
        """Convert to 3x3 intrinsic matrix K."""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1],
        ], dtype=np.float32)


@dataclass
class CameraExtrinsics:
    """Camera extrinsic parameters (camera-to-world transform)."""
    image_id: int
    image_name: str
    qvec: np.ndarray  # [4] quaternion (w, x, y, z)
    tvec: np.ndarray  # [3] translation
    camera_id: int
    
    def to_matrix(self) -> np.ndarray:
        """Convert to 4x4 camera-to-world matrix."""
        # qvec is (w, x, y, z), convert to rotation matrix
        w, x, y, z = self.qvec
        R = np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
        ], dtype=np.float32)
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R
        T[:3, 3] = self.tvec
        return T


class COLMAPRunner:
    """Run COLMAP and extract camera parameters."""
    
    def __init__(self, colmap_path: str = "colmap"):
        """
        Args:
            colmap_path: Path to COLMAP executable
        """
        self.colmap_path = colmap_path
        self._check_colmap()
    
    def _check_colmap(self):
        """Verify COLMAP is installed."""
        try:
            # Handle Windows paths properly
            cmd = [str(self.colmap_path), "--version"]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=10,
                shell=False
            )
            if result.returncode == 0:
                logger.info(f"COLMAP found: {result.stdout.strip()}")
            else:
                logger.warning(f"COLMAP version check returned: {result.stderr}")
        except FileNotFoundError as e:
            raise RuntimeError(
                f"COLMAP not found at '{self.colmap_path}'. "
                f"Tried to run: {str(self.colmap_path)}\n"
                "Install from: https://colmap.github.io/\n"
                f"Error: {e}"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to check COLMAP: {e}")
    
    def extract_frames(
        self,
        video_path: str,
        output_dir: str,
        num_frames: Optional[int] = None,
        start_time: float = 0.0,
        duration: Optional[float] = None,
    ) -> None:
        """Extract frames from video file.
        
        Args:
            video_path: Path to video file
            output_dir: Directory to save frames
            num_frames: Limit on number of frames to extract
            start_time: Start time in seconds
            duration: Duration in seconds
        """
        import cv2
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        assert cap.isOpened(), f"Failed to open {video_path}"
        
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Calculate frame range
        start_frame = int(start_time * video_fps)
        end_frame = None
        if duration is not None:
            end_frame = start_frame + int(duration * video_fps)
        
        logger.info(f"Extracting frames from {video_path}...")
        logger.info(f"  FPS: {video_fps}, Start: {start_time}s, Duration: {duration}s")
        
        # Extract frames at fixed temporal interval (default 1 frame per 0.5 seconds for COLMAP overlap)
        # For COLMAP to converge, consecutive frames need ~50-70% overlap
        # At 29.97 FPS, sampling every 15 frames ≈ 2 fps ≈ 0.5 sec intervals
        temporal_interval_sec = 0.5  # Extract 1 frame every 0.5 seconds
        stride = max(1, int(video_fps * temporal_interval_sec))
        
        logger.info(f"  Sampling interval: {temporal_interval_sec}s (stride={stride} frames, ~{video_fps/stride:.1f} frames/sec)")
        logger.info(f"  Will extract ~{((end_frame - start_frame) // stride) if end_frame else '?'} frames")
        
        # Seek to start frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        saved_count = 0
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            current_frame = start_frame + frame_idx
            
            # Check if we've reached the end
            if end_frame is not None and current_frame >= end_frame:
                break
            
            # Save every Nth frame based on stride
            if frame_idx % stride == 0:
                frame_path = output_dir / f"{saved_count:06d}.jpg"
                cv2.imwrite(str(frame_path), frame)
                saved_count += 1
                
                # Hard limit on number of frames
                if num_frames and saved_count >= num_frames:
                    break
            
            frame_idx += 1
        
        cap.release()
        logger.info(f"Extracted {saved_count} frames to {output_dir}")
    
    def run(
        self,
        image_dir: str,
        output_dir: str,
        database_path: Optional[str] = None,
        sparse_path: Optional[str] = None,
        camera_model: str = "PINHOLE",
    ) -> Tuple[str, str]:
        """Run COLMAP reconstruction.
        
        Args:
            image_dir: Directory with image files
            output_dir: Output directory for COLMAP files
            database_path: Custom database path (default: output_dir/database.db)
            sparse_path: Custom sparse model path (default: output_dir/sparse)
            camera_model: Camera model ("PINHOLE", "OPENCV", etc.)
            
        Returns:
            (database_path, sparse_model_path)
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if database_path is None:
            database_path = str(output_dir / "database.db")
        if sparse_path is None:
            sparse_path = str(output_dir / "sparse" / "0")
        
        # Remove existing database if present
        if Path(database_path).exists():
            logger.info(f"Removing existing database {database_path}")
            Path(database_path).unlink()
        
        Path(sparse_path).parent.mkdir(parents=True, exist_ok=True)
        
        # 1. Feature extraction
        logger.info("Running feature extraction (single camera)...")
        cmd = [
            str(self.colmap_path),
            "feature_extractor",
            "--database_path", str(database_path),
            "--image_path", str(image_dir),
            "--ImageReader.camera_model", camera_model,
            "--ImageReader.single_camera", "1",  # All images from same camera
            "--ImageReader.camera_params", "",  # Let COLMAP estimate, but share across all
        ]
        logger.info(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            logger.error("Feature extraction failed")
            raise RuntimeError("COLMAP feature extraction failed")
        logger.info("✓ Feature extraction complete")
        
        # 2. Feature matching (sequential for video - uses temporal ordering)
        logger.info("Running sequential feature matching (video-aware, 120s sequence)...")
        cmd = [
            str(self.colmap_path),
            "sequential_matcher",
            "--database_path", str(database_path),
            "--SequentialMatching.overlap", "15",  # Match each frame with next 15 frames
            "--SequentialMatching.quadratic_overlap", "1",  # Extra overlap for better coverage
        ]
        logger.info(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            logger.error("Feature matching failed")
            raise RuntimeError("COLMAP feature matching failed")
        logger.info("✓ Feature matching complete")
        
        # 3. Mapper (SfM) with relaxed constraints for video
        logger.info("Running mapper (SfM) with video-friendly parameters...")
        cmd = [
            str(self.colmap_path),
            "mapper",
            "--database_path", str(database_path),
            "--image_path", str(image_dir),
            "--output_path", str(Path(sparse_path).parent),
            # Single camera constraints (all frames from same camera)
            "--Mapper.multiple_models", "0",  # Only build one model
            "--Mapper.ba_refine_focal_length", "1",
            "--Mapper.ba_refine_principal_point", "0",  # Keep principal point fixed
            "--Mapper.ba_refine_extra_params", "0",  # No distortion params
            # Relax initialization constraints for forward-motion video
            "--Mapper.init_min_tri_angle", "2.0",  # Reduce from default 16
            "--Mapper.init_min_num_inliers", "50",  # Reduce from default 100
            "--Mapper.init_max_error", "8",  # Increase from default 4
            "--Mapper.abs_pose_min_num_inliers", "15",  # Reduce from default 30
            "--Mapper.abs_pose_min_inlier_ratio", "0.15",  # Reduce from default 0.25
        ]
        logger.info(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            logger.error("Mapper failed")
            raise RuntimeError("COLMAP mapper failed")
        logger.info(f"✓ Mapper complete, results in {sparse_path}")
        
        # 4. Convert binary model to text
        logger.info("Converting model to text format...")
        text_path = str(Path(output_dir) / "text")
        Path(text_path).mkdir(parents=True, exist_ok=True)
        cmd = [
            str(self.colmap_path),
            "model_converter",
            "--input_path", str(Path(sparse_path)),
            "--output_path", str(text_path),
            "--output_type", "TXT",
        ]
        logger.info(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, check=False)
        if result.returncode == 0:
            logger.info(f"✓ Converted to text format in {text_path}")
            # Use text format for extraction
            sparse_path = text_path
        else:
            logger.warning("Model conversion failed, attempting to read binary files")
        
        return database_path, sparse_path
    
    def extract_params(
        self,
        database_path: str,
        sparse_path: str,
    ) -> Dict:
        """Extract camera intrinsics and extrinsics from COLMAP results.
        
        Args:
            database_path: Path to COLMAP database.db
            sparse_path: Path to sparse reconstruction (with cameras.txt, images.txt)
            
        Returns:
            Dict with:
            - intrinsics: List of CameraIntrinsics
            - extrinsics: List of CameraExtrinsics
            - num_images: Number of reconstructed images
            - num_points: Number of 3D points
        """
        intrinsics_list = self._read_intrinsics(
            Path(sparse_path) / "cameras.txt"
        )
        extrinsics_list = self._read_extrinsics(
            Path(sparse_path) / "images.txt"
        )
        
        # Get 3D points info
        points_path = Path(sparse_path) / "points3D.txt"
        num_points = self._count_points(points_path) if points_path.exists() else 0
        
        result = {
            "intrinsics": [asdict(intr) for intr in intrinsics_list],
            "extrinsics": [
                {
                    "image_id": ext.image_id,
                    "image_name": ext.image_name,
                    "qvec": ext.qvec.tolist(),
                    "tvec": ext.tvec.tolist(),
                    "camera_id": ext.camera_id,
                    "matrix": ext.to_matrix().tolist(),
                }
                for ext in extrinsics_list
            ],
            "num_images": len(extrinsics_list),
            "num_points": num_points,
        }
        
        return result
    
    def _read_intrinsics(self, cameras_path: Path) -> list:
        """Read cameras.txt from COLMAP sparse model."""
        intrinsics = []
        
        if not cameras_path.exists():
            logger.warning(f"cameras.txt not found at {cameras_path}")
            return intrinsics
        
        with open(cameras_path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                
                parts = line.split()
                camera_id = int(parts[0])
                model = parts[1]
                width = int(parts[2])
                height = int(parts[3])
                params = list(map(float, parts[4:]))
                
                if model == "PINHOLE":
                    fx, fy, cx, cy = params
                    intr = CameraIntrinsics(
                        model=model,
                        width=width,
                        height=height,
                        fx=fx,
                        fy=fy,
                        cx=cx,
                        cy=cy,
                    )
                    intrinsics.append(intr)
                else:
                    logger.warning(f"Model {model} not fully supported, skipping")
        
        return intrinsics
    
    def _read_extrinsics(self, images_path: Path) -> list:
        """Read images.txt from COLMAP sparse model.
        
        COLMAP images.txt has 2 lines per image:
        - Line 1: IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
        - Line 2: POINTS2D[] (keypoint observations)
        """
        extrinsics = []
        
        if not images_path.exists():
            logger.warning(f"images.txt not found at {images_path}")
            return extrinsics
        
        with open(images_path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                
                parts = line.split()
                if len(parts) < 10:
                    # This is a keypoint line (line 2 of image entry), skip it
                    continue
                
                try:
                    image_id = int(parts[0])
                    qw, qx, qy, qz = map(float, parts[1:5])
                    tx, ty, tz = map(float, parts[5:8])
                    camera_id = int(parts[8])
                    image_name = parts[9]
                    
                    ext = CameraExtrinsics(
                        image_id=image_id,
                        image_name=image_name,
                        qvec=np.array([qw, qx, qy, qz], dtype=np.float32),
                        tvec=np.array([tx, ty, tz], dtype=np.float32),
                        camera_id=camera_id,
                    )
                    extrinsics.append(ext)
                except (ValueError, IndexError) as e:
                    logger.debug(f"Skipping malformed line: {line} ({e})")
                    continue
        
        return extrinsics
    
    def _count_points(self, points_path: Path) -> int:
        """Count 3D points in points3D.txt."""
        count = 0
        with open(points_path) as f:
            for line in f:
                if line.strip() and not line.startswith("#"):
                    count += 1
        return count


def main():
    parser = argparse.ArgumentParser(
        description="Run COLMAP and extract camera parameters"
    )
    parser.add_argument(
        "--video-path",
        type=str,
        help="Path to input video file"
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        help="Directory with image files (alternative to --video-path)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="colmap_results",
        help="Output directory for COLMAP results"
    )
    parser.add_argument(
        "--colmap-path",
        type=str,
        default="colmap",
        help="Path to COLMAP executable"
    )
    parser.add_argument(
        "--camera-model",
        type=str,
        default="PINHOLE",
        help="Camera model for COLMAP"
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=20,
        help="Number of frames to extract from video (fewer = more spacing = better reconstruction)"
    )
    parser.add_argument(
        "--start-time",
        type=float,
        default=15.0,
        help="Start time in seconds (15s skips opening)"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=120,
        help="Duration in seconds (longer = better COLMAP reconstruction)"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Visualize results in viser"
    )
    parser.add_argument(
        "--viser-port",
        type=int,
        default=8080,
        help="Port for viser server"
    )
    
    args = parser.parse_args()
    
    # Get or create image directory
    if args.video_path:
        image_dir = Path(args.output) / "frames"
        runner = COLMAPRunner(colmap_path=args.colmap_path)
        runner.extract_frames(
            args.video_path,
            str(image_dir),
            num_frames=args.num_frames,
            start_time=args.start_time,
            duration=args.duration,
        )
    elif args.image_dir:
        image_dir = args.image_dir
        runner = COLMAPRunner(colmap_path=args.colmap_path)
    else:
        parser.error("Must provide either --video-path or --image-dir")
    
    # Run COLMAP
    logger.info("=" * 60)
    logger.info("Starting COLMAP reconstruction")
    logger.info("=" * 60)
    
    database_path, sparse_path = runner.run(
        image_dir=str(image_dir),
        output_dir=args.output,
        camera_model=args.camera_model,
    )
    
    # Extract parameters
    logger.info("\nExtracting camera parameters...")
    params = runner.extract_params(database_path, sparse_path)
    
    logger.info(f"✓ Extracted parameters for {params['num_images']} images")
    logger.info(f"✓ Reconstructed {params['num_points']} 3D points")
    
    # Show intrinsics
    if params['intrinsics']:
        intr = params['intrinsics'][0]
        logger.info(f"\nIntrinsics (PINHOLE model):")
        logger.info(f"  Resolution: {intr['width']}x{intr['height']}")
        logger.info(f"  fx={intr['fx']:.2f}, fy={intr['fy']:.2f}")
        logger.info(f"  cx={intr['cx']:.2f}, cy={intr['cy']:.2f}")
    
    # Save to JSON
    output_json = Path(args.output) / "cameras.json"
    with open(output_json, "w") as f:
        json.dump(params, f, indent=2)
    logger.info(f"\n✓ Saved camera parameters to {output_json}")
    
    # Visualize if requested
    if args.visualize:
        visualize_colmap(params, args.output, args.viser_port)


def visualize_colmap(params: Dict, colmap_dir: str, port: int = 8080):
    """Visualize COLMAP reconstruction in viser."""
    try:
        import viser
        import torch
    except ImportError:
        logger.warning("viser not available, skipping visualization")
        return
    
    logger.info(f"\nStarting viser server on port {port}...")
    server = viser.ViserServer(port=port)
    
    # Add camera poses
    logger.info("Adding camera poses...")
    for i, ext in enumerate(params['extrinsics']):
        T = np.array(ext['matrix'], dtype=np.float32)
        
        # Add camera frame at pose
        server.scene.add_frame(
            f"camera_{i:03d}",
            wxyz=np.array([1.0, 0.0, 0.0, 0.0]),  # Identity rotation for now
            position=T[:3, 3],
            axes_length=0.1,
        )
    
    # Add sparse point cloud if available
    sparse_path = Path(colmap_dir) / "sparse" / "0" / "points3D.txt"
    if sparse_path.exists():
        logger.info("Loading 3D points...")
        points = []
        colors = []
        with open(sparse_path) as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.split()
                x, y, z = map(float, parts[1:4])
                r, g, b = map(int, parts[4:7])
                points.append([x, y, z])
                colors.append([r/255.0, g/255.0, b/255.0])
        
        if points:
            points = np.array(points, dtype=np.float32)
            colors = np.array(colors, dtype=np.float32)
            server.scene.add_point_cloud(
                "sparse_points",
                points=points,
                colors=colors[:, :3] if colors.shape[1] >= 3 else colors,
            )
            logger.info(f"Added {len(points)} 3D points")
    
    logger.info(f"\n✓ Viser server running at http://localhost:{port}")
    logger.info("Press Ctrl+C to exit")
    
    try:
        while True:
            import time
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutting down...")


if __name__ == "__main__":
    main()
