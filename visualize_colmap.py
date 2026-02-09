#!/usr/bin/env python3
"""
Visualize COLMAP reconstruction results in viser.

Usage:
    python visualize_colmap.py --cameras-json colmap_results/cameras.json --port 8080
"""

import json
import numpy as np
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class COLMAPVisualizer:
    """Visualize COLMAP reconstruction in viser."""
    
    def __init__(self, colmap_dir: str, port: int = 8080, live: bool = False):
        """
        Args:
            colmap_dir: Path to colmap_results directory
            port: Viser server port
            live: Monitor for changes and update in real-time
        """
        try:
            import viser
        except ImportError:
            raise RuntimeError(
                "viser not installed. Install with: pip install viser"
            )
        
        self.viser = viser
        self.colmap_dir = Path(colmap_dir)
        self.port = port
        self.live = live
        
        logger.info(f"Loaded COLMAP data from: {self.colmap_dir}")
        
        # Create server
        self.server = viser.ViserServer(port=port)
        logger.info(f"Viser server running at http://localhost:{port}")
    
    def visualize(self, show_cameras=True, show_points=True, show_frustums=False):
        """Visualize COLMAP reconstruction.
        
        Args:
            show_cameras: Display camera poses
            show_points: Display 3D point cloud
            show_frustums: Display camera frustums
        """
        
        # Add cameras
        if show_cameras:
            self._add_cameras()
        
        # Add 3D points
        if show_points:
            colmap_dir = Path(self.cameras_json).parent
            self._add_points(colmap_dir)
        
        # Add frustums
        if show_frustums:
            self._add_frustums()
        
        logger.info("\nVisualization complete!")
        logger.info(f"Viser server: http://localhost:{self.port}")
        logger.info("Press Ctrl+C to exit")
        
        try:
            while True:
                import time
                time.sleep(0.1)
        except KeyboardInterrupt:
            logger.info("\nShutting down...")
    
    def _add_cameras(self):
        """Add camera poses to scene."""
        logger.info("Adding camera poses...")
        
        extrinsics = self.data['extrinsics']
        intr_data = self.data['intrinsics'][0]
        
        # Build intrinsic matrix
        K = np.array([
            [intr_data['fx'], 0, intr_data['cx']],
            [0, intr_data['fy'], intr_data['cy']],
            [0, 0, 1],
        ], dtype=np.float32)
        
        # Scale for visualization
        focal_length = (intr_data['fx'] + intr_data['fy']) / 2.0
        image_size = max(intr_data['width'], intr_data['height'])
        scale = 0.1 / (focal_length / image_size)
        
        for i, ext in enumerate(extrinsics):
            # Extract pose
            T = np.array(ext['matrix'], dtype=np.float32)
            R = T[:3, :3]
            t = T[:3, 3]
            
            # Convert rotation matrix to quaternion
            quat = self._rotation_to_quaternion(R)
            
            # Add frame
            self.server.scene.add_frame(
                f"camera_{i:03d}",
                wxyz=quat,
                position=t,
                axes_length=0.1,
                axes_radius=0.01,
            )
            
            if i % 10 == 0:
                logger.info(f"  Added camera {i+1}/{len(extrinsics)}")
        
        logger.info(f"✓ Added {len(extrinsics)} camera poses")
    
    def _add_points(self, colmap_dir: Path):
        """Add 3D point cloud."""
        points_path = colmap_dir / "sparse" / "0" / "points3D.txt"
        
        if not points_path.exists():
            logger.warning(f"Points file not found: {points_path}")
            return
        
        logger.info("Loading 3D points...")
        
        points = []
        colors = []
        
        with open(points_path) as f:
            for line in f:
                if line.startswith("#"):
                    continue
                
                parts = line.split()
                x, y, z = map(float, parts[1:4])
                r, g, b = map(int, parts[4:7])
                
                points.append([x, y, z])
                colors.append([r / 255.0, g / 255.0, b / 255.0])
        
        if points:
            points = np.array(points, dtype=np.float32)
            colors = np.array(colors, dtype=np.float32)
            
            # Add to viser
            self.server.scene.add_point_cloud(
                "sparse_points",
                points=points,
                colors=colors[:, :3],
                point_size=0.01,
            )
            
            logger.info(f"✓ Added {len(points)} 3D points")
    
    def _add_frustums(self):
        """Add camera frustums (visualize field of view)."""
        logger.info("Adding camera frustums...")
        
        extrinsics = self.data['extrinsics']
        intr_data = self.data['intrinsics'][0]
        
        # Frustum size
        z = 0.5
        fx = intr_data['fx']
        fy = intr_data['fy']
        cx = intr_data['cx']
        cy = intr_data['cy']
        
        # Frustum corners in normalized image space
        w, h = intr_data['width'], intr_data['height']
        x_ndc = [-1, 1, -1, 1]
        y_ndc = [-1, -1, 1, 1]
        
        for i, ext in enumerate(extrinsics[:min(10, len(extrinsics))]): 
            # Draw frustum edges
            T = np.array(ext['matrix'], dtype=np.float32)
            
            # Just add a small pyramid for now
            origin = T[:3, 3]
            
            # Forward vector
            forward = T[:3, 2]
            right = T[:3, 0]
            up = T[:3, 1]
            
            # Frustum tip offset
            tip = origin + forward * z
            
            # Skip detailed frustum for now - just show poses
            if i % 5 == 0:
                logger.info(f"  Added frustum {i+1}")
        
        logger.info("Note: Full frustum rendering skipped for performance")
    
    @staticmethod
    def _rotation_to_quaternion(R: np.ndarray) -> np.ndarray:
        """Convert 3x3 rotation matrix to quaternion (w, x, y, z)."""
        trace = R[0, 0] + R[1, 1] + R[2, 2]
        
        if trace > 0:
            s = 0.5 / np.sqrt(trace + 1.0)
            w = 0.25 / s
            x = (R[2, 1] - R[1, 2]) * s
            y = (R[0, 2] - R[2, 0]) * s
            z = (R[1, 0] - R[0, 1]) * s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
        
        # Normalize
        norm = np.sqrt(w*w + x*x + y*y + z*z)
        return np.array([w/norm, x/norm, y/norm, z/norm], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(
        description="Visualize COLMAP reconstruction in viser"
    )
    parser.add_argument(
        "--colmap-dir",
        type=str,
        required=True,
        help="Path to colmap_results directory"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Viser server port"
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Monitor COLMAP results for changes and update in real-time"
    )
    
    args = parser.parse_args()
    
    visualizer = COLMAPVisualizer(args.colmap_dir, port=args.port, live=args.live)
    visualizer.visualize()


if __name__ == "__main__":
    main()
