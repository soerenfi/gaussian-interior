#!/usr/bin/env python3
"""
Live COLMAP reconstruction viewer in viser.

Usage:
    python visualize_colmap_live.py --colmap-dir colmap_results --port 8080 --live
"""

import json
import numpy as np
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import struct
import time

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def transform_coordinate_system(point: np.ndarray) -> np.ndarray:
    """Transform from COLMAP (X right, Y down, Z forward) to viser (X right, Y up, Z backward).
    
    Transformation: (x, y, z) -> (x, z, -y)
    - X stays right
    - Y (down in COLMAP) becomes backward (negative Z in viser)
    - Z (forward in COLMAP) becomes up (positive Y in viser)
    """
    return np.array([point[0], point[2], -point[1]], dtype=np.float32)


def transform_rotation_matrix(R: np.ndarray) -> np.ndarray:
    """Transform rotation matrix from COLMAP to viser coordinate system.
    
    Apply the transformation: (x, y, z) -> (x, z, -y)
    This is equivalent to pre-multiplying by T and post-multiplying by T^-1.
    """
    # Transformation matrix: maps COLMAP coords to viser coords
    T = np.array([
        [1,  0,  0],
        [0,  0,  1],
        [0, -1,  0]
    ], dtype=np.float32)
    
    # New rotation: T @ R @ T^-1
    # Since T is orthogonal, T^-1 = T^T
    R_new = T @ R @ T.T
    return R_new


def rotate_around_up_180_vec(v: np.ndarray) -> np.ndarray:
    """Rotate a 3-vector 180 degrees around the up (Y) axis.

    This is equivalent to multiplying by diag(-1, 1, -1).
    """
    return np.array([-v[0], v[1], -v[2]], dtype=np.float32)


def rotate_around_up_180_rot(R: np.ndarray) -> np.ndarray:
    """Rotate a 3x3 rotation matrix by 180 degrees around the Y axis.

    newR = Ry @ R @ Ry^T where Ry = diag(-1,1,-1)
    """
    Ry = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float32)
    return Ry @ R @ Ry.T


def create_camera_frustum(
    focal_length: float,
    width: int,
    height: int,
    depth: float = 0.5,
) -> tuple:
    """Calculate FOV and aspect ratio from camera intrinsics.
    
    Args:
        focal_length: Effective focal length (e.g., max(fx, fy))
        width: Image width in pixels
        height: Image height in pixels  
        depth: Depth parameter (unused, kept for compatibility)
        
    Returns:
        Tuple of (fov_degrees, aspect_ratio)
    """
    # Calculate vertical FOV from focal length
    # tan(fov/2) = (height/2) / focal_length
    # fov = 2 * arctan(height / (2 * focal_length))
    
    try:
        fov_rad = 2.0 * np.arctan(height / (2.0 * max(focal_length, 1e-6)))
        fov_deg = np.degrees(fov_rad)
    except:
        fov_deg = 45.0  # Default
    
    # Clamp to reasonable visualization range (20° to 150°)
    fov_deg = np.clip(fov_deg, 20.0, 150.0)
    
    aspect = width / height
    
    return fov_deg, aspect


class COLMAPLiveVisualizer:
    def __init__(self, colmap_dir: str, port: int = 8080):
        """
        Args:
            colmap_dir: Path to colmap_results directory
            port: Viser server port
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
        
        # Create server
        self.server = viser.ViserServer(port=port)
        self.server.gui.configure_theme(dark_mode=True)
        logger.info(f"Viser server running at http://localhost:{port}")
        
        # Add info panel
        self.info_panel = self.server.gui.add_markdown(
            "## COLMAP Reconstruction\n\nLoading..."
        )
        
        self.frames_loaded = {}
        self.cameras_loaded = {}
        self.points_loaded = None
        
        # Initial viewer camera (set after loading first camera pose)
        self._initial_viewer_pos = None
        self._initial_look_at = None
        self._initial_up = None
        
        @self.server.on_client_connect
        def _(client):
            if self._initial_viewer_pos is not None:
                client.camera.position = self._initial_viewer_pos
                client.camera.look_at = self._initial_look_at
                client.camera.up_direction = self._initial_up
    
    def visualize(self, live: bool = False):
        """Visualize COLMAP reconstruction.
        
        Args:
            live: Monitor for changes and update in real-time
        """
        logger.info(f"Loading COLMAP data from {self.colmap_dir}")
        
        # Load initial data
        self._load_and_display()
        
        if live:
            logger.info("Live mode: monitoring for changes... Press Ctrl+C to exit")
            self._monitor_live()
        else:
            logger.info("Press Ctrl+C to exit")
            try:
                while True:
                    import time
                    time.sleep(0.1)
            except KeyboardInterrupt:
                logger.info("\nShutting down...")
    
    def _load_and_display(self):
        """Load COLMAP data and display."""
        # Try text format first, then binary
        sparse_path = None
        if (self.colmap_dir / "text").exists():
            sparse_path = self.colmap_dir / "text"
            logger.info("Loading from text format")
        elif (self.colmap_dir / "sparse" / "0").exists():
            sparse_path = self.colmap_dir / "sparse" / "0"
            logger.info("Loading from binary format")
        
        if not sparse_path:
            logger.error(f"No reconstruction found in {self.colmap_dir}")
            return
        
        # Clear previous
        for frame_handle in self.frames_loaded.values():
            frame_handle.remove()
        self.frames_loaded.clear()
        
        # Load cameras (poses and intrinsics)
        cameras_data = self._load_cameras(sparse_path)
        
        # Add to viser
        num_cameras = 0
        frame_dir = self.colmap_dir / "frames"
        
        if cameras_data:
            for image_id, (image_name, pose, intrinsic) in enumerate(cameras_data):
                try:
                    # Extract pose
                    T = np.array(pose, dtype=np.float32)
                    R = T[:3, :3]  # Rotation
                    t = T[:3, 3]   # Translation (camera center)
                    
                    # Use COLMAP world-space pose directly (no extra transforms)
                    # T_world is already world-from-camera: R_wc and camera center C
                    R = T[:3, :3]
                    t = T[:3, 3]
                    
                    # Get camera intrinsics
                    if intrinsic is not None:
                        fx = intrinsic[0, 0]
                        fy = intrinsic[1, 1]
                        w = int(intrinsic[0, 2] * 2)
                        h = int(intrinsic[1, 2] * 2)
                        
                        # Use fy for vertical FOV calculation (more standard)
                        # If intrinsics look unreasonable (e.g., huge disparity), use a default
                        focal = fy
                        if abs(fx - fy) / max(abs(fx), abs(fy)) > 0.5:
                            # Focal lengths are suspiciously different, use default
                            focal = max(w, h) / 2  # Reasonable default: FOV ~ 50°
                    else:
                        focal = 50
                        w, h = 640, 480
                    
                    # Calculate FOV and aspect ratio
                    fov_deg, aspect = create_camera_frustum(focal, w, h)
                    
                    # Convert rotation matrix to quaternion for viser
                    quat = self._rotation_to_quaternion(R)
                    
                    # Add camera frustum to scene
                    frustum_id = f"camera_frustum_{image_id:02d}"
                    self.server.scene.add_camera_frustum(
                        name=frustum_id,
                        fov=fov_deg,
                        aspect=aspect,
                        scale=0.3,
                        line_width=2.0,
                        wxyz=quat,
                        position=t,
                    )
                    
                    logger.info(f"  ✓ Camera {image_id}: FOV={fov_deg:.1f}°, aspect={aspect:.2f}")
                    num_cameras += 1
                    
                except Exception as e:
                    logger.warning(f"Failed to add camera frustum: {e}")
                    import traceback
                    traceback.print_exc()
        
        # Set initial view: position viewer behind the first camera
        if cameras_data and len(cameras_data) > 0:
            _, first_pose, _ = cameras_data[0]
            T0 = np.array(first_pose, dtype=np.float32)
            R_wc = T0[:3, :3]
            C = T0[:3, 3]
            # Camera looks along +Z in camera space; up is -Y
            forward = R_wc[:, 2]
            up = -R_wc[:, 1]
            behind_dist = 2.0
            self._initial_viewer_pos = tuple((C - forward * behind_dist).tolist())
            self._initial_look_at = tuple((C + forward * behind_dist).tolist())
            self._initial_up = tuple(up.tolist())
            # Update any already-connected clients
            try:
                for cid, client in self.server.get_clients().items():
                    client.camera.position = self._initial_viewer_pos
                    client.camera.look_at = self._initial_look_at
                    client.camera.up_direction = self._initial_up
            except Exception:
                pass
        
        # Load 3D points
        num_points = 0
        points_data = self._load_points(sparse_path)
        if points_data is not None:
            points, colors = points_data
            if len(points) > 0:
                # Use points as provided by COLMAP (world coordinates)
                points_transformed = np.array(points, dtype=np.float32)
                self.server.scene.add_point_cloud(
                    "sparse_points",
                    points=points_transformed,
                    colors=colors[:, :3] if colors.shape[1] >= 3 else colors,
                    point_size=0.01,
                )
                num_points = len(points)
                self.points_loaded = points_data
        
        # Update info
        num_frames = len(list((self.colmap_dir / "frames").glob("*.jpg"))) if (self.colmap_dir / "frames").exists() else 0
        info_text = f"""## COLMAP Reconstruction

**Scene:** Sparse 3D reconstruction from video
- 🎥 **{num_cameras} camera frustums** (showing field of view)
- 🔴 **{num_points} 3D points** (sparse point cloud)
- 📹 **{num_frames} extracted frames** (15s-75s from video)

### Visualization
- **Frustums**: Camera field-of-view pyramids (wireframe)
  - Automatically calculated from focal length and image dimensions
  - Shows the area each camera can see
- **Points**: Reconstructed 3D points colored by RGB

### File Locations
- Sparse model: `{sparse_path}`
- Extracted frames: `{self.colmap_dir}/frames/`
- Camera params: `{self.colmap_dir}/cameras.json`

**Interact**: Rotate (drag), zoom (scroll), pan (right-click+drag)
"""
        self.info_panel.value = info_text
        logger.info(f"✓ Loaded {num_cameras} cameras and {num_points} 3D points")
    
    def _monitor_live(self):
        """Monitor COLMAP folder for changes and update visualization."""
        import time
        
        last_mtime = {}
        
        try:
            while True:
                # Check for changes in sparse folder
                sparse_path = None
                if (self.colmap_dir / "text").exists():
                    sparse_path = self.colmap_dir / "text"
                elif (self.colmap_dir / "sparse" / "0").exists():
                    sparse_path = self.colmap_dir / "sparse" / "0"
                
                if sparse_path:
                    # Check modification times
                    changed = False
                    for pattern in ["cameras.txt", "images.txt", "points3D.txt"]:
                        for f in sparse_path.glob(pattern):
                            mtime = f.stat().st_mtime
                            if pattern not in last_mtime or mtime > last_mtime[pattern]:
                                last_mtime[pattern] = mtime
                                changed = True
                    
                    if changed:
                        logger.info("Detected changes, updating visualization...")
                        try:
                            self._load_and_display()
                            logger.info("✓ Updated")
                        except Exception as e:
                            logger.warning(f"Update failed: {e}")
                
                time.sleep(2)  # Check every 2 seconds
        except KeyboardInterrupt:
            logger.info("\nShutting down...")
    
    def _load_cameras(self, sparse_path: Path) -> Optional[List]:
        """Load camera poses from text or binary format.
        
        Returns:
            List of (image_name, 4x4_pose, intrinsic_matrix)
        """
        cameras_data = []
        
        # Try text format
        images_txt = sparse_path / "images.txt"
        cameras_txt = sparse_path / "cameras.txt"
        
        if images_txt.exists() and cameras_txt.exists():
            return self._load_cameras_txt(images_txt, cameras_txt)
        
        # Try binary format
        images_bin = sparse_path / "images.bin"
        cameras_bin = sparse_path / "cameras.bin"
        
        if images_bin.exists() and cameras_bin.exists():
            return self._load_cameras_bin(images_bin, cameras_bin)
        
        return None
    
    def _load_cameras_txt(self, images_txt: Path, cameras_txt: Path) -> List:
        """Load cameras from text files.
        
        images.txt format (2 lines per image):
        - Line 1: IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
        - Line 2: POINTS2D[] as (X, Y, POINT3D_ID)
        """
        cameras_data = []
        
        # Load intrinsics
        intrinsics = {}
        try:
            with open(cameras_txt) as f:
                for line in f:
                    if line.startswith("#"):
                        continue
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    
                    try:
                        camera_id = int(parts[0])
                        model = parts[1]
                        width = int(parts[2])
                        height = int(parts[3])
                        params = list(map(float, parts[4:]))
                        
                        # Extract focal length and principal point
                        if model == "PINHOLE" and len(params) >= 4:
                            fx, fy, cx, cy = params[0], params[1], params[2], params[3]
                        elif model == "OPENCV" and len(params) >= 4:
                            fx, fy, cx, cy = params[0], params[1], params[2], params[3]
                        else:
                            fx = params[0] if len(params) > 0 else width
                            fy = params[1] if len(params) > 1 else height
                            cx = params[2] if len(params) > 2 else width / 2
                            cy = params[3] if len(params) > 3 else height / 2
                        
                        K = np.array([
                            [fx, 0, cx],
                            [0, fy, cy],
                            [0, 0, 1],
                        ], dtype=np.float32)
                        intrinsics[camera_id] = K
                    except (ValueError, IndexError):
                        continue
        except Exception as e:
            logger.error(f"Error loading cameras.txt: {e}")
            return []
        
        # Load extrinsics (handle 2 lines per image)
        try:
            with open(images_txt) as f:
                lines = f.readlines()
            
            i = 0
            while i < len(lines):
                line = lines[i].strip()
                i += 1
                
                # Skip comments and empty lines
                if not line or line.startswith("#"):
                    continue
                
                try:
                    parts = line.split()
                    
                    # Try to parse as image metadata line
                    # Should have at least: image_id, qw, qx, qy, qz, tx, ty, tz, camera_id, name
                    if len(parts) < 10:
                        # This is probably a keypoint line, skip it
                        continue
                    
                    # Try to parse the first element as int (image_id)
                    image_id = int(parts[0])
                    qw, qx, qy, qz = map(float, parts[1:5])
                    tx, ty, tz = map(float, parts[5:8])
                    camera_id = int(parts[8])
                    image_name = parts[9]
                    
                    # Skip the keypoint line that follows this image metadata line
                    if i < len(lines):
                        i += 1
                    
                    # Build 4x4 pose matrix from quaternion
                    # COLMAP stores rotation R and translation T such that
                    #   x_cam = R * x_world + T
                    # The camera center in world coords is C = -R^T * T
                    # and the world-from-camera rotation is R_wc = R^T.
                    quat = np.array([qw, qx, qy, qz], dtype=np.float32)
                    R_cam = self._quaternion_to_rotation(quat)
                    t_cam = np.array([tx, ty, tz], dtype=np.float32)

                    # Compute world-space pose: rotation (R_wc) and camera center C
                    R_wc = R_cam.T
                    C = -R_cam.T @ t_cam

                    T_world = np.eye(4, dtype=np.float32)
                    T_world[:3, :3] = R_wc
                    T_world[:3, 3] = C

                    K = intrinsics.get(camera_id, None)
                    cameras_data.append((image_name, T_world, K))
                    
                except (ValueError, IndexError) as e:
                    logger.debug(f"Skipping line (not metadata): {line[:50]}...")
                    # Skip the associated keypoint line if this was a failed metadata parse
                    if i < len(lines):
                        i += 1
                    continue
        
        except Exception as e:
            logger.error(f"Error loading images.txt: {e}")
            return []
        
        return cameras_data
    
    def _load_cameras_bin(self, images_bin: Path, cameras_bin: Path) -> List:
        """Load cameras from binary files (COLMAP format)."""
        # This requires parsing COLMAP binary format
        # For now, just log a message
        logger.warning("Binary format support not fully implemented, showing text format if available")
        return []
    
    def _load_points(self, sparse_path: Path) -> Optional[tuple]:
        """Load 3D points from text or binary format.
        
        Returns:
            (points_array, colors_array) or None
        """
        points_txt = sparse_path / "points3D.txt"
        if points_txt.exists():
            return self._load_points_txt(points_txt)
        
        points_bin = sparse_path / "points3D.bin"
        if points_bin.exists():
            logger.warning("Binary points not fully implemented yet")
            return None
        
        return None
    
    def _load_points_txt(self, points_txt: Path) -> tuple:
        """Load 3D points from text file."""
        points = []
        colors = []
        
        with open(points_txt) as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 7:
                    continue
                
                x, y, z = map(float, parts[1:4])
                r, g, b = map(int, parts[4:7])
                
                points.append([x, y, z])
                colors.append([r/255.0, g/255.0, b/255.0])
        
        points = np.array(points, dtype=np.float32) if points else np.zeros((0, 3), dtype=np.float32)
        colors = np.array(colors, dtype=np.float32) if colors else np.zeros((0, 3), dtype=np.float32)
        
        return (points, colors)
    
    @staticmethod
    def _quaternion_to_rotation(quat: np.ndarray) -> np.ndarray:
        """Convert quaternion (w, x, y, z) to 3x3 rotation matrix."""
        w, x, y, z = quat
        R = np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
        ], dtype=np.float32)
        return R
    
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
        description="Live COLMAP reconstruction viewer"
    )
    parser.add_argument(
        "--colmap-dir",
        type=str,
        default="colmap_results",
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
        help="Monitor COLMAP results for changes"
    )
    
    args = parser.parse_args()
    
    visualizer = COLMAPLiveVisualizer(args.colmap_dir, port=args.port)
    visualizer.visualize(live=args.live)


if __name__ == "__main__":
    main()
