"""Visualization using viser."""

import torch
import numpy as np
from typing import Optional, Dict, List, Tuple
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class ViserViewer:
    """Real-time browser-based 3D viewer for Gaussian splats.

    Supports simultaneous display of:
      - COLMAP sparse point cloud (reference geometry)
      - COLMAP camera frustums (with wireframe)
      - Training Gaussian point cloud (updated during training)
      - GUI controls for toggling visibility
    """

    def __init__(self, server_or_port=8080):
        self.server = None
        self.has_viser = True
        self._gui_handles: Dict[str, object] = {}
        self._scene_groups: Dict[str, bool] = {}

        try:
            import viser
            self.viser = viser
        except ImportError:
            logger.warning("viser not available. Install with: pip install viser")
            self.has_viser = False
            return

        if isinstance(server_or_port, self.viser.ViserServer):
            self.server = server_or_port
        else:
            self.server = viser.ViserServer(port=server_or_port)
            logger.info(f"Viser server running at http://localhost:{server_or_port}")

    # ------------------------------------------------------------------
    # COLMAP visualisation
    # ------------------------------------------------------------------

    def add_colmap_pointcloud(
        self,
        positions: np.ndarray,  # [N, 3]
        colors: np.ndarray,      # [N, 3] float in [0,1]
        point_size: float = 0.02,
        name: str = "colmap/points",
    ) -> None:
        """Show the COLMAP sparse reconstruction point cloud."""
        if not self.has_viser or self.server is None:
            return

        positions = np.asarray(positions, dtype=np.float32)
        colors = np.clip(np.asarray(colors, dtype=np.float32), 0, 1)
        if positions.ndim > 2:
            positions = positions.reshape(-1, 3)
        if colors.ndim > 2:
            colors = colors.reshape(-1, 3)

        try:
            self.server.scene.add_point_cloud(
                name=name,
                points=positions,
                colors=colors,
                point_size=point_size,
            )
            logger.info(
                f"[OK] COLMAP point cloud: {len(positions)} points, "
                f"bounds [{positions.min(axis=0)} .. {positions.max(axis=0)}]"
            )
        except Exception as e:
            logger.error(f"Error adding COLMAP point cloud: {e}")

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
        norm = np.sqrt(w * w + x * x + y * y + z * z)
        return np.array([w / norm, x / norm, y / norm, z / norm], dtype=np.float32)

    def add_colmap_cameras(
        self,
        extrinsics: np.ndarray,    # [N, 4, 4] W2C
        intrinsics: np.ndarray,    # [N, 3, 3] K
        image_size: Tuple[int, int],  # (H, W)
        scale: float = 0.3,
        color: Tuple[float, float, float] = (0.0, 1.0, 0.4),
        group_name: str = "colmap/cameras",
    ) -> None:
        """Add all COLMAP camera frustums to the scene using viser's camera frustum API."""
        if not self.has_viser or self.server is None:
            return

        n_cams = extrinsics.shape[0]
        h, w = image_size

        for i in range(n_cams):
            w2c = extrinsics[i]
            c2w = np.linalg.inv(w2c)
            K = intrinsics[i]

            R_wc = c2w[:3, :3]
            cam_pos = c2w[:3, 3]
            fy = K[1, 1]

            # Vertical FOV from intrinsics
            fov_rad = 2.0 * np.arctan(h / (2.0 * max(float(fy), 1e-6)))
            fov_deg = float(np.degrees(fov_rad))
            fov_deg = float(np.clip(fov_deg, 20.0, 150.0))
            aspect = w / h

            quat = self._rotation_to_quaternion(R_wc)

            name = f"{group_name}/cam_{i:02d}"
            try:
                self.server.scene.add_camera_frustum(
                    name=name,
                    fov=fov_deg,
                    aspect=aspect,
                    scale=scale,
                    line_width=2.0,
                    wxyz=quat,
                    position=cam_pos,
                )
            except Exception as e:
                logger.debug(f"Could not add camera {i}: {e}")

        logger.info(f"[OK] Added {n_cams} COLMAP camera frustums")

    def set_initial_camera_pose(self, extrinsics: np.ndarray) -> None:
        """Position the Viser viewer camera behind the first COLMAP camera.

        Args:
            extrinsics: [N, 4, 4] W2C matrices. The first camera is used.
        """
        if not self.has_viser or self.server is None:
            return

        try:
            w2c = extrinsics[0]  # first camera
            c2w = np.linalg.inv(w2c)
            R_wc = c2w[:3, :3]
            C = c2w[:3, 3]

            # Camera looks along +Z in camera space; up is -Y
            forward = R_wc[:, 2]
            up = -R_wc[:, 1]
            behind_dist = 2.0

            viewer_pos = tuple((C - forward * behind_dist).tolist())
            look_at = tuple((C + forward * behind_dist).tolist())
            up_dir = tuple(up.tolist())

            # Store for newly-connecting clients
            self._initial_viewer_pos = viewer_pos
            self._initial_look_at = look_at
            self._initial_up = up_dir

            # Set for currently-connected clients
            try:
                for _cid, client in self.server.get_clients().items():
                    client.camera.position = viewer_pos
                    client.camera.look_at = look_at
                    client.camera.up_direction = up_dir
            except Exception:
                pass

            # Also set for future clients
            @self.server.on_client_connect
            def _(client):
                client.camera.position = self._initial_viewer_pos
                client.camera.look_at = self._initial_look_at
                client.camera.up_direction = self._initial_up

            logger.info(f"[OK] Viewer camera set behind first COLMAP camera")
        except Exception as e:
            logger.debug(f"Could not set initial camera pose: {e}")

    # ------------------------------------------------------------------
    # Training Gaussian visualisation
    # ------------------------------------------------------------------

    def update_gaussians(
        self,
        means: torch.Tensor,
        colors: torch.Tensor,
        opacities: torch.Tensor,
        scales: Optional[torch.Tensor] = None,
        quats: Optional[torch.Tensor] = None,
        name: str = "training/gaussians",
    ) -> None:
        """Update the predicted Gaussians during training.

        When *scales* and *quats* are provided the viewer renders actual
        Gaussian splats via ``add_gaussian_splats``; otherwise it falls
        back to a simple point cloud.
        """
        if not self.has_viser or self.server is None:
            return

        if isinstance(means, torch.Tensor):
            means = means.cpu().detach().numpy()
        if isinstance(colors, torch.Tensor):
            colors = colors.cpu().detach().numpy()
        if isinstance(opacities, torch.Tensor):
            opacities = opacities.cpu().detach().numpy()
        if scales is not None and isinstance(scales, torch.Tensor):
            scales = scales.cpu().detach().numpy()
        if quats is not None and isinstance(quats, torch.Tensor):
            quats = quats.cpu().detach().numpy()

        if means.ndim > 2:
            means = means.reshape(-1, 3)
        if colors.ndim > 2:
            colors = colors.reshape(-1, 3)
        if opacities.ndim > 1:
            opacities = opacities.reshape(-1)
        if scales is not None and scales.ndim > 2:
            scales = scales.reshape(-1, 3)
        if quats is not None and quats.ndim > 2:
            quats = quats.reshape(-1, 4)

        colors = np.clip(colors, 0, 1).astype(np.float32)
        opacities = np.clip(opacities, 0, 1).astype(np.float32)

        try:
            if scales is not None and quats is not None:
                # Build covariance matrices from quaternion rotations and scales:
                # C = R @ diag(s^2) @ R^T
                covars = self._build_covariances(quats, scales)
                self.server.scene.add_gaussian_splats(
                    name=name,
                    centers=means.astype(np.float32),
                    covariances=covars.astype(np.float32),
                    rgbs=colors,
                    opacities=opacities.reshape(-1, 1),
                )
            else:
                # Fallback: simple point cloud
                self.server.scene.add_point_cloud(
                    name=name,
                    points=means,
                    colors=colors,
                    point_size=0.01,
                )
        except Exception as e:
            logger.error(f"Error updating gaussians: {e}")

    @staticmethod
    def _build_covariances(quats: np.ndarray, scales: np.ndarray) -> np.ndarray:
        """Compute [N, 3, 3] covariance matrices from quaternions and scales.

        Args:
            quats: [N, 4] wxyz quaternions
            scales: [N, 3] scale values (not log-scale)

        Returns:
            covars: [N, 3, 3]
        """
        w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]

        # Rotation matrices from quaternion (column-major, standard formula)
        R = np.zeros((len(w), 3, 3), dtype=np.float32)
        R[:, 0, 0] = 1 - 2*(y*y + z*z)
        R[:, 0, 1] = 2*(x*y - w*z)
        R[:, 0, 2] = 2*(x*z + w*y)
        R[:, 1, 0] = 2*(x*y + w*z)
        R[:, 1, 1] = 1 - 2*(x*x + z*z)
        R[:, 1, 2] = 2*(y*z - w*x)
        R[:, 2, 0] = 2*(x*z - w*y)
        R[:, 2, 1] = 2*(y*z + w*x)
        R[:, 2, 2] = 1 - 2*(x*x + y*y)

        # Covariance = R @ diag(s^2) @ R^T
        s2 = scales ** 2  # [N, 3]
        # RS = R @ diag(s)  =>  RS[:, :, k] = R[:, :, k] * s[:, k]
        RS = R * scales[:, np.newaxis, :]  # [N, 3, 3] broadcast
        covars = np.matmul(RS, RS.transpose(0, 2, 1))  # [N, 3, 3]

        return covars

    def clear_gaussians(self, name: str = "training/gaussians") -> None:
        """Remove the training Gaussian point cloud."""
        if not self.has_viser or self.server is None:
            return
        try:
            self.server.scene.remove(name)
        except Exception:
            pass  # node may not exist yet

    # ------------------------------------------------------------------
    # GUI controls
    # ------------------------------------------------------------------

    def add_gui_controls(self) -> None:
        """Add toggle checkboxes for COLMAP / training visibility."""
        if not self.has_viser or self.server is None:
            return

        try:
            self._gui_handles["show_colmap_pts"] = self.server.gui.add_checkbox(
                "Show COLMAP Points", initial_value=True,
            )
            self._gui_handles["show_colmap_cams"] = self.server.gui.add_checkbox(
                "Show COLMAP Cameras", initial_value=True,
            )
            self._gui_handles["show_training"] = self.server.gui.add_checkbox(
                "Show Training Gaussians", initial_value=True,
            )

            @self._gui_handles["show_colmap_pts"].on_update
            def _(_):
                self._set_node_visible(
                    "colmap/points",
                    self._gui_handles["show_colmap_pts"].value,
                )

            @self._gui_handles["show_colmap_cams"].on_update
            def _(_):
                self._set_node_visible(
                    "colmap/cameras",
                    self._gui_handles["show_colmap_cams"].value,
                )

            @self._gui_handles["show_training"].on_update
            def _(_):
                self._set_node_visible(
                    "training/gaussians",
                    self._gui_handles["show_training"].value,
                )

            logger.info("[OK] Viser GUI controls added")
        except Exception as e:
            logger.debug(f"Could not add GUI controls: {e}")

    def _set_node_visible(self, name: str, visible: bool) -> None:
        """Show / hide a scene node."""
        try:
            node = self.server.scene[name] if hasattr(self.server.scene, '__getitem__') else None
            if node is not None:
                node.visible = visible
        except Exception:
            pass  # node may not exist

    # ------------------------------------------------------------------
    # Legacy helpers (kept for backward-compat)
    # ------------------------------------------------------------------

    def add_camera_frustum(
        self,
        extrinsic: torch.Tensor,
        intrinsic: torch.Tensor,
        image_size: tuple = (256, 448),
        scale: float = 0.1,
        name: str = "camera",
    ) -> None:
        """Add a single camera frustum (thin wrapper kept for compat)."""
        if not self.has_viser or self.server is None:
            return

        if isinstance(extrinsic, torch.Tensor):
            extrinsic = extrinsic.cpu().detach().numpy()
        if isinstance(intrinsic, torch.Tensor):
            intrinsic = intrinsic.cpu().detach().numpy()

        self.add_colmap_cameras(
            extrinsics=extrinsic[np.newaxis],
            intrinsics=intrinsic[np.newaxis],
            image_size=image_size,
            scale=scale,
            group_name=name,
        )
