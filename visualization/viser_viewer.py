"""Visualization using viser — nerfstudio-inspired interactive viewer.

Features (inspired by nerfstudio's Viewer / RenderStateMachine):
  - Real-time rendering from the viewer camera via a render callback
  - COLMAP camera frustums with training-image thumbnails & click-to-snap
  - Pause / Resume training controls
  - Live stats display (step, loss, # Gaussians, render resolution)
  - Max-resolution slider controlling render quality vs. speed
  - Show / hide toggles for COLMAP overlays

Reference: github.com/nerfstudio-project/nerfstudio/blob/main/nerfstudio/viewer/viewer.py
"""

import contextlib
import threading
import time

import torch
import numpy as np
from typing import Optional, Dict, Tuple, Callable, Any
import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-client render thread  (nerfstudio: RenderStateMachine)
# ---------------------------------------------------------------------------

class _ViewerRenderThread(threading.Thread):
    """Background thread that renders the scene from a viser client's camera.

    Simplified version of nerfstudio's ``RenderStateMachine``.  Three quality
    states control output resolution:

        low_move   → camera is actively moving    → max_res / 4
        low_static → camera recently stopped      → max_res / 2
        high       → camera settled               → max_res

    The rendered JPEG is streamed to the client via
    ``client.scene.set_background_image``, producing a live, orbitable view
    of the Gaussian scene.
    """

    MOVE_TO_STATIC = 0.15   # seconds idle → low_static
    STATIC_TO_HIGH = 0.60   # seconds idle → high
    HEARTBEAT      = 2.0    # re-render periodically so training progress is visible

    def __init__(self, client, render_fn: Callable, viewer: "ViserViewer"):
        super().__init__(daemon=True)
        self.client = client
        self.render_fn = render_fn
        self.viewer = viewer
        self.running = True

        self._trigger = threading.Event()
        self._last_move = time.time()
        self._last_render = 0.0          # epoch — drives heartbeat
        self._render_count = 0           # for diagnostic logging
        self._state = "low_static"
        self._needs_render = True

    # --- external API (called from event threads) ---

    def on_camera_move(self):
        self._last_move = time.time()
        self._state = "low_move"
        self._needs_render = True
        self._trigger.set()

    def on_rerender(self):
        """Force immediate re-render (e.g. after settings change)."""
        self._state = "low_static"
        self._needs_render = True
        self._trigger.set()

    def on_step(self):
        """Training progressed — re-render if not actively moving."""
        if self._state != "low_move":
            self._needs_render = True
            self._trigger.set()

    # --- internals ---

    def _resolution(self) -> Tuple[int, int]:
        max_res = self.viewer._max_res
        aspect = max(self.client.camera.aspect, 0.1)
        if self._state == "high":
            h = max_res
        elif self._state == "low_static":
            h = max(max_res // 2, 64)
        else:
            h = max(max_res // 4, 32)
        w = int(h * aspect)
        return max(h - h % 2, 2), max(w - w % 2, 2)

    def _camera_to_matrices(self, h: int, w: int):
        """Convert viser client camera → numpy ``(W2C [4,4], K [3,3])``."""
        try:
            import viser.transforms as vtf
        except ImportError:
            return None, None

        # viser exposes camera.wxyz / camera.position in OpenCV convention
        # (matching nerfview / gsplat).  No additional rotation is needed.
        R = np.asarray(
            vtf.SO3(wxyz=self.client.camera.wxyz).as_matrix(), dtype=np.float32
        )
        pos = np.asarray(self.client.camera.position, dtype=np.float32)

        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = R
        c2w[:3, 3] = pos
        w2c = np.linalg.inv(c2w)

        fov = max(self.client.camera.fov, 0.01)  # vertical, radians
        fy = h / (2.0 * np.tan(fov / 2.0))
        K = np.array(
            [[fy, 0, w / 2.0], [0, fy, h / 2.0], [0, 0, 1]],
            dtype=np.float32,
        )
        return w2c, K

    def run(self):
        while self.running:
            self._trigger.wait(timeout=0.15)
            self._trigger.clear()

            now = time.time()
            idle = now - self._last_move

            # Automatic state escalation
            if self._state == "low_move" and idle > self.MOVE_TO_STATIC:
                self._state = "low_static"
                self._needs_render = True
            if self._state == "low_static" and idle > self.STATIC_TO_HIGH:
                self._state = "high"
                self._needs_render = True

            # Heartbeat: re-render every HEARTBEAT seconds so the user
            # sees training progress even when the camera is idle.
            if not self._needs_render and (now - self._last_render) > self.HEARTBEAT:
                self._needs_render = True

            if not self._needs_render:
                continue
            self._needs_render = False

            h, w = self._resolution()
            w2c, K = self._camera_to_matrices(h, w)
            if w2c is None:
                logger.warning("Render thread: failed to build camera matrices")
                continue

            try:
                lock = self.viewer._train_lock or contextlib.nullcontext()
                with lock:
                    rgb = self.render_fn(w2c, K, w, h)

                if rgb is not None and self.running:
                    quality = {"high": 95, "low_static": 60, "low_move": 30}.get(
                        self._state, 50
                    )
                    self.client.scene.set_background_image(
                        rgb, format="jpeg", jpeg_quality=quality,
                    )
                    self._last_render = time.time()
                    self.viewer._last_render_res = f"{w}\u00d7{h}"
                    self._render_count += 1
                    if self._render_count == 1:
                        logger.info(
                            f"[OK] First viewer render: {w}x{h} "
                            f"({self._state}), pixel range "
                            f"[{rgb.min()}, {rgb.max()}]"
                        )
                elif rgb is None and self._render_count == 0:
                    logger.warning(
                        "Render callback returned None — params may not "
                        "be initialized yet (will retry in ~2 s)"
                    )
            except Exception as e:
                if self.running:
                    logger.warning(f"Render thread error: {e}")


# ---------------------------------------------------------------------------
# Main viewer class
# ---------------------------------------------------------------------------

class ViserViewer:
    """Real-time interactive Gaussian splatting viewer.

    Inspired by the nerfstudio Viewer (nerfstudio-project/nerfstudio).
    Two visualisation modes:

    1. **Background rendering** *(recommended)*: register a render callback
       via :meth:`set_render_callback`.  The viewer renders from the user's
       camera pose in real time and streams the result as a background JPEG.
    2. **Splat overlay** *(legacy / debug)*: call :meth:`update_gaussians` to
       push Gaussians directly to viser's built-in renderer.
    """

    def __init__(self, server_or_port=8080):
        self.server = None
        self.has_viser = True

        # GUI & scene handles
        self._gui_handles: Dict[str, Any] = {}
        self._camera_handles: Dict[int, Any] = {}
        self._pointcloud_handle = None
        self._gaussian_handle = None

        # Per-client render threads
        self._render_threads: Dict[int, _ViewerRenderThread] = {}
        self._render_fn: Optional[Callable] = None
        self._train_lock: Optional[threading.Lock] = None

        # Training state
        self._train_state: str = "training"   # "training" | "paused"
        self._max_res: int = 512
        self._last_render_res: str = ""
        self.step: int = 0
        self._stats: Dict[str, Any] = {}

        try:
            import viser
            self.viser = viser
        except ImportError:
            logger.warning("viser not available — install with: pip install viser")
            self.has_viser = False
            return

        if isinstance(server_or_port, self.viser.ViserServer):
            self.server = server_or_port
        else:
            self.server = viser.ViserServer(port=server_or_port)
            logger.info(f"Viser server running at http://localhost:{server_or_port}")

    # ==================================================================
    # Interactive rendering  (nerfstudio: RenderStateMachine)
    # ==================================================================

    def set_render_callback(
        self,
        render_fn: Callable[[np.ndarray, np.ndarray, int, int], Optional[np.ndarray]],
        train_lock: Optional[threading.Lock] = None,
    ) -> None:
        """Enable real-time rendering from the viewer camera.

        Args:
            render_fn: ``fn(w2c_4x4, K_3x3, width, height) -> [H,W,3] uint8``
                Called from a background thread whenever the viewer needs a
                new frame.  Return ``None`` to skip.
            train_lock: Optional lock shared with the training loop to
                serialise GPU access (prevents torn reads during opt.step).
        """
        if not self.has_viser or self.server is None:
            return

        self._render_fn = render_fn
        self._train_lock = train_lock

        @self.server.on_client_connect
        def _on_connect(client):
            renderer = _ViewerRenderThread(client, render_fn, self)
            self._render_threads[client.client_id] = renderer
            renderer.start()

            @client.camera.on_update
            def _(_):
                renderer.on_camera_move()

        @self.server.on_client_disconnect
        def _on_disconnect(client):
            cid = client.client_id
            if cid in self._render_threads:
                self._render_threads[cid].running = False
                del self._render_threads[cid]

        logger.info("[OK] Render callback registered — interactive viewer active")

    def trigger_rerender(self) -> None:
        """Force all clients to re-render (e.g. after a settings change)."""
        for r in self._render_threads.values():
            r.on_rerender()

    # ==================================================================
    # Training integration
    # ==================================================================

    @property
    def is_training_paused(self) -> bool:
        """True when the user has pressed Pause in the viewer."""
        return self._train_state == "paused"

    def update_step(self, step: int, **stats) -> None:
        """Update training stats and nudge render threads.

        Call this from the training loop (e.g. every *log_interval* steps).
        Keyword arguments (``loss``, ``num_gaussians``, …) appear in the
        stats panel.
        """
        self.step = step
        self._stats.update(stats)
        if "stats_md" in self._gui_handles:
            self._gui_handles["stats_md"].content = self._make_stats_md()
        # Nudge render threads to show latest training state
        for r in self._render_threads.values():
            r.on_step()

    # ==================================================================
    # COLMAP visualisation
    # ==================================================================

    def add_colmap_pointcloud(
        self,
        positions: np.ndarray,   # [N, 3]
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
            self._pointcloud_handle = self.server.scene.add_point_cloud(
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
        extrinsics: np.ndarray,            # [N, 4, 4] W2C
        intrinsics: np.ndarray,            # [N, 3, 3] K
        image_size: Tuple[int, int],       # (H, W)
        images: Optional[np.ndarray] = None,  # [N, H, W, 3] float32 [0,1]
        scale: float = 0.3,
        color: Tuple[float, float, float] = (0.0, 1.0, 0.4),
        group_name: str = "colmap/cameras",
    ) -> None:
        """Add COLMAP camera frustums with optional thumbnails and click-to-snap.

        Clicking a frustum snaps the viewer camera to that training view
        (nerfstudio-style).  If *images* is provided, small thumbnails are
        shown on the frustum planes.
        """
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
            fov_deg = float(np.clip(np.degrees(fov_rad), 20.0, 150.0))
            aspect = w / h

            quat = self._rotation_to_quaternion(R_wc)

            # Prepare optional thumbnail (stride-downscale to ~100px height)
            thumbnail = None
            if images is not None:
                try:
                    img = images[i]  # [H, W, 3] float [0,1]
                    sh = max(1, img.shape[0] // 100)
                    sw = max(1, img.shape[1] // 100)
                    thumbnail = (np.clip(img[::sh, ::sw], 0, 1) * 255).astype(np.uint8)
                except Exception:
                    pass

            name = f"{group_name}/cam_{i:02d}"
            kwargs = dict(
                name=name,
                fov=fov_deg,
                aspect=aspect,
                scale=scale,
                line_width=2.0,
                wxyz=quat,
                position=cam_pos,
            )
            if thumbnail is not None:
                kwargs["image"] = thumbnail

            try:
                handle = self.server.scene.add_camera_frustum(**kwargs)
                self._camera_handles[i] = handle

                # Click-to-snap (nerfstudio-style)
                def _make_click_cb(pos, wxyz):
                    def cb(event):
                        with event.client.atomic():
                            event.client.camera.position = tuple(pos.tolist())
                            event.client.camera.wxyz = tuple(wxyz.tolist())
                    return cb

                try:
                    handle.on_click(_make_click_cb(cam_pos, quat))
                except (AttributeError, TypeError):
                    pass  # older viser without click support
            except Exception as e:
                logger.debug(f"Could not add camera {i}: {e}")

        logger.info(f"[OK] Added {n_cams} COLMAP camera frustums (click to snap)")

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

            self._initial_viewer_pos = tuple((C - forward * behind_dist).tolist())
            self._initial_look_at = tuple((C + forward * behind_dist).tolist())
            self._initial_up = tuple(up.tolist())

            # Set for currently-connected clients
            try:
                for _cid, client in self.server.get_clients().items():
                    client.camera.position = self._initial_viewer_pos
                    client.camera.look_at = self._initial_look_at
                    client.camera.up_direction = self._initial_up
            except Exception:
                pass

            # Also set for future clients
            @self.server.on_client_connect
            def _(client):
                client.camera.position = self._initial_viewer_pos
                client.camera.look_at = self._initial_look_at
                client.camera.up_direction = self._initial_up

            logger.info("[OK] Viewer camera set behind first COLMAP camera")
        except Exception as e:
            logger.debug(f"Could not set initial camera pose: {e}")

    # ==================================================================
    # Gaussian splat overlay (legacy / debug)
    # ==================================================================

    def update_gaussians(
        self,
        means: torch.Tensor,
        colors: torch.Tensor,
        opacities: torch.Tensor,
        scales: Optional[torch.Tensor] = None,
        quats: Optional[torch.Tensor] = None,
        name: str = "training/gaussians",
        use_simple_points: bool = False,  # Fallback to simple points for stability
    ) -> None:
        """Update the predicted Gaussians during training.

        When *scales* and *quats* are provided and use_simple_points=False,
        the viewer renders actual Gaussian splats via ``add_gaussian_splats``;
        otherwise it falls back to a simple point cloud (more stable).
        
        Args:
            means: [N, 3] 3D positions
            colors: [N, 3] RGB colors in [0, 1]
            opacities: [N] opacities in [0, 1]
            scales: [N, 3] LINEAR scales (not log-space). Will be clamped to [0.0001, 5.0]
            quats: [N, 4] quaternions in wxyz order. Will be normalized automatically.
            name: Scene graph name for the Gaussian splats
            use_simple_points: If True, always use point cloud (more stable than splats)
        """
        if not self.has_viser or self.server is None:
            return
        
        # Throttle updates - viser can't handle rapid updates
        import time
        now = time.time()
        if not hasattr(self, '_last_gaussian_update'):
            self._last_gaussian_update = 0
        if now - self._last_gaussian_update < 0.5:  # Max 2 updates/second
            return
        self._last_gaussian_update = now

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

        # --- Filter non-finite and near-invisible Gaussians ---
        valid = np.isfinite(means).all(axis=1) & np.isfinite(opacities)
        if scales is not None:
            valid &= np.isfinite(scales).all(axis=1)
        vis_mask = valid & (opacities > 0.01)
        means = means[vis_mask]
        colors = colors[vis_mask]
        opacities = opacities[vis_mask]
        if scales is not None:
            scales = scales[vis_mask]
        if quats is not None:
            quats = quats[vis_mask]

        n = means.shape[0]
        if n == 0:
            logger.warning("update_gaussians: no valid Gaussians to display")
            return

        # --- Deterministic subsampling (stride, not random -> no flicker) ---
        # Viser's splat renderer is fragile - keep count very conservative (5k max)
        max_pts = 5_000
        if n > max_pts:
            stride = max(1, n // max_pts)
            idx = np.arange(0, n, stride)[:max_pts]
            means, colors, opacities = means[idx], colors[idx], opacities[idx]
            if scales is not None:
                scales = scales[idx]
            if quats is not None:
                quats = quats[idx]
            n = len(idx)
            if not hasattr(self, '_subsample_warned'):
                logger.info(f"Subsampling {np.sum(vis_mask)} -> {max_pts} Gaussians for viser stability")
                self._subsample_warned = True

        # Remove old visualization before adding new one
        # Small delay helps viser process the removal before we add new splats
        try:
            self.server.scene.remove(name)
            import time
            time.sleep(0.01)  # 10ms delay to let viser process removal
        except Exception:
            pass

        try:
            # Use simple point cloud if requested or if scales/quats missing
            if use_simple_points or scales is None or quats is None:
                self.server.scene.add_point_cloud(
                    name=name,
                    points=means.astype(np.float32),
                    colors=colors.astype(np.float32),
                    point_size=0.005,
                )
                return
            
            # Try to render as Gaussian splats
            # Normalize quaternions to ensure unit length (required for rotation matrix)
            quat_norms = np.linalg.norm(quats, axis=-1, keepdims=True)
            quats_normalized = quats / np.clip(quat_norms, 1e-8, None)
            
            # Quaternions should already be normalized from training code, but check anyway
            max_norm_err = np.abs(quat_norms - 1.0).max()
            if max_norm_err > 0.5:  # Very loose check - just catch catastrophic failures
                logger.warning(
                    f"Quaternion catastrophically far from unit length (max_err={max_norm_err:.4f}), "
                    "falling back to point cloud"
                )
                raise ValueError("Invalid quaternions")
            
            # Keep scale range VERY conservative for viser stability
            # Viser's Gaussian renderer is more fragile than gsplat
            VIZ_MIN_SCALE = 0.0005
            VIZ_MAX_SCALE = 2.0  # Very strict - viser can't handle large splats well
            scales_clamped = np.clip(scales, VIZ_MIN_SCALE, VIZ_MAX_SCALE)
            
            # Log scale statistics periodically
            if not hasattr(self, '_update_count'):
                self._update_count = 0
            self._update_count += 1
            
            if self._update_count == 1 or self._update_count % 50 == 0:
                logger.info(
                    f"Viser Gaussians: n={n}, "
                    f"scale=[{scales.min():.4f},{scales.max():.4f}] -> clamped to [{VIZ_MIN_SCALE},{VIZ_MAX_SCALE}], "
                    f"opacity=[{opacities.min():.3f},{opacities.max():.3f}]"
                )
            
            covars = self._build_covariances(quats_normalized, scales_clamped)
            
            # Validate covariances - viser is sensitive to bad values
            if not np.isfinite(covars).all():
                logger.warning("Non-finite covariances detected, falling back to point cloud")
                raise ValueError("Invalid covariances")
            
            # Check for degenerate covariances (determinant too small or too large)
            dets = np.linalg.det(covars)
            if not np.all(np.isfinite(dets)) or np.any(dets <= 0):
                logger.warning(f"Degenerate covariances detected (det range [{dets.min():.2e}, {dets.max():.2e}]), "
                               "falling back to point cloud")
                raise ValueError("Degenerate covariances")
            
            self._gaussian_handle = self.server.scene.add_gaussian_splats(
                name=name,
                centers=means.astype(np.float32),
                covariances=covars.astype(np.float32),
                rgbs=colors.astype(np.float32),
                opacities=opacities.astype(np.float32).reshape(-1, 1),
            )
            if self._update_count <= 5 or self._update_count % 20 == 0:
                logger.info(
                    f"✓ Update #{self._update_count}: {n} Gaussian splats added to viser scene (name={name})"
                )
        except Exception as e:
            # Fallback to point cloud if splats fail
            logger.error(f"Gaussian splats failed on update #{getattr(self, '_update_count', 0)} ({type(e).__name__}: {e}), "
                        "using point cloud fallback", exc_info=True)
            try:
                # Name was already removed earlier, just add point cloud
                self.server.scene.add_point_cloud(
                    name=name,
                    points=means.astype(np.float32),
                    colors=colors.astype(np.float32),
                    point_size=0.005,
                )
                logger.info(f"✓ Fallback successful: {n} points added as point cloud")
            except Exception as e2:
                logger.error(f"Point cloud fallback also failed: {type(e2).__name__}: {e2}")

    @staticmethod
    def _build_covariances(quats: np.ndarray, scales: np.ndarray) -> np.ndarray:
        """Compute [N, 3, 3] covariance matrices from quaternions and scales.

        Args:
            quats: [N, 4] normalized wxyz quaternions (unit quaternions)
            scales: [N, 3] scale values in linear space (not log-scale)

        Returns:
            covars: [N, 3, 3] covariance matrices: R @ diag(s²) @ R^T
        """
        w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]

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

        RS = R * scales[:, np.newaxis, :]  # [N, 3, 3]
        covars = np.matmul(RS, RS.transpose(0, 2, 1))  # [N, 3, 3]
        return covars

    def clear_gaussians(self, name: str = "training/gaussians") -> None:
        """Remove the training Gaussian point cloud."""
        if not self.has_viser or self.server is None:
            return
        try:
            self.server.scene.remove(name)
        except Exception:
            pass

    # ==================================================================
    # GUI — control panel  (nerfstudio: ControlPanel)
    # ==================================================================

    def add_control_panel(self) -> None:
        """Add nerfstudio-inspired control panel.

        Includes: stats markdown, pause/resume, max-resolution slider,
        visibility toggles, and a reset-camera button.
        """
        if not self.has_viser or self.server is None:
            return

        import viser

        # --- Stats markdown at the top ---
        self._gui_handles["stats_md"] = self.server.gui.add_markdown(
            self._make_stats_md()
        )

        # --- Pause / Resume buttons ---
        self._gui_handles["pause_btn"] = self.server.gui.add_button(
            label="Pause Training",
            disabled=False,
            icon=viser.Icon.PLAYER_PAUSE_FILLED,
        )
        self._gui_handles["resume_btn"] = self.server.gui.add_button(
            label="Resume Training",
            disabled=False,
            icon=viser.Icon.PLAYER_PLAY_FILLED,
        )
        self._gui_handles["resume_btn"].visible = False

        @self._gui_handles["pause_btn"].on_click
        def _(_):
            self._train_state = "paused"
            self._gui_handles["pause_btn"].visible = False
            self._gui_handles["resume_btn"].visible = True
            if "stats_md" in self._gui_handles:
                self._gui_handles["stats_md"].content = self._make_stats_md()

        @self._gui_handles["resume_btn"].on_click
        def _(_):
            self._train_state = "training"
            self._gui_handles["pause_btn"].visible = True
            self._gui_handles["resume_btn"].visible = False
            if "stats_md" in self._gui_handles:
                self._gui_handles["stats_md"].content = self._make_stats_md()

        # --- Render options ---
        with self.server.gui.add_folder("Render Options"):
            self._gui_handles["max_res"] = self.server.gui.add_slider(
                "Max Resolution",
                min=64,
                max=2048,
                step=64,
                initial_value=self._max_res,
            )

            @self._gui_handles["max_res"].on_update
            def _(_):
                self._max_res = int(self._gui_handles["max_res"].value)
                self.trigger_rerender()

        # --- Visibility toggles ---
        with self.server.gui.add_folder("Visibility"):
            self._gui_handles["show_points"] = self.server.gui.add_checkbox(
                "COLMAP Points", initial_value=True,
            )
            self._gui_handles["show_cameras"] = self.server.gui.add_checkbox(
                "Training Cameras", initial_value=True,
            )

            @self._gui_handles["show_points"].on_update
            def _(_):
                if self._pointcloud_handle is not None:
                    try:
                        self._pointcloud_handle.visible = (
                            self._gui_handles["show_points"].value
                        )
                    except Exception:
                        pass

            @self._gui_handles["show_cameras"].on_update
            def _(_):
                vis = self._gui_handles["show_cameras"].value
                for h in self._camera_handles.values():
                    try:
                        h.visible = vis
                    except Exception:
                        pass

        # --- Reset camera button ---
        self._gui_handles["reset_cam"] = self.server.gui.add_button(
            label="Reset Camera",
            icon=viser.Icon.HOME,
        )

        @self._gui_handles["reset_cam"].on_click
        def _(_):
            if hasattr(self, "_initial_viewer_pos"):
                try:
                    for _, client in self.server.get_clients().items():
                        client.camera.position = self._initial_viewer_pos
                        client.camera.look_at = self._initial_look_at
                        client.camera.up_direction = self._initial_up
                except Exception:
                    pass

        logger.info("[OK] Control panel added (pause, resolution, visibility)")

    def _make_stats_md(self) -> str:
        """Build the stats markdown string for the GUI panel."""
        parts = [f"**Step**: {self.step}"]
        if "loss" in self._stats:
            parts.append(f"**Loss**: {self._stats['loss']:.5f}")
        if "num_gaussians" in self._stats:
            parts.append(f"**Gaussians**: {self._stats['num_gaussians']:,}")
        if self._last_render_res:
            parts.append(f"**Render**: {self._last_render_res}")
        if self._train_state == "paused":
            parts.append("\u23f8 **Paused**")
        return "  \n".join(parts)

    # Backward-compat alias
    def add_gui_controls(self) -> None:
        """Alias for :meth:`add_control_panel`."""
        self.add_control_panel()

    # ==================================================================
    # Legacy helpers
    # ==================================================================

    def add_camera_frustum(
        self,
        extrinsic: torch.Tensor,
        intrinsic: torch.Tensor,
        image_size: tuple = (256, 448),
        scale: float = 0.1,
        name: str = "camera",
    ) -> None:
        """Add a single camera frustum (thin wrapper for backward compat)."""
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
