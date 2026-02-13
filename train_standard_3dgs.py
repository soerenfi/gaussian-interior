#!/usr/bin/env python3
"""
Standard 3D Gaussian Splatting training — no encoder/decoder.

Verifies that COLMAP calibration + gsplat rendering work correctly
by directly optimizing Gaussian parameters from COLMAP sparse points.

Usage:
    # Via batch file (recommended — uses the correct .venv):
    cmd /c run_standard_3dgs.bat

    # Or manually:
    .venv\\Scripts\\python.exe train_standard_3dgs.py --epochs 300
"""

import os
import sys
import json
import math
import logging
from pathlib import Path
from datetime import datetime
from typing import Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from PIL import Image

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
Path("logs").mkdir(exist_ok=True)
log_file = Path("logs") / "standard_3dgs.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler(log_file, mode="w"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SSIM (same as train_with_viz.py)
# ---------------------------------------------------------------------------
def ssim_loss(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """1 - SSIM between two [1, H, W, 3] images."""
    if img1.dim() == 3:
        img1 = img1.unsqueeze(0)
        img2 = img2.unsqueeze(0)
    img1 = img1.clamp(0, 1)
    img2 = img2.clamp(0, 1)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    p = window_size // 2
    i1 = img1.permute(0, 3, 1, 2)
    i2 = img2.permute(0, 3, 1, 2)
    m1 = F.avg_pool2d(i1, window_size, stride=1, padding=p)
    m2 = F.avg_pool2d(i2, window_size, stride=1, padding=p)
    s1 = F.avg_pool2d(i1 ** 2, window_size, stride=1, padding=p) - m1 ** 2
    s2 = F.avg_pool2d(i2 ** 2, window_size, stride=1, padding=p) - m2 ** 2
    cov = F.avg_pool2d(i1 * i2, window_size, stride=1, padding=p) - m1 * m2
    ssim_map = ((2 * m1 * m2 + c1) * (2 * cov + c2)) / (
        (m1 ** 2 + m2 ** 2 + c1) * (s1 + s2 + c2)
    )
    return 1.0 - ssim_map.mean()


# ---------------------------------------------------------------------------
# Data loading helpers (no dependency on data/ package)
# ---------------------------------------------------------------------------
def load_colmap_data(
    cameras_json: str,
    points3d_txt: str,
    frames_dir: str,
    target_size: Tuple[int, int],
) -> dict:
    """Load everything needed from COLMAP results.

    Returns dict with keys:
        intrinsics_K   [V, 3, 3]  (rescaled to target_size)
        extrinsics_w2c [V, 4, 4]
        gt_images      [V, H, W, 3] float32 [0,1]
        points_xyz     [P, 3]
        points_rgb     [P, 3] float32 [0,1]
    """
    import cv2

    with open(cameras_json) as f:
        data = json.load(f)

    # --- Intrinsics (rescaled) ---
    intr = data["intrinsics"][0]
    orig_h, orig_w = intr["height"], intr["width"]
    tgt_h, tgt_w = target_size
    sx = tgt_w / orig_w
    sy = tgt_h / orig_h
    fx, fy = intr["fx"] * sx, intr["fy"] * sy
    cx, cy = intr["cx"] * sx, intr["cy"] * sy
    logger.info(
        f"Intrinsics rescaled {orig_w}x{orig_h} -> {tgt_w}x{tgt_h}: "
        f"fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f}"
    )
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    n_images = len(data["extrinsics"])
    Ks = np.tile(K, (n_images, 1, 1))  # [V, 3, 3]

    # --- Extrinsics (W2C — COLMAP convention) ---
    w2c_mats = np.zeros((n_images, 4, 4), dtype=np.float32)
    image_names = []
    for i, ext in enumerate(data["extrinsics"]):
        w2c_mats[i] = np.array(ext["matrix"], dtype=np.float32)
        image_names.append(ext["image_name"])
    logger.info(f"Loaded {n_images} camera poses (W2C)")

    # Verify extrinsics are W2C: camera position should be at -R^T @ t
    R0 = w2c_mats[0, :3, :3]
    t0 = w2c_mats[0, :3, 3]
    cam0_pos = -R0.T @ t0
    logger.info(f"Camera 0 world position: [{cam0_pos[0]:.2f}, {cam0_pos[1]:.2f}, {cam0_pos[2]:.2f}]")

    # --- GT images ---
    frames_path = Path(frames_dir)
    gt_images = []
    for name in image_names:
        img = cv2.imread(str(frames_path / name))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (tgt_w, tgt_h))
        gt_images.append(img.astype(np.float32) / 255.0)
    gt_images = np.stack(gt_images)  # [V, H, W, 3]
    logger.info(f"Loaded {n_images} GT images at {tgt_w}x{tgt_h}")

    # --- Sparse 3D points ---
    positions, colors = [], []
    with open(points3d_txt) as f:
        for line in f:
            if line.startswith("#") or line.strip() == "":
                continue
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            r, g, b = int(parts[4]), int(parts[5]), int(parts[6])
            positions.append([x, y, z])
            colors.append([r / 255.0, g / 255.0, b / 255.0])
    points_xyz = np.array(positions, dtype=np.float32)
    points_rgb = np.array(colors, dtype=np.float32)
    logger.info(f"Loaded {len(points_xyz)} sparse 3D points")

    return {
        "intrinsics_K": Ks,
        "extrinsics_w2c": w2c_mats,
        "gt_images": gt_images,
        "points_xyz": points_xyz,
        "points_rgb": points_rgb,
    }


# ---------------------------------------------------------------------------
# Gaussian initialization from sparse points
# ---------------------------------------------------------------------------
def init_gaussians(points_xyz: np.ndarray, points_rgb: np.ndarray, device: str):
    """Initialize Gaussian parameters from COLMAP sparse points.

    Returns a dict of optimizable tensors on *device*.
    """
    N = len(points_xyz)

    # Means: directly from COLMAP
    means = torch.tensor(points_xyz, dtype=torch.float32, device=device)

    # Colors: sigmoid-inverse of COLMAP colors (so sigmoid(param) ≈ colmap_color)
    rgb_clamped = np.clip(points_rgb, 1e-4, 1 - 1e-4)
    colors_logit = np.log(rgb_clamped / (1 - rgb_clamped))
    colors = torch.tensor(colors_logit, dtype=torch.float32, device=device)

    # Opacities: start at ~0.5 (logit = 0)
    opacities_logit = torch.full((N,), 0.0, dtype=torch.float32, device=device)

    # Quaternions: identity rotation [w, x, y, z] = [1, 0, 0, 0]
    quats = torch.zeros((N, 4), dtype=torch.float32, device=device)
    quats[:, 0] = 1.0

    # Scales (log-space): set from mean nearest-neighbor distance
    from scipy.spatial import KDTree
    tree = KDTree(points_xyz)
    dists, _ = tree.query(points_xyz, k=4)  # k=4: self + 3 neighbors
    mean_nn_dist = dists[:, 1:].mean(axis=1)  # exclude self
    log_scales = np.log(np.clip(mean_nn_dist * 0.5, 1e-4, 10.0))
    scales = torch.tensor(
        np.stack([log_scales] * 3, axis=-1), dtype=torch.float32, device=device
    )

    # Make everything require grad
    params = {
        "means": means.requires_grad_(True),
        "colors": colors.requires_grad_(True),
        "opacities": opacities_logit.requires_grad_(True),
        "quats": quats.requires_grad_(True),
        "scales": scales.requires_grad_(True),
    }

    logger.info(
        f"Initialized {N} Gaussians | "
        f"mean scale={scales[:, 0].exp().mean():.4f} | "
        f"means bounds: [{means.min():.1f}, {means.max():.1f}]"
    )
    return params


# ---------------------------------------------------------------------------
# Densification & Pruning
# ---------------------------------------------------------------------------
class AdaptiveDensityController:
    """Adaptive Gaussian density control (clone, split, prune)."""

    def __init__(
        self,
        grad_threshold: float = 0.0002,
        min_opacity: float = 0.005,
        max_screen_size: float = 20.0,
        densify_interval: int = 100,
        prune_interval: int = 100,
        densify_start: int = 500,
        densify_stop: int = 15000,
        max_gaussians: int = 200_000,
    ):
        self.grad_threshold = grad_threshold
        self.min_opacity = min_opacity
        self.max_screen_size = max_screen_size
        self.densify_interval = densify_interval
        self.prune_interval = prune_interval
        self.densify_start = densify_start
        self.densify_stop = densify_stop
        self.max_gaussians = max_gaussians

        # Accumulators for mean-position gradients
        self._grad_accum = None
        self._grad_count = None

    def reset_accum(self, n: int, device):
        self._grad_accum = torch.zeros(n, device=device)
        self._grad_count = torch.zeros(n, device=device, dtype=torch.int32)

    def accumulate(self, means: torch.Tensor):
        """Call after backward() — accumulates norm of position grads."""
        if means.grad is None:
            return
        grad_norm = means.grad.detach().norm(dim=-1)  # [N]
        if self._grad_accum is None or self._grad_accum.shape[0] != means.shape[0]:
            self.reset_accum(means.shape[0], means.device)
        self._grad_accum += grad_norm
        self._grad_count += 1

    def should_densify(self, step: int) -> bool:
        return (
            step >= self.densify_start
            and step < self.densify_stop
            and step % self.densify_interval == 0
        )

    def should_prune(self, step: int) -> bool:
        return step >= self.densify_start and step % self.prune_interval == 0

    def densify(self, params: dict) -> dict:
        """Clone under-reconstructed Gaussians (high grad, small scale)."""
        if self._grad_accum is None or self._grad_count is None:
            return params

        avg_grad = self._grad_accum / self._grad_count.clamp(min=1).float()
        N = params["means"].shape[0]
        device = params["means"].device

        # Find candidates: high gradient
        mask = avg_grad > self.grad_threshold  # [N] bool

        # Split large Gaussians vs clone small ones
        scale_magnitude = params["scales"].exp().max(dim=-1).values  # [N]
        median_scale = scale_magnitude.median()

        clone_mask = mask & (scale_magnitude <= median_scale)
        split_mask = mask & (scale_magnitude > median_scale)

        n_clone = clone_mask.sum().item()
        n_split = split_mask.sum().item()
        total_new = n_clone + n_split * 2

        if total_new == 0 or N + total_new > self.max_gaussians:
            self.reset_accum(N, device)
            return params

        new_params = {}
        for key, val in params.items():
            parts = [val.detach()]
            if n_clone > 0:
                parts.append(val[clone_mask].detach())
            if n_split > 0:
                split_vals = val[split_mask].detach()
                # Perturb split copies
                if key == "means":
                    noise = torch.randn_like(split_vals) * split_vals.std(dim=0, keepdim=True) * 0.1
                    parts.append(split_vals + noise)
                    parts.append(split_vals - noise)
                elif key == "scales":
                    parts.append(split_vals - math.log(1.6))  # shrink
                    parts.append(split_vals - math.log(1.6))
                else:
                    parts.append(split_vals.clone())
                    parts.append(split_vals.clone())

            new_params[key] = torch.cat(parts, dim=0).requires_grad_(True)

        logger.info(
            f"  Densify: cloned {n_clone}, split {n_split} -> "
            f"{new_params['means'].shape[0]} total Gaussians"
        )
        self.reset_accum(new_params["means"].shape[0], device)
        return new_params

    def prune(self, params: dict) -> dict:
        """Remove Gaussians with low opacity."""
        opacities = torch.sigmoid(params["opacities"])
        keep = opacities > self.min_opacity
        n_pruned = (~keep).sum().item()
        if n_pruned == 0:
            return params

        new_params = {}
        for key, val in params.items():
            new_params[key] = val[keep].detach().requires_grad_(True)

        logger.info(
            f"  Pruned {n_pruned} low-opacity Gaussians -> "
            f"{new_params['means'].shape[0]} remaining"
        )
        self.reset_accum(new_params["means"].shape[0], params["means"].device)
        return new_params


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------
def save_comparison(
    gt: np.ndarray, rendered: np.ndarray, epoch: int, view: int, outdir: str
):
    """Save side-by-side GT | Rendered comparison."""
    Path(outdir).mkdir(parents=True, exist_ok=True)
    gt_u8 = (np.clip(gt, 0, 1) * 255).astype(np.uint8)
    rd_u8 = (np.clip(rendered, 0, 1) * 255).astype(np.uint8)
    sep = np.full((gt_u8.shape[0], 2, 3), 255, dtype=np.uint8)
    combined = np.concatenate([gt_u8, sep, rd_u8], axis=1)
    fp = Path(outdir) / f"epoch_{epoch:04d}_view_{view:02d}.png"
    Image.fromarray(combined).save(fp)


# ---------------------------------------------------------------------------
# Main training
# ---------------------------------------------------------------------------
def main():
    import argparse

    parser = argparse.ArgumentParser(description="Standard 3DGS training (no encoder)")
    parser.add_argument("--cameras-json", default="colmap_results/cameras.json")
    parser.add_argument("--points3d", default="colmap_results/text/points3D.txt")
    parser.add_argument("--frames-dir", default="colmap_results/frames")
    parser.add_argument("--target-h", type=int, default=256)
    parser.add_argument("--target-w", type=int, default=448)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr-means", type=float, default=1.6e-4)
    parser.add_argument("--lr-colors", type=float, default=2.5e-3)
    parser.add_argument("--lr-opacities", type=float, default=5e-2)
    parser.add_argument("--lr-scales", type=float, default=5e-3)
    parser.add_argument("--lr-quats", type=float, default=1e-3)
    parser.add_argument("--lambda-ssim", type=float, default=0.2)
    parser.add_argument("--densify-from", type=int, default=500)
    parser.add_argument("--densify-until", type=int, default=15000)
    parser.add_argument("--densify-every", type=int, default=100)
    parser.add_argument("--log-interval", type=int, default=100)  # Increased to reduce viser update frequency
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--outdir", default="outputs/standard_3dgs")
    parser.add_argument("--viser-port", type=int, default=8080)
    parser.add_argument("--viser-simple-points", action="store_true",
                      help="Use simple point cloud instead of Gaussian splats in viser "
                           "(faster but less accurate). Default: use splats with heavy restrictions")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")
    if device == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name()}")
        logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # --- Verify gsplat ---
    from gsplat import rasterization
    try:
        from gsplat.cuda._backend import _C  # noqa: F401
        logger.info("[OK] gsplat CUDA backend loaded")
    except ImportError:
        logger.warning("gsplat CUDA backend not pre-compiled — will JIT")

    target_size = (args.target_h, args.target_w)

    # --- Load data ---
    colmap = load_colmap_data(
        args.cameras_json, args.points3d, args.frames_dir, target_size
    )

    Ks = torch.tensor(colmap["intrinsics_K"], dtype=torch.float32, device=device)
    viewmats = torch.tensor(colmap["extrinsics_w2c"], dtype=torch.float32, device=device)
    gt_images = torch.tensor(colmap["gt_images"], dtype=torch.float32, device=device)
    n_views = gt_images.shape[0]
    logger.info(f"Training views: {n_views}, resolution: {target_size[1]}x{target_size[0]}")

    # Verify intrinsics are rescaled
    assert Ks[0, 0, 2] < target_size[1], (
        f"cx={Ks[0,0,2]:.1f} >= width={target_size[1]} — intrinsics NOT rescaled!"
    )
    logger.info(f"Intrinsics K[0]:\n{Ks[0]}")

    # --- Viser viewer (nerfstudio-inspired interactive viewer) ---
    import threading
    from visualization.viser_viewer import ViserViewer
    import viser

    viewer_server = viser.ViserServer(port=args.viser_port)
    viewer_server.gui.configure_theme(
        dark_mode=True,
        control_layout="collapsible",
        brand_color=(255, 211, 105),
    )
    logger.info(f"Viser viewer: http://localhost:{args.viser_port}")

    viewer = ViserViewer(viewer_server)
    viewer.add_control_panel()

    # COLMAP sparse points
    viewer.add_colmap_pointcloud(colmap["points_xyz"], colmap["points_rgb"])

    # Camera frustums with training-image thumbnails + click-to-snap
    viewer.add_colmap_cameras(
        extrinsics=colmap["extrinsics_w2c"],
        intrinsics=colmap["intrinsics_K"],
        image_size=target_size,
        images=colmap["gt_images"],   # thumbnails on frustums
        scale=0.3,
    )
    viewer.set_initial_camera_pose(colmap["extrinsics_w2c"])

    # Set viser camera FOV to match COLMAP intrinsics (prevents focal length mismatch)
    # Calculate vertical FOV from intrinsics: fov = 2 * atan(h / (2 * fy))
    fy = Ks[0, 1, 1].item()  # focal length in pixels
    fov_rad = 2.0 * np.arctan(target_size[0] / (2.0 * fy))
    fov_deg = np.degrees(fov_rad)
    logger.info(
        f"Setting viser camera FOV to {fov_deg:.1f}° (fy={fy:.1f} for {target_size[0]}px height)"
    )
    # Apply to all connected clients
    for _, client in viewer_server.get_clients().items():
        client.camera.fov = fov_rad
    # And for future clients
    @viewer_server.on_client_connect
    def _(client):
        client.camera.fov = fov_rad

    # --- Initialize Gaussians from COLMAP sparse points ---
    params = init_gaussians(colmap["points_xyz"], colmap["points_rgb"], device)

    # Real-time rendering from the viewer camera (nerfstudio-style)
    train_lock = threading.Lock()
    
    # Store reference COLMAP intrinsics for proper scaling
    ref_K = colmap["intrinsics_K"][0]  # [3, 3]
    ref_width, ref_height = target_size[1], target_size[0]
    ref_fx, ref_fy = ref_K[0, 0], ref_K[1, 1]
    ref_cx, ref_cy = ref_K[0, 2], ref_K[1, 2]

    def render_from_viewer(w2c_np, K_viser, width, height):
        """Render callback — called from background thread by ViserViewer.
        
        Note: K_viser from viser is FOV-based and unreliable when zooming.
        We override it with properly-scaled COLMAP intrinsics.
        """
        try:
            # Scale COLMAP intrinsics to current render resolution
            # This ensures focal length scales correctly with resolution
            scale_x = width / ref_width
            scale_y = height / ref_height
            
            fx = ref_fx * scale_x
            fy = ref_fy * scale_y
            cx = ref_cx * scale_x
            cy = ref_cy * scale_y
            
            K_scaled = np.array(
                [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32
            )
            
            viewmat = torch.tensor(w2c_np, dtype=torch.float32, device=device).unsqueeze(0)
            K_t = torch.tensor(K_scaled, dtype=torch.float32, device=device).unsqueeze(0)
            
            # Log camera info on first render
            if not hasattr(render_from_viewer, '_first_render_logged'):
                logger.info(
                    f"First viewer render: {width}x{height} | "
                    f"camera pos={(-w2c_np[:3,:3].T @ w2c_np[:3,3])}, "
                    f"focal=[{fx:.1f}, {fy:.1f}] (scaled from ref [{ref_fx:.1f}, {ref_fy:.1f}])"
                )
                render_from_viewer._first_render_logged = True
            
            with torch.no_grad():
                rendered, _, _ = rasterization(
                    means=params["means"],
                    quats=F.normalize(params["quats"], dim=-1),
                    scales=params["scales"].exp(),
                    opacities=torch.sigmoid(params["opacities"]),
                    colors=torch.sigmoid(params["colors"]),
                    viewmats=viewmat,
                    Ks=K_t,
                    width=width,
                    height=height,
                )
            img = rendered[0].clamp(0, 1).cpu().numpy()
            return (img * 255).astype(np.uint8)
        except Exception as e:
            logger.warning(f"Render callback error: {e}")
            return None

    # Render actual Gaussians instead of background render to avoid distortions
    # viewer.set_render_callback(render_from_viewer, train_lock)
    logger.info(f"[OK] Viser ready with {n_views} frustums + Gaussian splat rendering")

    # --- Optimizer (separate LR per parameter group) ---
    opt = Adam(
        [
            {"params": [params["means"]], "lr": args.lr_means, "name": "means"},
            {"params": [params["colors"]], "lr": args.lr_colors, "name": "colors"},
            {"params": [params["opacities"]], "lr": args.lr_opacities, "name": "opacities"},
            {"params": [params["scales"]], "lr": args.lr_scales, "name": "scales"},
            {"params": [params["quats"]], "lr": args.lr_quats, "name": "quats"},
        ],
        lr=0.0,  # default (overridden per group)
    )

    # --- Density controller ---
    density_ctrl = AdaptiveDensityController(
        densify_start=args.densify_from,
        densify_stop=args.densify_until,
        densify_interval=args.densify_every,
        prune_interval=args.densify_every,
    )

    # --- Training loop ---
    logger.info(f"\nStarting training for {args.epochs} steps ...")
    best_loss = float("inf")
    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    for step in range(1, args.epochs + 1):
        # Pause support (nerfstudio-style)
        while viewer.is_training_paused:
            import time as _t; _t.sleep(0.1)

        # Pick a random view (standard 3DGS trains one view per step)
        view_idx = torch.randint(0, n_views, (1,)).item()

        with train_lock:
            # Prepare Gaussian params for gsplat
            activated_opacities = torch.sigmoid(params["opacities"])
            activated_colors = torch.sigmoid(params["colors"])
            activated_scales = params["scales"].exp()

            # Normalize quaternions
            quats_norm = F.normalize(params["quats"], dim=-1)

            # Render
            rendered, alphas, _meta = rasterization(
                means=params["means"],
                quats=quats_norm,
                scales=activated_scales,
                opacities=activated_opacities,
                colors=activated_colors,
                viewmats=viewmats[view_idx : view_idx + 1],
                Ks=Ks[view_idx : view_idx + 1],
                width=target_size[1],
                height=target_size[0],
            )

            gt = gt_images[view_idx : view_idx + 1]

            # Loss
            l1 = F.l1_loss(rendered, gt)
            ss = ssim_loss(rendered[0], gt[0])
            loss = (1.0 - args.lambda_ssim) * l1 + args.lambda_ssim * ss

            # Backward
            opt.zero_grad()
            loss.backward()

            # Accumulate gradients for densification
            density_ctrl.accumulate(params["means"])

            # Gradient clipping on means
            if params["means"].grad is not None:
                torch.nn.utils.clip_grad_norm_([params["means"]], max_norm=1.0)

            opt.step()

        # Track best
        loss_val = loss.item()
        if loss_val < best_loss:
            best_loss = loss_val

        # --- Densify / Prune ---
        if density_ctrl.should_densify(step):
            params = density_ctrl.densify(params)
            # Rebuild optimizer with new params
            opt = Adam(
                [
                    {"params": [params["means"]], "lr": args.lr_means, "name": "means"},
                    {"params": [params["colors"]], "lr": args.lr_colors, "name": "colors"},
                    {"params": [params["opacities"]], "lr": args.lr_opacities, "name": "opacities"},
                    {"params": [params["scales"]], "lr": args.lr_scales, "name": "scales"},
                    {"params": [params["quats"]], "lr": args.lr_quats, "name": "quats"},
                ],
                lr=0.0,
            )

        if density_ctrl.should_prune(step):
            params = density_ctrl.prune(params)
            opt = Adam(
                [
                    {"params": [params["means"]], "lr": args.lr_means, "name": "means"},
                    {"params": [params["colors"]], "lr": args.lr_colors, "name": "colors"},
                    {"params": [params["opacities"]], "lr": args.lr_opacities, "name": "opacities"},
                    {"params": [params["scales"]], "lr": args.lr_scales, "name": "scales"},
                    {"params": [params["quats"]], "lr": args.lr_quats, "name": "quats"},
                ],
                lr=0.0,
            )

        # --- Logging + viewer stats ---
        if step % args.log_interval == 0 or step == 1:
            with torch.no_grad():
                opacity_mean = torch.sigmoid(params["opacities"]).mean().item()
                scale_mean = params["scales"].exp().mean().item()
            logger.info(
                f"Step {step:5d}/{args.epochs} | loss={loss_val:.6f} (L1={l1.item():.4f} "
                f"SSIM={ss.item():.4f}) | N={params['means'].shape[0]:,} | "
                f"opacity_mean={opacity_mean:.3f} scale_mean={scale_mean:.4f}"
            )
            # Push stats to viewer and update Gaussians
            viewer.update_step(
                step,
                loss=loss_val,
                num_gaussians=params["means"].shape[0],
            )
            # Update Gaussians in viser (heavily restricted splat count for stability)
            if step <= 500 or step % 200 == 0:  # Log when we're updating viser
                logger.info(f"Updating viser visualization at step {step}...")
            viewer.update_gaussians(
                means=params["means"],
                colors=torch.sigmoid(params["colors"]),
                opacities=torch.sigmoid(params["opacities"]),
                scales=params["scales"].exp(),
                quats=F.normalize(params["quats"], dim=-1),  # MUST normalize - params are learned and drift from unit length
                use_simple_points=args.viser_simple_points,
            )

        # --- Save comparisons ---
        if step % args.save_interval == 0 or step == 1:
            with torch.no_grad(), train_lock:
                logger.info(f"Rendering all {n_views} views for step {step}...")
                for vi in range(n_views):
                    rd, _, _ = rasterization(
                        means=params["means"],
                        quats=F.normalize(params["quats"], dim=-1),
                        scales=params["scales"].exp(),
                        opacities=torch.sigmoid(params["opacities"]),
                        colors=torch.sigmoid(params["colors"]),
                        viewmats=viewmats[vi : vi + 1],
                        Ks=Ks[vi : vi + 1],
                        width=target_size[1],
                        height=target_size[0],
                    )
                    save_comparison(
                        gt_images[vi].cpu().numpy(),
                        rd[0].cpu().numpy(),
                        step, vi,
                        args.outdir,
                    )
                logger.info(f"Saved comparison images for all {n_views} views")

        # --- Checkpoint ---
        if step % 500 == 0:
            ckpt = {k: v.detach().cpu() for k, v in params.items()}
            ckpt["step"] = step
            ckpt["loss"] = loss_val
            torch.save(ckpt, Path(args.outdir) / f"ckpt_step{step:05d}.pt")

    # --- Final ---
    logger.info(f"\n[DONE] Training complete. Best loss: {best_loss:.6f}")
    logger.info(f"Final Gaussians: {params['means'].shape[0]:,}")
    logger.info(f"Outputs saved to: {args.outdir}")

    # Final render of all views
    logger.info("Rendering final views ...")
    with torch.no_grad():
        for vi in range(n_views):
            rd, _, _ = rasterization(
                means=params["means"],
                quats=F.normalize(params["quats"], dim=-1),
                scales=params["scales"].exp(),
                opacities=torch.sigmoid(params["opacities"]),
                colors=torch.sigmoid(params["colors"]),
                viewmats=viewmats[vi : vi + 1],
                Ks=Ks[vi : vi + 1],
                width=target_size[1],
                height=target_size[0],
            )
            save_comparison(
                gt_images[vi].cpu().numpy(),
                rd[0].cpu().numpy(),
                args.epochs, vi,
                args.outdir + "/final",
            )

    # Save final checkpoint
    ckpt = {k: v.detach().cpu() for k, v in params.items()}
    ckpt["step"] = args.epochs
    ckpt["loss"] = loss_val
    torch.save(ckpt, Path(args.outdir) / "final.pt")
    logger.info("[OK] Final checkpoint saved")

    # Final viewer stats
    viewer.update_step(
        args.epochs,
        loss=loss_val,
        num_gaussians=params["means"].shape[0],
    )

    # Keep Viser alive
    if viewer_server:
        try:
            import time
            logger.info("Viser viewer still running. Ctrl+C to exit.")
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
