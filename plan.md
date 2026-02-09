# Gaussian Splat World Model — Implementation Plan

## Project Overview

Build a feed-forward encoder-decoder system that takes multi-camera driving video, encodes it into latent representations, decodes to 3D Gaussian splat parameters, and renders via a differentiable Gaussian splatting renderer. Training is self-supervised: the loss is photometric error between rendered and original images across all cameras.

### Architecture Summary

```
Per-camera input images
    ├─ Stream 1: DINOv2-base (frozen) → geometry features [B, V, H/14, W/14, 768]
    ├─ Stream 2: Cosmos-CI8x8 encoder (frozen) → appearance latents [B, V, 16, H/8, W/8]
    └─ Cross-view fusion (trainable) → fused features per camera
            │
            ▼
    Splat Decoder (trainable) → per-pixel Gaussian params per camera
            │
            ▼
    gsplat differentiable renderer (known rig intrinsics + extrinsics)
            │
            ▼
    Rendered images ──loss──► Ground truth images
```

### Key Design Decisions

- **Two-stream encoding**: DINOv2 for 3D-aware geometry features, Cosmos for appearance/texture features. Both frozen.
- **Ego-centric splats**: Each timestep predicts splats in the ego vehicle's coordinate frame. No world-space accumulation yet.
- **Known rig calibration**: Intrinsics and inter-camera extrinsics are known constants from calibration. No egomotion needed for phase 1.
- **Per-pixel Gaussian prediction**: Each pixel in each camera predicts one Gaussian (position, rotation, scale, opacity, color). Fixed splat budget = num_cameras × H × W.
- **Cross-frame validation (phase 2)**: A pose head predicts inter-frame relative egomotion. Splats from frame t are rendered into frame t+1's cameras for cross-temporal supervision.

---

## Component Inventory & Licenses

| Component | Source | License | Role |
|-----------|--------|---------|------|
| DINOv2-base | `facebookresearch/dinov2` | Apache 2.0 | Geometry encoder backbone |
| Cosmos-CI8x8 | `nvidia/Cosmos-0.1-Tokenizer-CI8x8` | Apache 2.0 (0.1) or NVIDIA Open Model (1.0) | Appearance encoder backbone |
| gsplat | `nerfstudio-project/gsplat` | Apache 2.0 | Differentiable Gaussian rasterizer |
| DrivingForward | `fangzhou2000/DrivingForward` | MIT | Reference architecture for driving-scene splat decoder |
| nuScenes | `nuScenes v1.0` | CC BY-NC-SA 4.0 (non-commercial) | Training/eval dataset |
| NVIDIA PhysicalAI-AV | `nvidia/PhysicalAI-Autonomous-Vehicles` | NVIDIA AV Dataset License (commercial OK for AV) | Scale-up dataset (later) |

---

## Step 0 — Environment & Dependencies

### Goal
Set up a reproducible Python environment with all required packages on a single 48GB GPU.

### Tasks

```bash
# Create conda environment
conda create -n gsplat-world python=3.10
conda activate gsplat-world

# PyTorch (CUDA 12.1)
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121

# gsplat — differentiable Gaussian rasterizer
pip install gsplat

# DINOv2
pip install timm

# Cosmos tokenizer
pip install cosmos-tokenizer
# OR clone: git clone https://github.com/NVIDIA/Cosmos-Tokenizer.git

# nuScenes devkit
pip install nuscenes-devkit

# Utilities
pip install einops tensorboard wandb lpips opencv-python-headless

# Visualization — browser-based 3D Gaussian splat viewer
pip install viser plyfile
```

### Validation Checklist
- [ ] `torch.cuda.is_available()` returns True
- [ ] `torch.cuda.get_device_properties(0).total_memory` ≥ 48GB
- [ ] `import gsplat` works, run the gsplat hello-world rasterization example
- [ ] DINOv2 forward pass: `torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')` runs on a dummy 448×448 image
- [ ] Cosmos encoder forward pass: load `Cosmos-0.1-Tokenizer-CI8x8`, encode a dummy 512×512 image, verify output shape `[1, 16, 64, 64]`
- [ ] Viser server starts: `viser.ViserServer(port=8080)` launches, browser connects at `http://localhost:8080`

### Known Issue — gsplat Camera Model
**BLOCKING DEPENDENCY**: We need gsplat to support:
1. Arbitrary extrinsic matrices (camera-to-world SE(3) transforms) for each camera in the rig
2. Either f-theta distortion (for NVIDIA PhysicalAI-AV) or standard pinhole + radial distortion (for nuScenes)

If gsplat does not natively support the required projection model:
- Option A: Undistort images to pinhole as a preprocessing step (loses FOV at edges, especially for 120° cameras)
- Option B: Implement a custom CUDA projection kernel wrapping gsplat
- Option C: Use a different differentiable renderer (e.g., diff-gaussian-rasterization from original 3DGS, or implement our own)

**This is currently being investigated. Resolution of this step gates everything else.**

---

## Step 1 — Data Pipeline (nuScenes)

### Goal
Build a PyTorch Dataset that yields synchronized multi-camera frames with calibration data for a given timestep.

### Input
nuScenes mini split (10 scenes) for development, full trainval (700 scenes) for training.

### Output per sample

```python
{
    "images": Tensor[V, 3, H, W],           # V=6 cameras, resized to target resolution
    "intrinsics": Tensor[V, 3, 3],           # 3x3 intrinsic matrices per camera
    "extrinsics": Tensor[V, 4, 4],           # 4x4 camera-to-ego SE(3) transforms
    "distortion": Tensor[V, D],              # distortion coefficients (if not pre-undistorting)
    "ego_pose": Tensor[4, 4],                # ego-to-world (only needed for phase 2)
    "timestamp": int,                        # for temporal ordering
    "scene_token": str,                      # for grouping
}
```

### Tasks

1. **Understand nuScenes camera layout**: 6 cameras — `CAM_FRONT`, `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`, `CAM_BACK`, `CAM_BACK_LEFT`, `CAM_BACK_RIGHT`. Each has intrinsic calibration and an extrinsic transform (camera → ego vehicle).

2. **Load calibration**: Use `nuscenes-devkit` to extract per-camera intrinsics (3×3 matrix) and extrinsics (4×4 camera-to-ego transform). These are constant per scene (fixed rig).

3. **Image loading and resizing**: Load images, resize to working resolution (start with 224×400 or 256×448 to maintain roughly 16:9 aspect). Record the resize transform so intrinsics can be adjusted.

4. **Adjust intrinsics for resize**: Scale fx, fy, cx, cy proportionally to the resize factor.

5. **Optional undistortion**: nuScenes cameras have minimal distortion. For the prototype, skip undistortion and assume pinhole. Revisit if quality is poor.

6. **Temporal indexing**: Build an index mapping `(scene, timestep)` → list of 6 camera sample_data tokens. This enables sequential access for phase 2.

### Validation Checklist
- [ ] Load one sample, visualize all 6 camera images in a grid
- [ ] Print intrinsic matrices — verify focal lengths are reasonable (typically 800-1200 pixels at original resolution)
- [ ] Print extrinsic matrices — verify translations are in the range of a few meters (rig dimensions)
- [ ] Verify that extrinsics form a plausible 360° rig layout (plot camera positions and orientations in BEV)
- [ ] Confirm dataset yields consistent shapes for all samples

### Reference
DrivingForward's `nuscenes_dataset.py` handles most of this. Study it, adapt as needed.

---

## Step 2 — Frozen Encoders

### Goal
Implement the two-stream feature extraction with frozen pretrained encoders.

### Architecture

```
Image [3, H, W]
    │
    ├──► DINOv2-base (frozen, ViT-B/14)
    │       Input:  [B*V, 3, 224, 224] (or 448×448 with interpolated pos embed)
    │       Output: [B*V, H/14, W/14, 768]  (patch tokens)
    │
    └──► Cosmos-CI8x8 encoder (frozen)
            Input:  [B*V, 3, H, W] (must be multiple of 8)
            Output: [B*V, 16, H/8, W/8]
```

### Tasks

1. **DINOv2 integration**:
   - Load `dinov2_vitb14` from torch hub
   - Freeze all parameters
   - Extract patch tokens (not CLS token) — shape `[B*V, num_patches, 768]`
   - Reshape to spatial grid `[B*V, H/14, W/14, 768]`
   - If input resolution ≠ 224, interpolate positional embeddings (DINOv2 supports this)

2. **Cosmos encoder integration**:
   - Load `Cosmos-0.1-Tokenizer-CI8x8` encoder
   - Freeze all parameters
   - Forward pass: image → continuous latent `[B*V, 16, H/8, W/8]`
   - Note: Cosmos expects `bfloat16`, handle dtype conversion

3. **Feature alignment**:
   - DINOv2 features are at stride 14, Cosmos at stride 8. These need to be brought to a common spatial resolution.
   - Interpolate DINOv2 features to match Cosmos spatial dims (or vice versa)
   - Concatenate along channel dim: `[B*V, 768+16, H', W']` = `[B*V, 784, H', W']`

4. **Memory profiling**:
   - Measure VRAM for forward pass through both encoders with V=6 cameras at target resolution
   - Use `torch.no_grad()` and `torch.cuda.amp.autocast()` to minimize memory
   - Target: both encoders should use < 12GB total for a batch of 6 images

### Validation Checklist
- [ ] Both encoders run without errors on a batch of 6 camera images
- [ ] Output shapes are as expected
- [ ] Features are on the same spatial grid after alignment
- [ ] VRAM usage is within budget (< 12GB for both encoders combined)
- [ ] Gradients are NOT flowing through either encoder (`requires_grad` is False for all encoder params)

---

## Step 3 — Cross-View Fusion Module

### Goal
Build a trainable module that takes per-camera features and enables information exchange between viewpoints, producing 3D-aware fused features.

### Architecture

```
Per-camera features [B, V, C, H', W']
    │
    ├──► Flatten spatial dims: [B, V, C, N]  where N = H' * W'
    │
    ├──► Self-attention within each view (spatial context)
    │
    ├──► Cross-attention across views (multi-view reasoning)
    │       Each view's tokens attend to all other views' tokens
    │       Optionally: inject relative camera pose as positional encoding
    │
    └──► Output: [B, V, C_fused, H', W']
```

### Tasks

1. **Design the fusion transformer**:
   - Input: concatenated DINOv2 + Cosmos features per camera `[B, V, 784, H', W']`
   - Project to a smaller dimension (e.g., 256) to save compute
   - 2-4 transformer layers with:
     - Within-view self-attention (each camera attends to its own spatial tokens)
     - Cross-view attention (each camera's tokens attend to all other cameras' tokens)
   - Output: `[B, V, C_fused, H', W']` where C_fused = 256 or similar

2. **Camera pose encoding**:
   - Encode each camera's extrinsic pose as a positional embedding
   - Add to tokens before cross-view attention so the model knows the spatial relationship between cameras
   - Simple approach: MLP on flattened 4×4 extrinsic matrix → embedding per camera

3. **Efficiency considerations**:
   - Full cross-view attention over all spatial tokens is O(V²·N²) — expensive
   - For prototype: use a small spatial resolution (e.g., 28×50 = 1400 tokens per view, 8400 total) — this is manageable
   - Later: explore windowed attention, deformable attention, or epipolar attention (attend only along epipolar lines between views)

4. **Output head interface**:
   - The fusion module outputs features that the splat decoder will consume
   - Define a clean interface: `fused_features: Tensor[B, V, C_fused, H', W']`

### Validation Checklist
- [ ] Module runs forward + backward on dummy input
- [ ] Output shape is correct
- [ ] Parameter count is reasonable (target: 10-50M trainable params)
- [ ] VRAM usage for fusion forward+backward < 8GB

---

## Step 4 — Gaussian Splat Decoder

### Goal
Build a decoder head that takes fused features and predicts per-pixel 3D Gaussian parameters.

### Per-Pixel Gaussian Parameterization

For each pixel in each camera view, predict:

| Parameter | Dims | Activation | Description |
|-----------|------|------------|-------------|
| depth | 1 | softplus (> 0) | Distance from camera along ray |
| offset_xy | 2 | tanh (bounded) | Sub-pixel offset from ray center |
| rotation | 4 | normalize to unit quaternion | Gaussian orientation |
| scale | 3 | softplus + clamp | Gaussian extent (log-scale prediction) |
| opacity | 1 | sigmoid (0-1) | Transparency |
| color (SH) | 3 or more | none (raw SH coefficients) | Appearance (start with order 0 = RGB) |

**Total: 14 parameters per pixel** (with SH order 0). Start simple, increase SH order later if needed.

### Architecture

```
Fused features [B, V, C_fused, H', W']
    │
    ├──► Upsample to target render resolution (if H' < render_H)
    │       Use learned transposed convolutions or PixelShuffle
    │
    ├──► Conv layers → 14-channel output per pixel
    │
    └──► Activation functions per parameter group
            │
            ▼
    Gaussian params [B, V, H_render, W_render, 14]
```

### Tasks

1. **Depth-to-position conversion**:
   - The decoder predicts depth `d` per pixel
   - Using the camera intrinsics, compute the ray direction `r` for each pixel
   - Gaussian 3D position in camera frame: `p_cam = d * r + offset`
   - Transform to ego frame: `p_ego = extrinsic @ p_cam` (using known rig extrinsics)
   - This is where camera calibration enters the pipeline

2. **Upsampling strategy**:
   - Fused features are at ~1/8 or ~1/14 of input resolution
   - Target: render at input resolution (or half for efficiency)
   - Use a lightweight FPN or progressive upsampling (2-3 stages of ConvTranspose2d + conv refinement)
   - Reference: DrivingForward's Gaussian prediction head

3. **Parameter activations**:
   ```python
   depth = F.softplus(raw_depth) + 0.1          # minimum depth 0.1m
   offset_xy = 0.5 * torch.tanh(raw_offset)      # bounded sub-pixel offset
   rotation = F.normalize(raw_quat, dim=-1)       # unit quaternion
   scale = torch.clamp(F.softplus(raw_scale), min=1e-4, max=1.0)  # reasonable Gaussian size
   opacity = torch.sigmoid(raw_opacity)
   color = raw_sh                                  # SH coefficients (unconstrained)
   ```

4. **Gaussian assembly**:
   - Pack predicted params into the format gsplat expects:
     - `means`: `[N_total, 3]` — all Gaussian centers in ego frame
     - `quats`: `[N_total, 4]` — quaternion rotations
     - `scales`: `[N_total, 3]` — scale in each axis
     - `opacities`: `[N_total]` — opacity values
     - `colors/sh`: `[N_total, K, 3]` — SH coefficients
   - Where `N_total = V * H_render * W_render`

### Validation Checklist
- [ ] Decoder produces correct output shapes from dummy fused features
- [ ] Depth predictions are positive after activation
- [ ] Quaternions are unit-norm after normalization
- [ ] Scales and opacities are in valid ranges
- [ ] 3D positions computed from depth + intrinsics + extrinsics are spatially plausible (visualize point cloud)
- [ ] Total Gaussian count is manageable (e.g., 6 × 112 × 200 = ~134K Gaussians per timestep)

---

## Step 5 — Rendering & Loss

### Goal
Render the predicted Gaussians from all camera viewpoints using gsplat and compute the training loss.

### Rendering

```python
# For each camera v in the rig:
rendered_image_v = gsplat.rasterize(
    means=all_gaussian_means,       # [N_total, 3] in ego frame
    quats=all_gaussian_quats,       # [N_total, 4]
    scales=all_gaussian_scales,     # [N_total, 3]
    opacities=all_gaussian_opacities,  # [N_total]
    colors=all_gaussian_colors,     # [N_total, 3] (or SH)
    viewmat=extrinsics[v],          # [4, 4] ego-to-camera transform
    K=intrinsics[v],                # [3, 3] camera intrinsic matrix
    width=W, height=H,
)
```

**Critical**: Each camera renders ALL Gaussians (from all cameras), not just its own. Camera A's predicted Gaussians should be visible in Camera B's render if they're in Camera B's field of view. This is what enforces cross-view consistency.

### Loss Function

```python
# Per-camera losses
L_rgb = 0.8 * L1(rendered, target) + 0.2 * (1 - SSIM(rendered, target))
L_lpips = LPIPS(rendered, target)  # perceptual loss

# Total loss
L_total = L_rgb + 0.1 * L_lpips

# Optional regularizers:
L_depth_smooth = edge_aware_smoothness(predicted_depth, target_image)
L_scale_reg = mean(gaussian_scales)  # prevent Gaussians from growing too large
L_opacity_reg = mean(opacity * (1 - opacity))  # push opacity toward 0 or 1 (binary)
```

### Tasks

1. **gsplat rendering wrapper**:
   - Write a function that takes Gaussian params + camera params → rendered image
   - Handle the coordinate system conventions (gsplat expects specific conventions for viewmat)
   - Test with a known simple scene (e.g., a few manually placed Gaussians) before connecting to the decoder

2. **Multi-camera rendering loop**:
   - Render from all 6 viewpoints
   - Average loss across cameras
   - Optionally: hold out 1 camera for validation (render Gaussians predicted from 5 cameras, test on 6th)

3. **Loss implementation**:
   - L1 loss: straightforward
   - SSIM: use a windowed implementation (e.g., from `pytorch_msssim`)
   - LPIPS: use `lpips` package with frozen VGG backbone
   - Balance weights — start with L1 + SSIM only, add LPIPS later if needed

4. **Gradient sanity check**:
   - Verify that gradients flow from the rendered image loss back through the renderer to the Gaussian parameters to the decoder weights
   - Check gradient magnitudes — they should be non-zero and finite

### Validation Checklist
- [ ] gsplat renders a manually constructed scene correctly (place 100 colored Gaussians, render from known viewpoint, visually inspect)
- [ ] Rendering from all 6 nuScenes camera viewpoints produces images of correct resolution
- [ ] Loss computation works and produces reasonable values
- [ ] `loss.backward()` completes without error
- [ ] Gradient norms on decoder parameters are non-zero and finite
- [ ] VRAM usage for full forward + backward pass fits in 48GB

---

## Step 5.5 — Live Visualization (viser)

### Goal
Set up a browser-based 3D viewer that runs alongside training, allowing real-time inspection of predicted Gaussian splats, camera rig layout, rendered images, and depth maps.

This is critical for debugging 3D structure. The authors of the original 3DGS paper attributed their biggest progress to using an interactive visualizer during optimization. You need to be able to fly around the predicted splats to immediately see whether the model is producing real geometry or flat billboards.

### Architecture

```
Training loop (Python)
    │
    ├──► viser.ViserServer (websocket on port 8080)
    │       Pushes Gaussian splat data to browser
    │       Pushes camera frustums, images, depth maps
    │
    └──► Browser (http://localhost:8080)
            WebGL Gaussian splat renderer
            Orbit/fly camera controls
            GUI panels for metrics and controls
```

### Core Integration

```python
import viser
import numpy as np

# Start server once at training init
server = viser.ViserServer(port=8080)

def update_visualization(
    gaussian_means,       # [N, 3] tensor
    gaussian_colors,      # [N, 3] tensor
    gaussian_opacities,   # [N, 1] tensor
    gaussian_covariances, # [N, 3, 3] tensor (or compute from quats + scales)
    rig_extrinsics,       # [V, 4, 4] tensor
    rig_intrinsics,       # [V, 3, 3] tensor
    rendered_images,      # [V, 3, H, W] tensor
    gt_images,            # [V, 3, H, W] tensor
    depth_maps,           # [V, H, W] tensor
    step,                 # int
    metrics,              # dict with psnr, ssim, loss etc.
):
    # 1. Update Gaussian splats in 3D scene
    server.scene.add_gaussian_splats(
        "/splats",
        centers=gaussian_means.detach().cpu().numpy().astype(np.float32),
        rgbs=gaussian_colors.detach().cpu().numpy().astype(np.float32),
        opacities=gaussian_opacities.detach().cpu().numpy().astype(np.float32),
        covariances=gaussian_covariances.detach().cpu().numpy().astype(np.float32),
    )

    # 2. Show camera rig as frustums
    camera_names = ["front", "front_left", "front_right", "back", "back_left", "back_right"]
    colors = [(1,0,0), (1,0.5,0), (0,1,0), (0,0,1), (0,0.5,1), (1,0,1)]
    for i, (name, color) in enumerate(zip(camera_names, colors)):
        ext = rig_extrinsics[i].detach().cpu().numpy()
        # Extract rotation and position from extrinsic matrix
        R = ext[:3, :3]
        t = ext[:3, 3]
        # Convert to quaternion (wxyz) for viser
        # ... (use scipy.spatial.transform.Rotation or viser.transforms)
        server.scene.add_camera_frustum(
            f"/cameras/{name}",
            fov=60.0,  # approximate, adjust per camera
            aspect=16/9,
            scale=0.3,
            color=color,
            wxyz=...,  # quaternion from R
            position=t,
        )

    # 3. Show rendered vs GT images as panels (for selected cameras)
    for i, name in enumerate(camera_names[:3]):  # show front 3 cameras
        rendered_np = (rendered_images[i].detach().cpu().permute(1,2,0).numpy() * 255).astype(np.uint8)
        gt_np = (gt_images[i].detach().cpu().permute(1,2,0).numpy() * 255).astype(np.uint8)
        # Stack rendered and GT side by side
        comparison = np.concatenate([gt_np, rendered_np], axis=1)
        server.scene.add_image(f"/images/{name}", comparison, render_width=2.0, render_height=1.0)

    # 4. GUI metrics panel
    with server.gui.add_folder("Metrics"):
        server.gui.add_text(f"Step: {step}")
        server.gui.add_text(f"PSNR: {metrics.get('psnr', 0):.2f} dB")
        server.gui.add_text(f"SSIM: {metrics.get('ssim', 0):.4f}")
        server.gui.add_text(f"Loss: {metrics.get('loss', 0):.6f}")
        server.gui.add_text(f"Num Gaussians: {gaussian_means.shape[0]}")
```

### Tasks

1. **Basic viser server setup**:
   - Initialize `ViserServer` at training start
   - Verify browser connection on remote machine (may need port forwarding: `ssh -L 8080:localhost:8080 remote_host`)

2. **Gaussian splat visualization**:
   - Convert predicted Gaussian params (means, quats, scales) to the covariance matrix format viser expects: `cov = R @ diag(s²) @ R^T`
   - Push to viser every N training steps (e.g., every 500 steps)
   - Color Gaussians by predicted RGB color (default), but also support coloring by depth, opacity, or per-camera origin for debugging

3. **Camera rig visualization**:
   - Show all 6 camera frustums in the ego coordinate frame
   - Color-code by camera identity
   - This is a one-time setup (rig is fixed), helps verify coordinate conventions are correct

4. **Rendered vs GT comparison**:
   - Show side-by-side image pairs for a few cameras
   - Update every visualization step
   - Optionally: add a viser GUI dropdown to select which camera to display

5. **Depth map visualization**:
   - Color-code predicted depth maps (e.g., turbo colormap)
   - Show as 2D image panels or as colored point cloud in 3D

6. **Training controls** (optional but useful):
   - Add GUI sliders/buttons for adjusting visualization (e.g., opacity threshold, max depth for display)
   - Add a pause/resume toggle for training
   - Add a "save checkpoint" button

### Performance Notes
- Visualization adds overhead — only update every N steps, not every step
- For large Gaussian counts (>100K), subsample before sending to viser (e.g., random 50K subset)
- The viser server runs in a background thread and shouldn't block training
- If on a remote machine, viser works over SSH port forwarding — no X11/display needed

### Alternative: Static Export for Post-hoc Viewing
For sharing results or detailed inspection after training:
- Export Gaussians as `.ply` file (standard 3DGS format)
- Open in **SuperSplat** (https://superspl.at/editor) — MIT licensed browser editor
- Or use **antimatter15/splat** viewer (https://antimatter15.com/splat/) — drag and drop .ply

```python
# Export predicted Gaussians to .ply for external viewers
from plyfile import PlyData, PlyElement

def export_gaussians_to_ply(means, colors, opacities, scales, quats, path):
    """Export Gaussians in standard 3DGS .ply format."""
    n = means.shape[0]
    dtype = [
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('f_dc_0', 'f4'), ('f_dc_1', 'f4'), ('f_dc_2', 'f4'),
        ('opacity', 'f4'),
        ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
        ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4'),
    ]
    data = np.zeros(n, dtype=dtype)
    data['x'], data['y'], data['z'] = means[:, 0], means[:, 1], means[:, 2]
    data['f_dc_0'], data['f_dc_1'], data['f_dc_2'] = colors[:, 0], colors[:, 1], colors[:, 2]
    data['opacity'] = opacities.squeeze()
    data['scale_0'], data['scale_1'], data['scale_2'] = scales[:, 0], scales[:, 1], scales[:, 2]
    data['rot_0'], data['rot_1'], data['rot_2'], data['rot_3'] = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    el = PlyElement.describe(data, 'vertex')
    PlyData([el]).write(path)
```

### Validation Checklist
- [ ] Viser server starts, browser connects and shows empty 3D scene
- [ ] Manually placed test Gaussians (e.g., colored cube corners) render correctly in viewer
- [ ] Camera frustums appear at correct positions/orientations matching the rig layout
- [ ] During training, splat visualization updates in browser without crashing
- [ ] Can fly around the scene and inspect Gaussians from arbitrary viewpoints
- [ ] Exported .ply loads correctly in SuperSplat or antimatter15/splat viewer

---

### Goal
Train the system end-to-end on single-timestep multi-camera reconstruction.

### Training Configuration

```yaml
# Data
dataset: nuscenes_mini  # start with mini, scale to trainval
image_size: [224, 400]  # H, W per camera (adjust to maintain aspect)
num_cameras: 6

# Model
geometry_encoder: dinov2_vitb14 (frozen)
appearance_encoder: cosmos_ci8x8 (frozen)
fusion_layers: 4
fusion_dim: 256
decoder_channels: [256, 128, 64]

# Training
optimizer: AdamW
lr: 1e-4
lr_schedule: cosine with warmup (1000 steps)
weight_decay: 0.01
batch_size: 1  # 1 timestep = 6 images, may need gradient accumulation
gradient_clip: 1.0
total_steps: 50000  # ~70 epochs on nuScenes mini, adjust for full dataset
mixed_precision: bf16

# Loss
loss_weights:
  l1: 0.8
  ssim: 0.2
  lpips: 0.0  # enable after initial convergence
  depth_smooth: 0.01
  scale_reg: 0.001
```

### Tasks

1. **Training script**:
   - Standard PyTorch training loop with AMP (bfloat16)
   - Log: loss components, learning rate, gradient norms, VRAM usage
   - Save checkpoints every N steps

2. **Visualization callbacks** (every 500 steps, via viser — see Step 5.5):
   - Update Gaussian splats in viser viewer (fly around in browser to inspect 3D structure)
   - Render all 6 cameras, push predicted vs ground truth side-by-side to viser image panels
   - Visualize predicted depth maps (color-coded) as image panels
   - Visualize Gaussian point cloud from bird's eye view (automatic in viser — just fly the camera above)
   - Held-out camera test: render from a camera whose images were NOT used for this step's prediction
   - Export .ply snapshot every 5000 steps for archival / sharing via SuperSplat

3. **Metrics**:
   - PSNR per camera and averaged
   - SSIM per camera and averaged
   - LPIPS per camera and averaged
   - Track separately: front camera vs side cameras vs rear camera (different difficulty)

4. **Debugging strategy**:
   - First: overfit on a SINGLE sample (1 timestep, 6 cameras). Loss should drop to near-zero within a few hundred steps. If it doesn't, something is wrong with the pipeline.
   - Then: overfit on 10 samples. Loss should still converge well.
   - Then: train on full mini split (10 scenes × ~40 timesteps = ~400 samples).
   - Then: scale to trainval.

### Validation Checklist
- [ ] Single-sample overfitting converges (PSNR > 30 dB within 1000 steps)
- [ ] Rendered images are visually recognizable
- [ ] Depth maps show plausible scene structure (road is flat, buildings are further away)
- [ ] Bird's eye Gaussian point cloud looks like a road scene
- [ ] Multi-sample training shows steady loss decrease
- [ ] VRAM stays within 48GB throughout training

### Success Criteria for Phase 1
**The prototype succeeds if:**
1. Rendered images achieve PSNR > 22 dB averaged across all cameras on held-out scenes
2. Predicted Gaussian point cloud, when viewed from above, shows recognizable road/scene structure
3. **Critical test**: Gaussians predicted from one subset of cameras render plausibly from OTHER cameras (proves real 3D structure, not view-dependent billboards)

---

## Step 7 — Cross-Frame Validation (Phase 2)

### Goal
Add a pose prediction head and cross-temporal rendering loss to enforce geometric consistency across timesteps.

### Prerequisites
Phase 1 must be working with reasonable reconstruction quality.

### Architecture Addition

```
Encoder features from time t and t+1
    │
    ├──► Pose Head (trainable MLP/transformer)
    │       Input: fused features from t and t+1
    │       Output: relative SE(3) transform [4, 4] from ego_t to ego_{t+1}
    │
    └──► Cross-frame rendering:
            1. Predict Gaussians at time t (using existing pipeline)
            2. Transform Gaussians by predicted relative pose
            3. Render transformed Gaussians from time t+1's camera rig
            4. Compare with ground truth images at time t+1
```

### Tasks

1. **Temporal data loading**:
   - Extend dataset to yield consecutive timesteps: `(sample_t, sample_t+1)`
   - nuScenes keyframes are at 2Hz (0.5s apart). The gap is significant — lots of ego motion.
   - Consider using sweeps (intermediate non-keyframe images at 12Hz) for smaller temporal gaps

2. **Pose prediction head**:
   - Input: concatenation or cross-attention between fused features at t and t+1
   - Output: 6-DoF relative pose (3 translation + 3 rotation, or directly as a 4×4 matrix)
   - Rotation representation: use 6D rotation representation (Zhou et al. 2019) for better gradient flow than quaternions or Euler angles

3. **Cross-frame rendering loss**:
   - Take Gaussians predicted at time t
   - Apply predicted relative pose: `means_in_t1 = R @ means_in_t + t`
   - Render from time t+1's cameras using the *same* rig extrinsics (rig is fixed)
   - Photometric loss against time t+1's ground truth images
   - This loss is weighted lower than the same-frame loss initially (e.g., 0.3×)

4. **Bidirectional consistency** (optional but recommended):
   - Also predict Gaussians at t+1, transform backward to t, render, compare
   - This prevents the model from cheating by only making forward-facing Gaussians detailed

### Validation Checklist
- [ ] Pose head produces plausible relative poses (translation ~1-3m per 0.5s at urban speeds)
- [ ] Cross-frame rendered images are recognizable (not just noise)
- [ ] Adding cross-frame loss improves held-out camera rendering quality (the main Phase 1 metric)
- [ ] Predicted poses, when accumulated over a sequence, produce a plausible trajectory (visualize)

---

## Step 8 — Evaluation & Ablations

### Metrics to Report

| Metric | Description |
|--------|-------------|
| PSNR (same-view) | Reconstruction quality, render from same camera viewpoint |
| PSNR (cross-view) | Render from held-out camera — measures true 3D quality |
| PSNR (cross-time) | Render from adjacent timestep — measures temporal consistency |
| SSIM, LPIPS | Perceptual quality variants of above |
| Depth accuracy | If LiDAR depth available (nuScenes has it), compare predicted depth |
| Pose error | If ground truth ego poses available, compare predicted relative poses (ATE, RPE) |

### Key Ablations

1. **Two-stream vs. DINOv2 only vs. Cosmos only** — does the dual backbone help?
2. **With vs. without cross-view fusion** — does cross-camera attention help, or is per-camera prediction sufficient?
3. **With vs. without cross-frame loss (Phase 2)** — does temporal supervision improve 3D quality?
4. **Number of cameras held out** — how does quality degrade as you hold out more cameras?
5. **Resolution scaling** — 224px vs 448px, impact on quality and VRAM

---

## File Structure

```
gsplat-world/
├── configs/
│   ├── default.yaml            # default hyperparameters
│   └── nuscenes_mini.yaml      # mini dataset config
├── data/
│   ├── nuscenes_dataset.py     # nuScenes dataloader
│   └── transforms.py           # image preprocessing, intrinsic adjustment
├── models/
│   ├── encoders/
│   │   ├── dinov2.py           # DINOv2 wrapper (frozen)
│   │   └── cosmos.py           # Cosmos encoder wrapper (frozen)
│   ├── fusion/
│   │   └── cross_view.py       # Cross-view attention fusion
│   ├── decoder/
│   │   ├── splat_head.py       # Per-pixel Gaussian prediction
│   │   └── upsample.py         # Feature upsampling
│   ├── pose_head.py            # Relative pose prediction (Phase 2)
│   └── model.py                # Full model assembly
├── rendering/
│   ├── gsplat_wrapper.py       # gsplat rendering interface
│   └── camera.py               # Camera model, projection utilities
├── visualization/
│   ├── viser_viewer.py         # Viser server + update_visualization()
│   ├── ply_export.py           # Export Gaussians to .ply for SuperSplat/external viewers
│   └── colormaps.py            # Depth/error colormapping utilities
├── losses/
│   ├── photometric.py          # L1, SSIM, LPIPS
│   └── regularization.py       # Depth smoothness, scale/opacity reg
├── train.py                    # Training script
├── eval.py                     # Evaluation script
└── README.md
```

---

## Dependency Graph

```
Step 0 (env setup)
    │
    ▼
Step 1 (data pipeline) ◄── can start immediately
    │
    ▼
Step 2 (frozen encoders) ◄── can start in parallel with Step 1
    │
    ▼
Step 3 (cross-view fusion) ◄── needs Step 2 output shapes
    │
    ▼
Step 4 (splat decoder) ◄── needs Step 3 output shapes
    │
    ▼
Step 5 (rendering + loss) ◄── needs Step 4 + gsplat camera model resolution from Step 0
    │
    ▼
Step 5.5 (viser visualization) ◄── needs Step 4 output format, can develop in parallel with Step 5
    │
    ▼
Step 6 (training loop) ◄── needs all above
    │
    ▼
Step 7 (cross-frame / Phase 2) ◄── needs Step 6 working
    │
    ▼
Step 8 (evaluation)
```

**Critical path**: Step 0 (gsplat camera model investigation) → Step 5 → Step 6

Steps 1 and 2 can proceed in parallel while the gsplat camera model question is being resolved.

---

## Open Questions & Risks

1. **gsplat projection model**: Can it handle the required camera models? This is the single biggest technical risk for the prototype. Fallback: use the original diff-gaussian-rasterization with custom CUDA kernel.

2. **VRAM budget at training time**: The estimate is ~30-40GB for forward+backward. If it exceeds 48GB, mitigations: reduce resolution, gradient checkpointing on the fusion module, reduce number of cameras per batch (e.g., train on 4 of 6, rotate).

3. **Billboard degeneration**: The model may learn flat Gaussians that look correct from training views but have no 3D structure. Primary defense: multi-camera rendering (all Gaussians rendered from all views). Secondary: held-out camera evaluation, geometric regularization.

4. **Depth ambiguity at distance**: With only rig-baseline stereo (few meters), depth estimation beyond ~50m is very uncertain. Accept this for the prototype — distant Gaussians will be coarse. This is actually consistent with the implicit LOD property discussed earlier.

5. **Cosmos encoder dtype**: Cosmos expects bfloat16, which may cause issues with mixed precision training. Test early in Step 2.
