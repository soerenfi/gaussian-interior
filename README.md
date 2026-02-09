# Gaussian Splat World Model — YouTube Interior Edition

**Status**: Phase 1 - Core architecture validation using YouTube interior video tours

## Overview

This project implements a feed-forward encoder-decoder system that learns to reconstruct 3D Gaussian splats from multi-camera video. Unlike the original plan which targets autonomous driving (nuScenes), this version uses **YouTube interior video tours** for easier testing and iteration.

### Key Advantages of Interior Video Testing
- ✅ Static geometry (buildings don't move)
- ✅ No ego-motion estimation needed (camera moves, not the scene)
- ✅ Easier to verify 3D correctness (known room layouts)
- ✅ Simpler camera models (no distortion)
- ✅ Cheap to acquire (public YouTube videos)
- ✅ Can incrementally add complexity (temporal consistency, large-scale scenes)

## Project Structure

```
gaussian-interior/
├── configs/
│   └── youtube_interior.yaml      # Default config for YouTube videos
├── data/
│   ├── youtube_dataset.py         # Video downloader + frame extractor + dataset
│   └── (youtube cache goes here)
├── models/
│   ├── encoders/
│   │   ├── dinov2.py              # DINOv2-B/14 (frozen)
│   │   └── cosmos.py              # Cosmos-CI8x8 tokenizer (frozen/mock)
│   ├── fusion/
│   │   └── cross_view.py          # Multi-view attention fusion (TODO)
│   ├── decoder/
│   │   └── splat_head.py          # Per-pixel Gaussian prediction (TODO)
│   └── __init__.py
├── rendering/
│   ├── gsplat_wrapper.py          # gsplat rendering interface (TODO)
│   └── camera.py                  # Camera projection utilities (TODO)
├── visualization/
│   ├── viser_viewer.py            # Browser-based 3D viewer (TODO)
│   └── ply_export.py              # Export to .ply format (TODO)
├── losses/
│   ├── photometric.py             # L1, SSIM, LPIPS (TODO)
│   └── regularization.py          # Depth smoothness, etc. (TODO)
├── train.py                       # Training loop (TODO)
├── eval.py                        # Evaluation/metrics (TODO)
└── README.md                      # This file
```

## Quick Start

### 1. Soft Dependency Setup

Install the core packages:

```bash
# PyTorch (CUDA 12.1)
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121

# Core dependencies
pip install gsplat timm einops tensorboard wandb opencv-python-headless

# YouTube downloading
pip install yt-dlp

# Optional: Cosmos tokenizer (will use mock if not installed)
# pip install cosmos-tokenizer

# Optional: Visualization
pip install viser plyfile

# Optional: Metrics
pip install lpips pytorch-msssim
```

### 2. Download a Test Video

Get a 30s-2min interior video clip:

```bash
# Example: nice interior tour
yt-dlp -f best[ext=mp4] -o "data/sample_video.mp4" "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"
```
[example](https://www.youtube.com/watch?v=8jsXi_51B40)
[driving](https://www.youtube.com/watch?v=naz_RVh48vg)   
https://www.youtube.com/watch?v=eZfR2wO-0co
Or use a local video file.

### 3. Test Data Pipeline

```bash
python -c "
from data.youtube_dataset import YouTubeInteriorDataset
import torch

dataset = YouTubeInteriorDataset(
    'data/sample_video.mp4',
    target_size=(256, 448),
    num_views=9,
    stride=5,
)
print(f'Dataset length: {len(dataset)}')

sample = dataset[0]
print('Sample shapes:')
print(f'  images: {sample[\"images\"].shape}')
print(f'  intrinsics: {sample[\"intrinsics\"].shape}')
print(f'  extrinsics: {sample[\"extrinsics\"].shape}')
"
```

Expected output:
```
Dataset length: 123
Sample shapes:
  images: torch.Size([9, 3, 256, 448])
  intrinsics: torch.Size([9, 3, 3])
  extrinsics: torch.Size([9, 4, 4])
```

### 4. Test Encoders

```bash
python -c "
import torch
from models.encoders import DINOv2Encoder, MockCosmosEncoder

# DINOv2 (geometry)
dino = DINOv2Encoder(freeze=True)
x = torch.randn(1, 3, 224, 224)
features_dino = dino(x)
print(f'DINOv2 output: {features_dino.shape}')  # [1, 256, 768]

# Cosmos (appearance, using mock)
cosmos = MockCosmosEncoder()
x = torch.randn(1, 3, 256, 448)
features_cosmos = cosmos(x)
print(f'Cosmos output: {features_cosmos.shape}')  # [1, 16, 32, 56]
"
```

## Development Roadmap

### Phase 1: Single-Frame Multi-View Reconstruction (Current)

- [x] YouTube video data loading
- [x] Frozen DINOv2 + Cosmos encoders
- [ ] Cross-view fusion module
- [ ] Splat decoder
- [ ] gsplat rendering + loss
- [ ] Single-frame training loop
- [ ] Viser visualization
- [ ] Evaluation metrics

**Goal**: Reconstruct 3D Gaussian splats from a single timestep of 9 video frames
- Input: 9 multi-view frames extracted from ~1s of video
- Output: 3D point cloud visible from arbitrary viewpoint
- Success metric: PSNR > 22 dB on held-out camera view

### Phase 2: Temporal Consistency (Later)

- [ ] Temporal fusion module
- [ ] Pose prediction head
- [ ] Cross-frame rendering loss
- [ ] Multi-frame training (frame t → t+1)

**Goal**: Enforce geometric consistency across video frames
- Gaussians predicted at time t should be visible (with predicted pose) at time t+1
- This prevents billboard degeneration

### Phase 3: Large-Scale Scenes (Future)

- [ ] Scene decomposition / chunking
- [ ] Incremental SLAM
- [ ] Relocalization for multi-room scenes
- [ ] Octree-based Gaussian management

## Key Design Decisions for Interior Video

1. **Multi-view from temporal sequence**: Extract 9 frames across ~1 second of video. Treat temporal separation as inter-camera "views" in a virtual rig.

2. **Known camera intrinsics**: Estimate from image size + assumed 60° FOV (YouTube house tours typically use wide lenses).

3. **Relative pose estimation**: Use optical flow or lightweight SLAM to estimate relative camera poses between frames.

4. **No pre-trained depth**: Unlike autonomous driving which has LiDAR, we rely purely on photometric consistency.

5. **Static scene assumption**: Interior layouts don't move. This simplifies Phase 1 validation before tackling dynamic scenes (Phase 2+).

## Memory & Speed Estimates (48GB GPU)

| Component | VRAM | Time (1 sample) |
|-----------|------|-----------------|
| DINOv2 (9 views ×  224×224) | 2 GB | 200ms |
| Cosmos (9 views × 256×448) | 3 GB | 300ms |
| Fusion (9 × 256-dim features) | 2 GB | 100ms |
| Decoder (→ 14 params/pixel) | 3 GB | 150ms |
| gsplat render (9 views) | 4 GB | 200ms |
| **Total forward** | ~14 GB | ~950ms |
| **Backward** | ~12 GB | ~2s |
| **Total f+b** | ~26 GB | ~3s |

✅ Comfortably fits in 48GB

## References & Links

**Original Plan**: See `plan.md` for full nuScenes-based design

**Key Papers**:
- [3D Gaussian Splatting for Real-Time Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) (Kerbl et al., 2023)
- [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193) (Oquab et al., 2023)
- [Cosmos AI: World Foundation Models](https://arxiv.org/abs/2406.09671) (NVIDIA, 2024)

**3DGS Tools**:
- gsplat: https://github.com/nerfstudio-project/gsplat
- SuperSplat: https://superspl.at/ (interactive .ply viewer)
- antimatter15 splat: https://antimatter15.com/splat/

**Issues & Workarounds**:

| Issue | Status | Workaround |
|-------|--------|-----------|
| gsplat camera model (arbitrary extrinsics) | ⚠️ BLOCKING | Using per-view rendering; may need custom projection kernel |
| Cosmos bfloat16 dtype issues | ⚠️ TESTING | Using mock encoder for now |
| Interior video camera motion | ⚠️ ESTIMATED | Optical flow-based pose estimation |

## Contributing

To extend this:

1. Add new video URLs to test:
   - Edit config to point to YouTube URL or local file
   - Run training

2. Improve pose estimation:
   - Replace `SimplePoseEstimator` with COLMAP or MonoSLAM
   - Store estimated poses in dataset cache

3. Add evaluation metrics:
   - Depth accuracy vs. estimated SfM point clouds
   - Cross-consistency metrics (symmetry between forward/backward passes)

4. Scale to larger spaces:
   - Chunk scenes spatially (divide ego-centric scene into grids)
   - Implement incremental fusion (running average of Gaussians)

## License

See `plan.md` for component licenses. Code in this repo is licensed under MIT.
