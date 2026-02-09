# COLMAP Integration Quick Start

This guide shows how to use COLMAP for precise camera intrinsics and extrinsics estimation instead of the default FOV-based approximation.

## Overview

The system now supports two camera calibration modes:

1. **Estimated** (default): Intrinsics from assumed FOV, extrinsics from optical flow
2. **COLMAP**: Precise intrinsics and extrinsics from COLMAP structure-from-motion

## Workflow

### Step 1: Run COLMAP on your video

Extract frames and run COLMAP reconstruction:

```bash
python run_colmap.py \
    --video-path data/youtube_cache/8jsXi_51B40.mp4 \
    --output colmap_results \
    --start-time 15 \
    --duration 30 \
    --num-frames 100
```

**Options:**
- `--video-path`: YouTube video cache or local video file
- `--image-dir`: Use pre-extracted image directory instead
- `--output`: Directory for COLMAP results (default: `colmap_results`)
- `--num-frames`: Limit frames to extract (useful for testing)
- `--camera-model`: Camera model for COLMAP (default: `PINHOLE`)

**Output:**
```
colmap_results/
├── frames/              # Extracted video frames
├── database.db          # COLMAP internal database
├── sparse/
│   └── 0/
│       ├── cameras.txt      # Intrinsic matrices
│       ├── images.txt       # Extrinsic poses
│       └── points3D.txt     # Sparse 3D points
└── cameras.json         # Machine-readable camera parameters
```

### Step 2: Visualize COLMAP results (optional)

Inspect the reconstruction in an interactive 3D viewer:

```bash
python visualize_colmap.py \
    --cameras-json colmap_results/cameras.json \
    --port 8080
```

Then open http://localhost:8080 in your browser to see:
- Camera pose frames (colored axes)
- Sparse 3D point cloud
- Reconstruction statistics

### Step 3: Train with COLMAP cameras

Use the COLMAP-derived intrinsics and extrinsics for training:

```bash
python train.py \
    --video-path data/youtube_cache/8jsXi_51B40.mp4 \
    --start-time 15 \
    --duration 30 \
    --colmap-cameras-json colmap_results/cameras.json \
    --epochs 100 \
    --lr 1e-3
```

The training loop will automatically use COLMAP intrinsics and extrinsics instead of estimating them.

**Comparison:**

Without COLMAP (default):
```
Intrinsics: Estimated from FOV (60° default)
Extrinsics: Estimated from optical flow per frame
```

With COLMAP:
```
Intrinsics: Calibrated from image keypoint matching
Extrinsics: Estimated from essential matrix decomposition & pose refinement
```

## API Reference

### COLMAPRunner

```python
from run_colmap import COLMAPRunner

runner = COLMAPRunner()

# Run reconstruction
database_path, sparse_path = runner.run(
    image_dir="frames",
    output_dir="colmap_results"
)

# Extract parameters
params = runner.extract_params(database_path, sparse_path)

# params contains:
# - intrinsics: List of camera calibrations
# - extrinsics: List of camera poses (4x4 matrices)
# - num_images: Number of reconstructed images
# - num_points: Number of 3D points
```

### COLMAPCameraLoader

```python
from data.colmap_loader import COLMAPCameraLoader

loader = COLMAPCameraLoader("colmap_results/cameras.json")

# Get tensors for training
intrinsics = loader.get_intrinsics_tensor()  # [num_images, 3, 3]
extrinsics = loader.get_extrinsics_tensor()  # [num_images, 4, 4]

# Get metadata
image_names = loader.get_image_names()
resolution = loader.get_resolution()
focal_length = loader.get_focal_length()
```

## Example: Full Pipeline

```python
import subprocess
import logging

logging.basicConfig(level=logging.INFO)

# 1. Run COLMAP
print("Step 1: COLMAP reconstruction...")
subprocess.run([
    "python", "run_colmap.py",
    "--video-path", "data/my_video.mp4",
    "--output", "colmap_results",
    "--num-frames", "50"
], check=True)

# 2. Visualize (optional)
print("Step 2: Visualizing in viser...")
subprocess.Popen([
    "python", "visualize_colmap.py",
    "--cameras-json", "colmap_results/cameras.json",
    "--port", "8080"
])

# 3. Train
print("Step 3: Training with COLMAP cameras...")
subprocess.run([
    "python", "train.py",
    "--video-path", "data/my_video.mp4",
    "--colmap-cameras-json", "colmap_results/cameras.json",
    "--epochs", "100"
], check=True)
```

## Troubleshooting

### COLMAP not found
Install from: https://colmap.github.io/

On Ubuntu:
```bash
sudo apt-get install colmap
```

On macOS with Homebrew:
```bash
brew install colmap
```

### Poor reconstruction
- Ensure video has good texture
- Increase number of frames
- Try different camera model (e.g., `OPENCV`)
- Increase matching overlap

### Viser connection issues
- Check port is not already in use
- Try different `--port` number
- Ensure viser is installed: `pip install viser`

## Dataset Integration

The `YouTubeInteriorDataset` now supports both modes:

```python
# Default: estimated cameras
dataset = YouTubeInteriorDataset(
    video_path="video.mp4",
    num_views=9,
    camera_fov_deg=60.0  # Default FOV assumption
)

# With COLMAP: use actual calibration
dataset = YouTubeInteriorDataset(
    video_path="video.mp4",
    num_views=9,
    colmap_cameras_json="colmap_results/cameras.json"  # Actual calibration
)

# Both return identical tensor format
sample = dataset[0]
# sample['images']:    [9, 3, 256, 448]
# sample['intrinsics']: [9, 3, 3]
# sample['extrinsics']: [9, 4, 4]
```

## Performance Impact

COLMAP reconstruction typically takes:
- **Feature extraction**: ~30s for 100 frames
- **Matching**: ~2-5 min for 100 frames  
- **Mapping (SfM)**: ~1-2 min for 100 frames

**Total**: ~3-7 minutes for 100 HD frames on a modern CPU.

Cache the result to reuse: COLMAP database is saved and won't re-run if present.

## Next Steps

1. Compare training results with/without COLMAP
2. Fine-tune camera calibration if needed
3. Export reconstructed 3D scene for downstream processing
4. Integrate with other reconstruction pipelines
