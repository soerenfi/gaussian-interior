# Quick Start Guide

Get up and running in 5 minutes.

## 1. Install Dependencies

```bash
cd gaussian-interior

# Create conda environment (optional but recommended)
conda create -n gsplat-interior python=3.10
conda activate gsplat-interior

# Install PyTorch (CUDA 12.1)
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121

# Install all dependencies
pip install -r requirements.txt
```

## 2. Get a Test Video

### Option A: Use a local video file
```bash
# Place your video in the data/ directory
# Example: data/sample_video.mp4
```

### Option B: Download from YouTube
```bash
# Auto-download from YouTube URL (requires yt-dlp)
python -c "
from data.youtube_dataset import YouTubeVideoDownloader
downloader = YouTubeVideoDownloader()
video_path = downloader.download('https://www.youtube.com/watch?v=YOUR_VIDEO_ID')
print(f'Downloaded to: {video_path}')
"
```

## 3. Test the Data Pipeline

```bash
python test_pipeline.py --video-path data/sample_video.mp4
```

**Expected output:**
```
TEST 1: Data Pipeline
✓ Dataset created: 123 samples
✓ Sample retrieved:
  - images: torch.Size([9, 3, 256, 448])
  - intrinsics: torch.Size([9, 3, 3])
  - extrinsics: torch.Size([9, 4, 4])
✓ Data pipeline test PASSED

TEST 2: DINOv2 Encoder
✓ DINOv2 model loaded
✓ Forward pass successful
✓ Parameters are frozen
✓ DINOv2 encoder test PASSED

TEST 3: Cosmos Encoder
✓ Cosmos encoder loaded (using mock)
✓ Forward pass successful
✓ Cosmos encoder test PASSED

TEST 4: Cross-View Fusion
✓ Fusion module loaded
✓ Forward pass successful
✓ Cross-view fusion test PASSED

TEST 5: Splat Decoder Head
✓ Decoder loaded
✓ Forward pass successful
✓ All parameter ranges valid
✓ Splat decoder test PASSED

✓ ALL COMPONENT TESTS PASSED
```

## 4. Verify GPU Setup

```bash
python -c "
import torch
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'CUDA device: {torch.cuda.get_device_name(0)}')
print(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
"
```

## 5. What's Implemented

- ✅ **Data Pipeline**: YouTube video download + frame extraction + multi-view generation
- ✅ **Encoders**: DINOv2 (frozen geometry features) + Cosmos mock (appearance features)
- ✅ **Cross-View Fusion**: Transformer-based multi-camera feature aggregation
- ✅ **Splat Decoder**: Per-pixel Gaussian parameter prediction (depth, rotation, scale, opacity, color)
- ✅ **Test Suite**: End-to-end pipeline validation

## 6. Next Steps

**Coming soon:**
1. **gsplat Renderer**: Differentiable Gaussian rasterization
2. **Loss Functions**: Photometric (L1 + SSIM) + regularization
3. **Training Loop**: Full end-to-end training script
4. **viser Visualization**: Real-time 3D Gaussian viewer
5. **Evaluation Metrics**: PSNR, SSIM, LPIPS per camera

## 7. Helpful Commands

```bash
# Test with a specific video
python test_pipeline.py --video-path path/to/video.mp4

# Skip data pipeline (faster, needs models only)
python test_pipeline.py --skip-data

# Check available log files
ls logs/

# View TensorBoard
tensorboard --logdir logs/
```

## 8. Troubleshooting

### "CUDA out of memory"
- Reduce batch size in config (currently batch_size: 1)
- Reduce image size (currently 256×448)
- Enable gradient checkpointing

### "DINOv2 download fails"
- Check internet connection
- torch.hub may cache in ~/.cache/torch/hub
- Try: `rm -rf ~/.cache/torch/hub && python test_pipeline.py`

### "yt-dlp download fails"
- Update yt-dlp: `pip install --upgrade yt-dlp`
- Some videos may be geo-restricted or unavailable

### "Cosmos-tokenizer not available"
- Not required, project uses MockCosmosEncoder by default
- Optional install: `pip install cosmos-tokenizer`

## 9. Video Recommendations

Good YouTube channels for interior tours:
- **[Interior Design Inspiration]**: Wide-angle room tours, steady camera
- **[Real Estate Walkthroughs]**: Professional multi-angle content
- **[Home & Architecture Channels]**: High-quality production

Look for videos with:
- Consistent lighting
- Steady camera motion (no rapid pans)
- Clear geometric structure (typical rooms, hallways)
- 30s-2min clips (start short for testing)

## 10. Project Structure

```
gaussian-interior/
├── data/
│   ├── youtube_dataset.py     # Video loader & frame extractor
│   └── (video cache)
├── models/
│   ├── encoders/              # Frozen DINOv2 + Cosmos
│   ├── fusion/                # Cross-view transformer
│   ├── decoder/               # Gaussian parameter prediction
│   └── model.py               # Full model assembly
├── rendering/                 # gsplat wrapper (TODO)
├── losses/                    # Photometric + regularization (TODO)
├── visualization/             # viser viewer (TODO)
├── test_pipeline.py           # Validation script
├── train.py                   # Training loop (TODO)
├── README.md                  # Full documentation
└── requirements.txt           # Dependencies
```

---

**Ready to go!** 🚀

Run: `python test_pipeline.py --video-path data/sample_video.mp4`
