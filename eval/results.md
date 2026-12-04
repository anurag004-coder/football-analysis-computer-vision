# Football CV Pipeline — Benchmark & Proxy Tracking Results

- **Hardware:** `NVIDIA GeForce RTX 3050 Laptop GPU (CUDA True) / AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD`
- **Labeling Note:** No ground-truth MOT / bounding-box labels exist for these broadcast clips; therefore **MOTA, IDF1, and mAP50 are not measured**. Tracking stability is reported strictly via unlabelled proxy metrics (`spatial-jump switches >150 px/frame` and `short-track fragmentation <10 frames`).

## 1. Live Detection + Tracking Benchmark (100-Frame Clip Run)

Clip: `sample_match.mp4` (`1920x1080` @ `25.0 fps`, weights: `yolo11n.pt`, device: `cuda:0`)

| Metric | Measured Result |
|---|---:|
| Frames Evaluated | 100 |
| End-to-End Inference Throughput | **8.8 FPS** (11.36s total on NVIDIA GeForce RTX 3050 Laptop GPU) |
| Avg Detected Players / Frame | 13.61 |
| Ball Track Coverage | 0.0% of frames |
| Unique Player Track IDs | 53 |
| Mean Track Length | 25.7 frames |
| Track Fragmentation (<10 frames) | 41.5% (22 / 53 tracks) |
| Jump Proxy ID Switches (>150 px/frame) | 0 (0.0 / min) |

## 2. Full 499-Frame Broadcast Telemetry Outputs (Saved Clips)

| Clip | Frames | Duration | Unique Player Tracks | Avg Players/Frame | Mean Track Length | Frag (<10f) | Jump Switches / min |
|---|---:|---:|---:|---:|---:|---:|---:|
| VfB Stuttgart vs Greuther Furth | 500 | 20.0s | 188 | 13.35 | 35.5f | 41.0% | 0.0 |
| Borussia M'gladbach vs VfL Wolfsburg | 500 | 20.0s | 83 | 14.02 | 84.4f | 30.1% | 0.0 |

- **Synthetic Homography Unit Test (`tests/test_pipeline.py`):** `< 0.10 px` reprojection error verified on exact 4-point synthetic plane correspondence (not measured against survey pitch camera ground truth).
- **Demo GIF generated:** `assets/demo_clip.gif`
