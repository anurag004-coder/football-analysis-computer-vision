# Autonomous Football Computer Vision & Tactical Analytics Pipeline

End-to-end computer vision pipeline transforming uncalibrated single-camera broadcast football footage into 2D pitch coordinates, Voronoi spatial dominance maps, passing networks, and an interactive dashboard.

![Football CV synchronized broadcast and 2D tactical radar demo](assets/demo_clip.gif)

## Live demo

- **Interactive Tactical Dashboard (Vercel):** https://football-analysis-computer-vision-eight.vercel.app/

## Problem

Single-camera broadcast football footage lacks calibrated top-down coordinates, team pitch-control heatmaps, and passing telemetry without specialized multi-camera optical stadium rigs or wearable GPS vests.

## Approach

The pipeline runs a two-pass workflow: Pass 1 executes YOLOv11 player/ball detection (`FootballDetector`), ByteTrack multi-object association (`FootballTracker`), and HSV grass-masked torso color extraction for unsupervised K-Means ($k=2$) kit clustering; Pass 2 maps image ground points (`bbox` bottom-center) onto standard $105\text{m} \times 68\text{m}$ FIFA pitch coordinates via planar homography, computes speeds/distances, constructs bounded Voronoi space-control polygons, and extracts passing networks into an interactive video dashboard.

## Results

Measured via [`eval/run_benchmark.py`](eval/run_benchmark.py) and saved in [`eval/results.md`](eval/results.md).

> **Evaluation scope:** Broadcast match clips do not ship with ground-truth bounding-box or MOT identity annotations, so **MOTA, IDF1, and mAP50 are not measured**. Tracking stability is reported strictly using unlabelled proxy metrics (`spatial-jump switches >150 px/frame` and `short-track fragmentation <10 frames`).

### Live 100-Frame Detection + Tracking Benchmark (`sample_match.mp4`)

Hardware: `NVIDIA GeForce RTX 3050 Laptop GPU` (CUDA) · Weights: `yolo11n.pt` · Input: `1920x1080` @ `25.0 fps`

| Metric | Measured Result |
|---|---:|
| End-to-End Inference Throughput (Detect + Track) | **8.80 FPS** (`11.36 s` / 100 frames) |
| Average Players Detected / Frame | 13.61 |
| Unique Player Track IDs | 53 (mean track length: 25.7 frames) |
| Track Fragmentation (<10 frames) | 41.5% (`22 / 53` tracks) |
| Jump Proxy ID Switches (>150 px/frame) | 0 (`0.0 / min`) |

### Saved 500-Frame Match Telemetry Outputs

| Match Clip (20s @ 25 fps) | Unique Player Tracks | Avg Players/Frame | Mean Track Length | Frag (<10f) | Jump Switches / min |
|---|---:|---:|---:|---:|---:|
| VfB Stuttgart vs Greuther Fürth | 188 | 13.35 | 35.5 frames | 41.0% | 0.0 |
| Borussia M'gladbach vs VfL Wolfsburg | 83 | 14.02 | 84.4 frames | 30.1% | 0.0 |

- **Homography unit test (`tests/test_pipeline.py`):** `< 0.10 px` reprojection error verified on exact 4-point synthetic plane correspondence (not measured against surveyed pitch camera ground truth).

## Architecture

![Two-pass football computer vision architecture](assets/architecture.svg)

1. **Pass 1 (Detection & Clustering):** YOLOv11 detection → ByteTrack Kalman association → HSV pitch masking + torso K-Means ($k=2$) team separation.
2. **Pass 2 (Metric Spatial Analytics):** 4-point planar homography projection ($105\text{m} \times 68\text{m}$) → speed/distance kinematics → bounded Voronoi polygons → directed pass network extraction.
3. **Export & Dashboard:** Transcodes H.264 synchronized dual-view MP4s and CSV/Parquet telemetry served by `serve_dashboard.py` / Vercel static UI.

## Tech stack

- **Vision & Tracking:** Python 3.11, PyTorch (`2.6.0+cu124`), Ultralytics YOLO11 (`8.4.163`), Supervision ByteTrack, OpenCV (`5.0.0`)
- **Geometry & Clustering:** NumPy, SciPy (Voronoi), Scikit-Learn (K-Means), Planar Homography (`cv2.findHomography`)
- **Telemetry & UI:** Pandas, PyArrow, Matplotlib, Seaborn, PyAV (H.264), HTML5/CSS/JS Vercel Dashboard
- **Containerization & Testing:** Docker, Docker Compose, Pytest (`7` unit/integration tests)

## Run locally

**Prerequisites:** Python 3.11+ (NVIDIA GPU recommended for faster inference)

```bash
git clone https://github.com/anurag004-coder/football-analysis-computer-vision.git
cd football-analysis-computer-vision

# Configure optional runtime defaults
cp .env.example .env

python -m venv venv
# Windows: .\venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt

# Run pipeline on a match clip
python analyze.py data/samples/sample_match.mp4 --team-a "Team A" --team-b "Team B"

# Launch local dashboard (http://localhost:8000/dashboard.html)
python serve_dashboard.py
```

Run tests and reproducible benchmark:

```bash
pytest tests/ -v
python eval/run_benchmark.py
```

## Limitations and future work

- Pretrained COCO `yolo11n.pt` frequently misses small, fast-moving distant footballs (`0.0%` ball detections in the 100-frame `sample_match.mp4` benchmark) and requires fine-tuned sports-ball weights for reliable pass detection.
- Track fragmentation (`30.1%–41.5%` short tracks `<10` frames) occurs during rapid broadcast camera pans and player occlusions; evaluating against a labeled SoccerNet / MOT dataset would yield exact MOTA and IDF1 scores.
- Homography currently relies on static/calibrator landmark correspondences rather than dynamic per-frame pitch-line keypoint detection under camera zoom.
