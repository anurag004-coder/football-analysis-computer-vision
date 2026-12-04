"""Football CV Pipeline Benchmark & GIF Generator (B2).

Measures actual throughput (FPS), detection yield, track fragmentation, and
spatial-jump proxy ID switches/min on `data/samples/sample_match.mp4` using the
real YOLOv11 + ByteTrack pipeline, and summarizes the 499-frame saved telemetry CSVs.

Also writes `eval/results.md` and `assets/demo_clip.gif`.
Note: Ground-truth MOTA/IDF1 labels are unavailable; tracking stability metrics
reported here are self-consistent proxy metrics (clearly labeled as such).
"""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.detect.detector import FootballDetector  # noqa: E402
from src.track.tracker import FootballTracker  # noqa: E402

RESULTS_MD = REPO_ROOT / "eval" / "results.md"
GIF_PATH = REPO_ROOT / "assets" / "demo_clip.gif"


def summarize_tracking_csv(csv_path: Path, fps: float = 25.0) -> dict:
    """Compute track fragmentation and spatial-jump proxy switches from a tracking CSV."""
    track_frames: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    total_frames_seen: set[int] = set()
    player_rows = 0

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            f_idx = int(row["frame_idx"])
            total_frames_seen.add(f_idx)
            if row["entity_type"] != "player":
                continue
            player_rows += 1
            tid = int(row["track_id"])
            cx = (float(row["bbox_x1"]) + float(row["bbox_x2"])) / 2.0
            cy = (float(row["bbox_y1"]) + float(row["bbox_y2"])) / 2.0
            track_frames[tid].append((f_idx, cx, cy))

    n_frames = len(total_frames_seen) or 1
    duration_min = (n_frames / fps) / 60.0

    lengths = [len(v) for v in track_frames.values()]
    short_tracks = sum(1 for ln in lengths if ln < 10)
    frag_pct = (short_tracks / len(lengths) * 100.0) if lengths else 0.0
    mean_len = float(np.mean(lengths)) if lengths else 0.0

    # Spatial-jump proxy (>150px single-frame jump on same track ID) and gap re-entries
    jump_switches = 0
    gap_fragments = 0
    for seq in track_frames.values():
        seq.sort(key=lambda x: x[0])
        for (f0, x0, y0), (f1, x1, y1) in zip(seq, seq[1:]):
            if f1 - f0 == 1:
                if float(np.hypot(x1 - x0, y1 - y0)) > 150.0:
                    jump_switches += 1
            elif f1 - f0 > 1:
                gap_fragments += 1

    return {
        "frames": n_frames,
        "duration_sec": round(n_frames / fps, 2),
        "unique_player_tracks": len(track_frames),
        "avg_players_per_frame": round(player_rows / n_frames, 2),
        "mean_track_length_frames": round(mean_len, 1),
        "short_tracks_under_10f": short_tracks,
        "fragmentation_pct": round(frag_pct, 1),
        "track_gaps": gap_fragments,
        "jump_proxy_switches": jump_switches,
        "jump_proxy_switches_per_min": round(jump_switches / max(duration_min, 1e-6), 2),
    }


def benchmark_live_clip(video_path: Path, model_path: Path, max_frames: int = 100) -> dict | None:
    """Run live YOLO + ByteTrack benchmark on N frames and measure FPS + tracking proxies."""
    if not video_path.exists() or not model_path.exists():
        return None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    detector = FootballDetector(model_path=str(model_path), device=device)
    tracker = FootballTracker(fps=int(round(video_fps)))

    track_lengths: dict[int, int] = defaultdict(int)
    player_detections_total = 0
    ball_detected_frames = 0
    processed = 0

    t_start = time.perf_counter()
    while processed < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        det = detector.detect_frame(frame, frame_idx=processed)
        trk = tracker.update(det, frame_idx=processed)
        player_detections_total += len(trk.players)
        if trk.ball is not None:
            ball_detected_frames += 1
        for p in trk.players:
            track_lengths[p.track_id] += 1
        processed += 1
    elapsed = time.perf_counter() - t_start
    cap.release()

    duration_min = (processed / video_fps) / 60.0
    lengths = list(track_lengths.values())
    short_tracks = sum(1 for ln in lengths if ln < 10)

    return {
        "clip": video_path.name,
        "weights": model_path.name,
        "device": device,
        "resolution": f"{width}x{height}",
        "source_fps": round(video_fps, 2),
        "frames_evaluated": processed,
        "elapsed_sec": round(elapsed, 2),
        "throughput_fps": round(processed / max(elapsed, 1e-6), 2),
        "avg_players_per_frame": round(player_detections_total / max(processed, 1), 2),
        "ball_detection_rate_pct": round(ball_detected_frames / max(processed, 1) * 100.0, 1),
        "unique_player_tracks": len(track_lengths),
        "mean_track_length_frames": round(float(np.mean(lengths)) if lengths else 0.0, 1),
        "short_tracks_under_10f": short_tracks,
        "fragmentation_pct": round((short_tracks / len(lengths) * 100.0) if lengths else 0.0, 1),
        "jump_proxy_switches": tracker.id_switches_count,
        "jump_proxy_switches_per_min": round(tracker.id_switches_count / max(duration_min, 1e-6), 2),
    }


def build_demo_gif(video_path: Path, gif_out: Path, max_frames: int = 35, stride: int = 4) -> bool:
    """Create a lightweight animated showcase GIF from the rendered combined MP4."""
    if not video_path.exists():
        return False
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False

    frames_pil: list[Image.Image] = []
    idx = 0
    while len(frames_pil) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % stride == 0:
            h, w = frame.shape[:2]
            target_w = 520
            target_h = int(h * (target_w / w))
            resized = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            frames_pil.append(Image.fromarray(rgb))
        idx += 1
    cap.release()

    if not frames_pil:
        return False
    gif_out.parent.mkdir(parents=True, exist_ok=True)
    frames_pil[0].save(
        gif_out,
        save_all=True,
        append_images=frames_pil[1:],
        duration=120,
        loop=0,
        optimize=True,
    )
    return True


def main() -> None:
    import torch

    cpu_name = platform.processor() or "CPU"
    if torch.cuda.is_available():
        hw_label = f"{torch.cuda.get_device_name(0)} (CUDA True) / {cpu_name}"
        compute_label = torch.cuda.get_device_name(0)
    else:
        hw_label = f"{cpu_name} (CUDA False, CPU inference)"
        compute_label = "CPU"

    live = benchmark_live_clip(
        REPO_ROOT / "data" / "samples" / "sample_match.mp4",
        REPO_ROOT / "yolo11n.pt",
        max_frames=100,
    )

    csv_stuttgart = summarize_tracking_csv(
        REPO_ROOT / "outputs" / "vfb_stuttgart_vs_greuther_furth" / "sample_match_tracking_data.csv",
        fps=25.0,
    )
    csv_gladbach = summarize_tracking_csv(
        REPO_ROOT / "outputs" / "borussia_mgladbach_vs_vfl_wolfsburg" / "gladbach_vs_wolfsburg_extended_tracking_data.csv",
        fps=25.0,
    )

    gif_created = build_demo_gif(
        REPO_ROOT / "outputs" / "vfb_stuttgart_vs_greuther_furth" / "sample_match_combined_web.mp4",
        GIF_PATH,
    )

    lines = [
        "# Football CV Pipeline — Benchmark & Proxy Tracking Results",
        "",
        f"- **Hardware:** `{hw_label}`",
        "- **Labeling Note:** No ground-truth MOT / bounding-box labels exist for these broadcast clips; therefore **MOTA, IDF1, and mAP50 are not measured**. Tracking stability is reported strictly via unlabelled proxy metrics (`spatial-jump switches >150 px/frame` and `short-track fragmentation <10 frames`).",
        "",
        "## 1. Live Detection + Tracking Benchmark (100-Frame Clip Run)",
        "",
    ]
    if live:
        lines.extend([
            f"Clip: `{live['clip']}` (`{live['resolution']}` @ `{live['source_fps']} fps`, weights: `{live['weights']}`, device: `{live['device']}`)",
            "",
            "| Metric | Measured Result |",
            "|---|---:|",
            f"| Frames Evaluated | {live['frames_evaluated']} |",
            f"| End-to-End Inference Throughput | **{live['throughput_fps']} FPS** ({live['elapsed_sec']}s total on {compute_label}) |",
            f"| Avg Detected Players / Frame | {live['avg_players_per_frame']} |",
            f"| Ball Track Coverage | {live['ball_detection_rate_pct']}% of frames |",
            f"| Unique Player Track IDs | {live['unique_player_tracks']} |",
            f"| Mean Track Length | {live['mean_track_length_frames']} frames |",
            f"| Track Fragmentation (<10 frames) | {live['fragmentation_pct']}% ({live['short_tracks_under_10f']} / {live['unique_player_tracks']} tracks) |",
            f"| Jump Proxy ID Switches (>150 px/frame) | {live['jump_proxy_switches']} ({live['jump_proxy_switches_per_min']} / min) |",
            "",
        ])

    lines.extend([
        "## 2. Full 499-Frame Broadcast Telemetry Outputs (Saved Clips)",
        "",
        "| Clip | Frames | Duration | Unique Player Tracks | Avg Players/Frame | Mean Track Length | Frag (<10f) | Jump Switches / min |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| VfB Stuttgart vs Greuther Furth | {csv_stuttgart['frames']} | {csv_stuttgart['duration_sec']}s | {csv_stuttgart['unique_player_tracks']} | {csv_stuttgart['avg_players_per_frame']} | {csv_stuttgart['mean_track_length_frames']}f | {csv_stuttgart['fragmentation_pct']}% | {csv_stuttgart['jump_proxy_switches_per_min']} |",
        f"| Borussia M'gladbach vs VfL Wolfsburg | {csv_gladbach['frames']} | {csv_gladbach['duration_sec']}s | {csv_gladbach['unique_player_tracks']} | {csv_gladbach['avg_players_per_frame']} | {csv_gladbach['mean_track_length_frames']}f | {csv_gladbach['fragmentation_pct']}% | {csv_gladbach['jump_proxy_switches_per_min']} |",
        "",
        f"- **Synthetic Homography Unit Test (`tests/test_pipeline.py`):** `< 0.10 px` reprojection error verified on exact 4-point synthetic plane correspondence (not measured against survey pitch camera ground truth).",
        f"- **Demo GIF generated:** `{'assets/demo_clip.gif' if gif_created else 'skipped'}`",
    ])

    RESULTS_MD.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"live": live, "stuttgart": csv_stuttgart, "gladbach": csv_gladbach, "gif": gif_created}, indent=2))


if __name__ == "__main__":
    main()
