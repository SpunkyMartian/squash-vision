# Squash Vision Analytics

Player tracking, ball tracking, and heat maps for PSA professional squash.

## Features

- **Player Detection & Tracking** — YOLO11 + BoT-SORT with jersey-color player identification
- **Ball Tracking** — TrackNetV3 heatmap-based detection with Kalman filter interpolation
- **Court Calibration** — Manual corner annotation → homography pixel-to-court mapping
- **Heat Maps** — Player position, shot placement, ball bounce, and movement flow maps
- **Match Analytics** — T-position dominance, distance covered, rally stats, speed metrics
- **Score OCR** — Automatic score extraction from broadcast overlays
- **Annotated Video** — Bounding boxes, ball trails, mini-map, speed indicators
- **Web Dashboard** — Streamlit-based match analysis interface

## Quick Start

```bash
# Install dependencies
make install-dev

# Calibrate court corners (interactive)
uv run python -m pipeline.cli calibrate path/to/video.mp4

# Process a match
uv run python -m pipeline.cli process path/to/video.mp4

# Launch dashboard
make dashboard
```

## Tech Stack

| Component | Tool |
|---|---|
| Player Detection | YOLO11 (Ultralytics) |
| Player Tracking | BoT-SORT |
| Ball Detection | TrackNetV3 |
| Court Mapping | OpenCV Homography |
| Score OCR | PaddleOCR |
| Heat Maps | Supervision + OpenCV |
| Dashboard | Streamlit |
| Framework | PyTorch |

## Project Structure

```
src/
├── core/          # Data models, constants, court template
├── detection/     # Player detection + tracking (YOLO11 + BoT-SORT)
├── ball/          # Ball detection (TrackNetV3) + trajectory analysis
├── court/         # Court calibration + homography mapping
├── pose/          # Pose estimation (YOLO11-Pose)
├── ocr/           # Score extraction + rally segmentation
├── analytics/     # Heat maps + match statistics
├── video/         # Video I/O + annotation overlays
└── pipeline/      # End-to-end processing orchestration

app/               # Streamlit web dashboard
training/          # Model training scripts + configs
tests/             # Unit tests
```

## License

MIT
