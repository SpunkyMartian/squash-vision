# Squash Vision Analytics

## Project Overview
PSA professional squash analytics platform with player tracking, ball tracking, heat maps, and match statistics. Built on RoboFlow's open-source ecosystem (Supervision, Trackers, Inference) with YOLO11 and TrackNetV3.

## Architecture
- **Monorepo** with `src/` containing all CV modules, `app/` for the Streamlit dashboard, `training/` for model training
- **Python 3.12**, **PyTorch**, **uv** for package management
- **src/ layout**: core, detection, ball, court, pose, ocr, analytics, video, pipeline

## Key Technical Decisions
- **Player Detection**: YOLO11 (Ultralytics) fine-tuned on squash footage
- **Player Tracking**: BoT-SORT via `roboflow/trackers` — handles occlusions with ReID
- **Ball Tracking**: TrackNetV3 (heatmap-based) — purpose-built for tiny fast balls
- **Court Calibration**: Manual corner clicks → OpenCV homography (cv2.getPerspectiveTransform)
- **Score OCR**: PaddleOCR on cropped scoreboard region → rally segmentation
- **Heat Maps**: supervision.HeatMapAnnotator + homography to top-down court view
- **Dashboard**: Streamlit (MVP) → FastAPI + React (production)

## Court Dimensions
- Standard squash court: 9.75m x 6.4m
- T-position: center of court at the T-line intersection

## Conventions
- Use `ruff` for linting and formatting (line length 100)
- Type hints on all public functions
- Pydantic models for all data structures in `src/core/models.py`
- Tests in `tests/` using pytest
- Training configs in `training/configs/` as YAML

## Running
- `make process VIDEO=path/to/video.mp4` — process a match video
- `make dashboard` — launch Streamlit dashboard
- `make train-detector` — fine-tune YOLO11 player detector
- `make train-tracknet` — train TrackNetV3 ball detector
