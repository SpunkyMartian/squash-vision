# Squash Vision Analytics

## Product Vision
General-purpose squash analytics engine. Upload any PSA/SquashTV match recording (or live feed), get full match analysis: player tracking, heat maps, rally segmentation, movement stats, ball tracking. Target: process 50+ hours of match footage across tournaments. Must work on any PSA broadcast without manual per-video configuration.

## Architecture
- **Monorepo** with `src/` containing all CV modules, `app/` for the Streamlit dashboard, `training/` for model training
- **Python 3.12**, **PyTorch**, **uv** for package management
- **src/ layout**: core, detection, ball, court, pose, ocr, analytics, video, pipeline

## Key Technical Decisions
- **Player Detection**: YOLO11m fine-tuned on squash footage (single class: `player`)
- **Player Tracking**: supervision ByteTrack standalone (not Ultralytics built-in BoT-SORT)
- **Ball Tracking**: TrackNetV3 (heatmap-based) — purpose-built for tiny fast balls
- **Court Calibration**: Auto-detection planned (court keypoint model). Fallback: manual 4-corner click → homography
- **Score OCR**: PaddleOCR v5 on cropped scoreboard region → rally segmentation. PSA broadcasts use consistent scoreboard position
- **Heat Maps**: supervision.HeatMapAnnotator + homography to top-down court view
- **Jersey Classification**: K-means on HSV jersey crops, auto-calibrates per video during warmup (50 frames)
- **Dashboard**: Streamlit (MVP) → FastAPI + React (production)

## Pipeline Flow
```
Video → PlayerTracker (YOLO11m + ByteTrack) → JerseyClassifier (K-means HSV)
     → CourtAutoCalibrator (keypoint model or manual fallback)
     → HomographyMapper (pixel → court coords)
     → ScoreReader (PaddleOCR v5) → RallySegmenter
     → MatchProcessor (single-pass orchestrator)
     → Output: annotated video, heat maps, match_result.json, position .npy files
```

## Court Dimensions
- Standard squash court: 6.4m wide × 9.75m long (all courts worldwide)
- T-position: (3.2m, 5.44m) — center at service line intersection

## Generalization Strategy
The following must work across any PSA broadcast without manual config:
1. **Player detection** — train on diverse venues/lighting (glass courts, traditional courts, different sponsors/branding)
2. **Court calibration** — auto-detect court corners from visible court lines. PSA broadcasts always use elevated rear camera
3. **Scoreboard OCR** — PSA/SquashTV uses consistent scoreboard format and position. ROI auto-detection for other broadcasters is future work
4. **Jersey classifier** — already generalizes (auto-calibrates per video via warmup K-means)

## Training Infrastructure
- **Dev**: MacBook Air M4 (MPS, imgsz=640 only — imgsz=1280 causes memory thrashing)
- **Training**: Azure NC-series VMs — request NC24ads_A100_v4 (A100 80GB) for serious training, NCasT4_v3 (T4 16GB) as fallback
- **Credits**: $100K Azure (Microsoft Startups)
- **Dataset**: Roboflow project (universe.roboflow.com/anviths-workspace/squash-vision)

## Conventions
- Use `ruff` for linting and formatting (line length 100)
- Type hints on all public functions
- Pydantic models for all data structures in `src/core/models.py`
- Tests in `tests/` using pytest
- Training configs in `training/configs/` as YAML
- `PYTHONPATH=src` required for all script execution

## Running
- `make process VIDEO=path/to/video.mp4` — process a match video
- `make dashboard` — launch Streamlit dashboard
- `make train-detector` — fine-tune YOLO11 player detector
- `make train-tracknet` — train TrackNetV3 ball detector
- `make test` — run tests (18 passing)
- `make lint` — ruff check

## Roadmap
1. **Player detector** — fine-tune YOLO11m on multi-venue data (current: single match, target: 10+ matches)
2. **Court auto-calibration** — keypoint model to detect 4 court corners automatically
3. **Ball tracking** — annotate + train TrackNetV3 on squash ball data
4. **Batch processing** — process multiple matches in sequence on Azure
5. **Dashboard v2** — FastAPI + React, upload video → get results
6. **Pose estimation** — YOLO11-Pose for detailed movement analysis
