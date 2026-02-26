# HANDOVER — 2026-02-27 (Session 5)

## Where You Left Off

**The dataset is annotated and ready. The training pipeline is configured. You are waiting for Azure GPU access to fine-tune YOLO11m.**

### Immediate Resume Checklist
1. **Check Azure quota request** — NC-series VM with NVIDIA GPU (T4 or better)
2. **If approved**: Upload repo to Azure VM, then:
   ```bash
   PYTHONPATH=src python training/scripts/train_detector.py
   ```
   This trains YOLO11m on 321 annotated squash frames (100 epochs, early stopping at 20). Should take ~30-60 min on a T4.
3. **If still waiting**: See "What You Can Do Without GPU" below
4. **After training**: Replace `yolo11m.pt` with `data/models/detector/squash_player_v1/weights/best.pt` in the pipeline config, re-process the 5-min segment, and compare detection rates

### What You Can Do Without GPU
- **Review annotations** — Open Roboflow project (universe.roboflow.com/anviths-workspace/squash-vision) and verify bounding box quality, especially on hard frames (occluded players, overhead views)
- **Annotate more frames** — The 460 frames are auto-labeled by SAM3. Manual review + correction will improve quality. Focus on frames where only 1 player was detected (35% of overhead frames)
- **Dashboard testing** — `make dashboard` now has 5 pages including zone distribution, fatigue tracking, and position data
- **Process different video segments** — Try other parts of the match to test pipeline robustness

---

## What Got Done This Session

### 1. Dead Code Cleanup
- Deleted `src/detection/team_classifier.py` — fully replaced by `JerseyClassifier` in `processor.py`
- Removed `build_player_tracks()` from `tracker.py` — unused since v4 pipeline computes analytics directly from position logs
- Cleaned up imports in `detection/__init__.py`
- `PlayerTrack` model kept in `core/models.py` (still used by analytics, movement analysis, Rally model, tests)

### 2. Dashboard Enhancements (`app/streamlit_app.py`)
- **Player name inputs** — sidebar text fields, names propagate to all labels and charts
- **Court zone distribution** — Front/Mid/Back breakdown with progress bars (requires calibration data)
- **Rally duration bar chart** — visual bar chart on the Rallies page
- **Speed over time** — line chart on Statistics page for fatigue tracking (5-second windows)
- **Position Data page** — new 5th page showing .npy file stats (pixel ranges, frame coverage, court coordinate stats)

### 3. Training Pipeline Prepared
- **`training/configs/detector.yaml`** — batch 16→8 (T4 safe at imgsz 1280), hsv_s 0.7→0.3, scale 0.5→0.3 (squash court is fixed scale), added `warmup_epochs: 5`
- **`training/configs/squash_players.yaml`** — dataset config pointing to `data/dataset/` with train/valid/test splits
- **`training/scripts/train_detector.py`** — now returns best weights path, logs validation metrics (precision, recall, mAP50, mAP50-95), passes warmup_epochs to trainer

### 4. Dataset Annotated and Converted
- Used **Roboflow Rapid** (SAM3 auto-labeling) to annotate 458 frames
- Exported as YOLOv8 format from Roboflow with 70/20/10 split
- Converted polygon/segmentation labels to bounding box format
- **Final dataset** at `data/dataset/`:

| Split | Images | Annotations | Per Image |
|-------|--------|-------------|-----------|
| Train | 321    | 582         | 1.8       |
| Valid | 91     | 161         | 1.8       |
| Test  | 46     | 77          | 1.7       |

---

## Local Mac Training (M4 MacBook Air)

Training locally on MPS is possible but slow:
- **Estimated time**: 8-15 hours for 100 epochs (vs ~30-60 min on T4 GPU)
- **Memory**: M4 Air has unified memory — imgsz=1280 with batch=8 may OOM. Use batch=2 or imgsz=640
- **MPS backend**: PyTorch MPS works but ~5-8x slower than CUDA T4 for YOLO training
- **Recommendation**: Only train locally if Azure access is delayed >1 week. Use `device: mps` and `batch: 2` in detector.yaml

---

## Pipeline Architecture

```
Video → PlayerTracker (YOLO11m + ByteTrack) → JerseyClassifier (K-means HSV)
     → HomographyMapper (pixel → court coords) → ScoreReader (PaddleOCR v5)
     → MatchProcessor (single-pass orchestrator)
     → Output: annotated.mp4, heat maps, match_result.json, position .npy files
```

### Key Pipeline Numbers (Pre-Fine-Tune Baseline)
| Metric | Value |
|--------|-------|
| Both-player detection | 70.1% (YOLO11m pretrained) |
| Processing speed | 14 fps (M4 MacBook Air) |
| Rallies detected (5 min) | 6 |
| Score OCR accuracy | 97% |
| Distance per player | ~56-62m/min |

### Target After Fine-Tuning
- Both-player detection: **>90%** (up from 70.1%)
- Biggest gap: 35% of overhead frames have only 1 player detected

---

## Important Files

### Pipeline
```
src/pipeline/processor.py       — Single-pass orchestrator (detect+track+classify+OCR)
src/pipeline/cli.py             — Typer CLI: process, calibrate commands
src/detection/tracker.py        — ByteTrack + camera cut detection + court filtering
src/detection/detector.py       — YOLO11 detector wrapper
```

### Training
```
training/configs/detector.yaml        — YOLO11m fine-tuning hyperparameters
training/configs/squash_players.yaml  — Dataset config (points to data/dataset/)
training/scripts/train_detector.py    — Training script with metric logging
data/dataset/{train,valid,test}/      — Annotated dataset (gitignored)
data/training_frames/                 — Raw extracted frames (gitignored)
```

### Core
```
src/core/models.py              — Pydantic models + PipelineConfig
src/core/constants.py           — Court dimensions (6.4m x 9.75m), zones
src/court/homography.py         — Pixel ↔ court coordinate transforms
data/calibration.json           — Saved 4-corner calibration (gitignored)
```

### Analytics & Dashboard
```
src/analytics/heatmap.py        — Position/comparison heat maps
src/analytics/stats.py          — T-dominance, distance, zone statistics
src/ocr/reader.py               — PaddleOCR v5 scoreboard reader
src/ocr/rally_segmenter.py      — Score-change rally detection
app/streamlit_app.py            — Streamlit dashboard (5 pages)
```

### Output
```
output/<match_id>/
  match_result.json             — Full analytics JSON
  player_{a,b}_positions.npy    — Position logs (frame_idx, pixel_x, pixel_y)
  heatmap_{player_a,player_b,comparison}.jpg
  annotated.mp4
```

---

## How to Run

```bash
# Process a video segment
PYTHONPATH=src PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
  uv run python -m pipeline.cli process \
  "/path/to/video.mp4" \
  --calibration data/calibration.json \
  --start-time 600 --duration 300 \
  --scoreboard-roi "400,930,1500,980"

# Launch dashboard
make dashboard

# Train detector (needs GPU)
PYTHONPATH=src python training/scripts/train_detector.py

# Run tests
make test

# Court calibration (interactive)
PYTHONPATH=src uv run python -m pipeline.cli calibrate "/path/to/video.mp4" --frame 30000
```

---

## Next Steps (Prioritized)

1. **Fine-tune YOLO11m** on Azure (waiting for GPU quota)
2. **Evaluate fine-tuned model** — re-process 5-min segment, compare detection rates
3. **Process full 77-min match** — ~80 min at 14 fps
4. **Ball tracking** — annotate ~5000 frames for TrackNetV3 training
5. **SigLIP team classifier** — upgrade from HSV K-means for robustness across matches
6. **OCR optimization** — PaddleOCR mobile model or template matching

---

## Environment

- **Dev**: MacBook Air M4
- **Training**: Azure NC-series VM (pending), $100K Azure credits
- **Python**: 3.12.12 (uv), PyTorch 2.10.0, ultralytics 8.4.16, supervision 0.27.0
- **Roboflow project**: universe.roboflow.com/anviths-workspace/squash-vision (v1, 458 images)
- **GitHub**: github.com/SpunkyMartian/squash-vision (MIT)
- **Tests**: 18 passing, ruff clean
- **Test video**: Elias v Coll, Tournament of Champions 2026, 1920x1080 @ 50fps, glass court
