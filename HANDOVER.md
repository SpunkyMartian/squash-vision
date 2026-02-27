# HANDOVER — 2026-02-27 (Session 5)

## Where You Left Off

**Fine-tuned YOLO11m locally. Waiting for Azure GPU (NCads H100 v5 or NC A100 v4) to retrain at full resolution.**

### Immediate Resume Checklist
1. **Check Azure GPU quota** — requested NCads H100 v5 (West US2/Central US) and NC24ads_A100_v4
2. **If GPU approved**: Upload repo, retrain at imgsz=1280:
   ```bash
   PYTHONPATH=src python training/scripts/train_detector.py
   # Uses training/configs/detector.yaml (batch=8, imgsz=1280)
   ```
3. **Test retrained model**: Compare both-player detection rate vs the 78.8% local result
4. **If still waiting**: Annotate more frames from different matches to improve generalization

---

## What Got Done This Session

### 1. Dead Code Cleanup
- Deleted `src/detection/team_classifier.py` — fully replaced by `JerseyClassifier` in `processor.py`
- Removed `build_player_tracks()` from `tracker.py` — unused since v4 pipeline
- Updated `detection/__init__.py` imports
- `PlayerTrack` kept in `core/models.py` (still used by analytics, movement, Rally, tests)

### 2. Dashboard Enhancements (`app/streamlit_app.py`)
- **Player name inputs** — sidebar text fields, names propagate to all labels/charts
- **Court zone distribution** — Front/Mid/Back breakdown with progress bars
- **Rally duration bar chart** — visual chart on Rallies page
- **Speed over time** — line chart for fatigue tracking (5-second windows)
- **Position Data page** — new 5th page showing .npy file stats, pixel ranges, court coordinates

### 3. Training Pipeline
- Updated `training/configs/detector.yaml` — batch 16→8 (T4 safe), hsv_s 0.7→0.3, scale 0.5→0.3, added warmup_epochs=5
- Created `training/configs/detector_local.yaml` — M4 MPS config (imgsz=640, batch=8, device=mps)
- Created `training/configs/squash_players.yaml` — dataset config for data/dataset/
- Enhanced `training/scripts/train_detector.py` — validation metrics logging, best weights output, warmup passthrough

### 4. Dataset Annotation
- Used **Roboflow Rapid** (SAM3 auto-labeling) on 458 frames
- Exported as YOLOv8 → converted polygon annotations to bounding boxes
- Split: **321 train / 91 valid / 46 test** at `data/dataset/`
- Roboflow project: universe.roboflow.com/anviths-workspace/squash-vision (v1)

### 5. Local Training (M4 MacBook Air, MPS)
- **100 epochs in 3.3 hours** at imgsz=640, batch=8
- Final metrics: **mAP50=0.969, mAP50-95=0.823, precision=98.7%, recall=91.1%**
- Best weights: `data/models/detector/squash_player_v1_local/weights/best.pt` (39MB)

### 6. Pipeline Test with Fine-Tuned Model
- **78.8% both-player detection** (up from 70.1% pretrained, +12.4% relative)
- 11.6 fps processing speed
- 6 rallies detected, distance/speed metrics consistent
- Output: `output/a9a0a384/`

### 7. Product Vision & Planning
- Updated `CLAUDE.md` — reframed as general-purpose engine for 50+ hours of PSA footage
- Created `docs/auto-calibration-plan.md` — court keypoint detection via YOLO11n-pose

---

## What Worked

1. **imgsz=640 on MPS** — 100 epochs in 3.3 hours, stable 2.5 s/batch, no memory issues
2. **Roboflow Rapid + conversion** — SAM3 auto-labeled 458 frames, polygon→bbox conversion worked cleanly
3. **Fine-tuning gains** — validation mAP50 went from ~0.10 (epoch 1) to 0.969 (epoch 100)
4. **Pipeline backward-compatible** — fine-tuned model drops in via `--model` flag, no code changes needed

## What Didn't Work

1. **imgsz=1280 on MPS** — batch=4 at 1280 initially appeared to work (smoke test passed), but memory pressure caused exponential slowdown: 1.5 it/s → 47 s/it within one epoch. Killed after 5.5 hours on epoch 1. **Root cause**: M4 unified memory thrashing under sustained GPU load
2. **Validation mAP vs real-world gap** — model achieved 96.9% mAP50 on validation but only 78.8% both-player detection in pipeline. Gap caused by:
   - Trained at 640px, inference at 1920×1080 — feature scale mismatch
   - All training data from single match — no generalization pressure
   - Validation set is same distribution as training set
3. **ultralytics output path** — `project: data/models/detector` gets prefixed with `runs/detect/` unless absolute path is used. Fixed by using absolute paths in configs

---

## Key Decisions Made

| Decision | Choice | Why |
|----------|--------|-----|
| **imgsz for local training** | 640 (not 1280) | 1280 causes MPS memory thrashing, making training take days instead of hours |
| **Azure GPU target** | NCads H100 v5 (primary), NC24ads A100 v4 (fallback) | H100 is 2-3x faster than A100, both available; ND series (multi-GPU) hard to allocate |
| **Auto-calibration approach** | YOLO11n-pose keypoint regression | Simpler than Hough lines + segmentation; single model, fast, reuses ultralytics infrastructure |
| **Scoreboard detection** | Template-based ROI scaling (not a model) | PSA/SquashTV uses consistent position; auto-scaling from 1920×1080 base is sufficient |
| **Product scope** | General-purpose engine for 50+ hours | Not just one match — must generalize across venues, lighting, players |
| **Ball tracking approach** | TrackNetV3 only (not YOLO/Roboflow) | Squash ball is 4-8px, YOLO can't detect objects that small. TrackNetV3 uses temporal frame triplets |

---

## Lessons Learned & Gotchas

1. **MPS memory thrashing is silent** — no OOM error, just exponential slowdown. First batch runs fine, then each subsequent batch gets slower. The smoke test (1 epoch) didn't catch this because the degradation is gradual.

2. **Roboflow Rapid exports polygon/segmentation labels, not bounding boxes** — even when you select "YOLOv8" format. Must convert polygon coordinates to cx/cy/w/h bounding boxes.

3. **Validation mAP is misleading for single-source datasets** — 96.9% mAP50 on held-out frames from the same video doesn't mean 96.9% on real inference. The model saw very similar frames during training.

4. **ultralytics project path quirk** — relative paths get prefixed with `runs/detect/`. Use absolute paths in YAML configs to get predictable output directories.

5. **nohup + ultralytics log buffering** — ultralytics uses `\r` for progress bars. When redirecting to a file via nohup, epoch-level progress doesn't appear until the epoch completes. Use `tr '\r' '\n'` to parse the log.

6. **Dataset YAML needs absolute path** — `path: data/dataset` doesn't resolve correctly from all working directories. Use full absolute path.

---

## Pipeline Results Comparison

### 5-minute test segment (frames 30000-45000)

| Metric | Pretrained YOLO11m | Fine-tuned (imgsz=640) |
|--------|-------------------|----------------------|
| Both-player detection | 70.1% | **78.8%** (+12.4% rel) |
| Player A positions | 9,884 | **11,421** (+16%) |
| Player B positions | 9,801 | **11,313** (+15%) |
| Processing speed | 14 fps | 11.6 fps |
| Rallies detected | 6 | 6 |
| Player A distance | 280m | 264m |
| Player B distance | 309m | 311m |
| Output directory | output/0786a2fb | output/a9a0a384 |

---

## Next Steps (Prioritized)

### When Azure GPU Arrives
1. **Retrain YOLO11m at imgsz=1280** — `training/configs/detector.yaml` is ready, just run on Azure
   - Expected: 30-60 min on A100, <15 min on H100
   - Target: >90% both-player detection in pipeline

2. **Annotate frames from more matches** — upload to Roboflow, add 200+ frames from 5+ different venues
   - Focus: different court colors, lighting, camera angles
   - This is the biggest lever for generalization

3. **Train court keypoint model** — see `docs/auto-calibration-plan.md`
   - Annotate 4 court corners on 200+ frames from 10+ matches
   - Train YOLO11n-pose
   - Integrate `CourtAutoCalibrator` into pipeline

### Without GPU
4. **Review/correct Roboflow annotations** — SAM3 auto-labels need manual QA
   - Focus on hard cases: occluded players, players near walls, overhead views
5. **Implement scoreboard ROI auto-scaling** — simple resolution-based scaling, ~1 hour
6. **Dashboard testing** — `make dashboard` with existing output data

### Medium-term
7. **TrackNetV3 ball tracking** — annotate 5000+ frames, train on GPU
8. **Process full 77-min match** — validate pipeline at scale
9. **Multi-match batch processing** — CLI support for processing multiple videos
10. **Dashboard v2** — FastAPI + React with video upload flow

---

## Important Files

### Pipeline (main code path)
```
src/pipeline/processor.py           — Single-pass orchestrator (detect+track+classify+OCR)
src/pipeline/cli.py                 — Typer CLI: process, calibrate commands
src/detection/tracker.py            — ByteTrack + camera cut detection + court filtering
src/detection/detector.py           — YOLO11 detector wrapper
```

### Training
```
training/configs/detector.yaml      — Azure/GPU config (imgsz=1280, batch=8)
training/configs/detector_local.yaml — M4 MPS config (imgsz=640, batch=8)
training/configs/squash_players.yaml — Dataset YAML (points to data/dataset/)
training/scripts/train_detector.py  — Training script with metric logging
data/dataset/{train,valid,test}/    — Annotated dataset, 458 images (gitignored)
data/models/detector/squash_player_v1_local/ — Local training output (gitignored)
```

### Core
```
src/core/models.py                  — Pydantic models + PipelineConfig
src/core/constants.py               — Court dimensions (6.4m × 9.75m), zones
src/court/homography.py             — Pixel ↔ court transforms
src/court/calibration.py            — Manual 4-corner click UI
data/calibration.json               — Saved calibration for test video (gitignored)
```

### Analytics & Dashboard
```
src/analytics/heatmap.py            — Position/comparison heat maps
src/analytics/stats.py              — T-dominance, distance, zone statistics
src/ocr/reader.py                   — PaddleOCR v5 scoreboard reader
src/ocr/rally_segmenter.py          — Score-change rally detection
app/streamlit_app.py                — Streamlit dashboard (5 pages)
```

### Planning
```
docs/auto-calibration-plan.md       — Court keypoint detection design
CLAUDE.md                           — Project instructions + product vision
```

### Output
```
output/0786a2fb/                    — Pretrained model run (70.1% both-player)
output/a9a0a384/                    — Fine-tuned model run (78.8% both-player)
  match_result.json                 — Full analytics JSON
  player_{a,b}_positions.npy        — Position logs
  heatmap_{player_a,player_b,comparison}.jpg
  annotated.mp4
```

---

## How to Run

```bash
# Process with fine-tuned model
PYTHONPATH=src PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
  uv run python -m pipeline.cli process "/path/to/video.mp4" \
  --model data/models/detector/squash_player_v1_local/weights/best.pt \
  --calibration data/calibration.json \
  --start-time 600 --duration 300 \
  --scoreboard-roi "400,930,1500,980"

# Process with pretrained model (baseline comparison)
PYTHONPATH=src PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
  uv run python -m pipeline.cli process "/path/to/video.mp4" \
  --calibration data/calibration.json \
  --start-time 600 --duration 300

# Train on Azure/GPU
PYTHONPATH=src python training/scripts/train_detector.py \
  --config training/configs/detector.yaml

# Train locally (M4 MPS)
PYTHONPATH=src python training/scripts/train_detector.py \
  --config training/configs/detector_local.yaml

# Dashboard
make dashboard

# Tests
make test
```

---

## Environment
- **Dev**: MacBook Air M4 (MPS — imgsz=640 only, 1280 causes thrashing)
- **Training target**: Azure NCads H100 v5 or NC24ads A100 v4 (quota pending)
- **Credits**: $100K Azure (Microsoft Startups)
- **Python**: 3.12.12 (uv), PyTorch 2.10.0, ultralytics 8.4.16, supervision 0.27.0
- **Roboflow**: universe.roboflow.com/anviths-workspace/squash-vision (v1, 458 images)
- **GitHub**: github.com/SpunkyMartian/squash-vision (MIT)
- **Tests**: 18 passing, ruff clean
- **Test video**: Elias v Coll, Tournament of Champions 2026, 1920×1080 @ 50fps
