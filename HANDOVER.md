# HANDOVER - 2026-02-26 (Session 3)

## Session Summary

Continued from Session 2 which achieved 70.1% both-player detection with the v4 test script. This session **completed all 4 handover priorities** (court calibration, heat maps, score OCR, rally segmentation) and then **integrated the proven v4 approach into the main pipeline** — rewriting `tracker.py`, `processor.py`, `cli.py`, and the Streamlit dashboard. The pipeline now runs end-to-end: a single CLI command produces annotated video, heat maps, rally data, and player analytics.

**Repo**: https://github.com/SpunkyMartian/squash-vision

---

## What Got Done

### 1. Court Calibration — Homography from 4-Corner Clicks
- Interactive OpenCV UI (`src/court/calibration.py`) used to click 4 court corners on frame 30000
- Corners: FL(557,574), FR(1368,574), BR(1598,1072), BL(320,1073)
- T-position correctly maps to pixel (961, 796) — verified with overlay visualization
- Calibration saved to `data/calibration.json`
- Perspective is correct: front wall 811px wide, back wall 1278px wide (closer to camera)

### 2. Heat Map Generation — First Real Court-Coordinate Heat Maps
- Transformed 21,701 pixel positions → court coordinates using homography
- Generated 6 heat map images in `data/test_output_v4/`:
  - `heatmap_elias.jpg` / `heatmap_coll.jpg` — individual JET colormaps
  - `heatmap_comparison.jpg` — side-by-side (HOT vs OCEAN)
  - `heatmap_combined.jpg` — both players overlaid (red=Elias, blue=Coll)
  - `flow_elias.jpg` / `flow_coll.jpg` — movement trail maps
- **Key findings**: Both players concentrated behind the T (length-heavy play). Elias favors back-left, Coll favors back-center/right. Very little front-court activity in this segment.
- Average positions: Elias at (2.54, 7.37)m, Coll at (2.89, 6.77)m — both 1-2m behind T

### 3. Score OCR — PaddleOCR v5 with Breaking API Changes
- PaddleOCR v5 has **breaking API changes** from previous versions:
  - `use_gpu`, `use_angle_cls`, `show_log` parameters **removed**
  - `ocr()` method **deprecated** → use `predict()` instead
  - Results accessed via dict: `r['rec_texts']`, `r['rec_scores']` (not attributes)
  - Must set `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True` to skip slow connectivity check
- Updated `src/ocr/reader.py` with new API and correct scoreboard parsing
- **97% detection rate** on overhead frames (292/300 sampled frames)
- **Scoreboard format decoded**: `ELIAS [games_a] ● [point_a - point_b] [games_b] COLL`
  - Colored boxes = games won, center = current game point score, ● = serve indicator
- Best ROI for 1920x1080: `(400, 930, 1500, 980)`
- OCR speed: ~0.5 fps (1.85s per frame on M4) — acceptable for sampling every 50 frames

### 4. Rally Segmentation — Score Change Detection
- Tested `src/ocr/rally_segmenter.py` on first 5 min of gameplay
- **6 rallies detected** with correct score progression: 1-0 → 2-0 → 2-1 → 2-2 → 3-2 → 4-2 → 4-3
- Rally durations: avg 34.5s, range 17-68s (realistic for Elias vs Coll)
- Winner detection working: 3 rallies to Elias, 3 to Coll
- `min_rally_duration_s=3.0` filters noise effectively

### 5. Full Pipeline Integration — v4 Approach Wired into Main Pipeline
Complete rewrite of the detection/tracking pipeline:

**`src/detection/tracker.py`** — Rewritten from scratch:
- Replaced Ultralytics BoT-SORT with supervision ByteTrack standalone
- Uses `model.predict()` at conf=0.20 (not `model.track()`)
- Added `is_overhead_view()` — detects blue court color in upper frame region
- Added `is_inside_court()` + `filter_court_detections()` — court region filter
- Automatic tracker reset after camera cuts
- `DEFAULT_COURT_REGION` = `{x_min: 250, x_max: 1670, y_min: 200, y_max: 960}`

**`src/pipeline/processor.py`** — Major rewrite:
- Single-pass frame processing (detect + track + classify + OCR in one loop)
- `JerseyClassifier` class embedded — warmup-based K-means with auto-calibration
- Per-detection player identity (not per-track-ID) — balanced position counts
- Integrated OCR sampling every N frames for rally segmentation
- Automatic heat map generation with calibration data
- Distance computation with jitter filtering (subsample to 2fps, 0.2m min movement, 1s max gap)
- Rich console output with 4-step progress logging

**`src/core/models.py`** — `PipelineConfig` updated:
- `detector_confidence`: 0.5 → 0.20
- Removed `tracker_type` (always ByteTrack now)
- Added: `start_time_s`, `duration_s`, `lost_track_buffer`, `minimum_consecutive_frames`, `court_region`, `ocr_sample_interval`, `save_positions`, `save_heatmaps`

**`src/pipeline/cli.py`** — Enhanced CLI:
- Added `--start-time`, `--duration`, `--no-ocr`, `--scoreboard-roi` options
- Confidence default updated to 0.20

**`app/streamlit_app.py`** — Dashboard rewritten:
- Loads real match results from `output/` directory
- 4 pages: Overview, Heat Maps, Rallies, Statistics
- Overview: detection stats, player metrics, annotated video player
- Heat Maps: side-by-side comparison, individual player heat maps
- Rallies: table with score progression, winner distribution, duration stats
- Statistics: player comparison (detections, distance, speed, T-dominance)

**`Makefile`** — Updated:
- `make process` supports `CALIBRATION=` and `ARGS=` variables
- Added `make calibrate` target

### 6. Distance Computation Bugs Fixed
- **Bug 1**: `build_player_tracks()` grouped by track ID → imbalanced counts (3641 vs 431)
  - **Fix**: Compute analytics directly from per-detection position logs (balanced: 2049 vs 1937)
- **Bug 2**: Raw per-frame distances accumulated bounding box jitter → 4203m in 60s (impossibly high)
  - **Fix**: Subsample to ~2fps, skip frame gaps >1s (camera cuts), ignore movements <0.2m
  - Result: 35-66m per player per minute (realistic for professional squash)

---

## Pipeline Test Results (Session 3)

**1-minute test** (frames 30000-33000, overhead gameplay):
| Metric | Value |
|--------|-------|
| Both players detected | 68.5% |
| Processing speed | 15.9 fps |
| Player A positions | 2,049 |
| Player B positions | 1,937 |
| Player A distance | 35m |
| Player B distance | 66m |
| Rallies detected | 2 |
| Heat maps generated | 3 (A, B, comparison) |
| Tests passing | 18/18 |

---

## What Worked

1. **PaddleOCR v5** — once API changes were figured out, 97% accuracy with high confidence scores. The 3x upscaling trick is critical for small scoreboard text.
2. **Court calibration overlay** — drawing court lines via homography on the original frame instantly validates if corners were clicked correctly.
3. **Single-pass pipeline** — much more efficient than multi-pass. Detection + tracking + classification + OCR all happen in one frame loop.
4. **Position-based analytics** — computing distance/speed from position logs (not track objects) gives balanced, correct results regardless of track ID fragmentation.
5. **Distance jitter filtering** — subsampling to 2fps + 0.2m minimum movement eliminates bounding box noise while preserving real movement.

## What Didn't Work / Known Issues

1. **`build_player_tracks()` is now unused** — the old track-ID-based grouping produced wildly imbalanced results (3641 vs 431 detections). The new position-based analytics bypass it entirely. The function still exists in `tracker.py` but isn't called by the pipeline.

2. **T-dominance is very low (0.3-4.4%)** — this could be accurate for this segment (both players were mostly in the back half). But the 1.5m radius threshold for "near T" might need tuning, or the position data might have a slight bias toward the back of the court.

3. **OCR speed is slow (0.5 fps)** — PaddleOCR v5 takes ~1.85s per frame on M4. For a full match, sampling every 50 frames (1s) over 77 minutes would need ~4600 OCR calls = ~2.4 hours just for OCR. Consider:
   - Sampling less frequently (every 150 frames / 3 seconds)
   - Only running OCR when a score change is expected (e.g., after a rally ends)
   - Using a lighter PaddleOCR model (mobile vs server)

4. **Heat map positions skew toward back of court** — average Y positions are 6.7-7.4m from front wall (out of 9.75m). This is partly real (length-heavy play), but could also be affected by using bounding box center vs foot position for the homography transform.

5. **`src/detection/team_classifier.py` is now partially redundant** — the pipeline uses its own embedded `JerseyClassifier` class in `processor.py` (warmup-based, per-frame). The module in `team_classifier.py` still works for batch classification but isn't used by the pipeline.

---

## Key Decisions Made

| Decision | Choice | Why |
|----------|--------|-----|
| **Pipeline architecture** | Single-pass (not multi-pass) | More efficient; detection + tracking + classification in one frame loop |
| **Analytics source** | Position logs (not track objects) | Track ID fragmentation makes track-based grouping unreliable |
| **Distance computation** | Subsample 2fps + 0.2m threshold | Raw per-frame distances accumulate bounding box jitter → nonsensical values |
| **OCR sampling rate** | Every 50 frames (1s) | Balances OCR speed (slow) with score change detection granularity |
| **Scoreboard format** | `[games_a] [points] [games_b]` | Decoded from visual inspection: colored boxes = games, center = current game score |
| **PaddleOCR preprocessing** | 3x upscale + no binary threshold | Upscaling critical for small text; binary threshold actually hurts with colorful scoreboard |
| **Court corners** | Manual 4-point click | Automated detection not reliable enough for glass courts with LED lines |

---

## Lessons Learned & Gotchas

1. **PaddleOCR v5 is a breaking change** — the API is completely different from v4. No `use_gpu`, no `ocr()` method, results are dict-accessed via `r['rec_texts']`. The `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True` env var is essential to avoid a 30-second connectivity check on every init.

2. **Scoreboard ROI must be precise** — initial crops were too far left. The PSA broadcast scoreboard is perfectly centered at the bottom. ROI `(400, 930, 1500, 980)` for 1920x1080.

3. **Bounding box jitter creates fake distance** — at 50fps, tiny bbox fluctuations add up to thousands of meters per minute. Must subsample and threshold. Professional squash players cover ~25-50m per minute of play.

4. **Track ID grouping is a trap** — with 28 fragmenting track IDs for 2 players, any analytics grouped by track ID will be wrong. Always use per-detection player classification as the source of truth.

5. **`PYTHONPATH=src` is required** — all imports use bare module names (`from core.models import ...`), so `PYTHONPATH=src` must be set for CLI and script execution.

6. **`sv.VideoSink` must be used as context manager** — the pipeline uses `sink.__enter__()` / `sink.__exit__()` manually to support conditional video output (when `--no-video` is used).

---

## Next Steps (Prioritized)

### Immediate

1. **Process a longer segment (5-10 minutes)** — validate the pipeline at scale
   - Command: `PYTHONPATH=src PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True uv run python -m pipeline.cli process "/Users/anvith/Downloads/Semi Finals - Diego Elias v Paul Coll - SQUASHTV.mp4" --calibration data/calibration.json --start-time 600 --duration 300 --scoreboard-roi "400,930,1500,980" --output output`
   - Expected: ~20 min processing time, ~10 rallies, comprehensive heat maps

2. **RF-DETR evaluation** — quick comparison test
   - Install: `uv pip install rfdetr`
   - Write a quick test script similar to `scripts/quick_test_conf.py` but with RF-DETR-M
   - Compare both-player detection rate at conf=0.20 on same 1-minute segment
   - If significantly better, adopt for fine-tuning phase

3. **Annotate training data** — start building a squash-specific dataset
   - Use Roboflow or CVAT to annotate 500+ frames
   - Focus on hard cases: overlapping players, players near walls, lunging poses
   - Export in YOLO format for fine-tuning

### Short-term

4. **Fine-tune detector** on squash data (target: >90% both-player detection)
   - RF-DETR-M if evaluation shows improvement, otherwise YOLO11m
   - Training machine: ASUS laptop with NVIDIA GPU or Azure ($100K credits)
   - Config template: `training/configs/detector.yaml`

5. **SigLIP team classifier** — upgrade from HSV K-means
   - Pattern from roboflow/sports soccer example
   - SigLIP embeddings + UMAP + KMeans → handles varied lighting, jersey patterns
   - Would make classifier more robust across different matches/tournaments

6. **OCR optimization** — speed up score reading
   - Try PaddleOCR mobile model instead of server model
   - Or switch to direct template matching for the scoreboard (faster than OCR)
   - Consider only sampling OCR when overhead view changes or at rally boundaries

### Medium-term

7. **Ball tracking** — annotate ~5000 frames, train TrackNetV3
   - Modules ready: `src/ball/tracknet.py`, `src/ball/trajectory.py`, `src/ball/speed.py`
8. **Pose estimation** — integrate YOLO11-Pose for movement analysis
9. **Process full 77-minute match** — estimated ~80 min at 16 fps (without video output)
10. **Streamlit dashboard polish** — real-time processing progress, video seek to rally start

---

## Important Files Map

### Pipeline (the main code path)
```
src/pipeline/processor.py      — Single-pass orchestrator: detect+track+classify+OCR per frame
src/pipeline/cli.py            — Typer CLI: `process` and `calibrate` commands
src/detection/tracker.py       — ByteTrack + camera cut detection + court filtering
src/detection/detector.py      — YOLO11 detector wrapper (used by tracker internally)
```

### Core Data Models
```
src/core/models.py             — ALL data models + PipelineConfig (updated this session)
src/core/constants.py          — Court dimensions, reference points, zones
src/core/court.py              — 2D court renderer (512x780px at 80px/m)
```

### Court Calibration
```
src/court/calibration.py       — Interactive OpenCV 4-corner click UI
src/court/homography.py        — Pixel ↔ court coordinate transforms
data/calibration.json          — SAVED calibration for the test video
```

### Analytics & Visualization
```
src/analytics/heatmap.py       — Position/comparison/flow heat maps
src/analytics/stats.py         — T-dominance, distance, rally/zone statistics
```

### OCR & Rally Detection
```
src/ocr/reader.py              — PaddleOCR v5 scoreboard reader (UPDATED this session)
src/ocr/rally_segmenter.py     — Score-change-based rally boundary detection
```

### Dashboard
```
app/streamlit_app.py           — Streamlit MVP: overview, heat maps, rallies, stats
```

### Video I/O
```
src/video/annotator.py         — Multi-layer frame annotation (boxes, trails, minimap)
src/video/reader.py            — VideoReader with metadata extraction
```

### Classification (partially redundant)
```
src/detection/team_classifier.py — Batch K-means classifier (not used by pipeline; pipeline has its own JerseyClassifier)
```

### Test Scripts (development, not part of pipeline)
```
scripts/quick_test_v4.py       — V4 standalone: the original proven approach (70.1% detection)
scripts/quick_test_conf.py     — Confidence threshold comparison tool
scripts/quick_test_v3.py       — V3 with K-means (17.5%, deprecated by v4)
```

### Output (from pipeline test run)
```
output/<match_id>/
  match_result.json            — Full analytics: stats, player data, rally list
  player_a_positions.npy       — Position log (frame_idx, pixel_x, pixel_y)
  player_b_positions.npy       — Position log
  heatmap_player_a.jpg         — Individual heat map
  heatmap_player_b.jpg         — Individual heat map
  heatmap_comparison.jpg       — Side-by-side comparison
  annotated.mp4                — Annotated video (if --no-video not used)
```

### Earlier test outputs (session 2)
```
data/test_output_v4/
  tracked_v4.mp4               — 5 min annotated video from v4 test (647MB)
  elias_positions.npy          — 11,330 positions
  coll_positions.npy           — 10,371 positions
  heatmap_*.jpg                — Heat maps generated this session
```

---

## Test Video Reference

**File**: `/Users/anvith/Downloads/Semi Finals - Diego Elias v Paul Coll - SQUASHTV.mp4`
- **Tournament**: Sprott Tournament of Champions 2026, Grand Central Terminal, New York
- **Resolution**: 1920x1080 @ 50fps
- **Duration**: 77.5 minutes (232,646 frames), 3.1GB
- **Camera**: Fixed elevated behind back glass wall (standard PSA broadcast)
- **Court**: Glass court with cyan LED court lines, wood floor
- **Players**: Diego Elias (dark green/charcoal kit, V≈97) vs Paul Coll (maroon "ROWE" kit, V≈110)
- **Ball**: White
- **Scoreboard**: Bottom center, ROI `(400, 930, 1500, 980)`
  - Format: `ELIAS [games_a] ● [point_a - point_b] [games_b] COLL`
- **Gameplay starts**: ~10 minutes in (frame 30000)
- **Overhead frames**: ~82% of gameplay footage

---

## Environment

- **Dev machine**: MacBook Air M4
- **Training machine**: ASUS gaming laptop (Ryzen 9 + NVIDIA GPU)
- **Cloud**: $100K Azure credits (Microsoft Startups)
- **Python**: 3.12.12 (via uv)
- **Key packages**: torch 2.10.0, ultralytics 8.4.16, supervision 0.27.0, paddleocr (v5), lap 0.5.13
- **GitHub**: https://github.com/SpunkyMartian/squash-vision (public, MIT)
- **18 tests passing**, ruff clean

---

## How to Run the Pipeline

```bash
# Court calibration (interactive — click 4 corners)
PYTHONPATH=src uv run python -m pipeline.cli calibrate \
  "/Users/anvith/Downloads/Semi Finals - Diego Elias v Paul Coll - SQUASHTV.mp4" \
  --frame 30000

# Process a segment with all features
PYTHONPATH=src PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
  uv run python -m pipeline.cli process \
  "/Users/anvith/Downloads/Semi Finals - Diego Elias v Paul Coll - SQUASHTV.mp4" \
  --calibration data/calibration.json \
  --start-time 600 --duration 300 \
  --scoreboard-roi "400,930,1500,980" \
  --output output

# Launch Streamlit dashboard
make dashboard

# Run tests
make test
```
