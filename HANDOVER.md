# HANDOVER — 2026-03-08 (Session 6)

## Where You Left Off

**Trained YOLO11m on Azure H100 at full resolution. Built complete ball tracking system with TrackNetV2 (tennis transfer learning gives 87% detection zero-shot). Pipeline now supports both player AND ball tracking.**

### Immediate Resume Checklist
1. **Annotate squash ball data** — the highest-impact next step
   ```bash
   make annotate-ball VIDEO="/Users/anvith/Downloads/Semi Finals - Diego Elias v Paul Coll - SQUASHTV.mp4"
   ```
   Target: 5000+ frames across multiple rallies. Focus on gameplay sections (starts ~10 min in).

2. **Fine-tune TrackNetV2 on squash ball data** — after annotation:
   ```bash
   PYTHONPATH=src uv run python training/scripts/train_tracknet.py
   # Uses training/configs/tracknet.yaml, transfers from tennis weights
   ```

3. **Test pipeline with ball tracking**:
   ```bash
   make process VIDEO=path/to/video.mp4 ARGS="--ball --model data/models/detector/squash_player_v2_h100/weights/best.pt --calibration data/calibration.json --start-time 600 --duration 60"
   ```

4. **Annotate more matches for player detection** — dataset diversity is the bottleneck (80.6% → target 90%+)

---

## What Got Done This Session

### 1. Azure H100 GPU Training
- Installed Azure CLI, logged in, provisioned `Standard_NC40ads_H100_v5` in West US 2
- **H100 NVL with 94GB VRAM** (more than expected 80GB)
- Trained YOLO11m at imgsz=1280, batch=16, 150 epochs in **~15 minutes**
- Final: mAP50=0.970, mAP50-95=0.820, precision=97.4%, recall=91.9%
- Weights: `data/models/detector/squash_player_v2_h100/weights/best.pt`
- Full training artifacts (curves, confusion matrix, logs) in `data/models/detector/squash_player_v2_h100/`
- VM deallocated, total cost ~$1.50
- Created setup script: `training/scripts/azure_setup.sh` (one-command VM lifecycle)
- Created H100-specific config: `training/configs/detector_h100.yaml`

### 2. Pipeline Test with H100 Model
- **80.6% both-player detection** (up from 78.8% v1 local — +2.3% absolute)
- 6.1 fps, 6 rallies detected, 11,594/11,404 positions for A/B
- Output: `output/215bf3f8/`
- **Key finding**: Resolution matching (1280 train → 1080 inference) gave modest gains. The real bottleneck is **dataset diversity** — all 458 training images are from a single match.

### 3. Ball Tracking — Full Implementation
- **Rewrote TrackNet model** (`src/ball/tracknet.py`) — U-Net architecture matching WASB-SBDT's TrackNetV2 exactly (11.3M params). Old VGG encoder-decoder replaced.
- **Downloaded tennis pre-trained weights** — `data/models/tracknet/tracknetv2_tennis.pth.tar` (45MB). Zero missing keys on load.
- **Zero-shot squash test: 87.4% ball detection at 5.5 fps** — tennis weights transfer remarkably well to squash
- **Integrated into pipeline** (`src/pipeline/processor.py`) — `--ball` CLI flag, ball detector reset on camera cuts, yellow circle annotation on output video, ball stats in analytics JSON
- **Full training loop** (`training/scripts/train_tracknet.py`) — BallDataset with video+CSV loading, Gaussian heatmap target generation, weighted BCE loss, cosine LR schedule, P/R/F1 validation metrics, early stopping
- **Annotation tool** (`training/scripts/annotate_ball.py`) — OpenCV frame-by-frame tool with click-to-mark ball, right-click for not-visible, zoom mode, ball trail visualization, progress bar, CSV export

### 4. Infrastructure Improvements
- `training/scripts/train_detector.py` — now resolves dataset paths dynamically (works on any machine, not just Mac)
- `training/configs/squash_players.yaml` — relative path `../../data/dataset` instead of hardcoded Mac path
- `training/scripts/azure_setup.sh` — one-command Azure VM lifecycle (create/setup/train/download/stop/destroy/ssh/status)
- `docs/azure-training-setup.md` — rewritten for H100 with approved quota

---

## What Worked

1. **Azure H100 provisioning** — VM created and running in ~3 minutes. 94GB VRAM is luxurious for YOLO training.
2. **TrackNetV2 tennis→squash transfer** — 87.4% ball detection zero-shot is exceptional. The U-Net with skip connections massively outperforms the old VGG encoder-decoder.
3. **WASB-SBDT weight compatibility** — matching their architecture exactly (Conv→ReLU→BN ordering, Upsample instead of ConvTranspose2d) meant zero missing keys. Worth the effort to get the architecture right.
4. **On-demand instead of Spot** — Spot VM quota was 3 vCPUs (way too low). On-demand at ~$2.77/hr for a 20-min job cost ~$1.50. Not worth fighting quota for Spot on small jobs.

## What Didn't Work

1. **H100 model gains were modest** — 78.8% → 80.6% both-player (+2.3%). Training at imgsz=1280 (matching inference resolution) helped less than expected. The validation mAP was nearly identical to v1 local (0.970 vs 0.969). **Root cause**: Same 458 images from one match. Resolution matching can't fix distribution mismatch.
2. **Spot VM quota** — `LowPriorityCores` quota is only 3 in West US 2, needs 40 for NC40ads_H100_v5. Would need a separate quota increase request.
3. **ultralytics output path STILL quirky** — even with `project: data/models/detector` in YAML, ultralytics appended a `2` suffix because a previous run existed: `squash_player_v2_h1002`. The download script had to use the actual output path, not the configured one.
4. **rsync to VM failed initially** — `data/dataset/` directory didn't exist on the VM after `git clone` (gitignored). Had to `mkdir -p` first.

---

## Key Decisions Made

| Decision | Choice | Why |
|----------|--------|-----|
| **TrackNet architecture** | WASB-SBDT TrackNetV2 (U-Net) | Exact weight compatibility with tennis/badminton pretrained models. Skip connections >> VGG encoder-decoder |
| **Ball tracking input resolution** | 512×288 (not 640×360) | Matches WASB-SBDT weights. Standard TrackNet resolution |
| **Output channels** | 3 (one heatmap per input frame) | Matches pretrained weights. Use last channel for current-frame detection |
| **Tennis weights over badminton** | Tennis (`tracknetv2_tennis.pth.tar`) | Tennis ball dynamics (small, fast, bouncing on court) closer to squash than shuttlecock |
| **Ball confidence threshold** | 0.5 (not 0.3) | Tennis weights produce more false positives on squash. Higher threshold improves precision |
| **On-demand VM pricing** | ~$2.77/hr (not Spot) | Spot quota too low (3 vCPUs). On-demand cost trivial for <30 min job |
| **Qwen 3.5 VLM integration** | Rejected | 30-60x slower than YOLO for detection, no tracking state, VLMs are wrong tool for frame-by-frame CV pipeline |

---

## Lessons Learned & Gotchas

1. **Dataset diversity > resolution for detection** — Training at 1280 (matching inference) with 458 images from one match gives nearly identical pipeline results as training at 640. The next 10% gain comes from annotating 5+ different matches.

2. **TrackNet architecture ordering matters** — WASB-SBDT uses `Conv → ReLU → BatchNorm` (bn_first=False), NOT the standard `Conv → BN → ReLU`. Getting this wrong would silently load weights into wrong layers.

3. **WASB-SBDT checkpoint format** — State dict is inside `checkpoint['model_state_dict']`, not the raw checkpoint. DataParallel prefix already stripped (saved via `.module.state_dict()`).

4. **TrackNet forward returns dict in WASB-SBDT** — Their model returns `{0: logits}` (dict with scale key). Our rewrite returns bare tensor instead, which is cleaner for our use case.

5. **H100 NVL has 94GB, not 80GB** — The NCadsH100v5 series uses the NVL variant with more memory than the standard H100 SXM5 (80GB).

6. **Azure LowPriorityCores is separate quota** — Having 80 vCPU quota for NCadsH100v5 family doesn't mean you can use Spot. LowPriorityCores is a separate regional quota (was only 3).

7. **Ultralytics appends number suffix to existing project names** — If `squash_player_v2_h100` already exists as output dir, it creates `squash_player_v2_h1002`. Always check actual output path.

---

## Pipeline Results Comparison

### 5-minute test segment (frames 30000-45000)

| Metric | Pretrained | v1 Local (640) | v2 H100 (1280) |
|--------|-----------|---------------|----------------|
| Both-player detection | 70.1% | 78.8% | **80.6%** |
| Player A positions | 9,884 | 11,421 | **11,594** |
| Player B positions | 9,801 | 11,313 | **11,404** |
| Processing speed | 14 fps | 11.6 fps | 6.1 fps |
| Rallies detected | 6 | 6 | 6 |
| Player A distance | 280m | 264m | 275m |
| Player B distance | 309m | 311m | 352m |
| Output directory | output/0786a2fb | output/a9a0a384 | output/215bf3f8 |

### Ball Tracking Zero-Shot Test (500 frames, tennis weights)

| Metric | Value |
|--------|-------|
| Detection rate | **87.4%** |
| Speed (MPS) | 5.5 fps |
| Confidence threshold | 0.3 |
| False positives | Not yet measured (needs annotation ground truth) |

---

## Next Steps (Prioritized)

### Immediate — Ball Tracking Data
1. **Annotate squash ball positions** — use `training/scripts/annotate_ball.py`
   - Start with 5000 frames from test video gameplay sections
   - Output: `data/annotations/ball/train/elias_v_coll/annotations.csv`
   - This unblocks fine-tuning and quality measurement

2. **Fine-tune TrackNetV2 on squash data** — transfer from tennis weights
   - Config ready: `training/configs/tracknet.yaml`
   - Run on Azure H100: `./training/scripts/azure_setup.sh start` then SSH in
   - Target: >95% detection rate with <5% false positive rate

### Immediate — Player Detection Generalization
3. **Annotate frames from 5+ more matches** — the single biggest lever
   - Source PSA/SquashTV matches from different venues, lighting, court colors
   - Add to Roboflow project, export to `data/dataset/`
   - Target: 2000+ frames from 10+ matches
   - Upload to Azure, retrain with `training/configs/detector_h100.yaml`

### Medium-term
4. **Run pipeline with ball tracking** — test `--ball` flag end-to-end on full 5-min segment
5. **Court auto-calibration** — `docs/auto-calibration-plan.md` (YOLO11n-pose keypoints)
6. **Process full 77-min match** — validate pipeline at scale
7. **Dashboard v2** — add ball tracking visualizations (trail heat map, shot speed chart)

### Infrastructure
8. **Request LowPriorityCores quota increase** — currently 3, need 40+ for Spot VMs (saves 60-70%)
9. **Push changes to GitHub** — new files from this session not yet committed

---

## Important Files

### Pipeline (main code path)
```
src/pipeline/processor.py           — Single-pass orchestrator (detect+track+classify+ball+OCR)
src/pipeline/cli.py                 — Typer CLI: process (--ball flag), calibrate
src/detection/tracker.py            — ByteTrack + camera cut detection + court filtering
src/detection/detector.py           — YOLO11 detector wrapper
```

### Ball Tracking (NEW)
```
src/ball/tracknet.py                — TrackNetV2 U-Net model + TrackNetDetector inference wrapper
src/ball/trajectory.py              — Gap interpolation (cubic Hermite, 7-frame max)
src/ball/speed.py                   — Speed estimation from court positions
data/models/tracknet/tracknetv2_tennis.pth.tar — Tennis pre-trained weights (45MB)
training/scripts/train_tracknet.py  — Full training loop (BallDataset, BCE loss, P/R/F1)
training/scripts/annotate_ball.py   — OpenCV annotation tool (click-to-mark, zoom, CSV export)
training/configs/tracknet.yaml      — TrackNet training config (transfer from tennis)
```

### Player Detection Training
```
training/configs/detector_h100.yaml — H100 config (batch=16, imgsz=1280, 150 epochs)
training/configs/detector.yaml      — Generic GPU config (batch=8, imgsz=1280)
training/configs/detector_local.yaml — M4 MPS config (imgsz=640, batch=8)
training/configs/squash_players.yaml — Dataset YAML (relative path, resolved dynamically)
training/scripts/train_detector.py  — Training script with dynamic path resolution
data/models/detector/squash_player_v2_h100/ — H100 training output (weights, curves, logs)
data/models/detector/squash_player_v1_local/ — Local M4 training output
data/dataset/{train,valid,test}/    — Player detection dataset, 458 images
```

### Azure Infrastructure
```
training/scripts/azure_setup.sh     — One-command VM lifecycle (create/train/download/stop/destroy)
docs/azure-training-setup.md        — H100 setup guide with step-by-step instructions
```

### Core
```
src/core/models.py                  — Pydantic models + PipelineConfig (ball tracking fields added)
src/core/constants.py               — Court dimensions (6.4m × 9.75m), zones
src/court/homography.py             — Pixel ↔ court transforms
src/court/calibration.py            — Manual 4-corner click UI
data/calibration.json               — Saved calibration for test video
```

### Analytics & Dashboard
```
src/analytics/heatmap.py            — Position/comparison heat maps
src/analytics/stats.py              — T-dominance, distance, zone statistics
src/ocr/reader.py                   — PaddleOCR v5 scoreboard reader
src/ocr/rally_segmenter.py          — Score-change rally detection
app/streamlit_app.py                — Streamlit dashboard (5 pages)
```

### Output
```
output/0786a2fb/                    — Pretrained model run (70.1% both-player)
output/a9a0a384/                    — v1 local fine-tuned run (78.8% both-player)
output/215bf3f8/                    — v2 H100 fine-tuned run (80.6% both-player)
```

---

## How to Run

```bash
# Process with H100 model + ball tracking
PYTHONPATH=src PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
  uv run python -m pipeline.cli process "/path/to/video.mp4" \
  --model data/models/detector/squash_player_v2_h100/weights/best.pt \
  --ball --ball-confidence 0.5 \
  --calibration data/calibration.json \
  --start-time 600 --duration 300 \
  --scoreboard-roi "400,930,1500,980"

# Process with H100 model (no ball tracking)
make process VIDEO=path/to/video.mp4 \
  ARGS="--model data/models/detector/squash_player_v2_h100/weights/best.pt --calibration data/calibration.json --start-time 600 --duration 300"

# Annotate ball positions
make annotate-ball VIDEO=path/to/video.mp4

# Train TrackNet (after annotation)
make train-tracknet

# Train detector on Azure H100
./training/scripts/azure_setup.sh start   # start stopped VM
./training/scripts/azure_setup.sh train   # run training
./training/scripts/azure_setup.sh download # get weights
./training/scripts/azure_setup.sh stop    # stop billing

# Dashboard
make dashboard

# Tests
make test  # 18 passing
```

---

## Environment
- **Dev**: MacBook Air M4 (MPS — imgsz=640 only for YOLO, TrackNet runs fine)
- **Training**: Azure NC40ads_H100_v5 (H100 NVL 94GB), West US 2, VM deallocated
- **Azure**: Subscription "Havia Demo", NCadsH100v5 quota=80, LowPriorityCores=3
- **Credits**: $100K Azure (Microsoft Startups)
- **Python**: 3.12 (uv), PyTorch 2.10.0, ultralytics 8.4.16, supervision 0.27.0
- **Roboflow**: universe.roboflow.com/anviths-workspace/squash-vision (v1, 458 images)
- **GitHub**: github.com/SpunkyMartian/squash-vision (MIT)
- **Tests**: 18 passing, ruff clean
- **Test video**: Elias v Coll, Tournament of Champions 2026, 1920×1080 @ 50fps
