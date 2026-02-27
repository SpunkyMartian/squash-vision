# Court Auto-Calibration Plan

## Problem
Currently, court calibration requires manually clicking 4 corners on the first frame of each video. This doesn't scale to 50+ hours of match footage. We need automatic court corner detection that works across PSA/SquashTV broadcasts from different venues.

## What's Consistent Across PSA Broadcasts
- **Camera**: Always elevated, behind the back glass wall (standard SquashTV setup)
- **Court lines**: Yellow/white lines always visible — service line, half-court line, service boxes, out lines
- **Court dimensions**: Always 6.4m × 9.75m (WSF standard)
- **Scoreboard**: SquashTV uses consistent position and format (bottom center)
- **Glass courts**: Most PSA events use glass courts with LED line lighting

## What Varies
- Camera height and angle (different venues have different camera rigs)
- Court floor color/texture (wood, synthetic, painted)
- Lighting conditions (arena lighting, TV lighting)
- Court line brightness/color (LED vs painted, yellow vs white)
- Advertising boards/branding around the court

## Approach: Court Keypoint Detection

Train a small keypoint regression model to directly predict the 4 court corner pixel coordinates from a single frame.

### Why Keypoints Over Line Detection

| Approach | Pros | Cons |
|----------|------|------|
| **Hough lines** | No training needed | Fragile — sponsor logos, glass reflections, audience create false lines |
| **Court segmentation + line fitting** | More robust | Two-stage, complex, slow |
| **Keypoint regression (chosen)** | Single model, fast, end-to-end | Needs training data, but easy to annotate |

### Architecture

**Model**: YOLO11n-pose (nano, keypoint variant) or a simple ResNet18 with 4-keypoint head
- Input: single frame (resized to 640×640)
- Output: 4 keypoints (x, y) — the 4 court corners in pixel coords
- Lightweight — runs in <10ms, no overhead to the pipeline

**Why YOLO11-pose**: Ultralytics already supports keypoint detection. We can reuse the same training infrastructure. The model predicts bounding box + keypoints — we'd have one "court" class with 4 keypoints.

### Training Data

**Annotation approach**: For each training frame, annotate:
1. A bounding box around the entire visible court area
2. 4 keypoints: front-left, front-right, back-right, back-left (same order as manual calibration)

**Data needed**: ~200-500 frames from 10-20 different matches/venues
- Can reuse existing training frames (just add keypoint annotations)
- Each match only needs 5-10 frames (court doesn't move)
- Prioritize variety: different venues, lighting, camera angles

**Annotation tool**: Roboflow supports keypoint annotation (skeleton projects)

### Extended Keypoints (Optional)

For higher accuracy, detect 8 points instead of 4:
1. Front-left corner
2. Front-right corner
3. Back-right corner
4. Back-left corner
5. Short-line left (service line meets left wall)
6. Short-line right (service line meets right wall)
7. T-position (center of court)
8. Half-court at back wall

More keypoints → more robust homography via RANSAC (handles 1-2 occluded points).

### Pipeline Integration

```python
class CourtAutoCalibrator:
    """Automatic court corner detection for homography calibration."""

    def __init__(self, model_path: str = "court_keypoints.pt"):
        self.model = YOLO(model_path)

    def detect_corners(self, frame: np.ndarray) -> CalibrationData | None:
        """Detect court corners in a single frame.

        Returns CalibrationData if confident, None if detection fails.
        Uses average of first N overhead frames for robustness.
        """
        results = self.model.predict(frame, conf=0.5)
        if not results or len(results[0].keypoints) == 0:
            return None

        keypoints = results[0].keypoints.xy[0]  # shape: (4, 2)
        pixel_points = [(float(kp[0]), float(kp[1])) for kp in keypoints]
        court_points = [
            (0.0, 0.0),      # front-left
            (6.4, 0.0),      # front-right
            (6.4, 9.75),     # back-right
            (0.0, 9.75),     # back-left
        ]

        return CalibrationData(
            pixel_points=pixel_points,
            court_points=court_points,
            image_width=frame.shape[1],
            image_height=frame.shape[0],
        )

    def calibrate_from_video(
        self, video_path: str, n_frames: int = 10
    ) -> CalibrationData | None:
        """Average court corner predictions over N frames for stability."""
        # Sample N overhead frames, predict corners on each,
        # average the keypoint positions for robust calibration
        ...
```

### Fallback Strategy

```
1. Try auto-detection on first overhead frame
2. If confident (all 4 keypoints detected, confidence > 0.7):
   → Use automatically, log to console
3. If low confidence or partial detection:
   → Show detected corners overlaid on frame in dashboard
   → Let user adjust/correct via drag UI
4. If no detection:
   → Fall back to manual 4-corner click (current approach)
```

### Dashboard Integration

Add a "Calibration" step to the upload flow:
1. User uploads video
2. System extracts first overhead frame
3. Auto-detect court corners → show preview with corners overlaid
4. User can accept or drag corners to adjust
5. Save calibration → proceed with processing

This is better UX than the current OpenCV popup — it lives in the Streamlit dashboard.

## Scoreboard Auto-Detection

### PSA/SquashTV Consistency
SquashTV broadcasts have a **consistent scoreboard format and position** (bottom center, ~400-1500px x-range, ~930-980px y-range at 1080p). This means:

### Approach: Template-Based ROI with Verification

Rather than training a scoreboard detector model, use a simpler approach:

```python
# Default PSA/SquashTV scoreboard position (1920x1080)
DEFAULT_SCOREBOARD_ROI = (400, 930, 1500, 980)

# Scale for different resolutions
def get_scoreboard_roi(width: int, height: int) -> tuple[int, int, int, int]:
    """Scale default ROI to actual video resolution."""
    sx = width / 1920
    sy = height / 1080
    return (
        int(400 * sx), int(930 * sy),
        int(1500 * sx), int(980 * sy),
    )
```

**Verification**: On the first OCR read, check if we get valid player names/scores. If not, try sliding the ROI vertically ±50px and re-check. This handles slight variations across broadcasts.

**Future**: If supporting non-PSA broadcasts (club cameras, other tours), train a small scoreboard detection model. But for PSA, template-based scaling is sufficient.

## Implementation Priority

| Step | What | Effort | Dependency |
|------|------|--------|------------|
| 1 | Scoreboard ROI auto-scaling | 1 hour | None — can do now |
| 2 | Annotate court corners on 200+ frames from 10+ matches | 2-3 hours | Need match footage |
| 3 | Train YOLO11n-pose court keypoint model | 1 hour (on A100) | Step 2, Azure GPU |
| 4 | Integrate CourtAutoCalibrator into pipeline | 2 hours | Step 3 |
| 5 | Dashboard calibration UI (preview + adjust) | 3-4 hours | Step 4 |
| 6 | Multi-frame averaging for robust calibration | 1 hour | Step 4 |

**Total**: ~10-12 hours of work, most of which is annotation + model training.
