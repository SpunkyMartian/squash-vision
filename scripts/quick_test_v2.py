"""Quick test v2: improved detection with court-area filtering.

Improvements over v1:
- Filters detections to only those inside the court area
- Detects camera angle changes (close-ups vs overhead view)
- Better player identification via jersey color
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

VIDEO_PATH = "/Users/anvith/Downloads/Semi Finals - Diego Elias v Paul Coll - SQUASHTV.mp4"
OUTPUT_DIR = Path("data/test_output_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START_TIME_S = 10 * 60
DURATION_S = 30

# Approximate court bounding region in pixels (from the overhead view)
# Excludes the audience/sponsor areas outside the glass walls
# Estimated from the 10min frame: court occupies roughly the center
COURT_REGION = {
    "x_min": 280,   # left glass wall
    "x_max": 1640,  # right glass wall
    "y_min": 220,   # front wall area
    "y_max": 920,   # back wall / near camera
}


def is_overhead_view(frame: np.ndarray) -> bool:
    """Detect if the current frame is the overhead court view vs a close-up.

    The overhead view has the blue front wall in the upper portion.
    Close-ups are much brighter/warmer and show players filling the frame.
    """
    # Check the top-center region for the distinctive blue front wall
    h, w = frame.shape[:2]
    roi = frame[int(h * 0.05):int(h * 0.3), int(w * 0.25):int(w * 0.75)]

    # The overhead view has strong blue tones in the front wall
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Blue hue range: 100-130 in OpenCV HSV
    blue_mask = cv2.inRange(hsv, (100, 50, 50), (135, 255, 255))
    blue_ratio = blue_mask.sum() / (255 * blue_mask.size)

    return blue_ratio > 0.15  # if >15% of the top region is blue, it's overhead


def is_inside_court(bbox: np.ndarray) -> bool:
    """Check if a detection's bottom-center is inside the court region."""
    x_center = (bbox[0] + bbox[2]) / 2
    y_bottom = bbox[3]
    return (
        COURT_REGION["x_min"] < x_center < COURT_REGION["x_max"]
        and COURT_REGION["y_min"] < y_bottom < COURT_REGION["y_max"]
    )


def classify_player_color(frame: np.ndarray, bbox: np.ndarray) -> str:
    """Classify a player's jersey as 'dark' (Elias) or 'maroon' (Coll)."""
    x1, y1, x2, y2 = bbox.astype(int)
    # Upper body crop (jersey area: top 40%)
    jersey_y2 = y1 + int((y2 - y1) * 0.4)
    crop = frame[max(0, y1):max(0, jersey_y2), max(0, x1):max(0, x2)]

    if crop.size == 0:
        return "unknown"

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mean_hue = hsv[:, :, 0].mean()
    mean_sat = hsv[:, :, 1].mean()
    mean_val = hsv[:, :, 2].mean()

    # Coll wears maroon/red (hue ~0-10 or 170-180, high saturation)
    # Elias wears dark/black (low value, low saturation)
    if mean_val < 80:
        return "Elias"  # dark kit
    elif (mean_hue < 15 or mean_hue > 160) and mean_sat > 50:
        return "Coll"  # maroon/red
    elif mean_sat < 40 and mean_val < 120:
        return "Elias"  # dark desaturated
    else:
        return "Coll"


def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    start_frame = int(START_TIME_S * fps)
    end_frame = int((START_TIME_S + DURATION_S) * fps)
    total_frames = end_frame - start_frame

    print(f"Video: {width}x{height} @ {fps}fps")
    print(f"Processing frames {start_frame}-{end_frame} ({total_frames} frames, {DURATION_S}s)")

    model = YOLO("yolo11m.pt")

    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_thickness=2, text_scale=0.6)
    trace_annotator = sv.TraceAnnotator(thickness=2, trace_length=80)

    output_path = str(OUTPUT_DIR / "tracked_v2.mp4")
    video_info = sv.VideoInfo(width=width, height=height, fps=int(fps), total_frames=total_frames)

    overhead_count = 0
    closeup_count = 0
    elias_frames = 0
    coll_frames = 0

    print(f"\nRunning detection + tracking with court filtering...")
    start_time = time.time()
    frame_count = 0

    with sv.VideoSink(output_path, video_info) as sink:
        cap = cv2.VideoCapture(VIDEO_PATH)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        while cap.isOpened() and frame_count < total_frames:
            ret, frame = cap.read()
            if not ret:
                break

            annotated = frame.copy()

            # Check if this is the overhead view
            overhead = is_overhead_view(frame)
            if overhead:
                overhead_count += 1
            else:
                closeup_count += 1
                # Draw "CLOSE-UP" indicator and skip tracking
                cv2.putText(
                    annotated, "CLOSE-UP (skipping)",
                    (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2,
                )
                sink.write_frame(annotated)
                frame_count += 1
                continue

            # Run YOLO tracking
            results = model.track(
                frame, conf=0.4, classes=[0],
                tracker="botsort.yaml", persist=True, verbose=False,
            )[0]

            detections = sv.Detections.from_ultralytics(results)

            # Filter: only keep detections inside the court
            if len(detections) > 0:
                court_mask = np.array([is_inside_court(bbox) for bbox in detections.xyxy])
                detections = detections[court_mask]

            # Filter: keep top 2 by area
            if len(detections) > 2:
                areas = (detections.xyxy[:, 2] - detections.xyxy[:, 0]) * \
                        (detections.xyxy[:, 3] - detections.xyxy[:, 1])
                top_idx = np.argsort(-areas)[:2]
                detections = detections[top_idx]

            # Classify players by jersey color
            labels = []
            for i in range(len(detections)):
                player = classify_player_color(frame, detections.xyxy[i])
                conf = float(detections.confidence[i]) if detections.confidence is not None else 0
                tid = int(detections.tracker_id[i]) if detections.tracker_id is not None else -1
                labels.append(f"{player} (ID:{tid}, {conf:.2f})")

                if player == "Elias":
                    elias_frames += 1
                elif player == "Coll":
                    coll_frames += 1

            # Draw court boundary
            cv2.rectangle(
                annotated,
                (COURT_REGION["x_min"], COURT_REGION["y_min"]),
                (COURT_REGION["x_max"], COURT_REGION["y_max"]),
                (0, 255, 0), 1,
            )

            # Annotate
            if detections.tracker_id is not None and len(detections) > 0:
                annotated = trace_annotator.annotate(annotated, detections)
            if len(detections) > 0:
                annotated = box_annotator.annotate(annotated, detections)
            if labels:
                annotated = label_annotator.annotate(annotated, detections, labels=labels)

            # View indicator
            cv2.putText(
                annotated, f"OVERHEAD | Players: {len(detections)}",
                (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
            )

            sink.write_frame(annotated)
            frame_count += 1

            if frame_count % 100 == 0:
                elapsed = time.time() - start_time
                fps_actual = frame_count / elapsed
                print(f"  Frame {frame_count}/{total_frames} ({fps_actual:.1f} fps)")

        cap.release()

    elapsed = time.time() - start_time
    fps_actual = frame_count / elapsed

    print(f"\nDone! {frame_count} frames in {elapsed:.1f}s ({fps_actual:.1f} fps)")
    print(f"\n--- Results ---")
    print(f"Overhead view frames: {overhead_count} ({overhead_count/frame_count*100:.1f}%)")
    print(f"Close-up frames: {closeup_count} ({closeup_count/frame_count*100:.1f}%)")
    print(f"Elias detected in: {elias_frames} frames")
    print(f"Coll detected in: {coll_frames} frames")
    print(f"Output: {output_path}")

    # Save annotated samples
    cap = cv2.VideoCapture(output_path)
    for i, t in enumerate([0, total_frames // 4, total_frames // 2, 3 * total_frames // 4]):
        cap.set(cv2.CAP_PROP_POS_FRAMES, t)
        ret, frame = cap.read()
        if ret:
            cv2.imwrite(str(OUTPUT_DIR / f"annotated_v2_{i}.jpg"), frame)
    cap.release()
    print("Saved 4 annotated sample frames")


if __name__ == "__main__":
    main()
