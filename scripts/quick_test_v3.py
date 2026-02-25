"""Quick test v3: K-means jersey classifier + tracker reset on camera cuts.

Key improvements over v2:
- K-means clustering for jersey color (auto-calibrates, no hardcoded thresholds)
- Resets YOLO tracker on camera-cut transitions to reduce ID fragmentation
- Expanded court ROI to catch players near back wall
- Longer run (5 minutes) for stability testing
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
OUTPUT_DIR = Path("data/test_output_v3")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START_TIME_S = 10 * 60  # gameplay starts ~10 min in
DURATION_S = 5 * 60     # 5 minutes of gameplay

# Expanded court boundary (wider than v2 to catch players near walls)
COURT_REGION = {
    "x_min": 250,   # was 280 — wider left margin
    "x_max": 1670,  # was 1640 — wider right margin
    "y_min": 200,   # was 220 — slightly higher for front wall lunges
    "y_max": 960,   # was 920 — catches players near back wall
}

# Jersey classifier warm-up: collect crops for this many overhead frames before classifying
WARMUP_FRAMES = 50


class JerseyClassifier:
    """K-means based jersey color classifier.

    Collects jersey crops during a warm-up phase, then uses K-means (k=2)
    to find the two player color clusters. Classifies new detections by
    nearest cluster center.
    """

    def __init__(self, warmup_frames: int = WARMUP_FRAMES):
        self.warmup_frames = warmup_frames
        self.warmup_features: list[np.ndarray] = []
        self.warmup_count = 0
        self.calibrated = False
        self.cluster_centers: np.ndarray | None = None
        # Index into cluster_centers: 0 = Elias (darker), 1 = Coll (lighter/redder)
        self.elias_cluster: int = 0
        self.coll_cluster: int = 1

    def extract_jersey_features(self, frame: np.ndarray, bbox: np.ndarray) -> np.ndarray | None:
        """Extract HSV color features from the jersey region of a detection."""
        x1, y1, x2, y2 = bbox.astype(int)
        # Upper body crop (top 40% — jersey area)
        jersey_y2 = y1 + int((y2 - y1) * 0.4)
        # Also trim sides by 15% to avoid background bleed
        w = x2 - x1
        margin = int(w * 0.15)
        crop = frame[
            max(0, y1) : max(0, jersey_y2),
            max(0, x1 + margin) : max(0, x2 - margin),
        ]

        if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 5:
            return None

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # Use mean H, S, V as features
        mean_hsv = hsv.mean(axis=(0, 1))
        return mean_hsv

    def add_warmup_sample(self, features: np.ndarray) -> None:
        """Add a sample during the warm-up phase."""
        self.warmup_features.append(features)

    def tick_warmup(self) -> None:
        """Increment the warm-up frame counter and calibrate if ready."""
        self.warmup_count += 1
        if self.warmup_count >= self.warmup_frames and len(self.warmup_features) >= 10:
            self._calibrate()

    def _calibrate(self) -> None:
        """Run K-means on collected samples to find the two player clusters."""
        features = np.array(self.warmup_features, dtype=np.float32)

        # K-means with k=2
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, labels, centers = cv2.kmeans(
            features, 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS
        )
        self.cluster_centers = centers

        # Assign player names: Elias wears darker kit (lower V channel)
        # Centers shape: (2, 3) for [H, S, V]
        if centers[0][2] < centers[1][2]:
            # Cluster 0 is darker → Elias
            self.elias_cluster = 0
            self.coll_cluster = 1
        else:
            self.elias_cluster = 1
            self.coll_cluster = 0

        self.calibrated = True
        print(f"\n  [Classifier] Calibrated on {len(features)} samples")
        print(f"    Elias cluster (dark):  H={centers[self.elias_cluster][0]:.0f} "
              f"S={centers[self.elias_cluster][1]:.0f} V={centers[self.elias_cluster][2]:.0f}")
        print(f"    Coll cluster (maroon): H={centers[self.coll_cluster][0]:.0f} "
              f"S={centers[self.coll_cluster][1]:.0f} V={centers[self.coll_cluster][2]:.0f}")

    def classify(self, features: np.ndarray) -> str:
        """Classify a detection as Elias or Coll."""
        if not self.calibrated or self.cluster_centers is None:
            return "?"

        # Distance to each cluster center
        dists = np.linalg.norm(self.cluster_centers - features, axis=1)
        nearest = int(np.argmin(dists))

        if nearest == self.elias_cluster:
            return "Elias"
        else:
            return "Coll"


def is_overhead_view(frame: np.ndarray) -> bool:
    """Detect if the current frame is the overhead court view vs a close-up."""
    h, w = frame.shape[:2]
    roi = frame[int(h * 0.05) : int(h * 0.3), int(w * 0.25) : int(w * 0.75)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, (100, 50, 50), (135, 255, 255))
    blue_ratio = blue_mask.sum() / (255 * blue_mask.size)
    return blue_ratio > 0.15


def is_inside_court(bbox: np.ndarray) -> bool:
    """Check if a detection's bottom-center is inside the court region."""
    x_center = (bbox[0] + bbox[2]) / 2
    y_bottom = bbox[3]
    return (
        COURT_REGION["x_min"] < x_center < COURT_REGION["x_max"]
        and COURT_REGION["y_min"] < y_bottom < COURT_REGION["y_max"]
    )


def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    start_frame = int(START_TIME_S * fps)
    end_frame = min(int((START_TIME_S + DURATION_S) * fps), total_video_frames)
    total_frames = end_frame - start_frame

    print(f"Video: {width}x{height} @ {fps}fps ({total_video_frames} total frames)")
    print(f"Processing frames {start_frame}-{end_frame} ({total_frames} frames, {DURATION_S}s)")
    print(f"Court ROI: x=[{COURT_REGION['x_min']},{COURT_REGION['x_max']}] "
          f"y=[{COURT_REGION['y_min']},{COURT_REGION['y_max']}]")

    model = YOLO("yolo11m.pt")
    classifier = JerseyClassifier(warmup_frames=WARMUP_FRAMES)

    # Annotators with player-specific colors
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_thickness=2, text_scale=0.6)
    trace_annotator = sv.TraceAnnotator(thickness=2, trace_length=80)

    output_path = str(OUTPUT_DIR / "tracked_v3.mp4")
    video_info = sv.VideoInfo(
        width=width, height=height, fps=int(fps), total_frames=total_frames
    )

    # Stats tracking
    stats = {
        "overhead_frames": 0,
        "closeup_frames": 0,
        "both_detected": 0,
        "one_detected": 0,
        "none_detected": 0,
        "elias_frames": 0,
        "coll_frames": 0,
        "tracker_resets": 0,
        "unique_track_ids": set(),
    }

    print("\nRunning v3: K-means classifier + tracker reset on camera cuts...")
    start_time = time.time()
    frame_count = 0
    was_closeup = False  # track camera-cut transitions

    with sv.VideoSink(output_path, video_info) as sink:
        cap = cv2.VideoCapture(VIDEO_PATH)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        while cap.isOpened() and frame_count < total_frames:
            ret, frame = cap.read()
            if not ret:
                break

            annotated = frame.copy()

            # Check camera angle
            overhead = is_overhead_view(frame)
            if not overhead:
                stats["closeup_frames"] += 1
                was_closeup = True
                cv2.putText(
                    annotated, "CLOSE-UP (skipping)",
                    (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2,
                )
                sink.write_frame(annotated)
                frame_count += 1
                continue

            stats["overhead_frames"] += 1

            # Reset tracker after camera cut (close-up → overhead transition)
            if was_closeup:
                model.predictor = None  # forces Ultralytics to re-init tracker
                stats["tracker_resets"] += 1
                was_closeup = False

            # Run YOLO tracking
            results = model.track(
                frame, conf=0.4, classes=[0],
                tracker="botsort.yaml", persist=True, verbose=False,
            )[0]

            detections = sv.Detections.from_ultralytics(results)

            # Filter: only keep detections inside the court
            if len(detections) > 0:
                court_mask = np.array(
                    [is_inside_court(bbox) for bbox in detections.xyxy]
                )
                detections = detections[court_mask]

            # Filter: keep top 2 by area (largest = actual players, not artifacts)
            if len(detections) > 2:
                areas = (detections.xyxy[:, 2] - detections.xyxy[:, 0]) * (
                    detections.xyxy[:, 3] - detections.xyxy[:, 1]
                )
                top_idx = np.argsort(-areas)[:2]
                detections = detections[top_idx]

            # Track detection counts
            n_players = len(detections)
            if n_players >= 2:
                stats["both_detected"] += 1
            elif n_players == 1:
                stats["one_detected"] += 1
            else:
                stats["none_detected"] += 1

            # Collect track IDs
            if detections.tracker_id is not None:
                for tid in detections.tracker_id:
                    stats["unique_track_ids"].add(int(tid))

            # Classify players by jersey color
            labels = []
            for i in range(len(detections)):
                features = classifier.extract_jersey_features(frame, detections.xyxy[i])
                conf = (
                    float(detections.confidence[i])
                    if detections.confidence is not None
                    else 0
                )
                tid = (
                    int(detections.tracker_id[i])
                    if detections.tracker_id is not None
                    else -1
                )

                if features is not None:
                    if not classifier.calibrated:
                        # Warm-up: collect samples
                        classifier.add_warmup_sample(features)
                        player = "?"
                    else:
                        player = classifier.classify(features)
                else:
                    player = "?"

                labels.append(f"{player} (ID:{tid}, {conf:.2f})")

                if player == "Elias":
                    stats["elias_frames"] += 1
                elif player == "Coll":
                    stats["coll_frames"] += 1

            # Tick warm-up counter (once per overhead frame)
            if not classifier.calibrated:
                classifier.tick_warmup()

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
                annotated = label_annotator.annotate(
                    annotated, detections, labels=labels
                )

            # Status overlay
            status = "CALIBRATING" if not classifier.calibrated else "TRACKING"
            cv2.putText(
                annotated,
                f"{status} | Players: {n_players} | Resets: {stats['tracker_resets']}",
                (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
            )

            sink.write_frame(annotated)
            frame_count += 1

            if frame_count % 250 == 0:
                elapsed = time.time() - start_time
                fps_actual = frame_count / elapsed
                pct = frame_count / total_frames * 100
                print(
                    f"  Frame {frame_count}/{total_frames} ({pct:.0f}%) "
                    f"@ {fps_actual:.1f} fps | "
                    f"IDs: {len(stats['unique_track_ids'])} | "
                    f"Resets: {stats['tracker_resets']}"
                )

        cap.release()

    elapsed = time.time() - start_time
    fps_actual = frame_count / elapsed

    # Print results
    print(f"\n{'='*60}")
    print(" Quick Test v3 Results")
    print(f"{'='*60}")
    print(f"Processed: {frame_count} frames in {elapsed:.1f}s ({fps_actual:.1f} fps)")
    print("\n--- Camera ---")
    oh = stats["overhead_frames"]
    cu = stats["closeup_frames"]
    print(f"  Overhead: {oh} ({oh/frame_count*100:.1f}%)")
    print(f"  Close-up: {cu} ({cu/frame_count*100:.1f}%)")
    print(f"  Tracker resets: {stats['tracker_resets']}")
    print("\n--- Detection (overhead frames only) ---")
    if oh > 0:
        print(f"  Both players: {stats['both_detected']} ({stats['both_detected']/oh*100:.1f}%)")
        print(f"  One player:   {stats['one_detected']} ({stats['one_detected']/oh*100:.1f}%)")
        print(f"  No players:   {stats['none_detected']} ({stats['none_detected']/oh*100:.1f}%)")
    print(f"  Unique track IDs: {len(stats['unique_track_ids'])} (ideal: 2)")
    print("\n--- Classification ---")
    print(f"  Elias detections: {stats['elias_frames']}")
    print(f"  Coll detections:  {stats['coll_frames']}")
    print(f"\nOutput: {output_path}")

    # Save annotated samples at various timestamps
    cap = cv2.VideoCapture(output_path)
    sample_points = [0, total_frames // 6, total_frames // 3, total_frames // 2,
                     2 * total_frames // 3, 5 * total_frames // 6, total_frames - 1]
    for i, t in enumerate(sample_points):
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(t, frame_count - 1))
        ret, frame = cap.read()
        if ret:
            cv2.imwrite(str(OUTPUT_DIR / f"annotated_v3_{i}.jpg"), frame)
    cap.release()
    print(f"Saved {len(sample_points)} annotated sample frames")


if __name__ == "__main__":
    main()
