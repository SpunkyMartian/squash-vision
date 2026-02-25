"""Quick test v4: supervision ByteTrack + low confidence + decoupled identity.

Key changes from v3:
- model.predict() at conf=0.20 instead of model.track() at 0.40
- Supervision ByteTrack (standalone) with high track_buffer for camera-cut survival
- minimum_consecutive_frames=3 to filter spurious tracks
- Player identity (Elias/Coll) decoupled from track ID via jersey classifier
- Per-player position logging for future heat maps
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
OUTPUT_DIR = Path("data/test_output_v4")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START_TIME_S = 10 * 60
DURATION_S = 5 * 60  # 5 minutes

DETECTION_CONF = 0.20
PERSON_CLASS = 0

COURT_REGION = {
    "x_min": 250,
    "x_max": 1670,
    "y_min": 200,
    "y_max": 960,
}

WARMUP_FRAMES = 50

# Player-specific colors (BGR)
COLOR_ELIAS = (0, 200, 0)     # green
COLOR_COLL = (0, 80, 255)     # orange-red
COLOR_UNKNOWN = (180, 180, 180)  # gray


class JerseyClassifier:
    """K-means jersey color classifier with auto-calibration."""

    def __init__(self, warmup_frames: int = WARMUP_FRAMES):
        self.warmup_frames = warmup_frames
        self.warmup_features: list[np.ndarray] = []
        self.warmup_count = 0
        self.calibrated = False
        self.cluster_centers: np.ndarray | None = None
        self.elias_cluster: int = 0
        self.coll_cluster: int = 1

    def extract_features(self, frame: np.ndarray, bbox: np.ndarray) -> np.ndarray | None:
        x1, y1, x2, y2 = bbox.astype(int)
        jersey_y2 = y1 + int((y2 - y1) * 0.4)
        w = x2 - x1
        margin = int(w * 0.15)
        crop = frame[
            max(0, y1) : max(0, jersey_y2),
            max(0, x1 + margin) : max(0, x2 - margin),
        ]
        if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 5:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        return hsv.mean(axis=(0, 1)).astype(np.float32)

    def add_sample(self, features: np.ndarray) -> None:
        self.warmup_features.append(features)

    def tick(self) -> None:
        self.warmup_count += 1
        if self.warmup_count >= self.warmup_frames and len(self.warmup_features) >= 10:
            self._calibrate()

    def _calibrate(self) -> None:
        features = np.array(self.warmup_features, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, _, centers = cv2.kmeans(features, 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
        self.cluster_centers = centers
        self.elias_cluster = 0 if centers[0][2] < centers[1][2] else 1
        self.coll_cluster = 1 - self.elias_cluster
        self.calibrated = True
        print(f"\n  [Classifier] Calibrated on {len(features)} samples")
        ec = centers[self.elias_cluster]
        cc = centers[self.coll_cluster]
        print(f"    Elias (dark):  H={ec[0]:.0f} S={ec[1]:.0f} V={ec[2]:.0f}")
        print(f"    Coll (maroon): H={cc[0]:.0f} S={cc[1]:.0f} V={cc[2]:.0f}")

    def classify(self, features: np.ndarray) -> str:
        if not self.calibrated or self.cluster_centers is None:
            return "?"
        dists = np.linalg.norm(self.cluster_centers - features, axis=1)
        nearest = int(np.argmin(dists))
        return "Elias" if nearest == self.elias_cluster else "Coll"


def is_overhead_view(frame: np.ndarray) -> bool:
    h, w = frame.shape[:2]
    roi = frame[int(h * 0.05) : int(h * 0.3), int(w * 0.25) : int(w * 0.75)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, (100, 50, 50), (135, 255, 255))
    blue_ratio = blue_mask.sum() / (255 * blue_mask.size)
    return blue_ratio > 0.15


def is_inside_court(bbox: np.ndarray) -> bool:
    x_center = (bbox[0] + bbox[2]) / 2
    y_bottom = bbox[3]
    return (
        COURT_REGION["x_min"] < x_center < COURT_REGION["x_max"]
        and COURT_REGION["y_min"] < y_bottom < COURT_REGION["y_max"]
    )


def get_foot_position(bbox: np.ndarray) -> tuple[float, float]:
    """Get bottom-center of bbox (approximate foot position)."""
    return ((bbox[0] + bbox[2]) / 2, bbox[3])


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

    print(f"Video: {width}x{height} @ {fps}fps")
    print(f"Processing frames {start_frame}-{end_frame} ({total_frames} frames, {DURATION_S}s)")
    print(f"Detection conf: {DETECTION_CONF}")

    # Detection model (predict only, no built-in tracking)
    model = YOLO("yolo11m.pt")

    # Standalone ByteTrack from supervision
    tracker = sv.ByteTrack(
        track_activation_threshold=0.25,  # min conf to start a new track
        lost_track_buffer=250,            # 5 seconds at 50fps — survive camera cuts
        minimum_matching_threshold=0.8,   # IoU for matching
        minimum_consecutive_frames=3,     # need 3 consecutive frames to confirm track
        frame_rate=int(fps),
    )

    classifier = JerseyClassifier(warmup_frames=WARMUP_FRAMES)

    # Annotators
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_thickness=2, text_scale=0.6)
    trace_annotator = sv.TraceAnnotator(thickness=2, trace_length=80)

    output_path = str(OUTPUT_DIR / "tracked_v4.mp4")
    video_info = sv.VideoInfo(
        width=width, height=height, fps=int(fps), total_frames=total_frames
    )

    # Stats
    stats = {
        "overhead_frames": 0,
        "closeup_frames": 0,
        "both_detected": 0,
        "one_detected": 0,
        "none_detected": 0,
        "elias_detections": 0,
        "coll_detections": 0,
        "unique_track_ids": set(),
        "tracker_resets": 0,
    }

    # Per-player position log: list of (frame_idx, x, y) for future heat maps
    elias_positions: list[tuple[int, float, float]] = []
    coll_positions: list[tuple[int, float, float]] = []

    print("\nRunning v4: supervision ByteTrack + conf=0.20 + decoupled identity...")
    start_time = time.time()
    frame_count = 0
    was_closeup = False

    with sv.VideoSink(output_path, video_info) as sink:
        cap = cv2.VideoCapture(VIDEO_PATH)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        while cap.isOpened() and frame_count < total_frames:
            ret, frame = cap.read()
            if not ret:
                break

            annotated = frame.copy()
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

            # Reset tracker after camera cut
            if was_closeup:
                tracker.reset()
                stats["tracker_resets"] += 1
                was_closeup = False

            # Detect with model.predict() — no built-in tracking
            results = model.predict(
                frame, conf=DETECTION_CONF, classes=[PERSON_CLASS], verbose=False
            )[0]
            detections = sv.Detections.from_ultralytics(results)

            # Filter to court region
            if len(detections) > 0:
                court_mask = np.array([is_inside_court(b) for b in detections.xyxy])
                detections = detections[court_mask]

            # Keep top 2 by area
            if len(detections) > 2:
                areas = (detections.xyxy[:, 2] - detections.xyxy[:, 0]) * (
                    detections.xyxy[:, 3] - detections.xyxy[:, 1]
                )
                top_idx = np.argsort(-areas)[:2]
                detections = detections[top_idx]

            # Track with supervision ByteTrack
            detections = tracker.update_with_detections(detections)

            # Count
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

            # Classify and annotate each detection
            labels = []
            for i in range(len(detections)):
                features = classifier.extract_features(frame, detections.xyxy[i])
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
                        classifier.add_sample(features)
                        player = "?"
                    else:
                        player = classifier.classify(features)
                else:
                    player = "?"

                labels.append(f"{player} (ID:{tid}, {conf:.2f})")

                # Log position for heat maps
                fx, fy = get_foot_position(detections.xyxy[i])
                abs_frame = start_frame + frame_count
                if player == "Elias":
                    stats["elias_detections"] += 1
                    elias_positions.append((abs_frame, fx, fy))
                elif player == "Coll":
                    stats["coll_detections"] += 1
                    coll_positions.append((abs_frame, fx, fy))

            # Tick warm-up
            if not classifier.calibrated:
                classifier.tick()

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

            # Status overlay
            status = "CALIBRATING" if not classifier.calibrated else "TRACKING"
            cv2.putText(
                annotated,
                f"{status} | Players: {n_players} | IDs: {len(stats['unique_track_ids'])}",
                (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
            )

            sink.write_frame(annotated)
            frame_count += 1

            if frame_count % 250 == 0:
                elapsed = time.time() - start_time
                fps_actual = frame_count / elapsed
                oh = stats["overhead_frames"]
                both_pct = stats["both_detected"] / oh * 100 if oh > 0 else 0
                print(
                    f"  Frame {frame_count}/{total_frames} ({frame_count/total_frames*100:.0f}%) "
                    f"@ {fps_actual:.1f} fps | "
                    f"Both: {both_pct:.1f}% | "
                    f"IDs: {len(stats['unique_track_ids'])} | "
                    f"Resets: {stats['tracker_resets']}"
                )

        cap.release()

    elapsed = time.time() - start_time
    fps_actual = frame_count / elapsed

    # Save position logs for heat maps
    if elias_positions:
        np.save(str(OUTPUT_DIR / "elias_positions.npy"), np.array(elias_positions))
    if coll_positions:
        np.save(str(OUTPUT_DIR / "coll_positions.npy"), np.array(coll_positions))

    # Print results
    oh = stats["overhead_frames"]
    print(f"\n{'='*65}")
    print(" Quick Test v4 Results")
    print(f"{'='*65}")
    print(f"Processed: {frame_count} frames in {elapsed:.1f}s ({fps_actual:.1f} fps)")
    print("\n--- Camera ---")
    print(f"  Overhead: {oh} ({oh/frame_count*100:.1f}%)")
    print(f"  Close-up: {stats['closeup_frames']} ({stats['closeup_frames']/frame_count*100:.1f}%)")
    print(f"  Tracker resets: {stats['tracker_resets']}")
    print("\n--- Detection (overhead frames only) ---")
    if oh > 0:
        print(f"  Both players: {stats['both_detected']} ({stats['both_detected']/oh*100:.1f}%)")
        print(f"  One player:   {stats['one_detected']} ({stats['one_detected']/oh*100:.1f}%)")
        print(f"  No players:   {stats['none_detected']} ({stats['none_detected']/oh*100:.1f}%)")
    print(f"  Unique track IDs: {len(stats['unique_track_ids'])} (ideal: 2)")
    print("\n--- Player Identity (decoupled from track ID) ---")
    total_det = stats["elias_detections"] + stats["coll_detections"]
    if total_det > 0:
        print(f"  Elias: {stats['elias_detections']} detections "
              f"({stats['elias_detections']/total_det*100:.1f}%)")
        print(f"  Coll:  {stats['coll_detections']} detections "
              f"({stats['coll_detections']/total_det*100:.1f}%)")
    print(f"  Elias positions logged: {len(elias_positions)}")
    print(f"  Coll positions logged:  {len(coll_positions)}")
    print(f"\nOutput: {output_path}")

    # Save annotated samples
    cap = cv2.VideoCapture(output_path)
    sample_points = [0, total_frames // 6, total_frames // 3, total_frames // 2,
                     2 * total_frames // 3, 5 * total_frames // 6, total_frames - 1]
    for i, t in enumerate(sample_points):
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(t, frame_count - 1))
        ret, sframe = cap.read()
        if ret:
            cv2.imwrite(str(OUTPUT_DIR / f"annotated_v4_{i}.jpg"), sframe)
    cap.release()
    print(f"Saved {len(sample_points)} annotated sample frames")
    print("Position logs saved as .npy files for heat map generation")


if __name__ == "__main__":
    main()
