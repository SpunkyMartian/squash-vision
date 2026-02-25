"""Quick confidence threshold comparison test.

Runs 60 seconds of footage at different confidence thresholds
to find the sweet spot for both-player detection rate.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import cv2
import numpy as np
from ultralytics import YOLO

VIDEO_PATH = "/Users/anvith/Downloads/Semi Finals - Diego Elias v Paul Coll - SQUASHTV.mp4"
START_TIME_S = 10 * 60
DURATION_S = 60  # 1 minute = 3000 frames at 50fps

COURT_REGION = {
    "x_min": 250,
    "x_max": 1670,
    "y_min": 200,
    "y_max": 960,
}

CONF_THRESHOLDS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]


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


def test_confidence(conf: float) -> dict:
    """Run detection at a given confidence threshold, return stats."""
    model = YOLO("yolo11m.pt")

    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    start_frame = int(START_TIME_S * fps)
    total_frames = int(DURATION_S * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    stats = {"both": 0, "one": 0, "none": 0, "overhead": 0, "false_pos": 0}
    frame_count = 0
    t0 = time.time()

    while cap.isOpened() and frame_count < total_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if not is_overhead_view(frame):
            frame_count += 1
            continue

        stats["overhead"] += 1

        # Run detection (no tracking — just raw detection for speed)
        results = model.predict(frame, conf=conf, classes=[0], verbose=False)[0]
        boxes = results.boxes.xyxy.cpu().numpy() if results.boxes is not None else np.array([])

        # Filter to court
        if len(boxes) > 0:
            court_mask = np.array([is_inside_court(b) for b in boxes])
            court_boxes = boxes[court_mask]
        else:
            court_boxes = np.array([])

        n_in_court = len(court_boxes)
        n_total = len(boxes)

        if n_in_court >= 2:
            stats["both"] += 1
        elif n_in_court == 1:
            stats["one"] += 1
        else:
            stats["none"] += 1

        # Count false positives (detections outside court that passed conf threshold)
        stats["false_pos"] += n_total - n_in_court

        frame_count += 1

    cap.release()
    elapsed = time.time() - t0
    stats["fps"] = frame_count / elapsed if elapsed > 0 else 0
    return stats


def main():
    print("=" * 70)
    print("Confidence Threshold Comparison (1 min of footage)")
    print("=" * 70)

    results = {}
    for conf in CONF_THRESHOLDS:
        print(f"\nTesting conf={conf:.2f}...")
        stats = test_confidence(conf)
        results[conf] = stats
        oh = stats["overhead"]
        if oh > 0:
            print(
                f"  Overhead frames: {oh} | "
                f"Both: {stats['both']} ({stats['both']/oh*100:.1f}%) | "
                f"One: {stats['one']} ({stats['one']/oh*100:.1f}%) | "
                f"None: {stats['none']} ({stats['none']/oh*100:.1f}%) | "
                f"FP outside court: {stats['false_pos']} | "
                f"{stats['fps']:.1f} fps"
            )

    # Summary table
    print(f"\n{'='*70}")
    print(f"{'Conf':>6} | {'Overhead':>8} | {'Both':>10} | {'One':>10} | "
          f"{'None':>10} | {'FP':>6} | {'FPS':>5}")
    print(f"{'-'*70}")
    for conf in CONF_THRESHOLDS:
        s = results[conf]
        oh = s["overhead"]
        if oh > 0:
            print(
                f"{conf:>6.2f} | {oh:>8} | "
                f"{s['both']:>4} ({s['both']/oh*100:>4.1f}%) | "
                f"{s['one']:>4} ({s['one']/oh*100:>4.1f}%) | "
                f"{s['none']:>4} ({s['none']/oh*100:>4.1f}%) | "
                f"{s['false_pos']:>6} | {s['fps']:>5.1f}"
            )


if __name__ == "__main__":
    main()
