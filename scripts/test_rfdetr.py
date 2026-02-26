"""RT-DETR vs YOLO11m comparison test.

Runs 60 seconds of squash footage through both detectors at conf=0.20
and compares both-player detection rate.

Uses Ultralytics' built-in RT-DETR-L (transformer-based detector, same family as RF-DETR)
vs YOLO11m (CNN-based). No extra dependencies needed.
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
DURATION_S = 60
CONF = 0.20

COURT_REGION = {
    "x_min": 250,
    "x_max": 1670,
    "y_min": 200,
    "y_max": 960,
}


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


def load_frames():
    """Load frames once so both detectors use the exact same data."""
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    start_frame = int(START_TIME_S * fps)
    total_frames = int(DURATION_S * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frames = []
    overhead_mask = []
    count = 0
    while cap.isOpened() and count < total_frames:
        ret, frame = cap.read()
        if not ret:
            break
        oh = is_overhead_view(frame)
        frames.append(frame)
        overhead_mask.append(oh)
        count += 1

    cap.release()
    oh_count = sum(overhead_mask)
    print(f"Loaded {len(frames)} frames, {oh_count} overhead ({oh_count/len(frames)*100:.0f}%)")
    return frames, overhead_mask


def test_detector(model_name: str, frames: list, overhead_mask: list) -> dict:
    """Run detection with a given model, return stats."""
    model = YOLO(model_name)
    stats = {"both": 0, "one": 0, "none": 0, "overhead": 0, "total_persons": 0}
    t0 = time.time()

    for i, (frame, is_oh) in enumerate(zip(frames, overhead_mask)):
        if not is_oh:
            continue
        stats["overhead"] += 1

        results = model.predict(frame, conf=CONF, classes=[0], verbose=False)[0]
        boxes = results.boxes.xyxy.cpu().numpy() if results.boxes is not None else np.array([])

        if len(boxes) > 0:
            court_mask = np.array([is_inside_court(b) for b in boxes])
            court_boxes = boxes[court_mask]
        else:
            court_boxes = np.array([])

        n = len(court_boxes)
        stats["total_persons"] += n

        if n >= 2:
            stats["both"] += 1
        elif n == 1:
            stats["one"] += 1
        else:
            stats["none"] += 1

        # Progress every 500 overhead frames
        if stats["overhead"] % 500 == 0:
            elapsed = time.time() - t0
            fps = stats["overhead"] / elapsed
            pct = stats["both"] / stats["overhead"] * 100
            print(f"  [{model_name}] {stats['overhead']} frames | {pct:.1f}% both | {fps:.1f} fps")

    elapsed = time.time() - t0
    stats["fps"] = stats["overhead"] / elapsed if elapsed > 0 else 0
    stats["elapsed"] = elapsed
    stats["avg_persons"] = stats["total_persons"] / stats["overhead"] if stats["overhead"] > 0 else 0
    return stats


def main():
    models = {
        "YOLO11m": "yolo11m.pt",
        "YOLO11l": "yolo11l.pt",
        "RT-DETR-L": "rtdetr-l.pt",
    }

    print("=" * 70)
    print("Detector Comparison (1 min, conf=0.20)")
    print(f"Models: {', '.join(models.keys())}")
    print("=" * 70)

    print("\nLoading frames...")
    frames, overhead_mask = load_frames()

    results = {}
    for name, model_path in models.items():
        print(f"\n--- Testing {name} ({model_path}) ---")
        stats = test_detector(model_path, frames, overhead_mask)
        results[name] = stats
        oh = stats["overhead"]
        print(
            f"  Result: Both={stats['both']}/{oh} ({stats['both']/oh*100:.1f}%) | "
            f"One={stats['one']} ({stats['one']/oh*100:.1f}%) | "
            f"None={stats['none']} ({stats['none']/oh*100:.1f}%) | "
            f"Avg persons={stats['avg_persons']:.2f} | "
            f"{stats['fps']:.1f} fps ({stats['elapsed']:.0f}s)"
        )

    # Summary table
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"{'Model':<12} | {'Both%':>6} | {'One%':>6} | {'None%':>6} | {'AvgDet':>6} | {'FPS':>5}")
    print(f"{'-'*70}")
    for name, s in results.items():
        oh = s["overhead"]
        print(
            f"{name:<12} | {s['both']/oh*100:>5.1f}% | {s['one']/oh*100:>5.1f}% | "
            f"{s['none']/oh*100:>5.1f}% | {s['avg_persons']:>6.2f} | {s['fps']:>5.1f}"
        )

    # Best model
    best = max(results, key=lambda k: results[k]["both"])
    print(f"\nBest both-player detection: {best} ({results[best]['both']/results[best]['overhead']*100:.1f}%)")


if __name__ == "__main__":
    main()
