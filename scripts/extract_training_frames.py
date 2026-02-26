"""Extract diverse training frames for annotation.

Uses 3 strategies to build a well-curated dataset:
1. Uniform sampling — baseline coverage across the match
2. Hard-case mining — frames where YOLO11m struggles (low conf, missing detections)
3. High-motion frames — fast action, lunging, unusual poses

Outputs frames to data/training_frames/ with metadata CSV.
"""

import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import cv2
import numpy as np
from ultralytics import YOLO

VIDEO_PATH = "/Users/anvith/Downloads/Semi Finals - Diego Elias v Paul Coll - SQUASHTV.mp4"
OUTPUT_DIR = Path("data/training_frames")
START_TIME_S = 10 * 60  # gameplay starts at 10 min
CONF = 0.20

COURT_REGION = {
    "x_min": 250,
    "x_max": 1670,
    "y_min": 200,
    "y_max": 960,
}

# Sampling parameters
UNIFORM_INTERVAL_S = 10  # 1 frame every 10 seconds
HARD_CASE_INTERVAL_S = 2  # check every 2 seconds for hard cases
TARGET_UNIFORM = 250
TARGET_HARD = 250
TARGET_MOTION = 100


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


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


def classify_frame(boxes: np.ndarray, confs: np.ndarray) -> str:
    """Classify frame difficulty for hard-case mining."""
    if len(boxes) == 0:
        return "no_detection"

    court_mask = np.array([is_inside_court(b) for b in boxes])
    court_boxes = boxes[court_mask]
    court_confs = confs[court_mask]

    n_court = len(court_boxes)

    if n_court == 0:
        return "no_court_detection"
    elif n_court == 1:
        if court_confs[0] < 0.4:
            return "single_low_conf"
        return "single_detection"
    elif n_court == 2:
        iou = compute_iou(court_boxes[0], court_boxes[1])
        if iou > 0.2:
            return "occlusion"
        min_conf = min(court_confs)
        if min_conf < 0.35:
            return "low_confidence"
        # Check for large bbox (lunging/unusual pose)
        for box in court_boxes:
            h = box[3] - box[1]
            w = box[2] - box[0]
            if w / max(h, 1) > 0.8:  # wide bbox = lunging
                return "unusual_pose"
        return "normal"
    else:
        return "multi_detection"


def extract_frames():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO("yolo11m.pt")
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = int(START_TIME_S * fps)

    # Calculate gameplay duration (from 10 min to end)
    gameplay_frames = total_video_frames - start_frame
    gameplay_duration_s = gameplay_frames / fps

    print(f"Video: {total_video_frames} frames, {total_video_frames/fps:.0f}s")
    print(f"Gameplay: {gameplay_frames} frames ({gameplay_duration_s:.0f}s) from frame {start_frame}")
    print(f"Output: {OUTPUT_DIR}")
    print()

    # Phase 1: Scan video + collect candidate frames
    print("=" * 60)
    print("Phase 1: Scanning video for candidate frames...")
    print("=" * 60)

    uniform_interval = int(UNIFORM_INTERVAL_S * fps)
    hard_interval = int(HARD_CASE_INTERVAL_S * fps)

    candidates = {
        "uniform": [],
        "no_detection": [],
        "no_court_detection": [],
        "single_detection": [],
        "single_low_conf": [],
        "occlusion": [],
        "low_confidence": [],
        "unusual_pose": [],
        "multi_detection": [],
        "high_motion": [],
    }

    prev_frame_gray = None
    frame_idx = start_frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    scanned = 0
    t0 = time.time()

    while cap.isOpened() and frame_idx < total_video_frames:
        ret, frame = cap.read()
        if not ret:
            break

        # Skip non-overhead views
        if not is_overhead_view(frame):
            frame_idx += 1
            continue

        relative_frame = frame_idx - start_frame

        # Uniform sampling
        if relative_frame % uniform_interval == 0:
            candidates["uniform"].append((frame_idx, frame.copy(), "uniform"))

        # Hard-case mining (every 2 seconds)
        if relative_frame % hard_interval == 0:
            results = model.predict(frame, conf=CONF, classes=[0], verbose=False)[0]
            boxes = results.boxes.xyxy.cpu().numpy() if results.boxes is not None else np.array([])
            confs = results.boxes.conf.cpu().numpy() if results.boxes is not None else np.array([])

            category = classify_frame(boxes, confs)
            if category != "normal":
                candidates[category].append((frame_idx, frame.copy(), category))

            scanned += 1

        # High-motion detection (optical flow based, every 2 seconds)
        if relative_frame % hard_interval == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_frame_gray is not None:
                diff = cv2.absdiff(gray, prev_frame_gray)
                motion_score = diff.mean()
                if motion_score > 25:  # high motion threshold
                    candidates["high_motion"].append((frame_idx, frame.copy(), "high_motion"))
            prev_frame_gray = gray

        frame_idx += 1

        if (frame_idx - start_frame) % 10000 == 0:
            elapsed = time.time() - t0
            print(
                f"  Scanned {frame_idx - start_frame}/{gameplay_frames} frames "
                f"({(frame_idx-start_frame)/gameplay_frames*100:.0f}%) "
                f"@ {(frame_idx-start_frame)/elapsed:.0f} fps"
            )

    cap.release()
    elapsed = time.time() - t0

    print(f"\nScan complete in {elapsed:.0f}s")
    print("\nCandidate counts:")
    total_candidates = 0
    for cat, items in candidates.items():
        if items:
            print(f"  {cat}: {len(items)}")
            total_candidates += len(items)
    print(f"  Total: {total_candidates}")

    # Phase 2: Select diverse subset
    print(f"\n{'='*60}")
    print("Phase 2: Selecting diverse frames...")
    print(f"{'='*60}")

    selected = []
    selected_frames = set()  # track by frame index to avoid numpy comparison

    # Priority 1: Hard cases (most valuable for fine-tuning)
    hard_categories = [
        "no_detection",
        "no_court_detection",
        "single_detection",
        "single_low_conf",
        "occlusion",
        "low_confidence",
        "unusual_pose",
    ]
    hard_budget = TARGET_HARD
    hard_per_cat = max(hard_budget // len(hard_categories), 10)

    for cat in hard_categories:
        items = candidates[cat]
        if not items:
            continue
        # Sample evenly across time
        n = min(len(items), hard_per_cat)
        indices = np.linspace(0, len(items) - 1, n, dtype=int)
        for i in indices:
            frame_idx = items[i][0]
            if frame_idx not in selected_frames:
                selected.append(items[i])
                selected_frames.add(frame_idx)
        print(f"  Hard [{cat}]: selected {n}/{len(items)}")

    # Priority 2: Uniform baseline
    uniform_items = candidates["uniform"]
    n_uniform = min(len(uniform_items), TARGET_UNIFORM)
    indices = np.linspace(0, len(uniform_items) - 1, n_uniform, dtype=int)
    for i in indices:
        frame_idx = uniform_items[i][0]
        if frame_idx not in selected_frames:
            selected.append(uniform_items[i])
            selected_frames.add(frame_idx)
    print(f"  Uniform: selected {n_uniform}/{len(uniform_items)}")

    # Priority 3: High motion
    motion_items = candidates["high_motion"]
    n_motion = min(len(motion_items), TARGET_MOTION)
    if motion_items:
        indices = np.linspace(0, len(motion_items) - 1, n_motion, dtype=int)
        for i in indices:
            frame_idx = motion_items[i][0]
            if frame_idx not in selected_frames:
                selected.append(motion_items[i])
                selected_frames.add(frame_idx)
    print(f"  High motion: selected {n_motion}/{len(motion_items)}")

    # Deduplicate by frame index (frames within 25 frames of each other are too similar)
    selected.sort(key=lambda x: x[0])
    deduped = [selected[0]] if selected else []
    for item in selected[1:]:
        if item[0] - deduped[-1][0] >= 25:  # at least 0.5s apart
            deduped.append(item)

    print(f"\n  After dedup (0.5s min gap): {len(deduped)} frames")

    # Phase 3: Save frames
    print(f"\n{'='*60}")
    print("Phase 3: Saving frames...")
    print(f"{'='*60}")

    metadata = []
    for i, (frame_idx, frame, category) in enumerate(deduped):
        filename = f"frame_{frame_idx:06d}.jpg"
        filepath = OUTPUT_DIR / filename
        cv2.imwrite(str(filepath), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        metadata.append({
            "filename": filename,
            "frame_idx": frame_idx,
            "time_s": frame_idx / fps,
            "category": category,
        })

    # Save metadata CSV
    csv_path = OUTPUT_DIR / "metadata.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "frame_idx", "time_s", "category"])
        writer.writeheader()
        writer.writerows(metadata)

    print(f"  Saved {len(deduped)} frames to {OUTPUT_DIR}/")
    print(f"  Metadata: {csv_path}")

    # Summary by category
    cat_counts = {}
    for _, _, cat in deduped:
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
    print("\n  Category breakdown:")
    for cat, count in sorted(cat_counts.items(), key=lambda x: -x[1]):
        print(f"    {cat}: {count}")

    print(f"\nDone! Upload {OUTPUT_DIR}/ to Roboflow for annotation.")


if __name__ == "__main__":
    extract_frames()
