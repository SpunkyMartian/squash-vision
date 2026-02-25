"""Quick test: run player detection + tracking on a short clip.

Extracts a 30-second segment and runs YOLO11 + BoT-SORT tracking
to verify the pipeline works on real PSA footage.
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
OUTPUT_DIR = Path("data/test_output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Process 30 seconds starting at 10 minutes (during gameplay)
START_TIME_S = 10 * 60  # 10 minutes
DURATION_S = 30

def main():
    # Load video info
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    start_frame = int(START_TIME_S * fps)
    end_frame = int((START_TIME_S + DURATION_S) * fps)
    total_frames = end_frame - start_frame

    print(f"Video: {width}x{height} @ {fps}fps")
    print(f"Processing frames {start_frame} to {end_frame} ({total_frames} frames, {DURATION_S}s)")
    print(f"Output: {OUTPUT_DIR}")

    # Load YOLO model
    print("\nLoading YOLO11m model...")
    model = YOLO("yolo11m.pt")

    # Setup annotators
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_thickness=1, text_scale=0.5)
    trace_annotator = sv.TraceAnnotator(thickness=2, trace_length=50)

    # Setup output video
    output_path = str(OUTPUT_DIR / "tracked_30s.mp4")
    video_info = sv.VideoInfo(
        width=width,
        height=height,
        fps=int(fps),
        total_frames=total_frames,
    )

    # Track detections for stats
    track_appearances: dict[int, int] = {}
    track_classes: dict[int, list[float]] = {}  # track_id -> list of bbox areas

    print(f"\nRunning detection + tracking (BoT-SORT)...")
    start_time = time.time()

    frame_count = 0
    with sv.VideoSink(output_path, video_info) as sink:
        cap = cv2.VideoCapture(VIDEO_PATH)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        while cap.isOpened() and frame_count < total_frames:
            ret, frame = cap.read()
            if not ret:
                break

            # Run YOLO tracking
            results = model.track(
                frame,
                conf=0.4,
                classes=[0],  # person only
                tracker="botsort.yaml",
                persist=True,
                verbose=False,
            )[0]

            detections = sv.Detections.from_ultralytics(results)

            # Filter to top 2 detections by area (players are biggest)
            if len(detections) > 2:
                areas = (detections.xyxy[:, 2] - detections.xyxy[:, 0]) * \
                        (detections.xyxy[:, 3] - detections.xyxy[:, 1])
                top_idx = np.argsort(-areas)[:2]
                detections = detections[top_idx]

            # Track statistics
            if detections.tracker_id is not None:
                for i in range(len(detections)):
                    tid = int(detections.tracker_id[i])
                    track_appearances[tid] = track_appearances.get(tid, 0) + 1
                    bbox = detections.xyxy[i]
                    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                    if tid not in track_classes:
                        track_classes[tid] = []
                    track_classes[tid].append(area)

            # Build labels
            labels = []
            if detections.tracker_id is not None:
                for i in range(len(detections)):
                    tid = int(detections.tracker_id[i])
                    conf = float(detections.confidence[i])
                    labels.append(f"ID:{tid} ({conf:.2f})")

            # Annotate frame
            annotated = frame.copy()
            if detections.tracker_id is not None and len(detections) > 0:
                annotated = trace_annotator.annotate(annotated, detections)
            if len(detections) > 0:
                annotated = box_annotator.annotate(annotated, detections)
            if labels:
                annotated = label_annotator.annotate(annotated, detections, labels=labels)

            sink.write_frame(annotated)
            frame_count += 1

            if frame_count % 100 == 0:
                elapsed = time.time() - start_time
                fps_actual = frame_count / elapsed
                print(f"  Frame {frame_count}/{total_frames} ({fps_actual:.1f} fps)")

        cap.release()

    elapsed = time.time() - start_time
    fps_actual = frame_count / elapsed

    print(f"\nDone! Processed {frame_count} frames in {elapsed:.1f}s ({fps_actual:.1f} fps)")
    print(f"Output: {output_path}")

    # Print tracking stats
    print(f"\n--- Tracking Stats ---")
    print(f"Total unique track IDs: {len(track_appearances)}")
    sorted_tracks = sorted(track_appearances.items(), key=lambda x: x[1], reverse=True)
    for tid, count in sorted_tracks[:5]:
        avg_area = np.mean(track_classes[tid])
        print(f"  Track ID {tid}: {count} frames ({count/frame_count*100:.1f}%), avg area: {avg_area:.0f}px")

    # Identify the two main players
    if len(sorted_tracks) >= 2:
        player_a_id = sorted_tracks[0][0]
        player_b_id = sorted_tracks[1][0]
        print(f"\nIdentified players:")
        print(f"  Player A (most detected): Track ID {player_a_id} ({sorted_tracks[0][1]} frames)")
        print(f"  Player B: Track ID {player_b_id} ({sorted_tracks[1][1]} frames)")

    # Save a few annotated frames as images
    cap = cv2.VideoCapture(output_path)
    for i, t in enumerate([0, total_frames // 3, 2 * total_frames // 3]):
        cap.set(cv2.CAP_PROP_POS_FRAMES, t)
        ret, frame = cap.read()
        if ret:
            cv2.imwrite(str(OUTPUT_DIR / f"annotated_{i}.jpg"), frame)
            print(f"Saved annotated frame: annotated_{i}.jpg")
    cap.release()


if __name__ == "__main__":
    main()
