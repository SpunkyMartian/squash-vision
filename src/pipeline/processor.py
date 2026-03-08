"""End-to-end match processing pipeline.

Single-pass frame processing: detection → tracking → classification →
court mapping → OCR → analytics → annotated video output.

Uses the proven v4 approach:
- model.predict() at low confidence (0.20)
- supervision ByteTrack (standalone, not Ultralytics built-in)
- K-means jersey classifier with warmup auto-calibration
- Camera cut detection with tracker reset
- Per-player position logging for heat maps
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from rich.console import Console

from core.constants import PlayerLabel
from core.models import MatchResult, PipelineConfig, Score
from court.homography import HomographyMapper
from detection.tracker import PlayerTracker

console = Console()


class JerseyClassifier:
    """Warmup-based K-means jersey color classifier for per-frame use.

    Collects jersey color samples during an initial warmup period,
    then auto-calibrates via K-means clustering. After calibration,
    classifies each detection instantly by nearest cluster center.
    """

    def __init__(self, warmup_frames: int = 50):
        self.warmup_frames = warmup_frames
        self.warmup_features: list[np.ndarray] = []
        self.warmup_count = 0
        self.calibrated = False
        self.cluster_centers: np.ndarray | None = None
        self._player_a_cluster: int = 0

    def extract_features(self, frame: np.ndarray, bbox: np.ndarray) -> np.ndarray | None:
        """Extract HSV jersey color features from a detection."""
        x1, y1, x2, y2 = bbox.astype(int)
        # Upper 40% = jersey region
        jersey_y2 = y1 + int((y2 - y1) * 0.4)
        w = x2 - x1
        margin = int(w * 0.15)  # 15% side margin to avoid background
        crop = frame[
            max(0, y1) : max(0, jersey_y2),
            max(0, x1 + margin) : max(0, x2 - margin),
        ]
        if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 5:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        return hsv.mean(axis=(0, 1)).astype(np.float32)

    def add_sample(self, features: np.ndarray) -> None:
        """Add a jersey feature sample during warmup."""
        self.warmup_features.append(features)

    def tick(self) -> None:
        """Advance warmup counter and auto-calibrate when ready."""
        self.warmup_count += 1
        if self.warmup_count >= self.warmup_frames and len(self.warmup_features) >= 10:
            self._calibrate()

    def _calibrate(self) -> None:
        """Fit K-means (k=2) on collected jersey samples."""
        features = np.array(self.warmup_features, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, _, centers = cv2.kmeans(features, 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
        self.cluster_centers = centers
        # Darker jersey (lower V) = PLAYER_A, lighter = PLAYER_B
        self._player_a_cluster = 0 if centers[0][2] < centers[1][2] else 1
        self.calibrated = True
        console.print(
            f"  [green]Classifier calibrated[/] on {len(features)} samples "
            f"(A: V={centers[self._player_a_cluster][2]:.0f}, "
            f"B: V={centers[1 - self._player_a_cluster][2]:.0f})"
        )

    def classify(self, features: np.ndarray) -> PlayerLabel | None:
        """Classify a detection as PLAYER_A or PLAYER_B."""
        if not self.calibrated or self.cluster_centers is None:
            return None
        dists = np.linalg.norm(self.cluster_centers - features, axis=1)
        nearest = int(np.argmin(dists))
        return PlayerLabel.PLAYER_A if nearest == self._player_a_cluster else PlayerLabel.PLAYER_B


class MatchProcessor:
    """Processes a complete squash match video.

    Single-pass pipeline:
    1. Player detection (YOLO11 model.predict)
    2. Player tracking (supervision ByteTrack)
    3. Team classification (K-means jersey color, warmup-based)
    4. Court mapping (homography, if calibration provided)
    5. Score OCR + rally segmentation (optional)
    6. Analytics computation
    7. Heat map generation
    8. Annotated video output
    """

    def __init__(self, config: PipelineConfig):
        self.config = config

    def process(self) -> MatchResult:
        """Run the full processing pipeline."""
        config = self.config
        video_path = config.video_path

        # Video metadata
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        # Frame range
        start_frame = int(config.start_time_s * fps)
        if config.duration_s is not None:
            end_frame = min(
                int((config.start_time_s + config.duration_s) * fps), total_video_frames
            )
        else:
            end_frame = total_video_frames
        total_frames = end_frame - start_frame

        console.print(f"[bold]Processing:[/] {video_path}")
        console.print(
            f"  {width}x{height} @ {fps}fps | "
            f"Frames {start_frame}-{end_frame} ({total_frames} frames, "
            f"{total_frames / fps:.0f}s)"
        )

        # --- Initialize components ---
        tracker = PlayerTracker(
            model_path=config.detector_model,
            confidence=config.detector_confidence,
            lost_track_buffer=config.lost_track_buffer,
            minimum_consecutive_frames=config.minimum_consecutive_frames,
            court_region=config.court_region,
        )
        classifier = JerseyClassifier(warmup_frames=50)

        # Homography mapper (optional)
        mapper = HomographyMapper(config.calibration) if config.calibration else None

        # Ball detector (optional)
        ball_detector = None
        if config.enable_ball_tracking:
            try:
                from ball.tracknet import TrackNetDetector

                ball_detector = TrackNetDetector(
                    model_path=config.ball_model,
                    confidence=config.ball_confidence,
                )
                console.print(f"  [green]Ball tracking enabled[/] ({config.ball_model})")
            except Exception as e:
                console.print(f"  [yellow]Ball tracking failed to init: {e}[/]")

        # OCR reader (optional)
        ocr_reader = None
        if config.enable_ocr:
            try:
                from ocr.reader import ScoreReader

                ocr_reader = ScoreReader(scoreboard_roi=config.scoreboard_roi)
            except ImportError:
                console.print("  [yellow]PaddleOCR not available — OCR disabled[/]")

        # Annotators for video output
        box_annotator = sv.BoxAnnotator(thickness=2)
        label_annotator = sv.LabelAnnotator(text_thickness=2, text_scale=0.6)
        trace_annotator = sv.TraceAnnotator(thickness=2, trace_length=80)

        # Output setup
        match_id = str(uuid.uuid4())[:8]
        output_dir = Path(config.output_dir) / match_id
        output_dir.mkdir(parents=True, exist_ok=True)

        # --- Tracking state ---
        stats = {
            "overhead_frames": 0,
            "closeup_frames": 0,
            "both_detected": 0,
            "one_detected": 0,
            "none_detected": 0,
            "tracker_resets": 0,
        }
        player_a_positions: list[tuple[int, float, float]] = []
        player_b_positions: list[tuple[int, float, float]] = []
        frame_scores: dict[int, Score] = {}
        # Per-frame label map: track_id → PlayerLabel (built up over time)
        per_frame_labels: dict[int, PlayerLabel] = {}
        tracked_frames: dict[int, sv.Detections] = {}
        ball_detections: list = []

        # --- Single-pass processing ---
        console.print("\n[bold cyan]Step 1/4:[/] Detection, tracking & classification...")
        start_time = time.time()
        frame_count = 0

        output_video_path = output_dir / "annotated.mp4" if config.save_annotated_video else None
        video_info = sv.VideoInfo(
            width=width, height=height, fps=int(fps), total_frames=total_frames
        )
        sink = sv.VideoSink(str(output_video_path), video_info) if output_video_path else None

        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        try:
            if sink:
                sink.__enter__()

            while cap.isOpened() and frame_count < total_frames:
                ret, frame = cap.read()
                if not ret:
                    break

                abs_frame = start_frame + frame_count

                # Detect and track
                detections, is_overhead = tracker.detect_and_track(frame)

                if not is_overhead:
                    stats["closeup_frames"] += 1
                    if ball_detector:
                        ball_detector.reset()
                    if sink:
                        annotated = frame.copy()
                        cv2.putText(
                            annotated,
                            "CLOSE-UP",
                            (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (0, 0, 255),
                            2,
                        )
                        sink.write_frame(annotated)
                    frame_count += 1
                    continue

                stats["overhead_frames"] += 1

                # Count detections
                n_players = len(detections)
                if n_players >= 2:
                    stats["both_detected"] += 1
                elif n_players == 1:
                    stats["one_detected"] += 1
                else:
                    stats["none_detected"] += 1

                # Classify each detection
                labels = []
                for i in range(len(detections)):
                    features = classifier.extract_features(frame, detections.xyxy[i])
                    tid = int(detections.tracker_id[i]) if detections.tracker_id is not None else -1
                    conf = (
                        float(detections.confidence[i]) if detections.confidence is not None else 0
                    )

                    player_label = None
                    if features is not None:
                        if not classifier.calibrated:
                            classifier.add_sample(features)
                        else:
                            player_label = classifier.classify(features)

                    if player_label:
                        per_frame_labels[tid] = player_label
                        label_str = player_label.value
                    else:
                        label_str = "?"

                    labels.append(f"{label_str} (ID:{tid}, {conf:.2f})")

                    # Log position for heat maps
                    foot_x = (detections.xyxy[i][0] + detections.xyxy[i][2]) / 2
                    foot_y = detections.xyxy[i][3]
                    if player_label == PlayerLabel.PLAYER_A:
                        player_a_positions.append((abs_frame, foot_x, foot_y))
                    elif player_label == PlayerLabel.PLAYER_B:
                        player_b_positions.append((abs_frame, foot_x, foot_y))

                # Tick warmup
                if not classifier.calibrated:
                    classifier.tick()

                # Store tracked frame
                tracked_frames[abs_frame] = detections

                # OCR (sample periodically)
                if ocr_reader and abs_frame % config.ocr_sample_interval == 0:
                    score = ocr_reader.read_score(frame)
                    if score:
                        frame_scores[abs_frame] = score

                # Ball detection
                ball_det = None
                if ball_detector:
                    ball_det = ball_detector.detect(frame, abs_frame, fps)
                    if ball_det:
                        ball_detections.append(ball_det)

                # Annotate for video output
                if sink:
                    annotated = frame.copy()
                    if detections.tracker_id is not None and len(detections) > 0:
                        annotated = trace_annotator.annotate(annotated, detections)
                    if len(detections) > 0:
                        annotated = box_annotator.annotate(annotated, detections)
                    if labels:
                        annotated = label_annotator.annotate(annotated, detections, labels=labels)

                    # Draw ball
                    if ball_det:
                        bx, by = int(ball_det.x), int(ball_det.y)
                        cv2.circle(annotated, (bx, by), 5, (0, 255, 255), -1)
                        cv2.circle(annotated, (bx, by), 7, (0, 255, 255), 1)

                    status = "CALIBRATING" if not classifier.calibrated else "TRACKING"
                    ball_str = f" | Ball: {'YES' if ball_det else 'no'}" if ball_detector else ""
                    cv2.putText(
                        annotated,
                        f"{status} | Players: {n_players}{ball_str}",
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )
                    sink.write_frame(annotated)

                frame_count += 1

                # Progress logging
                if frame_count % 500 == 0:
                    elapsed = time.time() - start_time
                    fps_actual = frame_count / elapsed
                    oh = stats["overhead_frames"]
                    both_pct = stats["both_detected"] / oh * 100 if oh > 0 else 0
                    console.print(
                        f"  {frame_count}/{total_frames} ({frame_count / total_frames * 100:.0f}%) "
                        f"@ {fps_actual:.1f} fps | Both: {both_pct:.1f}%"
                    )

        finally:
            cap.release()
            if sink:
                sink.__exit__(None, None, None)

        elapsed = time.time() - start_time
        fps_actual = frame_count / elapsed if elapsed > 0 else 0
        oh = stats["overhead_frames"]
        both_pct = stats["both_detected"] / oh * 100 if oh > 0 else 0

        console.print(
            f"  [green]Done:[/] {frame_count} frames in {elapsed:.0f}s ({fps_actual:.1f} fps)"
        )
        ball_info = ""
        if ball_detector:
            ball_pct = len(ball_detections) / oh * 100 if oh > 0 else 0
            ball_info = f" | Ball: {len(ball_detections)} ({ball_pct:.1f}%)"
        console.print(
            f"  Overhead: {oh} | Both detected: {both_pct:.1f}% | "
            f"Positions: A={len(player_a_positions)}, B={len(player_b_positions)}"
            f"{ball_info}"
        )

        # --- Step 2: Court mapping + analytics ---
        console.print("\n[bold cyan]Step 2/4:[/] Court mapping & analytics...")

        # Compute analytics directly from position logs (more accurate than
        # track-ID grouping, since player identity is decoupled from track IDs)
        player_analytics: dict[str, dict] = {}
        for label, positions in [
            (PlayerLabel.PLAYER_A, player_a_positions),
            (PlayerLabel.PLAYER_B, player_b_positions),
        ]:
            if not positions:
                continue

            court_positions = []
            frame_indices = []
            if mapper:
                for frame_idx, px, py in positions:
                    cp = mapper.pixel_to_court(px, py)
                    court_positions.append(cp)
                    frame_indices.append(frame_idx)

            # Compute distance: subsample to ~2fps to avoid bounding box jitter,
            # skip camera cuts (frame gaps > 1s), and ignore tiny movements (<0.2m)
            subsample_step = max(1, int(fps / 2))  # ~2 samples per second
            max_frame_gap = int(fps * 1.0)  # 1 second max gap
            min_move_m = 0.2  # ignore movements smaller than 20cm (jitter)
            total_distance = 0.0
            active_time_frames = 0
            for i in range(subsample_step, len(court_positions), subsample_step):
                prev_i = max(0, i - subsample_step)
                frame_gap = frame_indices[i] - frame_indices[prev_i]
                if frame_gap <= max_frame_gap:
                    d = court_positions[i].distance_to(court_positions[prev_i])
                    if d >= min_move_m:
                        total_distance += d
                    active_time_frames += frame_gap

            active_time_s = active_time_frames / fps if fps > 0 else 0
            avg_speed = total_distance / active_time_s if active_time_s > 0 else 0

            # T-dominance
            from core.constants import T_LINE_X, T_LINE_Y

            t_count = sum(
                1
                for cp in court_positions
                if ((cp.x - T_LINE_X) ** 2 + (cp.y - T_LINE_Y) ** 2) ** 0.5 < 1.5
            )
            t_dominance = t_count / len(court_positions) if court_positions else 0

            player_analytics[label.value] = {
                "detections": len(positions),
                "total_distance_m": total_distance,
                "avg_speed_ms": avg_speed,
                "t_dominance": t_dominance,
                "court_positions": court_positions,
            }

            console.print(
                f"  {label.value}: {len(positions)} positions, "
                f"distance={total_distance:.0f}m, speed={avg_speed:.2f}m/s, "
                f"T-dominance={t_dominance:.1%}"
            )

        if mapper:
            console.print("  Court mapping complete")
        else:
            console.print("  [yellow]No calibration — pixel positions only[/]")

        # --- Step 3: Rally segmentation ---
        rallies = []
        if config.enable_ocr and frame_scores:
            console.print("\n[bold cyan]Step 3/4:[/] Rally segmentation...")
            from ocr.rally_segmenter import RallySegmenter

            segmenter = RallySegmenter(min_rally_duration_s=3.0)
            rallies = segmenter.segment(frame_scores, fps, end_frame)
            console.print(
                f"  {len(rallies)} rallies detected from {len(frame_scores)} score readings"
            )

            if rallies:
                durations = [(r.end_time_ms - r.start_time_ms) / 1000 for r in rallies]
                console.print(
                    f"  Rally durations: avg={sum(durations) / len(durations):.1f}s, "
                    f"min={min(durations):.1f}s, max={max(durations):.1f}s"
                )
        else:
            console.print("\n[bold cyan]Step 3/4:[/] Rally segmentation [yellow]skipped[/]")

        # --- Step 4: Save results ---
        console.print("\n[bold cyan]Step 4/4:[/] Saving results...")

        # Save position data
        if config.save_positions:
            if player_a_positions:
                np.save(str(output_dir / "player_a_positions.npy"), np.array(player_a_positions))
            if player_b_positions:
                np.save(str(output_dir / "player_b_positions.npy"), np.array(player_b_positions))
            console.print(
                f"  Positions saved: A={len(player_a_positions)}, B={len(player_b_positions)}"
            )

        # Generate heat maps
        if config.save_heatmaps and mapper and (player_a_positions or player_b_positions):
            console.print("  Generating heat maps...")
            self._generate_heatmaps(player_a_positions, player_b_positions, mapper, output_dir)

        # Build result
        result = MatchResult(
            match_id=match_id,
            video_path=config.video_path,
            fps=fps,
            frame_count=frame_count,
            duration_s=frame_count / fps,
        )

        # Save analytics JSON
        if config.save_analytics:
            import json

            analytics = {
                "match_id": match_id,
                "video_path": config.video_path,
                "fps": fps,
                "frame_count": frame_count,
                "duration_s": frame_count / fps,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "stats": {
                    "overhead_frames": stats["overhead_frames"],
                    "closeup_frames": stats["closeup_frames"],
                    "both_detected": stats["both_detected"],
                    "both_detected_pct": both_pct,
                    "one_detected": stats["one_detected"],
                    "none_detected": stats["none_detected"],
                    "processing_fps": fps_actual,
                },
                "players": {},
                "rallies": [
                    {
                        "number": r.rally_number,
                        "start_frame": r.start_frame,
                        "end_frame": r.end_frame,
                        "start_time_s": r.start_time_ms / 1000,
                        "end_time_s": r.end_time_ms / 1000,
                        "duration_s": (r.end_time_ms - r.start_time_ms) / 1000,
                        "score_before": f"{r.score_before.player_a}-{r.score_before.player_b}",
                        "score_after": f"{r.score_after.player_a}-{r.score_after.player_b}",
                        "winner": r.winner.value if r.winner else None,
                    }
                    for r in rallies
                ],
            }

            for label_val, pdata in player_analytics.items():
                analytics["players"][label_val] = {
                    "detections": pdata["detections"],
                    "total_distance_m": pdata["total_distance_m"],
                    "avg_speed_ms": pdata["avg_speed_ms"],
                    "t_dominance": pdata["t_dominance"],
                }

            if ball_detections:
                analytics["ball"] = {
                    "detections": len(ball_detections),
                    "detection_rate": len(ball_detections) / oh if oh > 0 else 0,
                }

            analytics_path = output_dir / "match_result.json"
            analytics_path.write_text(json.dumps(analytics, indent=2))
            console.print(f"  Analytics: {analytics_path}")

        if output_video_path:
            console.print(f"  Video: {output_video_path}")

        console.print(f"\n[bold green]Done![/] Results in {output_dir}")
        return result

    @staticmethod
    def _generate_heatmaps(
        player_a_positions: list[tuple[int, float, float]],
        player_b_positions: list[tuple[int, float, float]],
        mapper: HomographyMapper,
        output_dir: Path,
    ) -> None:
        """Generate heat map images from position data."""
        from analytics.heatmap import HeatmapGenerator
        from core.models import CourtPosition

        def transform_positions(raw: list[tuple[int, float, float]]) -> list[CourtPosition]:
            positions = []
            for _, px, py in raw:
                cp = mapper.pixel_to_court(px, py)
                positions.append(cp)
            return positions

        gen = HeatmapGenerator(scale=80, blur_radius=20, opacity=0.7)

        if player_a_positions:
            pos_a = transform_positions(player_a_positions)
            hm_a = gen.player_position_heatmap(pos_a, colormap=cv2.COLORMAP_JET)
            cv2.imwrite(str(output_dir / "heatmap_player_a.jpg"), hm_a)

        if player_b_positions:
            pos_b = transform_positions(player_b_positions)
            hm_b = gen.player_position_heatmap(pos_b, colormap=cv2.COLORMAP_JET)
            cv2.imwrite(str(output_dir / "heatmap_player_b.jpg"), hm_b)

        if player_a_positions and player_b_positions:
            comparison = gen.comparison_heatmap(pos_a, pos_b, "Player A", "Player B")
            cv2.imwrite(str(output_dir / "heatmap_comparison.jpg"), comparison)

        console.print("  Heat maps saved")
