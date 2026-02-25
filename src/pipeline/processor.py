"""End-to-end match processing pipeline.

Orchestrates all pipeline stages: detection → tracking → court mapping →
analytics → annotated video output.
"""

from __future__ import annotations

import uuid
from pathlib import Path

from rich.console import Console

from core.models import MatchResult, PipelineConfig
from court.homography import HomographyMapper
from detection.team_classifier import TeamClassifier
from detection.tracker import PlayerTracker
from video.reader import VideoReader

console = Console()


class MatchProcessor:
    """Processes a complete squash match video.

    Runs the full pipeline:
    1. Player detection (YOLO11)
    2. Player tracking (BoT-SORT)
    3. Team classification (jersey color)
    4. Court mapping (homography)
    5. Score OCR + rally segmentation (optional)
    6. Ball tracking (optional, requires trained model)
    7. Analytics computation
    8. Annotated video output
    """

    def __init__(self, config: PipelineConfig):
        self.config = config

    def process(self) -> MatchResult:
        """Run the full processing pipeline.

        Returns:
            MatchResult with all analytics data.
        """
        video = VideoReader(self.config.video_path)
        meta = video.metadata
        console.print(f"[bold]Processing:[/] {meta.path}")
        console.print(
            f"  Resolution: {meta.resolution} | FPS: {meta.fps} | "
            f"Duration: {meta.duration_s:.1f}s | Frames: {meta.total_frames}"
        )

        # Step 1-2: Detection + Tracking
        console.print("\n[bold cyan]Step 1/5:[/] Player detection & tracking...")
        tracker = PlayerTracker(
            model_path=self.config.detector_model,
            confidence=self.config.detector_confidence,
            tracker_config=self.config.tracker_type + ".yaml",
        )
        tracked_frames = tracker.track_video(self.config.video_path, fps=meta.fps)

        # Step 3: Team classification
        console.print("[bold cyan]Step 2/5:[/] Classifying players...")
        classifier = TeamClassifier()

        # Collect sample frames for classification
        sample_frames = []
        sample_indices = list(range(0, min(100, meta.total_frames), 3))
        for idx in sample_indices:
            frame = video.get_frame(idx)
            if frame is not None:
                sample_frames.append(frame)

        label_map = classifier.classify(sample_frames, tracked_frames)
        player_tracks = PlayerTracker.build_player_tracks(tracked_frames, meta.fps, label_map)

        console.print(f"  Found {len(player_tracks)} player tracks")
        for tid, track in player_tracks.items():
            console.print(
                f"  Track {tid} → {track.label.value}: "
                f"{len(track.detections)} detections"
            )

        # Step 4: Court mapping
        console.print("[bold cyan]Step 3/5:[/] Mapping to court coordinates...")
        if self.config.calibration:
            mapper = HomographyMapper(self.config.calibration)

            for track in player_tracks.values():
                for det in track.detections:
                    foot_x, foot_y = det.bbox.bottom_center
                    court_pos = mapper.pixel_to_court(foot_x, foot_y)
                    track.court_positions.append(court_pos)

            console.print("  Court mapping complete")
        else:
            console.print("  [yellow]Skipped — no calibration data provided[/]")

        # Step 5: Compute basic stats
        console.print("[bold cyan]Step 4/5:[/] Computing analytics...")
        for track in player_tracks.values():
            console.print(
                f"  {track.label.value}: "
                f"distance={track.total_distance_m:.1f}m, "
                f"avg_speed={track.avg_speed_ms:.2f}m/s, "
                f"T-dominance={track.t_dominance_ratio():.1%}"
            )

        # Build result
        match_id = str(uuid.uuid4())[:8]
        result = MatchResult(
            match_id=match_id,
            video_path=self.config.video_path,
            fps=meta.fps,
            frame_count=meta.total_frames,
            duration_s=meta.duration_s,
        )

        # Step 6: Save results
        console.print("[bold cyan]Step 5/5:[/] Saving results...")
        output_dir = Path(self.config.output_dir) / match_id
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save analytics JSON
        if self.config.save_analytics:
            analytics_path = output_dir / "match_result.json"
            analytics_path.write_text(result.model_dump_json(indent=2))
            console.print(f"  Analytics saved to {analytics_path}")

        # Save annotated video
        if self.config.save_annotated_video:
            console.print("  Writing annotated video...")
            from video.annotator import VideoAnnotator

            annotator = VideoAnnotator()
            output_video = output_dir / "annotated.mp4"

            frame_annotations = {}
            for idx, detections in tracked_frames.items():
                ann: dict = {"detections": detections}

                # Build labels
                if detections.tracker_id is not None:
                    labels = []
                    for i in range(len(detections)):
                        tid = int(detections.tracker_id[i])
                        label = label_map.get(tid)
                        labels.append(label.value if label else f"ID:{tid}")
                    ann["labels"] = labels

                frame_annotations[idx] = ann

            annotator.write_annotated_video(
                self.config.video_path,
                str(output_video),
                frame_annotations,
            )
            console.print(f"  Video saved to {output_video}")

        console.print(f"\n[bold green]Done![/] Results in {output_dir}")
        return result
