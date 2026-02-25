"""CLI entry point for squash-vision processing."""

from __future__ import annotations

from pathlib import Path

import typer

from core.models import PipelineConfig

app = typer.Typer(
    name="squash-vision",
    help="Squash vision analytics — player tracking, ball tracking, and heat maps.",
)


@app.command()
def process(
    video: Path = typer.Argument(..., help="Path to the match video file"),
    model: str = typer.Option("yolo11m.pt", help="YOLO model path"),
    confidence: float = typer.Option(0.5, help="Detection confidence threshold"),
    tracker: str = typer.Option("botsort", help="Tracker type (botsort or bytetrack)"),
    calibration: Path | None = typer.Option(None, help="Court calibration JSON file"),
    output: str = typer.Option("output", help="Output directory"),
    no_video: bool = typer.Option(False, help="Skip annotated video output"),
) -> None:
    """Process a squash match video."""
    from core.models import CalibrationData
    from pipeline.processor import MatchProcessor

    config = PipelineConfig(
        video_path=str(video),
        detector_model=model,
        detector_confidence=confidence,
        tracker_type=tracker,
        output_dir=output,
        save_annotated_video=not no_video,
    )

    if calibration and calibration.exists():
        import json

        cal_data = json.loads(calibration.read_text())
        config.calibration = CalibrationData(**cal_data)

    processor = MatchProcessor(config)
    processor.process()


@app.command()
def calibrate(
    video: Path = typer.Argument(..., help="Path to the video file"),
    output: Path = typer.Option("calibration.json", help="Output calibration file"),
    frame: int = typer.Option(0, help="Frame index to use for calibration"),
    extended: bool = typer.Option(False, help="Use 8-point extended calibration"),
) -> None:
    """Interactively calibrate court corners from a video frame."""
    from court.calibration import CourtCalibrator

    calibrator = CourtCalibrator(use_extended=extended)
    mapper = calibrator.calibrate_from_video(video, frame_index=frame)
    mapper.save(output)
    typer.echo(f"Calibration saved to {output}")


if __name__ == "__main__":
    app()
