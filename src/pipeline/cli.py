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
    confidence: float = typer.Option(0.20, help="Detection confidence threshold"),
    calibration: Path | None = typer.Option(None, help="Court calibration JSON file"),
    output: str = typer.Option("output", help="Output directory"),
    start_time: float = typer.Option(0.0, help="Start time in seconds"),
    duration: float | None = typer.Option(None, help="Duration in seconds (None = full video)"),
    no_video: bool = typer.Option(False, help="Skip annotated video output"),
    no_ocr: bool = typer.Option(False, help="Skip score OCR"),
    ball: bool = typer.Option(False, help="Enable ball tracking"),
    ball_model: str = typer.Option(
        "data/models/tracknet/tracknetv2_tennis.pth.tar", help="TrackNet model path"
    ),
    ball_confidence: float = typer.Option(0.5, help="Ball detection confidence threshold"),
    scoreboard_roi: str | None = typer.Option(
        None, help="Scoreboard ROI as 'x1,y1,x2,y2' (e.g. '400,930,1500,980')"
    ),
) -> None:
    """Process a squash match video."""
    from core.models import CalibrationData
    from pipeline.processor import MatchProcessor

    config = PipelineConfig(
        video_path=str(video),
        detector_model=model,
        detector_confidence=confidence,
        start_time_s=start_time,
        duration_s=duration,
        output_dir=output,
        save_annotated_video=not no_video,
        enable_ocr=not no_ocr,
        enable_ball_tracking=ball,
        ball_model=ball_model,
        ball_confidence=ball_confidence,
    )

    if calibration and calibration.exists():
        import json

        cal_data = json.loads(calibration.read_text())
        config.calibration = CalibrationData(**cal_data)

    if scoreboard_roi:
        parts = [int(x.strip()) for x in scoreboard_roi.split(",")]
        if len(parts) == 4:
            config.scoreboard_roi = tuple(parts)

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
