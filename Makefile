.PHONY: install install-dev install-training lint format test dashboard process train-detector train-tracknet clean

# Install production dependencies
install:
	uv sync

# Install development dependencies
install-dev:
	uv sync --extra dev

# Install training dependencies
install-training:
	uv sync --extra training

# Lint and format
lint:
	uv run ruff check src/ app/ tests/ training/
	uv run ruff format --check src/ app/ tests/ training/

format:
	uv run ruff check --fix src/ app/ tests/ training/
	uv run ruff format src/ app/ tests/ training/

# Type checking
typecheck:
	uv run mypy src/

# Run tests
test:
	uv run pytest tests/ -v

# Launch Streamlit dashboard
dashboard:
	uv run streamlit run app/streamlit_app.py

# Process a match video (use CALIBRATION=path and ARGS for extra options)
process:
	PYTHONPATH=src PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True uv run python -m pipeline.cli process $(VIDEO) $(if $(CALIBRATION),--calibration $(CALIBRATION)) $(ARGS)

# Calibrate court corners from a video frame
calibrate:
	PYTHONPATH=src uv run python -m pipeline.cli calibrate $(VIDEO) $(ARGS)

# Train player detector
train-detector:
	uv run python training/scripts/train_detector.py

# Train ball tracker (TrackNetV2)
train-tracknet:
	PYTHONPATH=src uv run python training/scripts/train_tracknet.py

# Annotate ball positions for TrackNet training
annotate-ball:
	PYTHONPATH=src uv run python training/scripts/annotate_ball.py $(VIDEO)

# Export models to ONNX
export:
	uv run python training/scripts/export_models.py

# Clean generated files
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	rm -rf dist/ build/ *.egg-info/
