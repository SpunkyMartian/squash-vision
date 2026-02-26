"""Squash Vision Analytics — Streamlit Dashboard.

Dashboard for viewing processed match results: annotated video,
heat maps, rally data, and player statistics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

st.set_page_config(
    page_title="Squash Vision Analytics",
    page_icon="🏸",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Squash Vision Analytics")
st.markdown("Player tracking, heat maps, and match statistics for professional squash.")


def find_results(base_dir: str = "output") -> list[Path]:
    """Find all processed match result directories."""
    base = Path(base_dir)
    if not base.exists():
        return []
    return sorted(base.glob("*/match_result.json"), reverse=True)


def load_result(result_path: Path) -> dict:
    """Load a match result JSON file."""
    return json.loads(result_path.read_text())


def load_positions(match_dir: Path) -> dict[str, np.ndarray | None]:
    """Load player position .npy files if they exist."""
    positions = {}
    for label in ["player_a", "player_b"]:
        path = match_dir / f"{label}_positions.npy"
        positions[label] = np.load(str(path)) if path.exists() else None
    return positions


def classify_zone(y_court: float) -> str:
    """Classify a court Y coordinate into Front/Mid/Back zone."""
    if y_court < 9.75 / 3:
        return "Front"
    elif y_court < 2 * 9.75 / 3:
        return "Mid"
    else:
        return "Back"


# Sidebar — select match
st.sidebar.header("Match Selection")
results_dir = st.sidebar.text_input("Results Directory", "output")
result_files = find_results(results_dir)

if not result_files:
    st.info(
        "No processed matches found. Process a video first:\n\n"
        "```bash\n"
        "make process VIDEO=path/to/video.mp4\n"
        "```\n\n"
        "Or with calibration:\n"
        "```bash\n"
        "PYTHONPATH=src uv run python -m pipeline.cli process video.mp4 "
        "--calibration data/calibration.json --start-time 600 --duration 300\n"
        "```"
    )
    st.stop()

selected_match = st.sidebar.selectbox(
    "Select Match",
    [f.parent.name for f in result_files],
)
match_dir = Path(results_dir) / selected_match
result = load_result(match_dir / "match_result.json")

# Player name inputs
st.sidebar.header("Player Names")
player_a_name = st.sidebar.text_input("Player A Name", "Player A")
player_b_name = st.sidebar.text_input("Player B Name", "Player B")
name_map = {"player_a": player_a_name, "player_b": player_b_name}

# Navigation
page = st.sidebar.radio(
    "View",
    ["Overview", "Heat Maps", "Rallies", "Statistics", "Position Data"],
)

# --- Overview ---
if page == "Overview":
    st.header("Match Overview")

    col1, col2, col3, col4 = st.columns(4)
    stats = result.get("stats", {})
    with col1:
        st.metric("Duration", f"{result.get('duration_s', 0):.0f}s")
    with col2:
        st.metric("Frames", f"{result.get('frame_count', 0):,}")
    with col3:
        st.metric("Both Detected", f"{stats.get('both_detected_pct', 0):.1f}%")
    with col4:
        st.metric("Processing FPS", f"{stats.get('processing_fps', 0):.1f}")

    # Detection breakdown
    st.subheader("Detection Stats")
    det_col1, det_col2, det_col3 = st.columns(3)
    oh = stats.get("overhead_frames", 0)
    with det_col1:
        st.metric("Overhead Frames", f"{oh:,}")
    with det_col2:
        st.metric("Close-up Frames", f"{stats.get('closeup_frames', 0):,}")
    with det_col3:
        if oh > 0:
            one_pct = stats.get("one_detected", 0) / oh * 100
            none_pct = stats.get("none_detected", 0) / oh * 100
            st.metric("One Player", f"{one_pct:.1f}%")

    # Player stats
    players = result.get("players", {})
    if players:
        st.subheader("Player Statistics")
        pcol1, pcol2 = st.columns(2)
        for i, (label, pdata) in enumerate(players.items()):
            with pcol1 if i == 0 else pcol2:
                display_name = name_map.get(label, label.replace("_", " ").title())
                st.markdown(f"**{display_name}**")
                st.metric("Detections", f"{pdata.get('detections', 0):,}")
                st.metric("Distance", f"{pdata.get('total_distance_m', 0):.0f}m")
                st.metric("Avg Speed", f"{pdata.get('avg_speed_ms', 0):.2f} m/s")
                st.metric("T-Dominance", f"{pdata.get('t_dominance', 0):.1%}")

    # Annotated video
    video_path = match_dir / "annotated.mp4"
    if video_path.exists():
        st.subheader("Annotated Video")
        st.video(str(video_path))

# --- Heat Maps ---
elif page == "Heat Maps":
    st.header("Position Heat Maps")

    heatmap_files = {
        player_a_name: match_dir / "heatmap_player_a.jpg",
        player_b_name: match_dir / "heatmap_player_b.jpg",
        "Comparison": match_dir / "heatmap_comparison.jpg",
    }

    available = {k: v for k, v in heatmap_files.items() if v.exists()}

    if not available:
        st.warning("No heat maps found. Process with calibration data to generate heat maps.")
    else:
        if "Comparison" in available:
            st.subheader("Side-by-Side Comparison")
            import cv2

            comparison = cv2.imread(str(available["Comparison"]))
            comparison_rgb = cv2.cvtColor(comparison, cv2.COLOR_BGR2RGB)
            st.image(comparison_rgb, use_container_width=True)

        col1, col2 = st.columns(2)
        if player_a_name in available:
            with col1:
                st.subheader(player_a_name)
                img = cv2.imread(str(available[player_a_name]))
                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)

        if player_b_name in available:
            with col2:
                st.subheader(player_b_name)
                img = cv2.imread(str(available[player_b_name]))
                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)

    # Court layout preview
    st.subheader("Court Layout")
    try:
        import cv2

        from core.court import render_court

        court = render_court(show_labels=True, show_t=True)
        court_rgb = cv2.cvtColor(court, cv2.COLOR_BGR2RGB)
        st.image(court_rgb, caption="Standard squash court (6.4m x 9.75m)", width=400)
    except ImportError:
        pass

# --- Rallies ---
elif page == "Rallies":
    st.header("Rally Analysis")

    rallies = result.get("rallies", [])
    if not rallies:
        st.info("No rally data available. Enable OCR during processing to detect score changes.")
    else:
        st.metric("Total Rallies", len(rallies))

        durations = [r["duration_s"] for r in rallies]
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Avg Duration", f"{sum(durations) / len(durations):.1f}s")
        with col2:
            st.metric("Shortest", f"{min(durations):.1f}s")
        with col3:
            st.metric("Longest", f"{max(durations):.1f}s")

        # Rally duration bar chart
        st.subheader("Rally Durations")
        chart_data = {
            "Rally": [f"R{r['number']}" for r in rallies],
            "Duration (s)": durations,
        }
        st.bar_chart(chart_data, x="Rally", y="Duration (s)")

        # Rally table
        st.subheader("Rally Details")
        rally_data = []
        for r in rallies:
            winner_raw = r["winner"] or "?"
            winner_display = name_map.get(winner_raw, winner_raw.replace("_", " ").title())
            rally_data.append(
                {
                    "#": r["number"],
                    "Start": f"{r['start_time_s']:.0f}s",
                    "End": f"{r['end_time_s']:.0f}s",
                    "Duration": f"{r['duration_s']:.0f}s",
                    "Score Before": r["score_before"],
                    "Score After": r["score_after"],
                    "Winner": winner_display,
                }
            )
        st.dataframe(rally_data, use_container_width=True, hide_index=True)

        # Winner distribution
        winners = [r["winner"] for r in rallies if r["winner"]]
        if winners:
            st.subheader("Rally Winners")
            from collections import Counter

            counts = Counter(winners)
            for player, count in counts.most_common():
                label = name_map.get(player, player.replace("_", " ").title())
                pct = count / len(winners) * 100
                st.progress(pct / 100, text=f"{label}: {count} rallies ({pct:.0f}%)")

# --- Statistics ---
elif page == "Statistics":
    st.header("Match Statistics")

    players = result.get("players", {})
    if not players:
        st.info("No player statistics available.")
    else:
        st.subheader("Player Comparison")

        labels = list(players.keys())
        metrics = ["detections", "total_distance_m", "avg_speed_ms", "t_dominance"]
        metric_labels = ["Detections", "Total Distance (m)", "Avg Speed (m/s)", "T-Dominance"]

        for metric, label in zip(metrics, metric_labels, strict=True):
            st.markdown(f"**{label}**")
            cols = st.columns(len(labels))
            for i, player_label in enumerate(labels):
                val = players[player_label].get(metric, 0)
                with cols[i]:
                    display_name = name_map.get(
                        player_label, player_label.replace("_", " ").title()
                    )
                    if metric == "t_dominance":
                        st.metric(display_name, f"{val:.1%}")
                    elif isinstance(val, float):
                        st.metric(display_name, f"{val:.1f}")
                    else:
                        st.metric(display_name, f"{val:,}")

        # Court zone distribution
        st.subheader("Court Zone Distribution")
        positions = load_positions(match_dir)
        has_court_data = False

        try:
            from core.models import CalibrationData
            from court.homography import HomographyMapper

            cal_path = Path("data/calibration.json")
            if cal_path.exists():
                cal_data = CalibrationData(**json.loads(cal_path.read_text()))
                mapper = HomographyMapper(cal_data)

                zone_cols = st.columns(2)
                for idx, (label, pos_array) in enumerate(positions.items()):
                    if pos_array is None:
                        continue
                    # Map pixel positions to court coordinates
                    zones = {"Front": 0, "Mid": 0, "Back": 0}
                    for row in pos_array:
                        cp = mapper.pixel_to_court(row[1], row[2])
                        zones[classify_zone(cp.y)] += 1
                    total = sum(zones.values())
                    if total == 0:
                        continue
                    has_court_data = True
                    display_name = name_map.get(label, label.replace("_", " ").title())
                    with zone_cols[idx]:
                        st.markdown(f"**{display_name}**")
                        for zone, count in zones.items():
                            pct = count / total * 100
                            st.progress(pct / 100, text=f"{zone}: {pct:.1f}%")
        except (ImportError, FileNotFoundError):
            pass

        if not has_court_data:
            st.info("Zone distribution requires calibration data and position .npy files.")

        # Speed over time
        st.subheader("Speed Over Time (Fatigue Tracking)")
        positions = load_positions(match_dir)

        try:
            from core.models import CalibrationData
            from court.homography import HomographyMapper

            cal_path = Path("data/calibration.json")
            if cal_path.exists():
                cal_data = CalibrationData(**json.loads(cal_path.read_text()))
                mapper = HomographyMapper(cal_data)
                fps = result.get("fps", 50.0)

                speed_data: dict[str, list] = {"Time (s)": []}
                for label in ["player_a", "player_b"]:
                    display_name = name_map.get(label, label.replace("_", " ").title())
                    speed_data[display_name] = []

                for label, pos_array in positions.items():
                    if pos_array is None:
                        continue
                    display_name = name_map.get(label, label.replace("_", " ").title())
                    # Compute speed in 5-second windows
                    window_frames = int(fps * 5)
                    start_frame = int(result.get("start_frame", pos_array[0][0]))

                    for win_start in range(0, len(pos_array) - window_frames, window_frames):
                        win_end = win_start + window_frames
                        window = pos_array[win_start:win_end]

                        # Map to court coords and compute distance
                        total_dist = 0.0
                        for j in range(1, len(window)):
                            cp1 = mapper.pixel_to_court(window[j - 1][1], window[j - 1][2])
                            cp2 = mapper.pixel_to_court(window[j][1], window[j][2])
                            d = ((cp2.x - cp1.x) ** 2 + (cp2.y - cp1.y) ** 2) ** 0.5
                            if d < 3.0:  # filter jitter spikes
                                total_dist += d

                        time_s = (window[0][0] - start_frame) / fps
                        duration_s = (window[-1][0] - window[0][0]) / fps
                        speed = total_dist / duration_s if duration_s > 0 else 0

                        if label == "player_a":
                            speed_data["Time (s)"].append(time_s)
                        speed_data[display_name].append(speed)

                # Trim to shortest list length
                min_len = min(len(v) for v in speed_data.values()) if speed_data["Time (s)"] else 0
                if min_len > 0:
                    trimmed = {k: v[:min_len] for k, v in speed_data.items()}
                    st.line_chart(trimmed, x="Time (s)")
                else:
                    st.info("Not enough position data to compute speed over time.")
            else:
                st.info("Speed tracking requires calibration data (data/calibration.json).")
        except (ImportError, FileNotFoundError):
            st.info("Speed tracking requires calibration data and court mapping modules.")

    # Raw JSON
    with st.expander("Raw Match Data"):
        st.json(result)

# --- Position Data ---
elif page == "Position Data":
    st.header("Position Data")

    positions = load_positions(match_dir)
    has_data = False

    for label, pos_array in positions.items():
        if pos_array is None:
            continue
        has_data = True
        display_name = name_map.get(label, label.replace("_", " ").title())
        st.subheader(display_name)

        st.metric("Total Position Samples", f"{len(pos_array):,}")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Pixel Coordinates**")
            st.markdown(f"- X range: {pos_array[:, 1].min():.0f} - {pos_array[:, 1].max():.0f}")
            st.markdown(f"- Y range: {pos_array[:, 2].min():.0f} - {pos_array[:, 2].max():.0f}")
            st.markdown(f"- X mean: {pos_array[:, 1].mean():.0f}")
            st.markdown(f"- Y mean: {pos_array[:, 2].mean():.0f}")

        with col2:
            st.markdown("**Frame Coverage**")
            frame_range = pos_array[:, 0]
            st.markdown(f"- First frame: {frame_range.min():.0f}")
            st.markdown(f"- Last frame: {frame_range.max():.0f}")
            st.markdown(f"- Frame span: {frame_range.max() - frame_range.min():.0f}")

            fps = result.get("fps", 50.0)
            time_span = (frame_range.max() - frame_range.min()) / fps
            st.markdown(f"- Time span: {time_span:.1f}s")
            density = len(pos_array) / time_span if time_span > 0 else 0
            st.markdown(f"- Samples/sec: {density:.1f}")

        # Court coordinate stats (if calibration available)
        try:
            from core.models import CalibrationData
            from court.homography import HomographyMapper

            cal_path = Path("data/calibration.json")
            if cal_path.exists():
                cal_data = CalibrationData(**json.loads(cal_path.read_text()))
                mapper = HomographyMapper(cal_data)

                court_x = []
                court_y = []
                for row in pos_array[::10]:  # subsample for speed
                    cp = mapper.pixel_to_court(row[1], row[2])
                    court_x.append(cp.x)
                    court_y.append(cp.y)

                st.markdown("**Court Coordinates (meters, subsampled)**")
                ccol1, ccol2 = st.columns(2)
                with ccol1:
                    st.markdown(
                        f"- X: {min(court_x):.2f} - {max(court_x):.2f} "
                        f"(mean {sum(court_x) / len(court_x):.2f})"
                    )
                with ccol2:
                    st.markdown(
                        f"- Y: {min(court_y):.2f} - {max(court_y):.2f} "
                        f"(mean {sum(court_y) / len(court_y):.2f})"
                    )
        except (ImportError, FileNotFoundError):
            pass

    if not has_data:
        st.info(
            "No position data found. Process with `save_positions=True` to generate .npy files."
        )
