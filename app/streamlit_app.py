"""Squash Vision Analytics — Streamlit Dashboard.

Dashboard for viewing processed match results: annotated video,
heat maps, rally data, and player statistics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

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

# Navigation
page = st.sidebar.radio(
    "View",
    ["Overview", "Heat Maps", "Rallies", "Statistics"],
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
                st.markdown(f"**{label.replace('_', ' ').title()}**")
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
        "Player A": match_dir / "heatmap_player_a.jpg",
        "Player B": match_dir / "heatmap_player_b.jpg",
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
        if "Player A" in available:
            with col1:
                st.subheader("Player A")
                img = cv2.imread(str(available["Player A"]))
                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)

        if "Player B" in available:
            with col2:
                st.subheader("Player B")
                img = cv2.imread(str(available["Player B"]))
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

        # Rally table
        st.subheader("Rally Details")
        rally_data = []
        for r in rallies:
            rally_data.append(
                {
                    "#": r["number"],
                    "Start": f"{r['start_time_s']:.0f}s",
                    "End": f"{r['end_time_s']:.0f}s",
                    "Duration": f"{r['duration_s']:.0f}s",
                    "Score Before": r["score_before"],
                    "Score After": r["score_after"],
                    "Winner": (r["winner"] or "?").replace("_", " ").title(),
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
                label = player.replace("_", " ").title()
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
                    display_label = player_label.replace("_", " ").title()
                    if metric == "t_dominance":
                        st.metric(display_label, f"{val:.1%}")
                    elif isinstance(val, float):
                        st.metric(display_label, f"{val:.1f}")
                    else:
                        st.metric(display_label, f"{val:,}")

    # Raw JSON
    with st.expander("Raw Match Data"):
        st.json(result)
