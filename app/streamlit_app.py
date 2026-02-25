"""Squash Vision Analytics — Streamlit Dashboard.

MVP dashboard for uploading match videos, viewing annotated output,
heat maps, and match statistics.
"""

from __future__ import annotations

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
st.markdown("Player tracking, ball tracking, and heat maps for professional squash.")

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Upload & Process", "Match Analysis", "Heat Maps", "Statistics"],
)

if page == "Upload & Process":
    st.header("Upload Match Video")
    uploaded_file = st.file_uploader(
        "Choose a match video",
        type=["mp4", "avi", "mov", "mkv"],
    )

    if uploaded_file is not None:
        st.video(uploaded_file)
        st.info("Video uploaded successfully. Configure processing options below.")

        col1, col2 = st.columns(2)
        with col1:
            confidence = st.slider("Detection Confidence", 0.1, 1.0, 0.5)
            tracker = st.selectbox("Tracker", ["botsort", "bytetrack"])
        with col2:
            enable_ball = st.checkbox("Enable Ball Tracking", value=False)
            enable_ocr = st.checkbox("Enable Score OCR", value=True)

        if st.button("Process Video", type="primary"):
            st.warning(
                "Processing pipeline not yet connected to the dashboard. "
                "Use the CLI: `make process VIDEO=path/to/video.mp4`"
            )

elif page == "Match Analysis":
    st.header("Match Analysis")
    st.info(
        "Process a video first, then load the results here. "
        "This page will show the annotated video with player tracking overlays."
    )

    # Placeholder for processed results
    results_dir = st.text_input("Results Directory", "output/")
    if Path(results_dir).exists():
        result_files = list(Path(results_dir).glob("*/match_result.json"))
        if result_files:
            selected = st.selectbox("Select Match", [f.parent.name for f in result_files])
            st.json(Path(results_dir, selected, "match_result.json").read_text())
        else:
            st.warning("No processed matches found.")

elif page == "Heat Maps":
    st.header("Heat Maps")
    st.info("Heat maps will be displayed here after processing a match.")

    # Demo court rendering
    st.subheader("Court Layout Preview")
    try:
        from core.court import render_court
        import cv2
        import numpy as np

        court = render_court(show_labels=True)
        court_rgb = cv2.cvtColor(court, cv2.COLOR_BGR2RGB)
        st.image(court_rgb, caption="Standard squash court layout", use_container_width=True)
    except ImportError:
        st.warning("Install dependencies first: `make install`")

elif page == "Statistics":
    st.header("Match Statistics")
    st.info("Statistics will be populated after processing a match.")

    # Placeholder layout
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Rallies", "—")
        st.metric("Avg Rally Duration", "—")
    with col2:
        st.metric("Player A Distance", "—")
        st.metric("Player A T-Dominance", "—")
    with col3:
        st.metric("Player B Distance", "—")
        st.metric("Player B T-Dominance", "—")
