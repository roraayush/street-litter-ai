#!/usr/bin/env python3
"""STREET LITTER AI — Streamlit home and project overview."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from src.analytics import dashboard_data, format_timestamp
from src.classes import class_names
from src.database import initialize_database
from src.utils import load_config, project_path

st.set_page_config(
    page_title="STREET LITTER AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)
initialize_database()
config = load_config()
css = project_path("src/style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🌱 STREET LITTER AI")
    st.caption("A computer vision project for cleaner streets")
    st.divider()
    st.markdown(
        "Use the navigation to open live detection, saved captures, analytics, "
        "history, location hotspots, and model details."
    )
    st.divider()
    st.caption("Video is never recorded; a still is stored only after you choose Capture and Save Frame.")
    st.caption("Session summaries and manually located still captures are saved locally after your action.")

data = dashboard_data()
weights_path = project_path(config["paths"]["model"])

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">COMPUTER VISION · COMMUNITY CLEANUP · REAL DATA</div>
      <h1>See litter.<br>Measure change.</h1>
      <p>STREET LITTER AI uses a custom-trained YOLO26 detector to find litter in camera
      frames, track detections across time, and turn saved sessions into practical
      cleanup insights.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not weights_path.is_file():
    st.info(
        "The custom model has not been trained yet. Download and prepare TACO, then run "
        "the training command in the project README before starting live detection."
    )
else:
    st.success("Custom litter model found and ready for live inference.")

metric_columns = st.columns(4)
metrics = [
    ("Recorded sessions", f"{data['session_count']}"),
    ("Tracked objects", f"{data['total_tracks']}"),
    ("Most seen category", str(data["most_common"])),
    ("Latest session", format_timestamp(data["latest"])),
]
for column, (label, value) in zip(metric_columns, metrics):
    column.markdown(
        f'<div class="card"><div class="card-label">{label}</div>'
        f'<div class="card-value">{value}</div></div>',
        unsafe_allow_html=True,
    )

st.write("")
left, right = st.columns([1.1, 0.9], gap="large")
with left:
    st.markdown("### From camera to useful data")
    st.markdown(
        """
        <div class="soft-panel">
        <b>1 · Detect</b><br><span class="section-note">A YOLO26 model trained on mapped TACO litter annotations predicts class, box, and confidence.</span><br><br>
        <b>2 · Track</b><br><span class="section-note">ByteTrack associates objects between consecutive frames for an estimated unique count.</span><br><br>
        <b>3 · Review</b><br><span class="section-note">Choose when to save a summary. Explore actual session counts, dates, and optional locations.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with right:
    st.markdown("### Detection categories")
    st.markdown(
        '<div class="soft-panel">'
        + "".join(f"<p>● &nbsp;{name}</p>" for name in class_names())
        + "</div>",
        unsafe_allow_html=True,
    )

st.write("")
st.markdown("### Project workflow")
st.markdown(
    """
    Download the official TACO annotations and images, inspect the class counts, prepare
    a reproducible 70/20/10 image-level split, train YOLO26n, then evaluate once against
    the held-out test images. Model scores become available only after that evaluation.
    """
)
with st.expander("Quick start"):
    st.code(
        "python -m venv .venv\n"
        ".venv\\Scripts\\activate\n"
        "pip install -r requirements.txt\n"
        "python scripts/download_dataset.py\n"
        "python scripts/prepare_taco.py\n"
        "python train.py --epochs 80 --imgsz 640\n"
        "python evaluate.py\n"
        "streamlit run app.py",
        language="powershell",
    )

