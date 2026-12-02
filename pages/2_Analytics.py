"""Interactive charts from actual saved SQLite session records."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics import dashboard_data, format_timestamp
from src.classes import class_names
from src.utils import project_path

st.set_page_config(page_title="Analytics · STREET LITTER AI", page_icon="📊", layout="wide")
st.markdown(f"<style>{project_path('src/style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
data = dashboard_data()

st.title("Analytics dashboard")
st.caption("Charts are computed from session reports saved in the local SQLite database.")
if not data["sessions"]:
    st.info("No saved sessions yet. Run a live detection session and choose Save Session Report to populate this dashboard.")
    st.stop()

columns = st.columns(5)
cards = [
    ("Detection sessions", str(data["session_count"])),
    ("Recorded tracked objects", str(data["total_tracks"])),
    ("Most frequent category", str(data["most_common"])),
    ("Latest session", format_timestamp(data["latest"])),
    ("Total duration", f"{data['total_duration'] / 60:.1f} min"),
]
for column, (label, value) in zip(columns, cards):
    column.markdown(
        f'<div class="card"><div class="card-label">{label}</div>'
        f'<div class="card-value">{value}</div></div>',
        unsafe_allow_html=True,
    )

category_totals = {name: int(data["category_counts"].get(name, 0)) for name in class_names()}
left, right = st.columns(2, gap="large")
category_frame = pd.DataFrame(
    [{"Category": name, "Tracked objects": count} for name, count in category_totals.items()]
)
with left:
    st.markdown("### Category totals")
    bar = px.bar(
        category_frame,
        x="Category",
        y="Tracked objects",
        color="Tracked objects",
        color_continuous_scale=["#c4e4d0", "#1f855e"],
    )
    bar.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Tracked objects")
    st.plotly_chart(bar, width="stretch")
with right:
    st.markdown("### Distribution")
    nonzero = category_frame[category_frame["Tracked objects"] > 0]
    if nonzero.empty:
        st.info("Saved sessions contain no tracked objects yet.")
    else:
        pie = px.pie(
            nonzero,
            names="Category",
            values="Tracked objects",
            hole=0.48,
            color_discrete_sequence=["#1f855e", "#75aa79", "#e2a849", "#6486c8", "#a67bc2", "#7a8f86"],
        )
        st.plotly_chart(pie, width="stretch")

st.markdown("### Detection activity over time")
activity = pd.DataFrame(data["sessions"])
activity["Session date"] = pd.to_datetime(activity["start_time"], errors="coerce").dt.date
by_day = (
    activity.groupby("Session date", as_index=False)
    .agg(sessions=("session_id", "count"), tracked_objects=("total_unique_tracks", "sum"))
    .sort_values("Session date")
)
line = px.line(
    by_day,
    x="Session date",
    y=["sessions", "tracked_objects"],
    markers=True,
    labels={"value": "Count", "variable": "Measure"},
    color_discrete_sequence=["#1f855e", "#e2a849"],
)
st.plotly_chart(line, width="stretch")

st.markdown("### Session summary")
st.dataframe(
    activity[
        ["session_id", "start_time", "duration", "total_unique_tracks", "average_confidence", "latitude", "longitude"]
    ].rename(
        columns={
            "session_id": "Session ID",
            "start_time": "Started",
            "duration": "Duration (s)",
            "total_unique_tracks": "Tracked objects",
            "average_confidence": "Average confidence",
            "latitude": "Latitude",
            "longitude": "Longitude",
        }
    ),
    hide_index=True,
    width="stretch",
)

