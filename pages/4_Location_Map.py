"""Map only manually supplied coordinates saved with reports."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.database import fetch_captures, fetch_categories_for_sessions, fetch_sessions
from src.utils import project_path

st.set_page_config(page_title="Litter Hotspots · STREET LITTER AI", page_icon="🗺️", layout="wide")
st.markdown(f"<style>{project_path('src/style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
st.title("Location and litter hotspots")
st.caption("Markers use coordinates that a person manually supplied when saving a session report or camera capture.")

sessions = fetch_sessions()
located = [
    item for item in sessions
    if item["latitude"] is not None and item["longitude"] is not None
]
located_captures = [
    item for item in fetch_captures()
    if item["latitude"] is not None and item["longitude"] is not None
]
if not located and not located_captures:
    st.info("No saved sessions or captures have coordinates yet. Add them when saving a live session or camera frame.")
    st.stop()

category_data = fetch_categories_for_sessions()
all_locations = located + located_captures
center = [
    sum(float(item["latitude"]) for item in all_locations) / len(all_locations),
    sum(float(item["longitude"]) for item in all_locations) / len(all_locations),
]
map_view = folium.Map(location=center, zoom_start=11, control_scale=True, tiles="OpenStreetMap")
for item in located:
    counts = category_data.get(str(item["session_id"]), {})
    breakdown = "<br>".join(
        f"{name}: {int(value)}" for name, value in sorted(counts.items()) if int(value) > 0
    ) or "No tracked objects"
    popup_html = (
        f"<b>Session</b>: {item['session_id'][:8]}<br>"
        f"<b>Date</b>: {item['start_time']}<br>"
        f"<b>Tracked objects</b>: {item['total_unique_tracks']}<br>"
        f"<b>Category totals</b><br>{breakdown}"
    )
    folium.Marker(
        location=[float(item["latitude"]), float(item["longitude"])],
        popup=folium.Popup(popup_html, max_width=360),
        tooltip=f"{item['total_unique_tracks']} tracked objects · {item['start_time']}",
        icon=folium.Icon(color="green", icon="recycle", prefix="fa"),
    ).add_to(map_view)
for item in located_captures:
    breakdown = "<br>".join(
        f"{name}: {int(value)}"
        for name, value in sorted(item["category_counts"].items())
        if int(value) > 0
    ) or "No detections"
    popup_html = (
        f"<b>Saved frame</b>: {item['capture_id'][:8]}<br>"
        f"<b>Date</b>: {item['captured_at']}<br>"
        f"<b>Objects in frame</b>: {item['total_detections']}<br>"
        f"<b>Category totals</b><br>{breakdown}"
    )
    folium.Marker(
        location=[float(item["latitude"]), float(item["longitude"])],
        popup=folium.Popup(popup_html, max_width=360),
        tooltip=f"{item['total_detections']} detections · {item['captured_at']}",
        icon=folium.Icon(color="blue", icon="camera", prefix="fa"),
    ).add_to(map_view)
st_folium(map_view, use_container_width=True, height=550, returned_objects=[])
if located:
    st.markdown("### Saved live sessions")
    st.dataframe(
        pd.DataFrame(located)[
            ["session_id", "start_time", "total_unique_tracks", "latitude", "longitude"]
        ].rename(
            columns={
                "session_id": "Session ID",
                "start_time": "Date and time",
                "total_unique_tracks": "Tracked objects",
                "latitude": "Latitude",
                "longitude": "Longitude",
            }
        ),
        hide_index=True,
        width="stretch",
    )
if located_captures:
    st.markdown("### Saved camera frames")
    st.dataframe(
        pd.DataFrame(located_captures)[
            ["capture_id", "captured_at", "total_detections", "latitude", "longitude"]
        ].rename(
            columns={
                "capture_id": "Capture ID",
                "captured_at": "Captured",
                "total_detections": "Detections",
                "latitude": "Latitude",
                "longitude": "Longitude",
            }
        ),
        hide_index=True,
        width="stretch",
    )

