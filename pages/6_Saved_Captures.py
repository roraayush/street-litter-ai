"""Browse, download, and delete explicitly saved annotated camera frames."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.capture_store import delete_saved_capture
from src.database import fetch_captures
from src.utils import project_path

st.set_page_config(page_title="Saved Captures · STREET LITTER AI", page_icon="🖼️", layout="wide")
st.markdown(
    f"<style>{project_path('src/style.css').read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)
st.title("Saved camera captures")
st.caption(
    "Only still frames saved with the Capture and Save Frame button appear here. Images are stored locally; coordinates are optional and manually entered."
)

records = fetch_captures()
if not records:
    st.info("No camera frames have been saved yet. Start Live Detection and capture a frame to add one.")
    st.stop()

for capture in records:
    capture_id = str(capture["capture_id"])
    image_path = project_path(capture["image_path"])
    with st.container(border=True):
        image_col, details_col = st.columns([1.35, 1], gap="large")
        if image_path.is_file():
            image_col.image(str(image_path), caption="Saved annotated frame", width="stretch")
            image_col.download_button(
                "Download this JPG",
                data=image_path.read_bytes(),
                file_name=f"street_litter_capture_{capture_id[:8]}.jpg",
                mime="image/jpeg",
                key=f"download_capture_{capture_id}",
            )
        else:
            image_col.error("The image file for this capture is missing.")

        details_col.markdown(f"**Captured:** {capture['captured_at']}")
        details_col.markdown(f"**Capture ID:** `{capture_id}`")
        details_col.markdown(f"**Live session:** `{capture['session_id']}`")
        details_col.metric("Objects in frame", int(capture["total_detections"]))
        details_col.write(f"Average confidence: {float(capture['average_confidence']):.1%}")
        details_col.write(f"Inference: {float(capture['inference_ms']):.1f} ms")
        if capture["latitude"] is not None and capture["longitude"] is not None:
            details_col.write(
                f"Location: {float(capture['latitude']):.6f}, {float(capture['longitude']):.6f}"
            )
        else:
            details_col.write("Location: not provided")
        count_rows = [
            {"Category": category, "Detections": count}
            for category, count in capture["category_counts"].items()
        ]
        if count_rows:
            details_col.dataframe(
                pd.DataFrame(count_rows), hide_index=True, width="stretch"
            )

        with st.form(f"delete_capture_form_{capture_id}"):
            confirmed = st.checkbox(
                "I understand this permanently deletes this saved image and its metadata.",
                key=f"confirm_delete_capture_{capture_id}",
            )
            delete_clicked = st.form_submit_button("Delete capture", type="secondary")
        if delete_clicked:
            if not confirmed:
                st.warning("Confirm deletion using the checkbox first.")
            else:
                try:
                    if delete_saved_capture(capture_id):
                        st.success("Capture deleted.")
                        st.rerun()
                    else:
                        st.error("This capture was not found in the database.")
                except Exception as exc:
                    st.error(f"Could not delete the capture: {exc}")
