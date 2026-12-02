"""Search, inspect, export, and confirm deletion of stored reports."""

from __future__ import annotations

import csv
import io
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st

from src.classes import class_names
from src.database import (
    delete_session,
    export_sessions_csv,
    fetch_categories_for_sessions,
    fetch_category_counts,
    fetch_sessions,
)
from src.utils import project_path

st.set_page_config(page_title="History · STREET LITTER AI", page_icon="🗂️", layout="wide")
st.markdown(f"<style>{project_path('src/style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
st.title("Detection history")
st.caption("Review saved aggregate reports. Deletion removes the selected session and its category totals.")

filters = st.columns([1.2, 1, 1])
search = filters[0].text_input("Search session ID or coordinates")
start_date = filters[1].date_input("From", value=None)
end_date = filters[2].date_input("To", value=None)
records = fetch_sessions(
    search=search,
    start_date=start_date.isoformat() if isinstance(start_date, date) else None,
    end_date=end_date.isoformat() if isinstance(end_date, date) else None,
)
if not records:
    st.info("No sessions match these filters.")
    st.download_button(
        "Download all session reports (CSV)",
        data=export_sessions_csv(),
        file_name="street_litter_sessions.csv",
        mime="text/csv",
    )
    st.stop()

category_by_session = fetch_categories_for_sessions()
export_rows = []
for session in records:
    row = {key: session.get(key) for key in (
        "session_id", "start_time", "end_time", "duration", "total_unique_tracks",
        "average_confidence", "latitude", "longitude",
    )}
    row.update(category_by_session.get(str(session["session_id"]), {}))
    export_rows.append(row)
buffer = io.StringIO(newline="")
columns = list(dict.fromkeys(key for row in export_rows for key in row))
writer = csv.DictWriter(buffer, fieldnames=columns)
writer.writeheader()
writer.writerows(export_rows)
download_col, _ = st.columns([1, 3])
download_col.download_button(
    "Download filtered CSV",
    data=buffer.getvalue(),
    file_name="street_litter_filtered_sessions.csv",
    mime="text/csv",
    type="primary",
)
st.dataframe(
    [
        {
            "Session ID": item["session_id"],
            "Date and time": item["start_time"],
            "Duration (s)": round(float(item["duration"]), 1),
            "Tracked objects": item["total_unique_tracks"],
            "Average confidence": f"{float(item['average_confidence']):.1%}",
            "Latitude": item["latitude"],
            "Longitude": item["longitude"],
        }
        for item in records
    ],
    hide_index=True,
    width="stretch",
)

st.markdown("### Session details")
for session in records:
    label = f"{session['start_time']} · {session['total_unique_tracks']} tracked · {session['session_id'][:8]}"
    with st.expander(label):
        details, counts_col = st.columns([1, 1])
        details.write(f"**Session ID:** {session['session_id']}")
        details.write(f"**Start:** {session['start_time']}")
        details.write(f"**End:** {session['end_time']}")
        details.write(f"**Duration:** {float(session['duration']):.1f} seconds")
        details.write(f"**Average confidence:** {float(session['average_confidence']):.1%}")
        details.write(f"**Coordinates:** {session['latitude']}, {session['longitude']}")
        counts = category_by_session.get(str(session["session_id"]), {})
        counts_col.dataframe(
            [{"Category": name, "Tracked count": counts.get(name, 0)} for name in class_names()],
            hide_index=True,
            width="stretch",
        )
        confirmation_key = f"confirm_delete_{session['session_id']}"
        with st.form(f"delete_form_{session['session_id']}"):
            confirmed = st.checkbox(
                "I understand this permanently deletes this session report.",
                key=confirmation_key,
            )
            delete_clicked = st.form_submit_button("Delete session", type="secondary")
        if delete_clicked:
            if not confirmed:
                st.warning("Confirm deletion using the checkbox first.")
            elif delete_session(str(session["session_id"])):
                st.success("Session deleted.")
                st.rerun()
            else:
                st.error("This session was not found in the database.")

st.download_button(
    "Download all session reports (CSV)",
    data=export_sessions_csv(),
    file_name="street_litter_sessions.csv",
    mime="text/csv",
)

