"""Small analytics queries derived exclusively from saved database records."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Any

from src.classes import class_names
from src.database import fetch_categories_for_sessions, fetch_sessions


def dashboard_data(database_path: str | None = None) -> dict[str, Any]:
    sessions = fetch_sessions(database_path=database_path)
    by_session = fetch_categories_for_sessions(database_path=database_path)
    class_totals = Counter({name: 0 for name in class_names()})
    for counts in by_session.values():
        class_totals.update(counts)
    latest = sessions[0]["start_time"] if sessions else None
    return {
        "sessions": sessions,
        "session_count": len(sessions),
        "total_tracks": sum(int(item["total_unique_tracks"]) for item in sessions),
        "total_duration": sum(float(item["duration"]) for item in sessions),
        "latest": latest,
        "category_counts": dict(class_totals),
        "most_common": class_totals.most_common(1)[0][0]
        if any(class_totals.values())
        else "No detections yet",
        "categories_by_session": by_session,
    }


def format_timestamp(value: str | None) -> str:
    if not value:
        return "—"
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone().strftime("%d %b %Y, %H:%M")
    except ValueError:
        return value

