"""Unique track accounting for live sessions."""

from __future__ import annotations

from collections import Counter

from src.detector import Detection


class TrackLedger:
    """Count each observed tracker ID once per session.

    Tracker IDs can be lost or reused in crowded or occluded scenes. Counts
    therefore estimate unique objects and are not guaranteed physical totals.
    """

    def __init__(self) -> None:
        self._tracks: dict[int, str] = {}

    def update(self, detections: list[Detection]) -> int:
        for detection in detections:
            if detection.track_id is not None:
                self._tracks.setdefault(detection.track_id, detection.class_name)
        return len(self._tracks)

    @property
    def total(self) -> int:
        return len(self._tracks)

    @property
    def category_counts(self) -> dict[str, int]:
        return dict(Counter(self._tracks.values()))

    @property
    def track_ids(self) -> set[int]:
        return set(self._tracks)

