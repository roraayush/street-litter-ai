"""Thread-safe Streamlit-WebRTC frame processor."""

from __future__ import annotations

import threading
import time
import uuid
from collections import Counter, deque
from datetime import datetime, timezone
from typing import Any

import av
from streamlit_webrtc import VideoProcessorBase

from src.classes import class_names
from src.detector import LitterDetector
from src.tracker import TrackLedger
from src.utils import get_logger

LOGGER = get_logger(__name__)


class LitterVideoProcessor(VideoProcessorBase):
    """Runs custom-model ByteTrack inference without touching Streamlit UI."""

    def __init__(self, confidence: float = 0.35, image_size: int = 640) -> None:
        self.confidence = confidence
        self.image_size = image_size
        self._lock = threading.Lock()
        self._ledger = TrackLedger()
        self._confidence_total = 0.0
        self._confidence_samples = 0
        self._last_frame_count = 0
        self._last_frame_categories: dict[str, int] = {}
        self._last_frame_average_confidence = 0.0
        self._latest_annotated_frame = None
        self._inference_ms = 0.0
        self._started_at: datetime | None = None
        self._ended_at: datetime | None = None
        self._frames_processed = 0
        self._fps_times: deque[float] = deque(maxlen=30)
        self._fps = 0.0
        self._error: str | None = None
        self.session_id = str(uuid.uuid4())
        try:
            self.detector = LitterDetector()
        except Exception as exc:
            self.detector = None
            self._error = str(exc)
            LOGGER.exception("Could not initialize live litter detector")

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        now = time.monotonic()
        try:
            image = frame.to_ndarray(format="bgr24")
            if self.detector is None:
                annotated = image
            else:
                with self._lock:
                    confidence, image_size = self.confidence, self.image_size
                detections, annotated, inference_ms = self.detector.track(
                    image,
                    confidence=confidence,
                    image_size=image_size,
                )
                with self._lock:
                    self._ledger.update(detections)
                    self._last_frame_count = len(detections)
                    self._last_frame_categories = dict(Counter(item.class_name for item in detections))
                    self._last_frame_average_confidence = (
                        sum(item.confidence for item in detections) / len(detections)
                        if detections
                        else 0.0
                    )
                    # Keep one replaceable in-memory frame for an explicit user capture.
                    self._latest_annotated_frame = annotated.copy()
                    self._inference_ms = inference_ms
                    self._confidence_total += sum(item.confidence for item in detections)
                    self._confidence_samples += len(detections)
                    frame_time = datetime.now(timezone.utc)
                    if self._started_at is None:
                        self._started_at = frame_time
                    self._ended_at = frame_time
                    self._frames_processed += 1
                    self._fps_times.append(now)
                    self._fps = (
                        (len(self._fps_times) - 1)
                        / max(0.001, self._fps_times[-1] - self._fps_times[0])
                        if len(self._fps_times) > 1
                        else 0.0
                    )
                    self._error = None
            return av.VideoFrame.from_ndarray(annotated, format="bgr24")
        except Exception as exc:
            LOGGER.exception("Frame processing failed")
            with self._lock:
                self._error = f"Frame processing error: {exc}"
            try:
                return av.VideoFrame.from_ndarray(frame.to_ndarray(format="bgr24"), format="bgr24")
            except Exception:
                return frame

    def set_settings(self, confidence: float, image_size: int) -> None:
        with self._lock:
            self.confidence = float(confidence)
            self.image_size = int(image_size)

    def capture_frame(self) -> dict[str, Any] | None:
        """Return a copy of the latest annotated frame for an explicit save action."""
        with self._lock:
            if self._latest_annotated_frame is None or self._ended_at is None:
                return None
            return {
                "image": self._latest_annotated_frame.copy(),
                "captured_at": self._ended_at.isoformat(),
                "category_counts": {
                    name: int(count) for name, count in self._last_frame_categories.items()
                },
                "total_detections": int(self._last_frame_count),
                "average_confidence": float(self._last_frame_average_confidence),
                "inference_ms": float(self._inference_ms),
                "session_id": self.session_id,
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            classes = class_names()
            track_counts = self._ledger.category_counts
            duration = (
                max(0.0, (self._ended_at - self._started_at).total_seconds())
                if self._ended_at is not None and self._started_at is not None
                else 0.0
            )
            return {
                "session_id": self.session_id,
                "start_time": self._started_at.isoformat() if self._started_at else None,
                "end_time": self._ended_at.isoformat() if self._ended_at else None,
                "duration": duration,
                "has_frames": self._frames_processed > 0,
                "current_frame_count": self._last_frame_count,
                "current_frame_categories": {
                    name: self._last_frame_categories.get(name, 0) for name in classes
                },
                "category_counts": {name: track_counts.get(name, 0) for name in classes},
                "total_unique_tracks": self._ledger.total,
                "average_confidence": (
                    self._confidence_total / self._confidence_samples
                    if self._confidence_samples
                    else 0.0
                ),
                "inference_ms": self._inference_ms,
                "fps": self._fps,
                "error": self._error,
            }

