"""Explicit still-frame capture persistence; live frames are otherwise transient."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from src.database import delete_capture_record, fetch_captures, save_capture_record
from src.utils import PROJECT_ROOT, load_config, project_path


def _capture_directory(override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override).resolve()
    config = load_config()
    return project_path(config.get("paths", {}).get("captures", "captures")).resolve()


def save_frame_capture(
    image_bgr: Any,
    *,
    session_id: str,
    captured_at: str,
    category_counts: dict[str, int],
    average_confidence: float,
    inference_ms: float,
    latitude: float | None = None,
    longitude: float | None = None,
    database_path: str | Path | None = None,
    captures_directory: str | Path | None = None,
) -> str:
    """Save one annotated frame and its metadata after an explicit UI action."""
    import cv2

    if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
        raise ValueError("There is no processed camera frame to capture yet.")
    ok, encoded = cv2.imencode(
        ".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92]
    )
    if not ok:
        raise RuntimeError("Could not encode the camera frame as JPEG.")

    capture_id = str(uuid.uuid4())
    directory = _capture_directory(captures_directory)
    directory.mkdir(parents=True, exist_ok=True)
    image_path = directory / f"{capture_id}.jpg"
    image_path.write_bytes(encoded.tobytes())
    resolved_path = image_path.resolve()
    try:
        relative_path = resolved_path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        relative_path = str(resolved_path)

    try:
        save_capture_record(
            session_id=session_id,
            captured_at=captured_at,
            image_path=relative_path,
            category_counts=category_counts,
            average_confidence=average_confidence,
            inference_ms=inference_ms,
            latitude=latitude,
            longitude=longitude,
            database_path=database_path,
            capture_id=capture_id,
        )
    except Exception:
        image_path.unlink(missing_ok=True)
        raise
    return capture_id


def delete_saved_capture(
    capture_id: str,
    database_path: str | Path | None = None,
    captures_directory: str | Path | None = None,
) -> bool:
    """Remove a capture record and its image, constrained to the captures folder."""
    record = next(
        (item for item in fetch_captures(database_path) if item["capture_id"] == capture_id),
        None,
    )
    if record is None:
        return False

    image_path = Path(record["image_path"])
    if not image_path.is_absolute():
        image_path = project_path(image_path)
    image_path = image_path.resolve()
    capture_root = _capture_directory(captures_directory)
    if not image_path.is_relative_to(capture_root):
        raise ValueError("Capture image path is outside the configured captures folder.")
    if image_path.is_file():
        image_path.unlink()
    return delete_capture_record(capture_id, database_path)
