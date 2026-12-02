"""Custom-model inference with an explicit no-fallback policy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.classes import class_names
from src.utils import get_logger, project_path

LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    track_id: int | None = None


def filter_by_confidence(detections: list[Detection], threshold: float) -> list[Detection]:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Confidence threshold must be between 0 and 1.")
    return [item for item in detections if item.confidence >= threshold]


def validate_model_class_names(model_names: Any, expected_names: list[str] | None = None) -> None:
    expected_names = expected_names or class_names()
    if isinstance(model_names, dict):
        actual = [str(model_names[key]) for key in sorted(model_names)]
    else:
        actual = [str(value) for value in model_names]
    if [name.strip().casefold() for name in actual] != [
        name.strip().casefold() for name in expected_names
    ]:
        raise ValueError(
            "Checkpoint class names do not match the six configured litter classes. "
            f"Expected {expected_names}, got {actual}. Train the custom project model."
        )


class LitterDetector:
    """Load only a supplied custom checkpoint; never substitute COCO weights."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        config_path = project_path("config.yaml")
        if model_path is None:
            import yaml

            with config_path.open("r", encoding="utf-8") as stream:
                config = yaml.safe_load(stream)
            model_path = config["inference"]["model"]
        resolved = project_path(model_path)
        if not resolved.is_file():
            raise FileNotFoundError(
                f"Custom litter model not found: {resolved}. Prepare the TACO dataset "
                "and train the model first; no generic model is substituted."
            )
        try:
            from ultralytics import YOLO

            self.model: Any = YOLO(str(resolved))
            validate_model_class_names(self.model.names)
        except Exception as exc:
            LOGGER.exception("Failed to load custom model at %s", resolved)
            raise RuntimeError(f"Could not load custom model {resolved}: {exc}") from exc
        self.model_path = resolved

    def predict(
        self,
        frame: np.ndarray,
        confidence: float = 0.35,
        image_size: int = 640,
        device: str | int | None = None,
    ) -> tuple[list[Detection], np.ndarray, float]:
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty.")
        if not 0.0 <= confidence <= 1.0 or image_size < 32:
            raise ValueError("Confidence must be between 0 and 1 and image size must be at least 32.")
        kwargs: dict[str, Any] = {
            "conf": confidence,
            "imgsz": image_size,
            "verbose": False,
        }
        if device is not None:
            kwargs["device"] = device
        result = self.model.predict(source=frame, **kwargs)[0]
        detections = _extract_detections(result)
        annotated = result.plot(labels=True, conf=True)
        inference_ms = float(getattr(result, "speed", {}).get("inference", 0.0))
        return detections, annotated, inference_ms

    def track(
        self,
        frame: np.ndarray,
        confidence: float = 0.35,
        image_size: int = 640,
        tracker: str = "bytetrack.yaml",
    ) -> tuple[list[Detection], np.ndarray, float]:
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty.")
        if not 0.0 <= confidence <= 1.0 or image_size < 32:
            raise ValueError("Confidence must be between 0 and 1 and image size must be at least 32.")
        result = self.model.track(
            source=frame,
            conf=confidence,
            imgsz=image_size,
            tracker=tracker,
            persist=True,
            verbose=False,
        )[0]
        detections = _extract_detections(result)
        annotated = result.plot(labels=True, conf=True)
        inference_ms = float(getattr(result, "speed", {}).get("inference", 0.0))
        return detections, annotated, inference_ms


def _extract_detections(result: Any) -> list[Detection]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    names = getattr(result, "names", {})
    expected_names = class_names()
    rows: list[Detection] = []
    xyxy = boxes.xyxy.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy().astype(int)
    track_ids = boxes.id
    ids = track_ids.cpu().numpy().astype(int) if track_ids is not None else [None] * len(xyxy)
    for coordinates, confidence, class_id, track_id in zip(xyxy, confidences, class_ids, ids):
        model_name = str(
            names.get(int(class_id), class_id)
            if isinstance(names, dict)
            else names[int(class_id)] if 0 <= int(class_id) < len(names) else class_id
        )
        name = expected_names[class_id] if 0 <= class_id < len(expected_names) else model_name
        rows.append(
            Detection(
                class_id=int(class_id),
                class_name=name,
                confidence=float(confidence),
                bbox_xyxy=tuple(float(value) for value in coordinates),
                track_id=int(track_id) if track_id is not None else None,
            )
        )
    return rows

