#!/usr/bin/env python3
"""Run the trained litter model against a local webcam with ByteTrack IDs."""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import cv2

from src.classes import class_names
from src.detector import LitterDetector
from src.utils import load_config, project_path


def run(camera: int, confidence: float, image_size: int, model_path: Path) -> None:
    detector = LitterDetector(model_path)
    capture = cv2.VideoCapture(camera, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            f"Could not open camera {camera}. Check OS camera permission, close other camera apps, "
            "or try --camera with another device index."
        )
    last = time.perf_counter()
    fps = 0.0
    unique_ids: set[int] = set()
    print("Press Q or Escape to stop. Frames are not recorded.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                print("Camera returned an empty frame; stopping.")
                break
            detections, annotated, inference_ms = detector.track(
                frame, confidence=confidence, image_size=image_size
            )
            current = Counter(item.class_name for item in detections)
            unique_ids.update(item.track_id for item in detections if item.track_id is not None)
            now = time.perf_counter()
            instant = 1.0 / max(0.001, now - last)
            fps = instant if fps == 0 else (0.85 * fps + 0.15 * instant)
            last = now
            labels = "  ".join(f"{name}: {count}" for name, count in current.items()) or "No litter detected in the current frame."
            cv2.putText(
                annotated,
                f"FPS {fps:.1f} | Inference {inference_ms:.1f} ms | Frame objects {len(detections)} | Unique tracks {len(unique_ids)}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (34, 115, 76),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                labels[:130],
                (12, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (34, 115, 76),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("STREET LITTER AI — press Q to stop", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
    print(f"Session estimate: {len(unique_ids)} unique tracked IDs.")
    print("ByteTrack IDs can change or disappear; the estimate is not a guaranteed physical-object count.")


def main() -> None:
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera device index.")
    parser.add_argument("--conf", type=float, default=float(config["inference"]["confidence"]))
    parser.add_argument("--imgsz", type=int, default=int(config["inference"]["imgsz"]))
    parser.add_argument("--model", type=Path, default=project_path(config["inference"]["model"]))
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1.")
    try:
        run(args.camera, args.conf, args.imgsz, args.model)
    except Exception as exc:
        raise SystemExit(f"Live detection could not start: {exc}") from exc


if __name__ == "__main__":
    main()

