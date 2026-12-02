#!/usr/bin/env python3
"""Evaluate the trained custom detector on the held-out TACO test images."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.classes import class_names  # noqa: E402
from src.detector import validate_model_class_names  # noqa: E402
from src.utils import get_logger, load_config, project_path  # noqa: E402

LOGGER = get_logger("evaluate")


def _metric_array(box_metrics: Any, key: str, count: int) -> list[float | None]:
    raw = getattr(box_metrics, key, None)
    if raw is None:
        return [None] * count
    import numpy as np

    values = np.asarray(raw)
    if values.ndim == 0:
        values = values.reshape(1)
    elif values.ndim > 1:
        values = values.reshape(values.shape[0], -1).mean(axis=1)
    values = [float(value) for value in values.tolist()]
    class_indices = getattr(box_metrics, "ap_class_index", None)
    try:
        class_indices = [int(value) for value in class_indices] if class_indices is not None else []
    except TypeError:
        class_indices = []
    mapped: list[float | None] = [None] * count
    if len(class_indices) == len(values):
        for class_id, value in zip(class_indices, values):
            if 0 <= class_id < count:
                mapped[class_id] = value
    elif len(values) == count:
        mapped = values
    else:
        for index, value in enumerate(values[:count]):
            mapped[index] = value
    return mapped


def _test_support(dataset_root: Path, names: list[str]) -> tuple[int, dict[str, int]]:
    labels_dir = dataset_root / "labels" / "test"
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    image_count = sum(
        1 for path in (dataset_root / "images" / "test").rglob("*")
        if path.is_file() and path.suffix.casefold() in image_extensions
    )
    support = {index: 0 for index in range(len(names))}
    for path in labels_dir.rglob("*.txt"):
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if fields and fields[0].isdigit():
                    class_id = int(fields[0])
                    if class_id in support:
                        support[class_id] += 1
        except OSError as exc:
            LOGGER.warning("Could not read test label file %s: %s", path, exc)
    return image_count, {name: support[index] for index, name in enumerate(names)}


def evaluate(
    model_path: Path | None = None,
    image_size: int | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    config = load_config()
    model_path = model_path or project_path(config["paths"]["model"])
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Custom litter model not found: {model_path}. Train it with python train.py first."
        )
    dataset_root = project_path(config["paths"]["dataset"])
    data_yaml = dataset_root / "data.yaml"
    test_dir = dataset_root / "images" / "test"
    if not data_yaml.is_file() or not test_dir.is_dir() or not any(test_dir.rglob("*")):
        raise FileNotFoundError("The prepared test split is missing. Run python scripts/prepare_taco.py.")
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(f"Install project requirements before evaluation: {exc}") from exc
    selected_device = device
    if selected_device == "auto":
        selected_device = "0" if torch.cuda.is_available() else "cpu"
    image_size = int(image_size if image_size is not None else config["training"]["imgsz"])
    model = YOLO(str(model_path))
    try:
        validate_model_class_names(model.names)
    except ValueError as exc:
        raise RuntimeError(f"Checkpoint is not the configured custom litter model: {exc}") from exc
    start = time.perf_counter()
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=image_size,
        device=selected_device,
        plots=True,
        save_json=True,
        verbose=True,
    )
    wall_seconds = time.perf_counter() - start
    names = class_names()
    box = metrics.box
    precision = _metric_array(box, "p", len(names))
    recall = _metric_array(box, "r", len(names))
    ap50 = _metric_array(box, "ap50", len(names))
    ap = _metric_array(box, "ap", len(names))
    per_class = {
        name: {
            "precision": precision[index],
            "recall": recall[index],
            "map50": ap50[index],
            "map50_95": ap[index],
        }
        for index, name in enumerate(names)
    }
    speed = getattr(metrics, "speed", {}) or {}
    per_image_ms = sum(float(speed.get(key, 0.0)) for key in ("preprocess", "inference", "postprocess"))
    image_count, test_support = _test_support(dataset_root, names)
    for index, name in enumerate(names):
        per_class[name]["test_annotations"] = test_support[name]
    summary = {
        "model": str(model_path),
        "dataset": str(data_yaml),
        "split": "test",
        "test_images": image_count,
        "device": selected_device,
        "imgsz": image_size,
        "precision": float(getattr(box, "mp", 0.0)),
        "recall": float(getattr(box, "mr", 0.0)),
        "map50": float(getattr(box, "map50", 0.0)),
        "map50_95": float(getattr(box, "map", 0.0)),
        "per_class": per_class,
        "inference_ms_per_image": float(speed.get("inference", 0.0)),
        "total_pipeline_ms_per_image": per_image_ms,
        "approx_fps": 1000.0 / per_image_ms if per_image_ms > 0 else None,
        "validation_wall_seconds": wall_seconds,
        "metrics_are_measured": True,
        "limitations": (
            "TACO images are a small contextual litter dataset. Per-class scores may be unstable "
            "for classes with few held-out examples and should be read with the sample counts."
        ),
    }
    output_dir = project_path(config["paths"]["reports"])
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "evaluation.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_charts(summary, output_dir)
    save_dir = Path(str(getattr(metrics, "save_dir", "")))
    for name in ("confusion_matrix.png", "confusion_matrix_normalized.png"):
        candidate = save_dir / name
        if candidate.is_file():
            shutil.copy2(candidate, output_dir / name)
    print(json.dumps(summary, indent=2))
    print(f"Evaluation report: {report_path}")
    return summary


def _write_charts(summary: dict[str, Any], output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        LOGGER.warning("Matplotlib is unavailable; metrics JSON was saved but charts were skipped: %s", exc)
        return
    names = list(summary["per_class"])
    values = summary["per_class"]
    fig, axis = plt.subplots(figsize=(11, 5.6))
    x = list(range(len(names)))
    width = 0.24
    for offset, field, label, color in (
        (-width, "precision", "Precision", "#25815f"),
        (0, "recall", "Recall", "#e2a849"),
        (width, "map50", "mAP50", "#6486c8"),
    ):
        field_values = [values[name][field] or 0.0 for name in names]
        axis.bar([item + offset for item in x], field_values, width, label=label, color=color)
    axis.set_xticks(x, names, rotation=18, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Measured score")
    axis.set_title("Held-out TACO test performance by class")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False, ncols=3)
    fig.tight_layout()
    fig.savefig(output_dir / "evaluation_by_class.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=project_path(config["paths"]["model"]))
    parser.add_argument("--imgsz", type=int, default=int(config["training"]["imgsz"]))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    evaluate(args.model, args.imgsz, args.device)


if __name__ == "__main__":
    main()

