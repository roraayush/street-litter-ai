#!/usr/bin/env python3
"""Fine-tune YOLO26n on the prepared TACO litter dataset."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.classes import class_names  # noqa: E402
from src.utils import get_logger, load_config, project_path  # noqa: E402

LOGGER = get_logger("train")


def _device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
    except Exception as exc:
        LOGGER.warning("Could not initialize CUDA support; selecting CPU: %s", exc)
    LOGGER.warning("CUDA is unavailable to this PyTorch installation; training on CPU.")
    return "cpu"


def _class_counts(dataset_root: Path) -> dict[str, int]:
    statistics_path = dataset_root / "statistics.json"
    if statistics_path.is_file():
        try:
            statistics = json.loads(statistics_path.read_text(encoding="utf-8"))
            values = statistics.get("objects_per_target_class", {})
            return {name: int(values.get(name, 0)) for name in class_names()}
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            LOGGER.warning("Could not read %s; counting prepared YOLO labels.", statistics_path)
    counts = [0] * len(class_names())
    for label_path in (dataset_root / "labels").rglob("*.txt"):
        for line in label_path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if fields and fields[0].isdigit() and int(fields[0]) < len(counts):
                counts[int(fields[0])] += 1
    return dict(zip(class_names(), counts))


def _has_images(directory: Path) -> bool:
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    return directory.is_dir() and any(
        item.is_file() and item.suffix.casefold() in valid_extensions
        for item in directory.rglob("*")
    )


def train(
    epochs: int | None = None,
    image_size: int | None = None,
    batch: int | None = None,
    workers: int | None = None,
    device: str = "auto",
    resume: bool = False,
    patience: int | None = None,
) -> Path:
    config = load_config()
    dataset_root = project_path(config["paths"]["dataset"])
    data_yaml = dataset_root / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"Prepared dataset is missing: {data_yaml}. Run python scripts/prepare_taco.py first."
        )
    data = json.loads((dataset_root / "statistics.json").read_text(encoding="utf-8")) if (dataset_root / "statistics.json").exists() else {}
    class_counts = _class_counts(dataset_root)
    threshold = int(config["dataset"]["min_examples_warning"])
    unavailable_images = int(data.get("missing_or_invalid_image_files", 0))
    if unavailable_images:
        LOGGER.warning(
            "%d of %d source images were missing or unreadable during preparation; "
            "see %s and rerun the downloader to retry missing files.",
            unavailable_images,
            int(data.get("source_images", unavailable_images)),
            dataset_root / "statistics.json",
        )
    print("TACO annotations available per target class before training:")
    for name, count in class_counts.items():
        suffix = "  WARNING: collect more examples for this underrepresented class." if count < threshold else ""
        print(f"  {name}: {count}{suffix}")
    if int(data.get("mapped_valid_annotations", 0)) == 0:
        LOGGER.warning("Dataset statistics do not include mapped annotation totals; verify the preparation report.")

    for split in ("train", "val", "test"):
        directory = dataset_root / "images" / split
        if not _has_images(directory):
            raise FileNotFoundError(f"No {split} images found at {directory}.")

    settings = config["training"]
    epochs = int(epochs if epochs is not None else settings["epochs"])
    image_size = int(image_size if image_size is not None else settings["imgsz"])
    workers = int(workers if workers is not None else settings["workers"])
    patience = int(patience if patience is not None else settings["patience"])
    model_device = _device(device if device != "auto" else str(settings.get("device", "auto")))
    if batch is None:
        batch = int(settings["batch_gpu"] if model_device != "cpu" else settings["batch_cpu"])
    if epochs < 1 or image_size < 32 or batch < 1 or workers < 0 or patience < 0:
        raise ValueError("epochs, batch, image size, workers, and patience must be valid positive values.")

    run_dir = project_path(config["paths"]["runs"]) / "street_litter"
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO

    if resume:
        last_path = weights_dir / "last.pt"
        if not last_path.is_file():
            raise FileNotFoundError(f"Cannot resume: checkpoint not found at {last_path}.")
        model = YOLO(str(last_path))
        LOGGER.info("Resuming training from %s", last_path)
        results = model.train(resume=True)
    else:
        model = YOLO(str(project_path(settings["pretrained_model"])))
        LOGGER.info(
            "Starting %d-epoch training on %s: imgsz=%d, batch=%d, workers=%d",
            epochs,
            model_device,
            image_size,
            batch,
            workers,
        )
        results = model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=image_size,
            batch=batch,
            workers=workers,
            device=model_device,
            project=str(project_path(config["paths"]["runs"])),
            name="street_litter",
            exist_ok=True,
            patience=patience,
            seed=int(config["project"]["seed"]),
            deterministic=True,
            pretrained=True,
            augment=True,
            hsv_h=0.015,
            hsv_s=0.65,
            hsv_v=0.4,
            degrees=3.0,
            translate=0.1,
            scale=0.5,
            fliplr=0.5,
            mosaic=0.7,
            close_mosaic=10,
            plots=True,
            save=True,
            save_period=10,
            verbose=True,
        )
    best = weights_dir / "best.pt"
    last = weights_dir / "last.pt"
    if not best.is_file() or not last.is_file():
        raise RuntimeError(
            f"Training returned without expected checkpoints. Inspect logs under {run_dir}."
        )
    model_dir = project_path("models")
    model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, model_dir / "best.pt")
    LOGGER.info("Training completed. Best checkpoint: %s", best)
    LOGGER.info("Inference checkpoint copied to %s", model_dir / "best.pt")
    return best


def main() -> None:
    config = load_config()
    settings = config["training"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=int(settings["epochs"]))
    parser.add_argument("--imgsz", type=int, default=int(settings["imgsz"]))
    parser.add_argument("--batch", type=int)
    parser.add_argument("--workers", type=int, default=int(settings["workers"]))
    parser.add_argument("--device", default=str(settings.get("device", "auto")), help="auto, cpu, 0, or a CUDA device index.")
    parser.add_argument("--patience", type=int, default=int(settings["patience"]))
    parser.add_argument("--resume", action="store_true", help="Resume the run from weights/last.pt.")
    parser.add_argument("--confidence", type=float, default=float(settings["confidence"]), help="Default live inference threshold saved in config.yaml; not a training loss parameter.")
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1.")
    config_path = project_path("config.yaml")
    config["inference"]["confidence"] = args.confidence
    import yaml

    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    train(
        epochs=args.epochs,
        image_size=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        resume=args.resume,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()

