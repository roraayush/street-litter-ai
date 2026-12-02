#!/usr/bin/env python3
"""Prepare official TACO annotations as an image-level YOLO dataset."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.download_dataset import download_taco  # noqa: E402
from src.annotations import coco_bbox_to_yolo  # noqa: E402
from src.classes import category_to_class_id, class_names, mapping_config, normalize_name  # noqa: E402
from src.utils import get_logger, load_config, project_path  # noqa: E402

LOGGER = get_logger("prepare_taco")


def _safe_relative(file_name: str) -> Path:
    normalized = file_name.replace("\\", "/")
    relative = PurePosixPath(normalized)
    if relative.is_absolute() or ".." in relative.parts or (relative.parts and ":" in relative.parts[0]):
        raise ValueError(f"Unsafe image path in annotations: {file_name!r}")
    return Path(*relative.parts)


def _read_coco(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read TACO annotation file {path}: {exc}") from exc
    for key in ("images", "annotations", "categories"):
        if not isinstance(data.get(key), list):
            raise ValueError(f"TACO COCO file is missing a valid {key} array.")
    return data


def _split_image_ids(ids: list[int], seed: int, train: float, val: float) -> dict[str, list[int]]:
    shuffled = list(ids)
    random.Random(seed).shuffle(shuffled)
    train_count = int(round(len(shuffled) * train))
    val_count = int(round(len(shuffled) * val))
    if train_count + val_count > len(shuffled):
        val_count = len(shuffled) - train_count
    return {
        "train": shuffled[:train_count],
        "val": shuffled[train_count : train_count + val_count],
        "test": shuffled[train_count + val_count :],
    }


def _format_yolo(class_id: int, box: tuple[float, float, float, float]) -> str:
    return f"{class_id} " + " ".join(f"{value:.8f}" for value in box)


def _reset_generated_splits(dataset_root: Path, raw_root: Path) -> None:
    root = dataset_root.resolve()
    source_root = raw_root.resolve()
    for family in ("images", "labels"):
        for split_name in ("train", "val", "test"):
            target = root / family / split_name
            resolved_target = target.resolve()
            if not resolved_target.is_relative_to(root):
                raise ValueError(f"Generated split resolves outside the dataset folder: {target}")
            if (
                resolved_target == source_root
                or resolved_target.is_relative_to(source_root)
                or source_root.is_relative_to(resolved_target)
            ):
                raise ValueError(
                    f"Raw dataset and generated split paths overlap; refusing to replace {resolved_target}"
                )
            if target.is_symlink():
                raise ValueError(f"Refusing to replace a generated split directory symlink: {target}")
            if target.exists() and not target.is_dir():
                raise ValueError(f"Expected a generated split directory but found a file: {target}")
            if target.is_dir():
                shutil.rmtree(target)


def prepare_dataset(
    raw_root: Path | None = None,
    dataset_root: Path | None = None,
    seed: int | None = None,
    ensure_download: bool = True,
    download_limit: int | None = None,
) -> dict[str, Any]:
    config = load_config()
    raw_root = raw_root or project_path(config["paths"]["raw_dataset"])
    dataset_root = dataset_root or project_path(config["paths"]["dataset"])
    annotations_path = raw_root / "annotations.json"
    if ensure_download:
        result = download_taco(raw_root=raw_root, limit=download_limit)
        LOGGER.info("TACO download summary: %s", result)
        if result["failed"]:
            LOGGER.warning(
                "%d image downloads failed. Missing files will be reported and excluded; "
                "rerun scripts/download_dataset.py to retry.",
                result["failed"],
            )
    if not annotations_path.is_file():
        raise FileNotFoundError(
            f"Missing TACO annotations: {annotations_path}. Run python scripts/download_dataset.py."
        )
    coco = _read_coco(annotations_path)
    names = class_names()
    mapping = category_to_class_id()
    id_to_class: dict[int, int] = {}
    id_to_name: dict[int, str] = {}
    malformed_category_records = 0
    for item in coco["categories"]:
        try:
            category_id = int(item["id"])
            category_name = str(item["name"])
        except (KeyError, TypeError, ValueError):
            malformed_category_records += 1
            continue
        if category_id in id_to_name:
            malformed_category_records += 1
            continue
        id_to_name[category_id] = category_name
        class_id = mapping.get(normalize_name(category_name))
        if class_id is not None:
            id_to_class[category_id] = class_id
    images: dict[int, dict[str, Any]] = {}
    malformed_image_records = 0
    for item in coco["images"]:
        try:
            image_id = int(item["id"])
            str(item["file_name"])
        except (KeyError, TypeError, ValueError):
            malformed_image_records += 1
            continue
        if image_id in images:
            malformed_image_records += 1
            continue
        images[image_id] = item
    labels_by_image: dict[int, list[str]] = defaultdict(list)
    counts = Counter({index: 0 for index in range(len(names))})
    taco_category_counts: Counter[str] = Counter()
    invalid_boxes = 0
    malformed_annotations = 0
    ignored_unmapped = 0
    missing_image_records = 0

    image_sizes: dict[int, tuple[int, int]] = {}
    image_paths: dict[int, Path] = {}
    image_errors: dict[int, str] = {}
    eligible_records: dict[int, dict[str, Any]] = {}
    for image_id, record in images.items():
        try:
            relative = _safe_relative(str(record["file_name"]))
            path = raw_root / relative
            if not path.is_file():
                image_errors[image_id] = "missing image file"
                continue
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
            if width <= 0 or height <= 0:
                image_errors[image_id] = "invalid image dimensions"
                continue
            image_paths[image_id] = path
            image_sizes[image_id] = (width, height)
            eligible_records[image_id] = record
        except (KeyError, OSError, UnidentifiedImageError, ValueError) as exc:
            image_errors[image_id] = f"unreadable image: {exc}"

    for annotation in coco["annotations"]:
        try:
            image_id = int(annotation["image_id"])
            category_id = int(annotation["category_id"])
            bbox = annotation["bbox"]
        except (KeyError, TypeError, ValueError):
            malformed_annotations += 1
            continue
        if image_id not in images:
            missing_image_records += 1
            continue
        if category_id not in id_to_class:
            ignored_unmapped += 1
            continue
        if image_id not in image_sizes:
            continue
        width, height = image_sizes[image_id]
        converted = coco_bbox_to_yolo(bbox, width, height)
        if converted is None:
            invalid_boxes += 1
            continue
        class_id = id_to_class[category_id]
        labels_by_image[image_id].append(_format_yolo(class_id, converted))
        counts[class_id] += 1
        taco_category_counts[id_to_name.get(category_id, str(category_id))] += 1

    kept_ids = sorted(labels_by_image)
    if not kept_ids:
        raise RuntimeError(
            "No valid, mapped annotations were found. Check the class mapping and raw TACO images."
        )
    seed = int(seed if seed is not None else config["project"]["seed"])
    split_config = config["dataset"]
    train_fraction = float(split_config["train_fraction"])
    val_fraction = float(split_config["val_fraction"])
    test_fraction = float(split_config["test_fraction"])
    if min(train_fraction, val_fraction, test_fraction) <= 0 or abs(
        train_fraction + val_fraction + test_fraction - 1.0
    ) > 1e-9:
        raise ValueError("Dataset split fractions must be positive and sum to 1.")
    split = _split_image_ids(
        kept_ids,
        seed,
        train_fraction,
        val_fraction,
    )
    if set().union(*(set(ids) for ids in split.values())) != set(kept_ids):
        raise RuntimeError("Image-level split is incomplete.")
    if sum(len(items) for items in split.values()) != len(kept_ids):
        raise RuntimeError("An image was assigned to more than one split.")

    _reset_generated_splits(dataset_root, raw_root)
    for split_name in ("train", "val", "test"):
        image_dir = dataset_root / "images" / split_name
        label_dir = dataset_root / "labels" / split_name
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for image_id in split[split_name]:
            record = eligible_records[image_id]
            relative = _safe_relative(str(record["file_name"]))
            destination_image = image_dir / relative
            destination_label = label_dir / relative.with_suffix(".txt")
            destination_image.parent.mkdir(parents=True, exist_ok=True)
            destination_label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_paths[image_id], destination_image)
            destination_label.write_text("\n".join(labels_by_image[image_id]) + "\n", encoding="utf-8")

    absolute = dataset_root.resolve().as_posix()
    data_yaml = {
        "path": absolute,
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(names),
        "names": names,
    }
    import yaml

    (dataset_root / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    source_manifest: dict[str, str] = {}
    source_manifest_path = raw_root / "download_sources.json"
    if source_manifest_path.is_file():
        try:
            loaded_sources = json.loads(source_manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded_sources, dict):
                source_manifest = {
                    str(key): str(value) for key, value in loaded_sources.items() if value
                }
        except (OSError, json.JSONDecodeError):
            LOGGER.warning("Could not read TACO download source manifest: %s", source_manifest_path)
    attribution = {
        "dataset": "TACO: Trash Annotations in Context",
        "source": "https://github.com/pedropro/TACO",
        "paper": "https://arxiv.org/abs/2003.06975",
        "annotation_file": "annotations.json",
        "license_notice": (
            "The source COCO file has no licenses array. Image-level copyright and license "
            "terms are not established by this preparation script; check the original image "
            "source and current TACO terms before redistribution."
        ),
        "images": [
            {
                "id": int(record["id"]),
                "file_name": str(record.get("file_name", "")),
                "downloaded_from": source_manifest.get(str(record.get("file_name", ""))),
                "flickr_url": record.get("flickr_url"),
                "flickr_640_url": record.get("flickr_640_url"),
                "license_id": record.get("license"),
                "coco_url": record.get("coco_url"),
            }
            for record in coco["images"]
        ],
    }
    (dataset_root / "taco_attribution.json").write_text(
        json.dumps(attribution, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    target_distribution = {
        name: int(counts[index]) for index, name in enumerate(names)
    }
    split_counts = {}
    for split_name, ids in split.items():
        class_counts = Counter({index: 0 for index in range(len(names))})
        for image_id in ids:
            for line in labels_by_image[image_id]:
                class_counts[int(line.split()[0])] += 1
        split_counts[split_name] = {
            "images": len(ids),
            "annotations": int(sum(class_counts.values())),
            "objects_per_class": {
                name: int(class_counts[index]) for index, name in enumerate(names)
            },
        }
    statistics = {
        "dataset": "TACO",
        "source_images": len(coco["images"]),
        "source_annotations": len(coco["annotations"]),
        "mapped_valid_annotations": int(sum(counts.values())),
        "ignored_unmapped_annotations": ignored_unmapped,
        "invalid_boxes": invalid_boxes,
        "malformed_annotations": malformed_annotations,
        "malformed_category_records": malformed_category_records,
        "malformed_image_records": malformed_image_records,
        "annotations_with_missing_image_record": missing_image_records,
        "missing_or_invalid_image_files": len(image_errors),
        "eligible_images_with_mapped_objects": len(kept_ids),
        "images_excluded_without_valid_mapped_objects": len(coco["images"]) - len(kept_ids),
        "images_with_at_least_one_mapped_object": len(kept_ids),
        "seed": seed,
        "split": split_counts,
        "objects_per_target_class": target_distribution,
        "mapped_taco_category_counts": dict(sorted(taco_category_counts.items())),
        "taco_category_mapping": {
            item["name"]: list(item.get("taco_categories", []))
            for item in mapping_config()["classes"]
        },
        "image_errors": [
            {"image_id": image_id, "reason": reason}
            for image_id, reason in sorted(image_errors.items())
        ],
    }
    (dataset_root / "statistics.json").write_text(
        json.dumps(statistics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Source images: {statistics['source_images']}")
    print(f"Source annotations: {statistics['source_annotations']}")
    print(f"Valid mapped objects: {statistics['mapped_valid_annotations']}")
    print(f"Unmapped categories ignored: {ignored_unmapped}")
    print(f"Invalid boxes: {invalid_boxes}; malformed annotations: {malformed_annotations}")
    print(
        "Malformed category records: "
        f"{malformed_category_records}; malformed image records: {malformed_image_records}"
    )
    print(f"Missing/unreadable image files: {len(image_errors)}")
    print(f"Images split by original image, seed={seed}: {split_counts}")
    print("Annotations available per target class:")
    for name in names:
        count = target_distribution[name]
        warning = "  WARNING: insufficient examples; collect more labeled images." if count < int(split_config["min_examples_warning"]) else ""
        print(f"  {name}: {count}{warning}")
        missing_splits = [
            split_name for split_name in ("train", "val", "test")
            if split_counts[split_name]["objects_per_class"][name] == 0
        ]
        if missing_splits:
            print(f"    WARNING: no {name} annotations in: {', '.join(missing_splits)}")
    LOGGER.info("Wrote dataset, labels, data.yaml, statistics, and attribution to %s", dataset_root)
    return statistics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Override the reproducible image split seed.")
    parser.add_argument("--no-download", action="store_true", help="Use images already present in datasets/taco_raw.")
    parser.add_argument("--limit-download", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--raw-dir", type=Path, help="Override the raw TACO folder.")
    parser.add_argument("--output-dir", type=Path, help="Override the YOLO output folder.")
    args = parser.parse_args()
    stats = prepare_dataset(
        raw_root=args.raw_dir,
        dataset_root=args.output_dir,
        seed=args.seed,
        ensure_download=not args.no_download,
        download_limit=args.limit_download,
    )
    print(f"Prepared {stats['eligible_images_with_mapped_objects']} labeled images.")


if __name__ == "__main__":
    main()

