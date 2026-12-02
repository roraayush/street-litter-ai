#!/usr/bin/env python3
"""Print TACO annotation availability for the configured six classes."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.classes import category_to_class_id, class_names, normalize_name  # noqa: E402
from src.utils import load_config, project_path  # noqa: E402


def count_taco_annotations(annotation_path: Path) -> dict[str, int]:
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    id_to_name = {int(item["id"]): str(item["name"]) for item in data.get("categories", [])}
    mapping = category_to_class_id()
    counts: Counter[int] = Counter()
    for item in data.get("annotations", []):
        name = id_to_name.get(int(item.get("category_id", -1)))
        if name is not None:
            class_id = mapping.get(normalize_name(name))
            if class_id is not None:
                counts[class_id] += 1
    return {name: int(counts[index]) for index, name in enumerate(class_names())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    config = load_config()
    path = args.annotations or project_path(config["paths"]["annotations"])
    if not path.is_file():
        raise SystemExit(f"Annotation file not found: {path}. Run python scripts/download_dataset.py --annotations-only.")
    data = json.loads(path.read_text(encoding="utf-8"))
    counts = count_taco_annotations(path)
    if args.json:
        print(json.dumps({"images": len(data.get("images", [])), "annotations": len(data.get("annotations", [])), "classes": counts}, indent=2))
        return
    print(f"TACO source images: {len(data.get('images', []))}")
    print(f"TACO source annotations: {len(data.get('annotations', []))}")
    print("Annotations available per configured target class (before invalid-box filtering):")
    for name, count in counts.items():
        threshold = int(config["dataset"]["min_examples_warning"])
        suffix = " — WARNING: collect more examples before relying on this class." if count < threshold else ""
        print(f"  {name}: {count}{suffix}")


if __name__ == "__main__":
    main()

