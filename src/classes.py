"""Load and validate the editable TACO-to-project class mapping."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from src.utils import project_path


def normalize_name(value: str) -> str:
    """Normalize taxonomy text without doing fuzzy or substring matching."""
    return re.sub(r"\s+", " ", value.strip()).casefold()


@lru_cache(maxsize=1)
def mapping_config() -> dict[str, Any]:
    path = project_path("config/class_mapping.yaml")
    with path.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    classes = data.get("classes", [])
    if len(classes) != 6:
        raise ValueError(f"Expected exactly six target classes in {path}.")
    names = [str(item["name"]) for item in classes]
    if len({normalize_name(name) for name in names}) != len(names):
        raise ValueError("Target class names must be unique.")
    return data


def class_names() -> list[str]:
    return [str(item["name"]) for item in mapping_config()["classes"]]


def category_to_class_id() -> dict[str, int]:
    result: dict[str, int] = {}
    for class_id, target in enumerate(mapping_config()["classes"]):
        for name in target.get("taco_categories", []):
            key = normalize_name(str(name))
            if key in result:
                raise ValueError(f"TACO category {name!r} is mapped more than once.")
            result[key] = class_id
    return result


def map_category_name(name: str) -> int | None:
    """Return the exact mapped class id; unknown categories are not guessed."""
    return category_to_class_id().get(normalize_name(name))

