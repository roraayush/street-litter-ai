"""Pure helpers for validating COCO records and converting boxes to YOLO."""

from __future__ import annotations

import math


def coco_bbox_to_yolo(
    bbox: list[float] | tuple[float, ...], image_width: int, image_height: int
) -> tuple[float, float, float, float] | None:
    """Convert [x, y, width, height] to normalized center/size coordinates.

    Boxes crossing an image edge are clipped. Degenerate, non-finite, or
    out-of-frame boxes return None so callers can report and skip them.
    """
    if image_width <= 0 or image_height <= 0 or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x, y, width, height = (float(value) for value in bbox)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (x, y, width, height)):
        return None
    if width <= 0 or height <= 0:
        return None
    x1 = min(max(x, 0.0), float(image_width))
    y1 = min(max(y, 0.0), float(image_height))
    x2 = min(max(x + width, 0.0), float(image_width))
    y2 = min(max(y + height, 0.0), float(image_height))
    if x2 <= x1 or y2 <= y1:
        return None
    center_x = ((x1 + x2) / 2.0) / image_width
    center_y = ((y1 + y2) / 2.0) / image_height
    box_width = (x2 - x1) / image_width
    box_height = (y2 - y1) / image_height
    return center_x, center_y, box_width, box_height

