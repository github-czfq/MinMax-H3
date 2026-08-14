from __future__ import annotations

from typing import Any


CANVAS_ALIGNMENT = 32
HIGH_VRAM_CANVAS_WIDTH = 1344
HIGH_VRAM_CANVAS_HEIGHT = 768
HIGH_VRAM_CANVAS_PIXELS = HIGH_VRAM_CANVAS_WIDTH * HIGH_VRAM_CANVAS_HEIGHT
MAX_CANVAS_WIDTH = 1920
MAX_CANVAS_HEIGHT = 1088
MAX_CANVAS_PIXELS = MAX_CANVAS_WIDTH * MAX_CANVAS_HEIGHT


def canvas_pixel_count(width: int, height: int) -> int:
    return int(width) * int(height)


def canvas_policy_payload() -> dict[str, Any]:
    return {
        "policy": "area",
        "multiple": CANVAS_ALIGNMENT,
        "high_vram_warning": {
            "width": HIGH_VRAM_CANVAS_WIDTH,
            "height": HIGH_VRAM_CANVAS_HEIGHT,
            "pixels": HIGH_VRAM_CANVAS_PIXELS,
        },
        "maximum": {
            "width": MAX_CANVAS_WIDTH,
            "height": MAX_CANVAS_HEIGHT,
            "pixels": MAX_CANVAS_PIXELS,
        },
    }


__all__ = [
    "CANVAS_ALIGNMENT",
    "HIGH_VRAM_CANVAS_HEIGHT",
    "HIGH_VRAM_CANVAS_PIXELS",
    "HIGH_VRAM_CANVAS_WIDTH",
    "MAX_CANVAS_HEIGHT",
    "MAX_CANVAS_PIXELS",
    "MAX_CANVAS_WIDTH",
    "canvas_pixel_count",
    "canvas_policy_payload",
]
