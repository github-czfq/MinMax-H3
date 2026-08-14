"""Frame alignment extracted from the pinned WanGP scheduler."""

import math


def normalize_frame_count(frame_count: int, minimum: int, step: int, offset: int = 1) -> int:
    frame_count = max(minimum, frame_count)
    step = max(1, step)
    offset = max(0, offset)
    return math.ceil(max(0, frame_count - offset) / step) * step + offset if step > 1 else frame_count


__all__ = ["normalize_frame_count"]
