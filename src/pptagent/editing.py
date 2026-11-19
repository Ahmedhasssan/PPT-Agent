"""
Simple, safe edits to pictures before they go on a slide.

crop_to_fill: photos come in every shape (portrait, square, panorama). Cropping each to the
exact shape of its space on the slide makes every image slide look the same and leaves no
empty bands. The crop keeps the middle left-to-right and leans towards the top, where faces
and the main subject usually are, so people are not cut off at the forehead.

Nothing here changes what a picture shows beyond trimming its edges.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

KEEP_TOP = 0.3   # of the height that must go, take 30% from the top and 70% from the bottom


def crop_box(width: int, height: int, aspect: float) -> tuple[int, int, int, int]:
    """The (left, top, right, bottom) box of the largest area with this width/height ratio."""
    if width / height > aspect:                      # too wide: trim the sides equally
        new_width = round(height * aspect)
        left = (width - new_width) // 2
        return left, 0, left + new_width, height
    new_height = round(width / aspect)              # too tall: trim mostly from the bottom
    top = round((height - new_height) * KEEP_TOP)
    return 0, top, width, top + new_height


def crop_to_fill(source: Path, aspect: float, target: Path) -> Path:
    """Save a copy of source cropped to width/height = aspect, at target."""
    with Image.open(source) as picture:
        cropped = picture.crop(crop_box(picture.width, picture.height, aspect))
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix.lower() in (".jpg", ".jpeg"):
            cropped.convert("RGB").save(target, "JPEG", quality=90)
        else:
            cropped.save(target)
    return target
