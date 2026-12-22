# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-route projections of original inline images. No URL fetching or history edits."""

import base64
import io
import math
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, PositiveInt

from nooa.media_inputs import attachment_kind
from nooa.unifiedllm.media_inputs import _is_inline


class ImageLimits(BaseModel):
    """Provider ceilings apply even to high detail. The preview edge is optional."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    max_edge: PositiveInt | None = None
    max_pixels: PositiveInt | None = None
    preview_edge: PositiveInt | None = None

    def size(self, width, height, detail):
        edge = min(self.max_edge or max(width, height), max(width, height))
        if self.preview_edge and detail not in ("high", "original"):
            edge = min(edge, self.preview_edge)
        pixels = self.max_pixels or width * height
        scale = min(edge / max(width, height), math.sqrt(pixels / (width * height)))
        # With extreme aspect ratios the other axis can round up to one pixel.
        return tuple(min(pixels, max(1, int(side * scale))) for side in (width, height))


def _preview(block, limits):
    from PIL import Image, ImageOps

    nested = next(
        (key for key in ("image_url", "source") if isinstance(block.get(key), Mapping)), None
    )
    node = block[nested] if nested else block
    if node.get("type") == "base64":
        key = "data"
        payload = node.get(key)
        prefix = ""
    else:
        key = "url" if "url" in node else "image_url"
        prefix, _, payload = node[key].partition(",")
        if not prefix.lower().endswith(";base64"):
            return [block]
        prefix += ","
    try:
        with Image.open(io.BytesIO(base64.b64decode(payload))) as image:
            fmt = image.format
            if getattr(image, "is_animated", False):
                return [block]  # never silently flatten an animation
            original = ImageOps.exif_transpose(image) if image.getexif().get(274, 1) != 1 else image
            w, h = original.size
            tw, th = limits.size(w, h, node.get("detail", block.get("detail")))
            if (tw, th) == (w, h):
                return [block]
            output = io.BytesIO()
            original.resize((tw, th), Image.Resampling.LANCZOS).save(output, format=fmt)
    except (OSError, ValueError, TypeError):
        # Leave invalid/unsupported images for the existing media recovery.
        return [block]
    updated = {**node, key: prefix + base64.b64encode(output.getvalue()).decode("ascii")}
    preview = {**block, nested: updated} if nested else updated
    note = {
        "type": "input_text" if block["type"] == "input_image" else "text",
        "text": f"[Image preview {tw}x{th}, original {w}x{h}. Scale coordinates by {w}/{tw} and {h}/{th}.]",
    }
    return [note, preview]


def project_images(items, transform, *, top=True):
    """Transform image slots only, never tool arguments or native reasoning."""
    projected = []
    for item in items:
        if not isinstance(item, Mapping):
            projected.append(item)
            continue
        if attachment_kind(item) == "image" and _is_inline(item):
            blocks = transform(item)
            if top:
                blocks = [
                    {"role": "user", "content": b["text"]}
                    if b.get("type") in ("text", "input_text")
                    else b
                    for b in blocks
                ]
            projected.extend(blocks)
            continue
        slot = "output" if item.get("type") == "function_call_output" else "content"
        if (top or item.get("type") == "tool_result") and isinstance(item.get(slot), (tuple, list)):
            item = {**item, slot: project_images(item[slot], transform, top=False)}
        projected.append(item)
    return projected


def preview_images(messages, limits: ImageLimits):
    return project_images(messages, lambda block: _preview(block, limits))
