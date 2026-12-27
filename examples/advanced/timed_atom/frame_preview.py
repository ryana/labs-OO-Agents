# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build image previews in an isolated interpreter with Pillow."""

import asyncio
import io
import json
import sys
from pathlib import Path


def sheet(paths, width, columns):
    from PIL import Image

    tiles = []
    height = 0
    errors = {}
    for path in paths:
        try:
            with Image.open(path) as image:
                image.thumbnail((width, width))
                tiles.append(image.convert("RGB"))
                height = max(height, image.height)
        except (OSError, ValueError) as exc:
            errors[path] = str(exc)
    if errors:
        raise ValueError(json.dumps(errors))
    rows = (len(tiles) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * width, rows * height))
    for k, tile in enumerate(tiles):
        canvas.paste(tile, (k % columns * width, k // columns * height))
    output = io.BytesIO()
    canvas.save(output, "JPEG", quality=90)
    return output.getvalue()


def tile_width(width):
    """Treat the requested width as an upper bound on preview detail."""
    if type(width) is not int or width < 64:
        raise ValueError("Use an integer tile width of at least 64")
    return min(width, 1280)


async def preview_batch(paths, *, width=640, columns=2, job=None, seconds=60, budget, display=True):
    """Show one fresh sheet. Fail closed if any input is missing or invalid."""
    from nooa.media import Image
    from nooa.runtime.media_capture import show

    paths = [str(Path(p).absolute()) for p in paths]
    width = tile_width(width)
    if not 1 <= len(paths) <= 12 or type(columns) is not int or not 1 <= columns <= 4:
        raise ValueError("Use 1–12 paths and 1–4 columns")
    if job is not None:
        states = await asyncio.gather(*(budget.wait_file(job, p, seconds) for p in paths))
        failed = {p: s for p, s in zip(paths, states, strict=True) if s != "ready"}
        if failed:
            return failed
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        __file__,
        json.dumps(paths),
        str(width),
        str(min(columns, len(paths))),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        data, error = await asyncio.wait_for(proc.communicate(), timeout=20)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    if proc.returncode or not data:
        raise ValueError(error.decode(errors="replace")[-1500:] or "Empty preview")
    image = Image.from_bytes(data, media_type="image/jpeg")
    if not display:
        return image
    show(image)
    return {"shown": len(paths)}


if __name__ == "__main__":
    sys.stdout.buffer.write(sheet(json.loads(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])))
