# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import io
import tempfile
import unittest
from pathlib import Path

from .frame_preview import sheet, tile_width

try:
    from PIL import Image
except ImportError:
    Image = None


@unittest.skipIf(Image is None, "Run with the task Pillow environment")
class SheetTests(unittest.TestCase):
    def test_all_or_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b, c = [Path(folder) / f"{name}.png" for name in "abc"]
            Image.new("RGB", (80, 40), "red").save(a)
            b.write_bytes(b"truncated")
            stale = Path(folder) / "sheet.jpg"
            stale.write_bytes(b"old preview")
            paths = list(map(str, (a, b, c)))
            with self.assertRaises(ValueError) as err:
                sheet(paths, 64, 2)
            self.assertIn("b.png", str(err.exception))
            self.assertIn("c.png", str(err.exception))
            self.assertEqual(stale.read_bytes(), b"old preview")
            for path in (b, c):
                Image.new("RGB", (80, 40), "green").save(path)
            with Image.open(io.BytesIO(sheet(paths, 64, 2))) as preview:
                self.assertEqual(preview.size, (128, 64))
                self.assertGreater(preview.getpixel((4, 4))[0], 240)
                self.assertGreater(preview.getpixel((4, 42))[1], 100)


class TileWidthTests(unittest.TestCase):
    def test_requested_maximum(self):
        for width in (64, 640, 1280, 1350, 1500, 10**12):
            self.assertEqual(tile_width(width), min(1280, width))

    def test_invalid_width(self):
        for width in (None, "1280", 512.0, -1, 63):
            with self.assertRaises(ValueError):
                tile_width(width)
