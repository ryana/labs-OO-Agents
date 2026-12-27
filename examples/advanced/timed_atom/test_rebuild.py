# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import sys
import tempfile
import unittest
from pathlib import Path

from .budget import Budget
from .rebuild import rebuild


class RebuildTests(unittest.IsolatedAsyncioTestCase):
    async def test_hidden_dependency(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "make.py"
            (root / "asset").write_text("oak")
            (root / "out").write_text("oak")
            header = "from pathlib import Path\na = Path('asset')\n"
            build = "Path('out').write_text(a.read_text() if a.exists() else 'missing')\n"
            script.write_text(header + build)
            args = (root, [sys.executable, "make.py"], ["make.py"], ["out"], Budget(1e10))
            first = await rebuild(*args)
            self.assertFalse(first["match"])
            self.assertEqual(first["differences"], ["out"])
            self.assertEqual((root / "out").read_text(), "oak")
            script.write_text(header + "a.write_text('oak')\n" + build)
            second = await rebuild(*args)
            self.assertTrue(second["match"])
            self.assertNotEqual(first["inputs"], second["inputs"])

    async def test_manifest_and_deadline(self):
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "make.py"
            script.write_text("import time\ntime.sleep(10)\n")
            args = (folder, [sys.executable, "make.py"], ["make.py"])
            for names in (["../bad"], ["make.py"], ["/bad"], []):
                with self.assertRaises(ValueError):
                    await rebuild(*args, names, Budget(1e10))
            self.assertFalse((await rebuild(*args, ["out"], Budget(0)))["match"])
            self.assertFalse((await rebuild(*args, ["out"], Budget(1e10), seconds=0.1))["match"])
