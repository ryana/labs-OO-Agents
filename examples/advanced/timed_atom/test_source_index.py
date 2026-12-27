# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .source_index import SourceIndex


class SourceIndexTests(unittest.TestCase):
    def test_index_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = SourceIndex(tmp)
            path = Path(tmp) / "solver.py"
            path.write_text("def step():\n    pass\n")
            self.assertIn("step:1-2", index.scan())
            with patch.object(Path, "read_bytes", side_effect=AssertionError):
                self.assertEqual(index.scan(changes=True), "")
            path.write_text("def solve():\n    pass\n")
            self.assertIn("solve:1-2", index.scan(changes=True))
            path.write_text("def unfinished(")
            self.assertIn("parse failed", index.scan())
            path.unlink()
            self.assertIn("removed", index.scan(changes=True))
            with self.assertRaises(ValueError):
                index.scan("..")

    def test_resume_after_compaction(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            index = SourceIndex(tmp)
            path = Path(tmp) / "encode.py"
            path.write_text("abc")
            (Path(tmp) / "link").symlink_to(path)
            jobs = [SimpleNamespace(name="encode", status="done")]
            self.assertEqual(index.resume(["1", "2..3"], jobs), "")
            snapshot = index.resume(["1..10", "11"], jobs)
            self.assertIn("'encode.py' 3", snapshot)
            self.assertIn("'encode' done", snapshot)
            self.assertNotIn("link", snapshot)
            self.assertIn("encode.py", index.scan(changes=True))
            self.assertEqual(index.resume(["1..10", "11..12"], jobs), "")
            path.write_text("abcd")
            self.assertIn("'encode.py' 4", index.resume(["1..20"], []))
