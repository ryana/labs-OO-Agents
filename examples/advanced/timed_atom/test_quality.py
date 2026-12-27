# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .quality import findings, measure, monitor


class QualityTests(unittest.IsolatedAsyncioTestCase):
    def test_ramp_cut_flash_and_hold(self):
        samples = [(v, str(v)) for v in [70, 71, 72, 50, 74, 75, 180, 180, 181]]
        report = findings(samples)
        self.assertEqual(report["flashes"], [(3, -23)])
        self.assertEqual(report["similar"], [7])
        samples[2] = None
        self.assertFalse(findings(samples)["flashes"])

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Requires Pillow")
    async def test_changes(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{i}.png" for i in range(4)]
            for path, value in zip(paths, [71, 40, 73, 75], strict=True):
                Image.new("L", (48, 32), value).save(path)
            paths[-1].write_bytes(b"incomplete")
            job = SimpleNamespace(status="running")
            alerts = []

            async def advance(_):
                self.assertEqual(len(alerts), 1)
                Image.new("L", (48, 32), 72).save(paths[1])
                Image.new("L", (48, 32), 74).save(paths[3])
                job.status = "done"

            async def local_decode(batch):
                return [measure(path) for path in batch]

            with (
                patch(f"{__package__}.quality.decode", local_decode),
                patch.object(asyncio, "sleep", advance),
            ):
                result = await monitor(
                    paths, job, SimpleNamespace(remaining=lambda: 600), alerts.append
                )
            self.assertTrue(result["complete"])
            self.assertEqual(result["read"], 4)
            self.assertEqual(result["flashes"], [])
            self.assertEqual(result["similar"], [])

    async def test_incomplete_at_reserve(self):
        alerts = []
        budget = SimpleNamespace(remaining=lambda: 160)
        result = await monitor(
            ["a", "b", "c"], SimpleNamespace(status="done"), budget, alerts.append
        )
        self.assertFalse(result["complete"])
        self.assertEqual(result["pending"], 3)
        self.assertIn("0/3", alerts[0])

    async def test_corrupt_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / str(i) for i in range(3)]
            paths[0].write_bytes(b"readable")
            paths[1].write_bytes(b"corrupt")
            with patch(f"{__package__}.quality.decode", return_value=[(100, "hash"), None]):
                result = await monitor(
                    paths,
                    SimpleNamespace(status="done"),
                    SimpleNamespace(remaining=lambda: 160),
                    lambda _: None,
                    reserve=90,
                )
            self.assertFalse(result["complete"])
            self.assertEqual(result["pending"], 1)
            self.assertEqual(result["unreadable"], 1)
            self.assertEqual(result["unchecked"], [1, 2])
