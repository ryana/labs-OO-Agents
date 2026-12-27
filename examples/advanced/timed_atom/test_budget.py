# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .budget import Budget, history_guidance, observe_preview


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    def test_eta(self):
        with (
            patch(f"{__package__}.budget.time.time", return_value=100),
            patch(f"{__package__}.budget.time.monotonic", return_value=10),
        ):
            budget = Budget(700)
            self.assertIn("OVER BUDGET", budget.estimate(360, 2847, 1840))
            self.assertIn("margin after 180s reserve +20s", budget.estimate(1, 5, 100))
            with self.assertRaises(ValueError):
                budget.estimate(0, 10, 1)

    async def test_wait_preserves_running_job_at_reserve(self):
        job = SimpleNamespace(status="running")
        with (
            patch(f"{__package__}.budget.time") as clock,
            patch(f"{__package__}.budget.asyncio.sleep") as sleep,
        ):
            clock.time.return_value = 100
            clock.monotonic.side_effect = [10, 10, 10, 11]
            self.assertEqual(await Budget(281).wait(job, 1700), "running")
            sleep.assert_awaited_once_with(1)

    async def test_wait_stops_on_completion(self):
        job = SimpleNamespace(status="running")
        with patch(f"{__package__}.budget.asyncio.sleep") as sleep:
            sleep.side_effect = lambda _: setattr(job, "status", "done")
            self.assertEqual(await Budget(1e10).wait(job, 100), "done")
            sleep.assert_awaited_once()

    async def test_file_replacement_waits_for_complete_image(self):
        job = SimpleNamespace(status="running")
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "frame.jpg"
            image.write_bytes(b"stale\xff\xd9")
            writes = iter([b"partial", b"partial", b"new frame\xff\xd9", None])

            async def write_chunk(_):
                content = next(writes)
                if content:
                    image.write_bytes(content)

            with patch(f"{__package__}.budget.asyncio.sleep", side_effect=write_chunk):
                status = await Budget(1e10).wait_file(job, image, changed=True)
            self.assertEqual(status, "ready")
            self.assertEqual(image.read_bytes(), b"new frame\xff\xd9")
            self.assertEqual(job.status, "running")

    async def test_wait_file_stops_on_failure_and_reserve(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "missing"
            job = SimpleNamespace(status="failed")
            self.assertIn("failed", await Budget(1e10).wait_file(job, path))
            job.status = "running"
            self.assertEqual(await Budget(0).wait_file(job, path), "wait limit reached")
            self.assertEqual(job.status, "running")

    async def test_log_milestone(self):
        job = SimpleNamespace(status="running")
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "output"
            log.write_text("ready from old run\n")
            writes = iter(["", "warming\nwarming\n", "rea", "dy\n"])

            async def advance(_):
                with log.open("a") as stream:
                    stream.write(next(writes))

            with patch(f"{__package__}.budget.asyncio.sleep", side_effect=advance):
                result = await Budget(1e10).watch(job, log, "ready")
            self.assertEqual(result["reason"], "milestone")
            self.assertEqual(result["tail"].count("warming"), 1)
            self.assertEqual(job.status, "running")
            self.assertIn("ready from old run", log.read_text())

    async def test_watch_missing_log(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "output"
            job = SimpleNamespace(status="failed")
            result = await Budget(1e10).watch(job, log, "first")
            self.assertEqual(result["status"], "failed")
            job.status = "running"
            result = await Budget(0).watch(job, log, "first")
            self.assertEqual(result["reason"], "wait limit")
            self.assertEqual(job.status, "running")

    async def test_wait_any_preserves_slow_jobs(self):
        a = SimpleNamespace(name="first", status="running")
        b = SimpleNamespace(name="second", status="running")
        with patch(f"{__package__}.budget.asyncio.sleep") as sleep:
            sleep.side_effect = lambda _: setattr(b, "status", "failed")
            self.assertEqual(await Budget(1e10).wait_any([a, b]), {"second": "failed"})
            sleep.assert_awaited_once()
        self.assertEqual(await Budget(0).wait_any([a]), {})
        self.assertEqual(a.status, "running")

    async def test_slow_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "log"
            a, b = Path(tmp) / "a.png", Path(tmp) / "b.png"
            alerts = []
            flag = asyncio.Event()

            def notify(line):
                alerts.append(line)
                if "No new" in line:
                    flag.set()

            async def produce():
                log.write_text("busy")
                a.write_bytes(b"incomplete")
                await flag.wait()
                await asyncio.sleep(0.025)
                a.write_bytes(b"completeIEND\xaeB`\x82")
                await asyncio.sleep(0.005)
                return "preview"

            result = await asyncio.wait_for(
                observe_preview(produce, [a, b], notify, log=log, stall=0.02, interval=0.001), 2
            )
            self.assertEqual(result, "preview")
            self.assertEqual(len(alerts), 2)
            self.assertIn("log changed", alerts[0])
            self.assertIn("resumed, 1/2", alerts[1])

    def test_history_advice(self):
        stats = SimpleNamespace(overall_utilization=0.5, events_dropped=0)
        original = "stats\nCompact history: self.events.collapse()\ncontext docs"
        self.assertEqual(history_guidance(original, None), original)
        low = history_guidance(original, stats)
        self.assertIn("stats", low)
        self.assertIn("context docs", low)
        self.assertNotIn("collapse", low)
        stats.events_dropped = 1
        self.assertIn("collapse", history_guidance(original, stats))
        stats.events_dropped = 0
        stats.overall_utilization = 0.7
        self.assertIn("batch disjoint", history_guidance(original, stats))

    async def test_quality_alert_interrupts_wait(self):
        budget = Budget(1e10)
        job = SimpleNamespace(name="render", status="running")
        with patch(f"{__package__}.budget.asyncio.sleep") as sleep:
            sleep.side_effect = lambda _: budget.quality_alerts.append("frame 21")
            ready = await budget.wait_any([job])
            sleep.assert_awaited_once()
        self.assertEqual(ready, {})
        self.assertEqual(job.status, "running")
        self.assertEqual(budget.quality_alerts[0], "frame 21")
