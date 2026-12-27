# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Advisory timing for background jobs. The host owns the hard timeout."""

import asyncio
import time
from collections import deque
from pathlib import Path


class Budget:
    def __init__(self, deadline):
        self.quality_alerts = deque(maxlen=8)
        self.end = time.monotonic() + (deadline - time.time())

    def remaining(self):
        return max(0, self.end - time.monotonic())

    def estimate(self, done, total, elapsed, reserve=180):
        """Estimate from observed units over elapsed seconds, excluding startup."""
        if not 0 < done <= total or elapsed <= 0 or reserve < 0:
            raise ValueError("Expected 0 < done <= total, elapsed > 0 and reserve >= 0")
        eta = (total - done) * elapsed / done
        margin = self.remaining() - reserve - eta
        state = "OVER BUDGET" if margin < 0 else "on pace"
        return f"{state} · ETA {eta:.0f}s · margin after {reserve}s reserve {margin:+.0f}s"

    async def wait_any(self, jobs, seconds=120, reserve=180):
        """Observe the first terminal state without draining or cancelling jobs."""
        jobs = list(jobs)
        if not jobs or seconds < 0 or reserve < 0:
            raise ValueError("Pass jobs and nonnegative wait limits")
        stop = min(time.monotonic() + seconds, self.end - reserve)
        while True:
            ready = {job.name: job.status for job in jobs if job.status != "running"}
            if ready or self.quality_alerts:
                return ready
            delay = stop - time.monotonic()
            if delay <= 0:
                return {}
            await asyncio.sleep(min(delay, 0.5))

    async def wait(self, job, seconds, reserve=180):
        """Observe without consuming progress events or cancelling the job."""
        if seconds < 0 or reserve < 0:
            raise ValueError("Use nonnegative seconds and reserve")
        stop = min(time.monotonic() + seconds, self.end - reserve)
        while job.status == "running":
            delay = stop - time.monotonic()
            if delay <= 0:
                break
            await asyncio.sleep(min(delay, 1))
        return job.status

    async def watch(self, job, log, marker, seconds=180, reserve=180):
        """Wait for literal text in newly appended log bytes, keeping a small tail."""
        if not marker or seconds < 0 or reserve < 0:
            raise ValueError("Use a nonempty marker and nonnegative time limits")
        path = Path(log)
        needle = marker.encode()
        stop = min(time.monotonic() + seconds, self.end - reserve)
        tail = deque(maxlen=5)
        carry = b""
        try:
            stat = path.stat()
            inode, offset = stat.st_ino, stat.st_size
        except FileNotFoundError:
            inode, offset = None, 0
        while True:
            chunk = b""
            try:
                stat = path.stat()
                if not path.is_file():
                    raise ValueError("Expected a regular log file")
                if stat.st_ino != inode or stat.st_size < offset:
                    inode, offset, carry = stat.st_ino, 0, b""
                with path.open("rb") as source:
                    source.seek(offset)
                    chunk = source.read(65536)
                    offset = source.tell()
            except FileNotFoundError:
                pass
            if chunk:
                for line in chunk.decode(errors="replace").splitlines():
                    line = line[-240:]
                    if line and (not tail or line != tail[-1]):
                        tail.append(line)
                if needle in carry + chunk:
                    reason = "milestone"
                    break
                carry = (carry + chunk)[1 - len(needle) :] if len(needle) > 1 else b""
            delay = stop - time.monotonic()
            if delay <= 0:
                reason = "wait limit"
                break
            if len(chunk) == 65536:
                await asyncio.sleep(0)
                continue
            if job.status != "running":
                reason = "job ended"
                break
            await asyncio.sleep(min(1, delay))
        return {"reason": reason, "status": job.status, "tail": list(tail)}

    async def wait_file(self, job, path, seconds=120, reserve=180, *, changed=False):
        """Wait for stable nonempty output, or a new generation with changed=True.

        Stability is a heuristic. Use atomic rename in producers when possible.
        Check JPEG/PNG end markers too, since an active writer can pause.
        """
        if seconds < 0 or reserve < 0:
            raise ValueError("Use nonnegative seconds and reserve")
        path = Path(path)
        stop = min(time.monotonic() + seconds, self.end - reserve)
        initial = _generation(path) if changed else None
        previous = None
        while True:
            current = _generation(path)
            if current and current != initial and current == previous:
                return "ready"
            if job.status != "running" and not current:
                return f"job {job.status}, file incomplete or missing"
            if job.status != "running" and current == initial:
                return f"job {job.status}, file unchanged"
            delay = stop - time.monotonic()
            if delay <= 0:
                return "wait limit reached"
            previous = current
            await asyncio.sleep(min(delay, 0.5))


def _generation(path):
    try:
        stat = path.stat()
        if not stat.st_size or not path.is_file():
            return None
        marker = {
            ".png": b"IEND\xaeB`\x82",
            ".jpg": b"\xff\xd9",
            ".jpeg": b"\xff\xd9",
        }.get(path.suffix.lower())
        if marker:
            if stat.st_size < len(marker):
                return None
            with path.open("rb") as stream:
                stream.seek(-len(marker), 2)
                if stream.read() != marker:
                    return None
        return stat.st_ino, stat.st_size, stat.st_mtime_ns
    except FileNotFoundError:
        return None


async def observe_preview(work, paths, notify, *, log=None, stall=90, interval=3):
    """Report stalled and resumed preview progress, never stop the producer."""
    if stall <= 0 or interval <= 0 or not 1 <= len(paths) <= 12:
        raise ValueError("Expected positive timings and 1–12 paths")
    last = time.monotonic()
    warned = False
    ready = set()
    log_path = Path(log) if log else None

    def log_state():
        if log_path:
            try:
                stat = log_path.stat()
                return stat.st_size, stat.st_mtime_ns
            except OSError:
                pass
        return None

    initial = log_state()
    pending = asyncio.create_task(work())
    try:
        while not pending.done():
            await asyncio.wait([pending], timeout=interval)
            now = time.monotonic()
            present = {p for p in paths if _generation(Path(p))}
            if present - ready:
                if warned or not ready:
                    reason = "resumed" if warned else "first output"
                    notify(f"{reason}, {len(present)}/{len(paths)} requested files present")
                warned = False
                last, initial = now, log_state()
            ready = present
            if pending.done() or warned or now - last < stall:
                continue
            detail = ""
            if log_path:
                detail = ", log changed" if initial != log_state() else ", log unchanged"
            notify(
                f"No new requested output for {int(now - last)}s{detail}. "
                "Check startup and progress before intervening."
            )
            warned = True
        return await pending
    finally:
        if not pending.done():
            pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


def history_guidance(message, stats):
    """Advise on voluntary edits without changing the automatic checkpoint policy."""
    pressure = stats.overall_utilization if stats is not None else None
    if pressure is None:
        return message
    if pressure < 0.65 and not stats.events_dropped:
        head, marker, tail = message.partition("Compact history: ")
        note = (
            "Keep history stable while there is room. Small manual edits can "
            "invalidate the cached prefix. Automatic checkpoints are enabled."
        )
        if marker:
            _, _, remainder = tail.partition("\n")
            return head + note + "\n" + remainder
        return message + "\n" + note
    return message + (
        "\nIf manually compacting, batch disjoint high-volume ranges in one cell. "
        "Retain live handles and verification evidence. Avoid rewriting existing summaries."
    )
