# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read-only sequence diagnostics. Decode changed images on one CPU worker."""

import asyncio
import hashlib
import json
import sys
from pathlib import Path


def measure(path):
    from PIL import Image, ImageStat

    try:
        with Image.open(path) as image:
            if image.width * image.height > 16_000_000:
                return None
            small = image.convert("L").resize((96, 54), Image.Resampling.BOX)
            return ImageStat.Stat(small).mean[0], hashlib.sha256(small.tobytes()).hexdigest()
    except (ValueError, OSError, Image.DecompressionBombError):
        return None


def findings(samples, threshold=8):
    """Look for reversals, not sustained changes such as a cut."""
    jumps, repeats = [], []
    for i, sample in enumerate(samples):
        if i == 0 or not sample or not samples[i - 1]:
            continue
        left = samples[i - 1]
        if left[1] == sample[1]:
            repeats.append(i)
        if i + 1 == len(samples) or not samples[i + 1]:
            continue
        right = samples[i + 1]
        a, b = sample[0] - left[0], sample[0] - right[0]
        if a * b > 0 and min(abs(a), abs(b)) >= threshold:
            jumps.append((i, round((a + b) / 2, 2)))
    jumps.sort(key=lambda pair: -abs(pair[1]))
    return {"read": sum(map(bool, samples)), "flashes": jumps[:10], "similar": repeats[:10]}


async def decode(paths):
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        __file__,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        data, error = await asyncio.wait_for(proc.communicate(json.dumps(paths).encode()), 20)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    if proc.returncode:
        raise RuntimeError(error.decode(errors="replace")[-300:])
    return json.loads(data)


def stamp(path):
    try:
        stat = path.stat()
        if stat.st_size and path.is_file():
            return stat.st_ino, stat.st_size, stat.st_mtime_ns
    except OSError:
        pass
    return None


async def monitor(
    paths, job, budget, notify, *, seconds=3600, interval=10, threshold=8, reserve=180
):
    from .budget import _generation

    if not 3 <= len(paths) <= 4096 or interval < 1 or threshold <= 0:
        raise ValueError("Expected 3–4096 paths, interval >= 1s and a positive threshold")
    if seconds <= 0 or reserve < 0:
        raise ValueError("Expected positive seconds and nonnegative reserve")
    paths = [Path(p).absolute() for p in paths]
    stamps, samples = [None] * len(paths), [None] * len(paths)
    stop = max(reserve, budget.remaining() - seconds)
    unreadable = set()
    previous = None
    while budget.remaining() > stop:
        final = job.status != "running"
        changed = []
        for i, path in enumerate(paths):
            version = stamp(path)
            if stamps[i] == version:
                continue
            unreadable.discard(i)
            samples[i] = stamps[i] = None
            if version and _generation(path) == version:
                changed.append((i, version))
        for start in range(0, len(changed), 48):
            if budget.remaining() <= stop:
                break
            batch = changed[start : start + 48]
            try:
                values = await asyncio.wait_for(
                    decode([str(paths[i]) for i, _ in batch]), budget.remaining() - stop
                )
            except TimeoutError:
                break
            for (i, version), value in zip(batch, values, strict=True):
                if not value:
                    unreadable.add(i)
                elif stamp(paths[i]) == version:
                    stamps[i], samples[i] = version, value
        report = findings(samples, threshold)
        signal = (report["flashes"][:3], report["similar"][:3])
        if signal != previous and any(signal):
            notify(f"Check sequence indices (possible flash, similar to previous): {signal}")
        previous = signal
        if final:
            break
        await asyncio.sleep(max(0, min(interval, budget.remaining() - stop)))
    # A producer can replace a file during the last pass.
    for i, path in enumerate(paths):
        if stamps[i] != stamp(path):
            samples[i] = None
    report = findings(samples, threshold)
    missing = [i for i, sample in enumerate(samples) if sample is None]
    report.update(
        total=len(paths),
        complete=not missing,
        unreadable=len(unreadable),
        pending=len(missing) - len(unreadable),
        unchecked=missing[:16],
    )
    if missing:
        notify(
            f"Quality scan incomplete: {report['read']}/{len(paths)} read. "
            f"First unchecked indices: {missing[:8]}"
        )
    return report


if __name__ == "__main__":
    json.dump([measure(path) for path in json.load(sys.stdin)], sys.stdout)
