# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rebuild declared files in a fresh working directory inside the trial."""

import asyncio
import hashlib
import os
import shutil
import signal
import tempfile
from pathlib import Path


def files(names):
    if isinstance(names, (str, bytes)):
        raise ValueError("Use a list of relative filenames")
    result = set(map(Path, names))
    if not 1 <= len(result) <= 128 or any(
        p.is_absolute() or ".." in p.parts or not p.name for p in result
    ):
        raise ValueError("Use 1–128 paths beneath the workspace")
    return result


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hashes(base, paths):
    result = {}
    for name in sorted(paths):
        path = base / name
        if path.resolve() != path:
            raise ValueError(f"Symlink in build manifest: {name}")
        result[str(name)] = digest(path) if path.is_file() else None
    return result


def prepare(root, fresh, inputs):
    hashes(root, inputs)  # validate before copying
    for name in inputs:
        (fresh / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, fresh / name)
    return hashes(fresh, inputs)


async def rebuild(root, argv, inputs, outputs, budget, *, seconds=120, reserve=180):
    """Run a trusted CPU build using relative paths. The cwd is not a sandbox."""
    if not isinstance(argv, (list, tuple)) or not argv or seconds <= 0 or reserve < 0:
        raise ValueError("Expected argv, positive seconds and a nonnegative reserve")
    inputs, outputs = files(inputs), files(outputs)
    if inputs & outputs:
        raise ValueError("Do not seed the build with expected outputs")
    stop = max(reserve, budget.remaining() - seconds)
    if budget.remaining() <= stop:
        return {"match": False, "reason": "deadline reserve"}
    root = Path(root).resolve()
    with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryFile() as log:
        fresh = Path(folder).resolve()
        before = await asyncio.to_thread(prepare, root, fresh, inputs)
        if budget.remaining() <= stop:
            return {"match": False, "reason": "deadline reserve"}
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            PWD=str(fresh),
            PYTHONPATH="",
        )
        proc = await asyncio.create_subprocess_exec(
            *argv, cwd=fresh, env=env, stdout=log, stderr=log, start_new_session=True
        )
        try:
            await asyncio.wait_for(proc.wait(), budget.remaining() - stop)
        except TimeoutError:
            return {"match": False, "reason": "build timed out"}
        finally:
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await proc.wait()
        log.seek(max(0, log.tell() - 1200))
        current = await asyncio.to_thread(hashes, root, outputs)
        built = await asyncio.to_thread(hashes, fresh, outputs)
        stale = before != await asyncio.to_thread(hashes, root, inputs)
        differences = [k for k in current if not current[k] or built[k] != current[k]]
        return {
            "match": not (proc.returncode or stale or differences),
            "inputs_changed": stale,
            "inputs": before,
            "returncode": proc.returncode,
            "differences": differences,
            "generated": built,
            "log_tail": log.read().decode(errors="replace"),
        }
