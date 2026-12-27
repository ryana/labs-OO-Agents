# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read-only queries of the visible GPU, isolated from rendering jobs."""

import math
import subprocess

FIELDS = "index,name,driver_version,memory.free,memory.total,utilization.gpu"


def gpu_info(fields=FIELDS, timeout=5):
    """Return nvidia-smi CSV, preserving partial results on timeout."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    # GNU timeout gives this diagnostic its own process group. Do not put a
    # wrapper on PATH: renderers and persistent monitoring use their own limits.
    try:
        result = subprocess.run(
            [
                "timeout",
                "--kill-after=1s",
                f"{timeout}s",
                "nvidia-smi",
                f"--query-gpu={fields}",
                "--format=csv",
            ],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
    except OSError as exc:
        return f"GPU query unavailable: {exc}"
    output = (result.stdout + result.stderr).strip()
    if result.returncode in (124, 137, -9):
        return f"GPU query timed out after {timeout}s. Device state unknown.\n{output}"
    if result.returncode:
        return f"GPU query failed (exit {result.returncode}).\n{output}"
    return output
