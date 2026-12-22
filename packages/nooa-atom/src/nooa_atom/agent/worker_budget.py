# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-request limits for delegated Atom work."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

from nooa.interactive import TaskResult

REPORT_TOKENS = 512
REPORT_SECONDS = 15


@dataclass(frozen=True)
class WorkerLimits:
    iterations: int | None
    tokens: int | None
    seconds: float | None

    def __post_init__(self) -> None:
        for value in (self.iterations, self.tokens):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError("Worker iteration and token limits must be positive integers")
        if self.seconds is not None and (
            type(self.seconds) not in (int, float)
            or not math.isfinite(self.seconds)
            or self.seconds <= 0
        ):
            raise ValueError("timeout_seconds must be finite and positive")


class WorkerBudget:
    """Live counters for one child turn. The current request counts until the next begins."""

    def __init__(self, limits: WorkerLimits):
        self._limits = limits
        self._start = time.monotonic()
        self._tokens = limits.tokens
        self._iteration = 0
        self._progress = ""

    @property
    def remaining_iterations(self) -> int | None:
        total = self._limits.iterations
        return None if total is None else max(0, total - max(0, self._iteration - 1))

    @property
    def remaining_output_tokens(self) -> int | None:
        return self._tokens

    @property
    def remaining_seconds(self) -> float | None:
        total = self._limits.seconds
        return None if total is None else max(0.0, total - (time.monotonic() - self._start))

    def _begin(self, params: dict[str, Any]) -> tuple[str, str | None]:
        self._iteration += 1
        left, tokens, seconds = self.remaining_iterations, self._tokens, self.remaining_seconds
        details = [f"Iteration {self._iteration}"]
        reason = None
        if left is not None:
            details[0] += f" of {self._limits.iterations}"
            details.append(f"{left} iterations left including this one")
            if left <= 1:
                reason = "iteration limit"
        if seconds is not None:
            details.append(f"{seconds:.1f} seconds left")
            if seconds <= REPORT_SECONDS:
                reason = "time limit"
        if tokens is not None:
            details.append(f"{tokens} output tokens left")
            if tokens <= REPORT_TOKENS:
                reason = "output token limit"
            cap = tokens if reason else tokens - REPORT_TOKENS
            params["max_tokens"] = min(params.get("max_tokens", cap), cap)
        if reason:
            instruction = (
                f"Report now ({reason}). Reply in plain text with findings, evidence "
                "and anything unverified. Start with COMPLETE: only if fully done. No tools, Python or return_result."
            )
        elif left == 2:
            instruction = "Last chance to use tools. Your next response must be the report."
        elif left is not None and left <= 4:
            instruction = "Prioritize outstanding work. Save the last iteration for your report."
        else:
            instruction = "Save budget for your final report."
        return "Worker budget (self.budget). " + ". ".join(details + [instruction]), reason

    def _charge(self, response: Any, params: dict[str, Any]) -> None:
        if self._tokens is not None:
            # Without usage, conservatively debit the entire requested allowance.
            used = getattr(response.usage, "output_tokens", None)
            self._tokens = max(
                0, self._tokens - (used if used is not None else params["max_tokens"])
            )

    def _result(self, reason: str, text: str = "", *, complete: bool = False) -> TaskResult:
        evidence = text or self._progress or "No findings recorded."
        status = "Final report" if complete else "Partial result"
        summary = f"{status} ({reason})"
        return TaskResult(
            solution_description=summary,
            evidence=evidence,
            how_to_verify="Verify outstanding claims before relying on this report.",
            report=f"{summary}. {evidence}"
            + ("" if complete else " Completion remains unverified."),
        )
