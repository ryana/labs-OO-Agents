# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Consume Responses events inside a single provider attempt."""

import inspect
import threading
import time
from types import SimpleNamespace
from typing import Any


def _field(item, name):
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


class ResponseStreamError(RuntimeError):
    def __init__(self, event):
        self.body = _field(event, "error") or event
        self.code = _field(self.body, "code")
        self.status_code = _field(self.body, "status_code")
        super().__init__(_field(self.body, "message") or self.code or "Responses stream error")


def _terminal(event: Any) -> Any:
    kind = _field(event, "type")
    if kind in ("error", "response.error"):
        raise ResponseStreamError(event)
    if kind not in ("response.completed", "response.failed", "response.incomplete"):
        return None  # Deltas are also in the terminal response. Never append them twice.
    response = _field(event, "response")
    if response is None:
        raise ResponseStreamError(event)
    if isinstance(response, dict):
        response = SimpleNamespace(**response)
    status = kind.split(".")[1]
    if status != "completed" or not _field(response, "status"):
        response.status = status
    if _field(response, "output") is None:
        if status == "completed":
            raise ConnectionError("Responses stream completed without output")
        response.output = []
    return response


def collect(stream, deadline: float | None):
    if hasattr(stream, "output"):
        return stream
    # LiteLLM holds the HTTP response on the iterator. Close a blocked
    # transport on deadline as well as checking between streamed events.
    close = getattr(stream, "close", None) or getattr(
        getattr(stream, "response", None), "close", None
    )
    timer = None
    expired = False

    def expire():
        nonlocal expired
        expired = True
        assert close is not None
        close()

    if deadline is not None and close and not inspect.isgenerator(stream):
        timer = threading.Timer(max(0, deadline - time.monotonic()), expire)
        timer.daemon = True
        timer.start()
    try:
        for event in stream:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Responses stream exceeded request_timeout")
            if (response := _terminal(event)) is not None:
                return response
        raise ConnectionError("Responses stream closed before a terminal event")
    except Exception as exc:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Responses stream exceeded request_timeout") from exc
        raise
    finally:
        if timer:
            timer.cancel()
            timer.join()
        if close and not expired:
            close()


async def acollect(stream):
    if hasattr(stream, "output"):
        return stream
    try:
        async for event in stream:
            if (response := _terminal(event)) is not None:
                return response
        raise ConnectionError("Responses stream closed before a terminal event")
    finally:
        close = (
            getattr(stream, "aclose", None)
            or getattr(stream, "close", None)
            or getattr(getattr(stream, "response", None), "aclose", None)
        )
        if close:
            result = close()
            if inspect.isawaitable(result):
                await result
