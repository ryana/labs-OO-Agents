# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Byte ceilings for an endpoint's projected chat or Responses request."""

import json
import logging
import re
from collections.abc import Mapping
from decimal import Decimal

from nooa.unifiedllm.image_previews import project_images
from nooa.unifiedllm.media_inputs import _error_texts, _http_status, rejected_media_kinds

logger = logging.getLogger(__name__)
_UNITS = {
    "b": 1,
    "bytes": 1,
    "kb": 1000,
    "kib": 1024,
    "mb": 1000**2,
    "mib": 1024**2,
    "gb": 1000**3,
    "gib": 1024**3,
}
_TRANSPORT = {
    "api_key",
    "client",
    "api_base",
    "base_url",
    "extra_headers",
    "timeout",
    "max_retries",
    "num_retries",
    "custom_llm_provider",
    "api_version",
    "organization",
}


def _body(exc):
    body = getattr(exc, "body", None)
    if body is None:
        response = getattr(exc, "response", None)
        if response is not None and getattr(response, "status_code", None) in (400, 413, 422):
            try:
                body = response.json()
            except (ValueError, AttributeError, RuntimeError):
                pass
    if isinstance(body, dict):
        error = body.get("error", body)
        if isinstance(error, dict):
            return error
    return {}


def aggregate_rejection(exc):
    status = _http_status(exc) or getattr(getattr(exc, "response", None), "status_code", None)
    code = getattr(exc, "code", None) or _body(exc).get("code")
    if code in ("request_too_large", "payload_too_large", "request_entity_too_large"):
        return True
    if status != 413 or rejected_media_kinds(exc):
        return False
    text = _error_texts(exc)
    return not re.search(
        r"\b(?:per[ -]?(?:image|file|attachment)|(?:image|file|attachment) (?:is too large|size|exceeds|too large))\b",
        text,
    )


def byte_limit(exc):
    body = _body(exc)
    for key in ("max_request_bytes", "limit_bytes", "max_bytes"):
        limit = body.get(key)
        if type(limit) is int and limit > 0:
            return limit
    match = re.search(
        r"(?:limit(?:ed)?|max(?:imum)?|exceeds?|up to|larger than|allowed)\D{0,48}([\d,]+(?:\.\d+)?)\s*(bytes|[kmg]i?b|b)\b",
        _error_texts(exc) + " " + str(body.get("message", "")).lower(),
    )
    if match:
        return int(Decimal(match[1].replace(",", "")) * _UNITS[match[2]])
    return None


def _size(data):
    return len(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode())


def _request_size(params):
    # Serialize the projected JSON body, including tools, framing and base64.
    # Transport options and auth headers never belong to the JSON entity.
    body = {k: v for k, v in params.items() if k not in _TRANSPORT}
    body.update(body.pop("extra_body", None) or {})
    return _size(body)


class RequestTooLarge(ValueError):
    status_code = 413


class RequestBudget:
    """One byte recovery per turn. Only retain the route's limit across calls."""

    def __init__(self, params, limits):
        self.params = params
        self.limits = limits
        self.slot = "messages" if "messages" in params else "input"
        self.key = (
            self.slot,
            params.get("model"),
            str(params.get("api_base") or params.get("base_url")),
            params.get("custom_llm_provider"),
        )
        self.retried = False
        if self.key in limits:
            self._reduce(*limits[self.key])

    def _reduce(self, limit, overhead, original=None):
        items = self.params[self.slot]
        try:
            before = _request_size(self.params) + overhead
        except (ValueError, TypeError) as exc:
            if original is not None:
                original.add_note("Unable to measure request safely")
                raise original from exc
            raise RequestTooLarge("Unable to measure request against known byte ceiling") from exc
        if limit is not None and before <= limit and original is None:
            return
        # Protect the latest user message even when a system suffix follows it.
        newest = max(
            (
                i
                for i, item in enumerate(items)
                if isinstance(item, Mapping)
                and (item.get("role") == "user" or item.get("type") == "input_image")
            ),
            default=len(items) - 1,
        )
        target = limit if limit is not None else 0
        size = before
        count = removed = 0

        def replace(image):
            nonlocal size, count, removed
            count += 1
            note = {
                "type": "input_text" if self.slot == "input" else "text",
                "text": "[Older image omitted for request size. Original retained in history.]",
            }
            saved = _size(image) - _size(note)
            if size > target and saved > 0:
                size -= saved
                removed += 1
                return [note]
            return [image]

        reduced = project_images(items[:newest], replace) + items[newest:]
        after = _request_size({**self.params, self.slot: reduced}) + overhead
        message = (
            f"Request bytes {before} -> {after}, limit {limit if limit is not None else 'unknown'}, "
            f"older inline images {count} -> {count - removed}"
        )
        logger.warning("%s", message)
        if after >= before or (limit is not None and after > limit):
            reason = message + ". Cannot fit without removing text or latest input."
            if original is not None:
                original.add_note(reason)
                raise original
            raise RequestTooLarge(reason)
        self.params[self.slot] = reduced

    def recover(self, exc):
        if self.retried or not aggregate_rejection(exc):
            return False
        self.retried = True
        limit = byte_limit(exc)
        # Prefer the wire measurement if the SDK exposes it. Keep a
        # conservative allowance for provider framing on subsequent turns.
        overhead = 0
        try:
            wire = int(exc.request.headers["content-length"])
            overhead = max(0, wire - _request_size(self.params))
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
            pass
        if limit:
            self.limits[self.key] = (limit, overhead)
        self._reduce(limit, overhead, exc)
        return True

    def send(self, call):
        try:
            return call()
        except Exception as exc:
            if not self.recover(exc):
                raise
        return call()

    async def asend(self, call):
        try:
            return await call()
        except Exception as exc:
            if not self.recover(exc):
                raise
        return await call()
