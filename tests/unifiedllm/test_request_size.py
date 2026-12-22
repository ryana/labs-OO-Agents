# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A byte-limited gateway spanning several individually valid images."""

import base64
import copy
import io
import json
from types import SimpleNamespace

import litellm
import pytest
from PIL import Image

from nooa.unifiedllm import CompletionClient, ResponsesClient
from nooa.unifiedllm.request_size import RequestTooLarge, aggregate_rejection, byte_limit


class Rejection(Exception):
    status_code = 413


def image(color):
    out = io.BytesIO()
    Image.new("RGB", (400, 400), color).save(out, "PNG")
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()},
    }


@pytest.mark.parametrize("async_call", [True, False])
@pytest.mark.parametrize("client_type", [CompletionClient, ResponsesClient])
async def test_gateway(monkeypatch, client_type, async_call, caplog):
    chat = client_type == CompletionClient
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Keep this ☃"},
                image("red"),
                image("yellow"),
                image("green"),
            ],
        },
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [image("blue")]},
    ]
    original = copy.deepcopy(messages)
    requests = []

    def gateway(**params):
        key = "messages" if chat else "input"
        body = json.dumps(
            {k: params[k] for k in ("model", key)}, ensure_ascii=False, separators=(",", ":")
        ).encode()
        requests.append(body)
        if len(body) > 4096:
            raise Rejection("request body exceeds maximum of 4 KiB")
        if chat:
            return litellm.ModelResponse(
                choices=[{"message": {"role": "assistant", "content": "ok"}}]
            )
        return SimpleNamespace(output=[], usage=None, status="completed")

    async def agateway(**params):
        return gateway(**params)

    method = "completion" if chat else "responses"
    monkeypatch.setattr(
        litellm, ("a" if async_call else "") + method, agateway if async_call else gateway
    )
    async with client_type("openai/test", api_key="test", media_inputs=["image"]) as client:
        for _ in range(2):
            if async_call:
                await client.acall(messages)
            else:
                client.call(messages)
        assert messages == original
        assert len(requests) == 3
        assert len(requests[0]) > 4096 >= len(requests[1])
        assert requests[1] == requests[2]
        assert b"Keep this" in requests[1]
        assert original[0]["content"][1]["image_url"]["url"].encode() not in requests[1]
        assert original[-1]["content"][0]["image_url"]["url"].encode() in requests[1]
        assert "base64" not in caplog.text
        assert "limit 4096" in caplog.text
        # The only image now is the latest input. Refuse this turn locally.
        with pytest.raises(RequestTooLarge, match="latest input"):
            client.call([{"role": "user", "content": [image("red")] * 4}])
        assert len(requests) == 3


@pytest.mark.parametrize(
    "text,limit",
    [("max 1 MB", 1000000), ("limit: 1.5 MiB", 1572864), ("maximum 5,000 bytes", 5000)],
)
def test_units(text, limit):
    assert byte_limit(Rejection(text)) == limit


def test_specific_rejections():
    assert not aggregate_rejection(Rejection("Image too large"))
    assert not aggregate_rejection(ConnectionError())
    error = Rejection("invalid request")
    error.status_code = 400
    assert not aggregate_rejection(error)
    error.body = {"error": {"code": "request_too_large"}}
    assert aggregate_rejection(error)


def test_only_one_smaller_retry_and_no_text_retry(monkeypatch):
    calls = []

    def reject(**params):
        calls.append(params)
        raise Rejection("Payload too large")

    monkeypatch.setattr(litellm, "completion", reject)
    with CompletionClient("openai/test", api_key="test", media_inputs=["image"]) as client:
        with pytest.raises(Rejection):
            client.call(
                [{"role": "user", "content": [image("red")]}, {"role": "user", "content": "latest"}]
            )
        assert len(calls) == 2
        assert "base64" in str(calls[0]["messages"]) and "base64" not in str(calls[1]["messages"])
        with pytest.raises(Rejection) as exc:
            client.call([{"role": "user", "content": "unchanged"}])
        assert len(calls) == 3
        assert "Cannot fit" in exc.value.__notes__[0]


def test_request_framing_and_route_isolation():
    import httpx

    from nooa.unifiedllm.request_size import RequestBudget

    limits = {}

    def request():
        return {
            "model": "example",
            "messages": [
                {"role": "user", "content": [image("blue")]},
                {"role": "user", "content": "newest"},
            ],
        }

    rejected = request()
    budget = RequestBudget(rejected, limits)
    wire = httpx.Request("POST", "https://example.invalid", content=b"x" * 5000)
    response = httpx.Response(413, request=wire, json={"error": {"max_request_bytes": 4096}})
    assert budget.recover(httpx.HTTPStatusError("too large", request=wire, response=response))
    assert "base64" not in str(rejected)
    later = request()
    RequestBudget(later, limits)
    assert later == rejected
    other = request() | {"api_base": "https://other.invalid"}
    RequestBudget(other, limits)
    assert "base64" in str(other)
