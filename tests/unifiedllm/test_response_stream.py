# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import litellm
import pytest
from pydantic import BaseModel

from nooa.unifiedllm import ResponsesClient, RetryConfig
from nooa.unifiedllm.http_config import HttpConfig
from nooa.unifiedllm.response_stream import ResponseStreamError

MESSAGES = [{"role": "user", "content": "go"}]
NO_RETRY = RetryConfig(max_retries=0, rate_limit_extra_retries=0)


class Answer(BaseModel):
    value: int


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("case", ["text", "tools", "incomplete", "failed", "error", "eof"])
async def test_response_stream(monkeypatch, asynchronous, case):
    output = [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": '{"value":1}'}],
        }
    ]
    if case == "tools":
        output = [
            {"type": "reasoning", "encrypted_content": "opaque", "summary": []},
            {"type": "function_call", "call_id": "xyz", "name": "tool", "arguments": '{"x":2}'},
        ]
    status = case if case in ("incomplete", "failed") else "completed"
    final = SimpleNamespace(
        output=output,
        status=status,
        usage={"input_tokens": 7, "output_tokens": 4},
        incomplete_details={"reason": "max_output_tokens"},
        error={"message": "failure"},
    )
    if case in ("incomplete", "failed"):
        final.output = []
    events = [{"type": "response.output_text.delta", "delta": "discard"}]
    if case == "error":
        events.append({"type": "error", "message": "bad request", "code": "invalid_request_error"})
    elif case != "eof":
        events.append(SimpleNamespace(type="response." + status, response=final))
    closed = []

    def stream():
        try:
            yield from events
        finally:
            closed.append(True)

    async def astream():
        try:
            for event in events:
                yield event
        finally:
            closed.append(True)

    async def run(streaming):
        async with ResponsesClient(
            "openai/gpt-5.6", api_key="test", retry_config=NO_RETRY, stream=streaming
        ) as client:
            options = {"output_model": Answer} if case != "tools" else {}
            if asynchronous:
                mock = AsyncMock(return_value=astream() if streaming else final)
                monkeypatch.setattr(litellm, "aresponses", mock)
                result = await client.acall(MESSAGES, **options)
            else:
                mock = Mock(return_value=stream() if streaming else final)
                monkeypatch.setattr(litellm, "responses", mock)
                result = client.call(MESSAGES, **options)
            assert mock.call_args.kwargs["stream"] == streaming
            return result

    if case in ("error", "eof"):
        with pytest.raises(ResponseStreamError if case == "error" else ConnectionError):
            await run(True)
    else:
        result = await run(True)
        plain = await run(False)
        assert result.parts == plain.parts and result.replay_scope == plain.replay_scope
        assert result.usage == plain.usage and result.usage.input_tokens == 7
        assert result.finish_reason == plain.finish_reason
        if case == "text":
            assert result.parsed == plain.parsed == Answer(value=1)
        elif case == "tools":
            assert result.tool_calls[0].id == "xyz"
            assert result.tool_calls[0].arguments == '{"x":2}'
            assert result.replay_scope
        else:
            assert result.finish_reason == ("length" if case == "incomplete" else "error")
            assert result.raw_response.status == case
    assert closed == [True]


@pytest.mark.parametrize("cancel", [True, False])
async def test_stream_released(monkeypatch, cancel):
    started = asyncio.Event()
    closed = asyncio.Event()

    async def events():
        try:
            started.set()
            await asyncio.Event().wait()
            yield {}
        finally:
            closed.set()

    monkeypatch.setattr(litellm, "aresponses", AsyncMock(return_value=events()))
    async with ResponsesClient(
        "openai/gpt-5.6",
        api_key="test",
        stream=True,
        retry_config=NO_RETRY,
        http_config=HttpConfig(request_timeout=None if cancel else 0.05),
    ) as client:
        task = asyncio.create_task(client.acall(MESSAGES))
        await asyncio.wait_for(started.wait(), 3)
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
            await task
        assert closed.is_set()


def test_sync_deadline_closes_blocked_http_response(monkeypatch):
    import threading

    closed = threading.Event()

    class Blocked:
        response = SimpleNamespace(close=closed.set)

        def __iter__(self):
            assert closed.wait(2)
            return iter(())

    monkeypatch.setattr(litellm, "responses", Mock(return_value=Blocked()))
    with ResponsesClient(
        "openai/test",
        api_key="test",
        stream=True,
        retry_config=NO_RETRY,
        http_config=HttpConfig(request_timeout=0.05),
    ) as client:
        with pytest.raises(TimeoutError):
            client.call(MESSAGES)
    assert closed.is_set()
