# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Accounting crosses provider formats and runs before response validation."""

import asyncio
import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import litellm
import pytest

from nooa.llm_types import LLMUsage
from nooa.tracing import exporters
from nooa.unifiedllm import CompletionClient, ResponsesClient, RetryConfig


@pytest.fixture
def journal(tmp_path):
    @contextmanager
    def collect(callback):
        exporter = exporters.journal_file(tmp_path, strict=True)
        try:
            yield
        finally:
            exporter.shutdown()
            for path in tmp_path.glob("*.nooa.jsonl"):
                for line in path.read_text().splitlines():
                    envelope = json.loads(line).get("nooaJournal", {})
                    if envelope.get("type") not in ("call", "call_start"):
                        continue
                    record = envelope["call"]
                    usage = record.get("usage")
                    callback(
                        SimpleNamespace(
                            event="start" if envelope["type"] == "call_start" else "finish",
                            request_id=record["call_id"],
                            model=record["model"],
                            usage=LLMUsage.model_validate(usage) if usage else None,
                            cost_usd=record.get("cost_usd"),
                            error=(record.get("extra") or {}).get("error"),
                        )
                    )

    return collect


NO_RETRY = RetryConfig(max_retries=0, rate_limit_extra_retries=0)
MESSAGES = [{"role": "user", "content": "private prompt"}]


def chat(content="ok", reasoning=None):
    return litellm.ModelResponse(
        model="test",
        usage={
            "prompt_tokens": 100,
            "completion_tokens": 7,
            "total_tokens": 107,
            "prompt_tokens_details": {"cached_tokens": 60},
        },
        choices=[
            litellm.Choices(
                index=0,
                finish_reason="stop",
                message=litellm.Message(
                    role="assistant", content=content, reasoning_content=reasoning
                ),
            )
        ],
    )


def responses():
    return SimpleNamespace(
        output=[
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok"}],
            }
        ],
        output_text="ok",
        usage={
            "input_tokens": 100,
            "output_tokens": 7,
            "total_tokens": 107,
            "input_tokens_details": {"cached_tokens": 60},
        },
    )


def assert_pair(events, model, *, expect_unknown_cost=True):
    assert [e.event for e in events] == ["start", "finish"]
    assert events[0].request_id == events[1].request_id
    assert events[1].model == model
    assert events[1].usage.input_tokens == 100
    assert events[1].usage.cached_input_tokens == 60
    assert events[1].usage.output_tokens == 7
    if expect_unknown_cost:
        assert events[1].cost_usd is None
    elif events[1].cost_usd is not None:
        assert events[1].cost_usd >= 0
    assert "private prompt" not in repr(events)


@pytest.mark.parametrize(
    "model", ["openai/test", "anthropic/claude-sonnet-4-5", "vertex_ai/gemini-2.5-pro"]
)
def test_native_provider_routes_sync(monkeypatch, journal, model):
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: chat())
    events = []
    client = CompletionClient(model, retry_config=NO_RETRY)
    try:
        with journal(events.append):
            assert client.call(MESSAGES).content == "ok"
    finally:
        client.close()
    assert_pair(events, model)


@pytest.mark.parametrize(
    "model", ["openai/test", "anthropic/claude-sonnet-4-5", "vertex_ai/gemini-2.5-pro"]
)
async def test_native_provider_routes_async(monkeypatch, journal, model):
    monkeypatch.setattr(litellm, "acompletion", AsyncMock(return_value=chat()))
    events = []
    client = CompletionClient(model, retry_config=NO_RETRY)
    try:
        with journal(events.append):
            await client.acall(MESSAGES)
    finally:
        await client.aclose()
    assert_pair(events, model)


def test_responses_sync(monkeypatch, journal):
    monkeypatch.setattr(litellm, "responses", lambda **kwargs: responses())
    events = []
    client = ResponsesClient("openai/test", retry_config=NO_RETRY)
    try:
        with journal(events.append):
            client.call(MESSAGES)
    finally:
        client.close()
    assert_pair(events, "openai/test")


async def test_responses_async(monkeypatch, journal):
    monkeypatch.setattr(litellm, "aresponses", AsyncMock(return_value=responses()))
    events = []
    client = ResponsesClient("openai/test", retry_config=NO_RETRY)
    try:
        with journal(events.append):
            await client.acall(MESSAGES)
    finally:
        await client.aclose()
    assert_pair(events, "openai/test")


async def test_paid_empty_response_is_counted_before_retry(monkeypatch, journal):
    calls = AsyncMock(side_effect=[chat("", "reasoning"), chat()])
    monkeypatch.setattr(litellm, "acompletion", calls)
    client = CompletionClient(
        "openai/test",
        retry_config=RetryConfig(
            max_retries=1, rate_limit_extra_retries=0, base_delay=0, retry_on_empty_content=True
        ),
    )
    events = []
    try:
        with journal(events.append):
            await client.acall(MESSAGES)
    finally:
        await client.aclose()
    finished = [e for e in events if e.event == "finish"]
    assert len(finished) == 2
    assert len({e.request_id for e in finished}) == 2
    assert sum(e.usage.input_tokens for e in finished) == 200


async def test_failure_has_explicit_unknown_then_retry(monkeypatch, journal):
    monkeypatch.setattr(
        litellm,
        "acompletion",
        AsyncMock(
            side_effect=[
                litellm.BadGatewayError(message="502", model="test", llm_provider="anthropic"),
                chat(),
            ]
        ),
    )
    client = CompletionClient(
        "anthropic/claude-sonnet-4-5",
        retry_config=RetryConfig(max_retries=1, rate_limit_extra_retries=0, base_delay=0),
    )
    events = []
    try:
        with journal(events.append):
            await client.acall(MESSAGES)
    finally:
        await client.aclose()
    finished = [e for e in events if e.event == "finish"]
    assert len(finished) == 2
    assert finished[0].usage is None and finished[0].error == "BadGatewayError"
    assert finished[1].usage.input_tokens == 100


async def test_cancelled_caller_retains_late_provider_usage(monkeypatch, journal):
    entered, release = asyncio.Event(), asyncio.Event()

    async def call(**kwargs):
        entered.set()
        await release.wait()
        return chat()

    monkeypatch.setattr(litellm, "acompletion", call)
    events = []
    client = CompletionClient("openai/test", retry_config=NO_RETRY)
    try:
        with journal(events.append):
            task = asyncio.create_task(client.acall(MESSAGES))
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()
            for _ in range(20):
                await asyncio.sleep(0)
                if len(events) == 2:
                    break
    finally:
        await client.aclose()
    assert_pair(events, "openai/test")


def test_opaque_sdk_retries_are_rejected(monkeypatch, journal):
    calls = []
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: calls.append(kwargs))
    client = CompletionClient("openai/test", max_retries=2, retry_config=NO_RETRY)
    try:
        with journal(lambda event: None), pytest.raises(ValueError, match="SDK retries"):
            client.call(MESSAGES)
    finally:
        client.close()
    assert not calls


@pytest.mark.parametrize("reported", [True, False])
async def test_stream_usage_is_counted_once_and_estimates_are_unknown(
    monkeypatch, journal, reported
):
    class Stream(litellm.CustomStreamWrapper):
        def __init__(self):
            pass

        async def __aiter__(self):
            yield SimpleNamespace(usage=None)
            yield SimpleNamespace(usage=chat().usage if reported else None)

    monkeypatch.setattr(litellm, "acompletion", AsyncMock(return_value=Stream()))
    # Simulate LiteLLM's builder, which can estimate usage absent provider data.
    monkeypatch.setattr(litellm, "stream_chunk_builder", lambda chunks: chat())
    client = CompletionClient("anthropic/claude-sonnet-4-5", retry_config=NO_RETRY)
    events = []
    try:
        with journal(events.append):
            await client.acall(MESSAGES, stream=True)
    finally:
        await client.aclose()
    assert len(events) == 2
    if reported:
        assert_pair(events, "anthropic/claude-sonnet-4-5")
    else:
        assert events[1].usage is None


def test_usage_survives_output_parsing_failure(monkeypatch, journal):
    from pydantic import BaseModel

    class Answer(BaseModel):
        number: int

    monkeypatch.setattr(litellm, "completion", lambda **kwargs: chat("not json"))
    client = CompletionClient("openai/test", retry_config=NO_RETRY)
    events = []
    try:
        with journal(events.append), pytest.raises(ValueError):
            client.call(MESSAGES, output_model=Answer)
    finally:
        client.close()
    assert_pair(events, "openai/test")


@pytest.mark.parametrize("cost", [0.0, 0.25, None])
def test_reported_prices_keep_known_zero_distinct_from_unknown(monkeypatch, journal, cost):
    response = chat()
    response._hidden_params["response_cost"] = cost
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: response)
    client = CompletionClient("openai/test", retry_config=NO_RETRY)
    events = []
    try:
        with journal(events.append):
            client.call(MESSAGES)
    finally:
        client.close()
    assert events[-1].cost_usd == cost


@pytest.mark.parametrize(
    "usage",
    [
        {
            "input_tokens": 10,
            "cache_read_input_tokens": 60,
            "cache_creation_input_tokens": 30,
            "output_tokens": 7,
        },
        {
            "promptTokenCount": 100,
            "cachedContentTokenCount": 60,
            "candidatesTokenCount": 5,
            "thoughtsTokenCount": 2,
            "totalTokenCount": 107,
        },
    ],
)
def test_custom_transport_native_usage(journal, usage):
    from nooa.tracing import journal_llm_attempt

    events = []
    with journal(events.append):
        with journal_llm_attempt(model="custom/native", messages=[]) as attempt:
            attempt.record(SimpleNamespace(usage=usage))
    assert_pair(events, "custom/native")


def test_strict_journal_start_failure_prevents_dispatch(monkeypatch, tmp_path):
    from nooa.tracing._journal_file_exporter import JournalFileWriter

    calls = []
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: calls.append(kwargs))

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(JournalFileWriter, "append_call_start", fail)
    exporter = exporters.journal_file(tmp_path, strict=True)
    client = CompletionClient("openai/test", retry_config=NO_RETRY)
    try:
        with pytest.raises(OSError, match="disk full"):
            client.call(MESSAGES)
    finally:
        exporter.shutdown()
        client.close()
    assert not calls


def test_strict_journal_finish_failure_is_visible(monkeypatch, tmp_path):
    from nooa.tracing._journal_file_exporter import JournalFileWriter

    monkeypatch.setattr(litellm, "completion", lambda **kwargs: chat())

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(JournalFileWriter, "append_call", fail)
    exporter = exporters.journal_file(tmp_path, strict=True)
    client = CompletionClient("openai/test", retry_config=NO_RETRY)
    try:
        with pytest.raises(OSError, match="disk full"):
            client.call(MESSAGES)
    finally:
        exporter.shutdown()
        client.close()
    records = [
        json.loads(line).get("nooaJournal", {})
        for path in tmp_path.glob("*.nooa.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert sum(record.get("type") == "call_start" for record in records) == 1
    assert not any(record.get("type") == "call" for record in records)


def test_delayed_callback_from_previous_export_is_excluded(tmp_path):
    from datetime import UTC, datetime, timedelta

    exporter = exporters.journal_file(tmp_path, strict=True)
    before = datetime.now(UTC) - timedelta(minutes=1)
    try:
        exporter._callback.log_success_event(
            {"model": "previous/run", "litellm_call_id": "old"}, chat(), before, before
        )
        assert not any(
            json.loads(line).get("nooaJournal", {}).get("type") == "call"
            for path in tmp_path.glob("*.nooa.jsonl")
            for line in path.read_text().splitlines()
        )
    finally:
        exporter.shutdown()


def test_attempt_start_is_accepted_by_trace_importer():
    from nooa_cli.commands._otlp_helpers import post_journal_record

    assert post_journal_record("http://unused.invalid", {"type": "call_start"}, "run")


@pytest.mark.parametrize(
    "usage",
    [
        {"input_tokens": 100},
        {"output_tokens": 7},
        {"input_tokens": -1, "output_tokens": 7},
        {"input_tokens": 1, "output_tokens": 7, "cached_input_tokens": 2},
    ],
)
def test_partial_or_invalid_usage_remains_unknown(journal, usage):
    from nooa.tracing import journal_llm_attempt

    events = []
    with journal(events.append):
        with journal_llm_attempt(model="custom/native", messages=[]) as attempt:
            attempt.record(SimpleNamespace(usage=usage))
    assert events[-1].usage is None


@pytest.mark.parametrize(
    ("model", "path", "response"),
    [
        (
            "anthropic/claude-sonnet-4-5",
            "/v1/messages",
            {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 7,
                    "cache_read_input_tokens": 60,
                    "cache_creation_input_tokens": 30,
                },
            },
        ),
        (
            "gemini/gemini-2.5-pro",
            "/models/gemini-2.5-pro:generateContent",
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "ok"}]},
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 100,
                    "candidatesTokenCount": 5,
                    "thoughtsTokenCount": 2,
                    "cachedContentTokenCount": 60,
                    "totalTokenCount": 107,
                },
                "modelVersion": "gemini-2.5-pro",
            },
        ),
    ],
)
async def test_native_http_endpoints_are_preserved(monkeypatch, journal, model, path, response):
    import httpx

    requests, events = [], []

    async def send(client, request, **kwargs):
        requests.append((request.url.host, request.url.path))
        return httpx.Response(200, request=request, json=response)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    client = CompletionClient(
        model, api_base="https://native.invalid", api_key="test", retry_config=NO_RETRY
    )
    try:
        with journal(events.append):
            await client.acall(MESSAGES)
    finally:
        await client.aclose()
    assert requests == [("native.invalid", path)]
    assert_pair(events, model, expect_unknown_cost=False)


@pytest.mark.parametrize(
    "setting",
    [
        {"fallbacks": ["openai/other-model"]},
        {"context_window_fallback_dict": {"openai/test": "openai/other-model"}},
    ],
)
def test_opaque_sdk_model_fallback_is_rejected(monkeypatch, journal, setting):
    calls = []
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: calls.append(kwargs))
    client = CompletionClient("openai/test", retry_config=NO_RETRY, **setting)
    try:
        with journal(lambda event: None), pytest.raises(ValueError, match="fallbacks disabled"):
            client.call(MESSAGES)
    finally:
        client.close()
    assert not calls
