# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real Switchyard, Atom, and provider adapters. Only the HTTP responses are scripted."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from nooa_atom.agent.factory import create_session_agent
from nooa_atom.session.loader import ATOM_AGENT
from nooa_atom.session.options import SessionOptions
from nooa_atom.session.registry import SessionRegistry
from nooa_atom.session.store import SessionStore
from nooa_atom.switchyard import Team

from nooa.media import Image
from nooa.tracing import exporters

pytest.importorskip("switchyard.libsy.deferred_images")

EXAMPLE = Path(__file__).parents[1] / "examples" / "switchyard.toml"
PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360f8cfc0f01f00050001ff8d4d9d0000000049454e44ae426082"
)
FINISH = (
    "python_cell",
    {"code": "self.message('done')\nreturn_result(Done(explanation='answered'))"},
)


@pytest.fixture
def provider(monkeypatch, tmp_path, sessions_dir):
    monkeypatch.setenv("NVIDIA_INTERNAL_API_KEY", "test-hub")
    monkeypatch.setenv("OPENAI_API_KEY", "ambient")
    calls = []
    script = []
    omit_worker_usage = False

    async def send(client, request, **kwargs):
        body = json.loads(request.content)
        calls.append((request.url.host, request.headers.get("authorization"), body))
        name, args = script.pop(0) if script else FINISH
        message = {
            "role": "assistant",
            "content": None,
            "reasoning_content": f"private-{len(calls)}",
            "tool_calls": [
                {
                    "type": "function",
                    "id": f"call_{len(calls)}",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ],
        }
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}],
                "usage": (
                    None
                    if omit_worker_usage and request.url.host == "127.0.0.1"
                    else {
                        "prompt_tokens": 120 if request.url.host == "127.0.0.1" else 12,
                        "completion_tokens": 30 if request.url.host == "127.0.0.1" else 3,
                        "total_tokens": 150 if request.url.host == "127.0.0.1" else 15,
                    }
                ),
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)

    async def run(
        actions, *, shell=False, config=EXAMPLE, uploads=True, missing_worker_usage=False
    ):
        nonlocal omit_worker_usage
        omit_worker_usage = missing_worker_usage
        team = Team(config, "team", shell=shell)
        script.extend(actions)
        registry = SessionRegistry(
            SessionStore(sessions_dir),
            agent_factory=create_session_agent,
            llm_factory=lambda alias, workspace: team.client(),
        )
        journal = exporters.journal_file(tmp_path / "journal", strict=True)
        try:
            root = await registry.create(SessionOptions(workspace=tmp_path, agent_spec=ATOM_AGENT))
            assert root.info.model == "switchyard:team"
            await asyncio.wait_for(
                root.prompt(
                    "Check the picture and files",
                    media=[
                        Image.from_bytes(PNG, media_type="image/png"),
                        Image.from_bytes(PNG + b"2", media_type="image/png"),
                    ]
                    if uploads
                    else [],
                ),
                30,
            )
        finally:
            await registry.close_all()
            journal.shutdown()
        assert not script
        lead_calls = sum(host != "127.0.0.1" for host, _, _ in calls)
        worker_calls = len(calls) - lead_calls
        counted_workers = 0 if missing_worker_usage else worker_calls
        usage = root.info.usage
        assert usage.input_tokens == lead_calls * 12 + counted_workers * 120
        assert usage.output_tokens == lead_calls * 3 + counted_workers * 30
        assert usage.missing_usage_calls == (worker_calls if missing_worker_usage else 0)
        assert usage.last_input_tokens == 12  # workers don't change lead context size
        stored = SessionStore(sessions_dir).get(root.id).usage
        assert stored.own() == usage.own()
        journal_calls = [
            envelope["call"]
            for path in (tmp_path / "journal").glob("*.nooa.jsonl")
            for line in path.read_text().splitlines()
            if (envelope := json.loads(line).get("nooaJournal", {})).get("type") == "call"
        ]
        assert len(journal_calls) == len(calls)
        assert (
            sum((record["usage"] or {}).get("input_tokens", 0) for record in journal_calls)
            == usage.input_tokens
        )
        assert sum(record["usage"] is None for record in journal_calls) == usage.missing_usage_calls
        assert {record["model"] for record in journal_calls} == {
            "openai/" + body["model"] for _, _, body in calls
        }
        records = SessionStore._read_rows(
            root.handle.path, event_types=frozenset({"SpecialistUsage"})
        )
        assert len(records) == worker_calls
        assert all(
            data["target"] == "qwen" and data["model_name"] == "openai/qwen3.8-flash-next-nvfp4"
            for _, data in records
        )
        return calls

    return run


def _images(body):
    return [
        part["image_url"]["url"]
        for m in body["messages"]
        if isinstance(m.get("content"), list)
        for part in m["content"]
        if part["type"] == "image_url"
    ]


async def test_forward_then_inspect_then_delegate(provider, tmp_path):
    calls = await provider(
        [
            ("forward_image", {"image_ids": ["img_2"]}),
            ("switchyard_handback", {"status": "completed", "summary": "vision result"}),
            ("attach_image", {"image_ids": ["img_1"]}),
            ("switchyard_delegate", {"target": "qwen", "assignment": "check files"}),
            ("run_shell", {"command": "pwd"}),
            ("switchyard_handback", {"status": "needs_review", "summary": "worker result"}),
            FINISH,
        ],
        shell=True,
    )
    hub = ("inference-api.nvidia.com", "Bearer test-hub")
    local = ("127.0.0.1", "Bearer no-key")
    assert [(host, key) for host, key, _ in calls] == [hub, local, hub, hub, local, local, hub]
    first, vision, returned, direct, worker, followup, final = [c[2] for c in calls]
    assert first["model"] == "azure/openai/gpt-6.1-terra"
    assert worker["model"] == vision["model"] == "qwen3.8-flash-next-nvfp4"
    assert "Check the picture" in str(first) and "img_2 withheld" in str(first)
    assert not _images(first) and not _images(returned)
    assert _images(vision) == [Image.from_bytes(PNG + b"2", media_type="image/png").data_url]
    assert (
        _images(direct)
        == _images(final)
        == [Image.from_bytes(PNG, media_type="image/png").data_url]
    )
    assert not _images(worker) and not _images(followup)
    assert [t["function"]["name"] for t in vision["tools"]] == ["switchyard_handback"]
    assert "vision result" in str(returned)
    assert "private-1" not in str(vision) and "private-2" not in str(returned)
    assert str(tmp_path) in followup["messages"][-1]["content"]
    assert "worker result" in str(final) and "run_shell" in str(final["messages"])
    assert "private-5" not in str(final)


async def test_invalid_routes_never_reach_worker(provider):
    calls = await provider(
        [
            ("forward_image", {"target": "terra"}),
            ("attach_image", {"image_ids": ["img_9"]}),
            ("switchyard_delegate", {"target": "unknown", "assignment": "bad"}),
            FINISH,
        ]
    )
    assert len(calls) == 4
    assert all(host == "inference-api.nvidia.com" and not _images(body) for host, _, body in calls)
    assert "failed" in str(calls[-1][2]["messages"])


async def test_omitted_ids_select_the_notification_despite_trailing_context(provider):
    first, worker, returned, attached = [
        c[2]
        for c in await provider(
            [
                ("forward_image", {}),
                ("switchyard_handback", {"status": "completed", "summary": "ok"}),
                ("attach_image", {}),
                FINISH,
            ]
        )
    ]
    assert not _images(first) and not _images(returned)
    assert len(_images(worker)) == 2 and _images(worker) == _images(attached)


async def test_without_image_target_and_with_summary_only(provider, tmp_path):
    config = tmp_path / "routes.toml"
    config.write_text(EXAMPLE.read_text().replace('image_target = "qwen"', ""))
    first, worker, final = [
        c[2]
        for c in await provider(
            [
                (
                    "switchyard_delegate",
                    {"target": "qwen", "assignment": "inspect", "inherit_trajectory": False},
                ),
                ("switchyard_handback", {"status": "blocked", "summary": "missing files"}),
                FINISH,
            ],
            config=config,
        )
    ]
    assert len(_images(first)) == 2
    assert "forward_image" not in str(first["tools"])
    assert [t["function"]["name"] for t in worker["tools"]] == ["switchyard_handback"]
    receipt = json.loads(final["messages"][-1]["content"])
    assert receipt["summary"] == "missing files" and "trajectory" not in receipt


SHOW = ("python_cell", {"code": f"show(Image.from_bytes({PNG!r}, media_type='image/png'))"})
HAND_BACK = ("switchyard_handback", {"status": "completed", "summary": "vision result"})


async def test_generated_images_require_ids_and_allow_retry(provider):
    first, shown, failed, worker, returned, retry, inspected = [
        body
        for _, _, body in await provider(
            [
                SHOW,
                ("forward_image", {"assignment": "Describe the picture"}),
                ("forward_image", {"image_ids": ["img_1"]}),
                HAND_BACK,
                ("attach_image", {}),
                ("attach_image", {"image_ids": ["img_1"]}),
                FINISH,
            ],
            uploads=False,
        )
    ]
    definitions = {t["function"]["name"]: t["function"]["parameters"] for t in shown["tools"]}
    for name in ("forward_image", "attach_image"):
        assert definitions[name]["required"] == ["image_ids"]
        selection = definitions[name]["properties"]["image_ids"]
        assert selection["items"]["enum"] == ["img_1"]
        assert "Omit" not in selection["description"]
    for call in (failed, retry):
        message = call["messages"][-1]["content"]
        assert "image_ids" in message and "img_1" in message
    assert all(not _images(b) for b in (first, shown, failed, returned, retry))
    assert (
        _images(worker)
        == _images(inspected)
        == [Image.from_bytes(PNG, media_type="image/png").data_url]
    )


async def test_generated_image_does_not_replace_upload_default(provider):
    first, shown, worker, returned, selected, final = [
        body
        for _, _, body in await provider(
            [
                (
                    "python_cell",
                    {"code": f"show(Image.from_bytes({PNG + b'3'!r}, media_type='image/png'))"},
                ),
                ("forward_image", {}),
                HAND_BACK,
                ("forward_image", {"image_ids": ["img_3"]}),
                HAND_BACK,
                FINISH,
            ]
        )
    ]
    schema = next(
        t["function"]["parameters"]
        for t in shown["tools"]
        if t["function"]["name"] == "forward_image"
    )
    assert "image_ids" not in schema.get("required", [])
    assert schema["properties"]["image_ids"]["items"]["enum"] == ["img_1", "img_2", "img_3"]
    assert _images(worker) == [
        Image.from_bytes(data, media_type="image/png").data_url for data in (PNG, PNG + b"2")
    ]
    assert _images(selected) == [Image.from_bytes(PNG + b"3", media_type="image/png").data_url]
    assert all(not _images(b) for b in (first, shown, returned, final))


async def test_failed_handback_usage_is_still_counted(provider):
    calls = await provider(
        [
            ("switchyard_delegate", {"target": "qwen", "assignment": "check"}),
            ("switchyard_handback", {"status": "invalid", "summary": "bad"}),
            FINISH,
        ]
    )
    assert len(calls) == 3
    assert "failed" in str(calls[-1][2]["messages"])


async def test_missing_worker_usage_is_reported(provider):
    calls = await provider(
        [
            ("forward_image", {"image_ids": ["img_1"]}),
            HAND_BACK,
            FINISH,
        ],
        missing_worker_usage=True,
    )
    assert len(calls) == 3
