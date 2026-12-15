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
                "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)

    async def run(actions, *, shell=False, config=EXAMPLE):
        team = Team(config, "team", shell=shell)
        script.extend(actions)
        registry = SessionRegistry(
            SessionStore(sessions_dir),
            agent_factory=create_session_agent,
            llm_factory=lambda alias, workspace: team.client(),
        )
        try:
            root = await registry.create(SessionOptions(workspace=tmp_path, agent_spec=ATOM_AGENT))
            assert root.info.model == "switchyard:team"
            await asyncio.wait_for(
                root.prompt(
                    "Check the picture and files",
                    media=[
                        Image.from_bytes(PNG, media_type="image/png"),
                        Image.from_bytes(PNG + b"2", media_type="image/png"),
                    ],
                ),
                30,
            )
        finally:
            await registry.close_all()
        assert not script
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
