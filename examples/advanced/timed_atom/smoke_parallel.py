# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise concurrent session construction with scripted clients in an offline session."""

import asyncio
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from nooa_atom.hosts.headless import run_task
from nooa_atom.session.options import SessionOptions

from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall


def cell(name, code):
    return LLMResponse(
        content="",
        tool_calls=[ToolCall(id=name, name="python_cell", arguments=json.dumps({"code": code}))],
        finish_reason="tool_calls",
    )


def finish(report):
    return (
        "return_result(TaskResult(solution_description='ok', evidence='checked', "
        f"how_to_verify='scripted', report={report!r}))"
    )


async def check(workspace):
    os.environ["ATOM_DEADLINE"] = str(time.time() + 600)
    lead = FakeLLMClient(
        [
            cell(
                "assign",
                """a = self.jobs.launch(Subagent('a').run('first'), name='first')
b = self.jobs.launch(Subagent('b').run('second'), name='second')
print((await a).report, (await b).report)""",
            ),
            cell("child1", finish("first-ok")),
            cell("child2", finish("second-ok")),
            cell("done", finish("complete")),
        ],
        strict_exhaustion=True,
    )
    options = SessionOptions(
        workspace=workspace,
        sessions_dir=workspace / "sessions",
        model="scripted",
        agent_spec="examples.advanced.timed_atom.timed_agent:TimedAgent",
        turn_method="handle_batch",
    )
    result = await run_task(
        options, "Scripted concurrency test", llm_factory=lambda *_: lead, timeout=30
    )
    last = str(lead.calls[-1].messages)
    assert not result.stopped and result.result.report == "complete"
    assert all(tag in last for tag in ("first-ok", "second-ok")), last[-1200:]
    assert len(lead.calls) == 4
    for call in lead.calls:
        assert "Task time left" in str(call.messages)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        asyncio.run(check(Path(tmp)))
