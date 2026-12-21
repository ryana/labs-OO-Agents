# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""run_task: one unattended task through the Atom agent's session tree."""

import asyncio

from atom_test_agents import ATOM_SPEC, CellLLM, cell
from nooa_atom import SessionOptions, SessionStore, TaskResult, run_task
from nooa_atom.session.store import sessions_root

from nooa.unifiedllm import LLMResponse, LLMUsage

TIMEOUT = 30

RESULT = (
    "return_result(Done(explanation='solved', result=TaskResult("
    "solution_description='wrote hello.py', evidence='it printed hello', "
    "how_to_verify='python hello.py', report='hello.py prints hello')))"
)

# A job that delivers on its own channel shortly after the turn ends. It is
# a running queue_manager job, so the turn may wait on its channel.
WAIT_FOR_JOB = """\
self.queue_manager.queue("test_jobs")
self.queue_manager.spawn(asyncio.sleep(0.05, result="job finished"), channel="test_jobs")
return_result(Waiting(explanation="job running", on=["test_jobs"]))
"""

WAIT_FOREVER = """\
self.queue_manager.queue("test_jobs")
self.queue_manager.spawn(asyncio.Event().wait(), channel="test_jobs")
return_result(Waiting(explanation="job running", on=["test_jobs"]))
"""


def _options(tmp_path, *responses: LLMResponse) -> SessionOptions:
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    return SessionOptions(workspace=workspace, agent_spec=ATOM_SPEC, llm=CellLLM(list(responses)))


async def test_a_task_solved_in_one_turn_returns_its_task_result(tmp_path):
    options = _options(tmp_path, cell(RESULT, usage=LLMUsage(input_tokens=120, output_tokens=30)))

    run = await asyncio.wait_for(run_task(options, "Create hello.py"), TIMEOUT)

    assert run.stopped is None
    assert run.done is not None and run.done.explanation == "solved"
    assert run.result == TaskResult(
        solution_description="wrote hello.py",
        evidence="it printed hello",
        how_to_verify="python hello.py",
        report="hello.py prints hello",
    )
    assert run.turns == 1
    assert (run.usage.input_tokens, run.usage.output_tokens) == (120, 30)
    # The session is recorded under the workspace like any other, run unattended.
    info = SessionStore(sessions_root(options.workspace)).get(run.session_id)
    assert info.turn_method == "handle_batch"
    # The root agent's events, in order, for the trajectory export.
    names = [type(event).__name__ for event in run.events]
    assert "LLMResponse" in names


async def test_a_waiting_turn_is_followed_until_done(tmp_path):
    options = _options(tmp_path, cell(WAIT_FOR_JOB), cell(RESULT))

    run = await asyncio.wait_for(run_task(options, "Run the job"), TIMEOUT)

    assert run.stopped is None
    assert run.result is not None and run.result.report == "hello.py prints hello"
    assert run.turns == 2


async def test_the_turn_limit_stops_a_run_that_is_still_waiting(tmp_path):
    options = _options(tmp_path, cell(WAIT_FOREVER))

    run = await asyncio.wait_for(run_task(options, "Run the job", max_turns=1), TIMEOUT)

    assert run.done is None and run.result is None
    assert run.stopped == "turn limit (1) reached while waiting on test_jobs"
    assert run.turns == 1


async def test_the_time_limit_stops_a_run(tmp_path):
    options = _options(tmp_path, cell(WAIT_FOREVER))

    run = await asyncio.wait_for(run_task(options, "Run the job", timeout=0.5), TIMEOUT)

    assert run.done is None
    assert run.stopped == "time limit (0.5 s) reached"


async def test_a_failed_turn_is_reported_not_raised(tmp_path):
    options = _options(tmp_path)  # the strict fake model has no response to give

    run = await asyncio.wait_for(run_task(options, "Do something"), TIMEOUT)

    assert run.done is None
    assert run.stopped is not None and run.stopped.startswith("turn failed: ")


async def test_the_turn_loop_registers_the_tracing_hooks(tmp_path, monkeypatch):
    """The loop runs in a fresh context; without the hooks a traced run has no spans."""
    import nooa.tracing as tracing

    calls = []
    monkeypatch.setattr(tracing, "register_hooks_in_current_context", lambda: calls.append(1))
    options = _options(tmp_path, cell(RESULT))

    run = await asyncio.wait_for(run_task(options, "Create hello.py"), TIMEOUT)

    assert run.done is not None
    assert calls


async def test_private_session_blocks_worker_database_reads_and_preserves_output(
    tmp_path, monkeypatch
):
    from atom_test_agents import PUBLIC_ATOM_SPEC, AtomModels, task_done
    from nooa_atom.hosts.headless import open_tree

    monkeypatch.setenv("NOOA_PRIVATE_SESSIONS", "1")
    options = SessionOptions(workspace=tmp_path, agent_spec=PUBLIC_ATOM_SPEC)
    models = AtomModels()
    models.scripts[None] = [
        cell(
            "job = self.jobs.launch(Subagent().run('check'), name='reader')\n"
            "return_result(Done(explanation=(await job).report))"
        )
    ]
    store = SessionStore(sessions_root(tmp_path))
    async with open_tree(options, agent_factory=models) as tree:
        parent_id = tree.root.id
        db = store.path_for(parent_id)
        assert not db.exists()
        (tmp_path / "project").write_text("shared")
        models.scripts["reader"] = [
            cell(
                "import sqlite3\n"
                f"uri = {db.as_uri()!r} + '?mode=ro'\n"
                "try:\n"
                "    sqlite3.connect(uri, uri=True)\n"
                "except sqlite3.OperationalError:\n"
                "    pass\n"
                "else:\n"
                "    raise AssertionError('live parent store is readable')\n"
                f"r = await Shell().run(\"test ! -r '{db}' && cat project > copy\")\n"
                "assert r.returncode == 0"
            ),
            task_done(report="read project"),
        ]
        result = await asyncio.wait_for(tree.root.prompt("test"), TIMEOUT)
        assert result.explanation == "read project"
        assert (tmp_path / "copy").read_text() == "shared"
        assert not db.exists()
    assert store.get(parent_id).id == parent_id
    with store.open(parent_id) as handle:
        assert handle.storage.path == db
        assert handle.storage.get_latest_snapshot_id() is not None


async def test_private_export_cannot_replace_an_existing_file(tmp_path, monkeypatch):
    import pytest
    from nooa_atom.hosts.headless import open_tree

    monkeypatch.setenv("NOOA_PRIVATE_SESSIONS", "1")
    with pytest.raises(RuntimeError, match="archive private session") as failure:
        async with open_tree(_options(tmp_path)) as tree:
            target = tree.root.handle.path
            target.write_text("keep this")
    assert isinstance(failure.value.__cause__, FileExistsError)
    assert target.read_text() == "keep this"
