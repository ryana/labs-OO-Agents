# Trace review integration build

Do these five changes reduce wasted worker turns and failed handoffs while
preserving task quality? This draft combines the changes for experiments.
Use the full PR head SHA for a run. The branch tip can move.

| Issue | What changes | Commits in this build |
| --- | --- | --- |
| [#3](https://github.com/ryana/labs-OO-Agents/issues/3) | Warn on the third identical read, pause on the fourth and return the action to the lead. | `ffefdf27`, `fe528538` |
| [#4](https://github.com/ryana/labs-OO-Agents/issues/4) | Name the worker, parent and owner of the assignment. Label job IDs explicitly. | `065743cf`, `52f8cbd9` |
| [#5](https://github.com/ryana/labs-OO-Agents/issues/5) | Retry one blocked SQLite event save. Optionally keep headless sessions private until close. | `3d84c98d` |
| [#6](https://github.com/ryana/labs-OO-Agents/issues/6) | Allow the lead to set a worker budget, including a tool-free final report. | `c5b7106f` |
| [#7](https://github.com/ryana/labs-OO-Agents/issues/7) | Teach unattended leads to suspend when waiting. Add `await self.jobs.wait_any(timeout=120)` for in-cell updates. | `1c58f0a0`, `a07f9a0e` |

## Running a comparison

Use `5214509273f1881f4a274ee9acf2b792a72025ce` as the unmodified baseline.
Run the same tasks with the same lead and worker models, settings, tools,
hardware, verifier and timeout. Record both SHAs and the settings for every run.
Compare task score, model calls, output tokens, elapsed time, repeated reads,
worker pauses, partial reports and failed saves. To measure the contribution
of one feature, repeat with that feature disabled or omitted.

The read guard recognizes simple Python file reads and single shell commands
such as `wc -l log` and `tail log`. A different action, a failed read, changed
output or a wait resets the count. Send a follow-up to a retained worker or
launch a new one-shot worker to continue after a pause.

Set `NOOA_PRIVATE_SESSIONS=1` in the headless agent process to keep new SQLite
sessions in memory. Each session becomes a file on close. Allow memory for
the history and use a filesystem that supports hard links. A hard kill can
lose open sessions. The default keeps durable files throughout the run.
Workers can still share project files. For untrusted code, isolate worker
execution in separate processes or containers with only the project mounted.
Python cells in the runtime process share its privileges.

The lead can set any combination of limits on a native worker per request.

```python
worker = Subagent("Review a change", max_iterations=10,
                  max_output_tokens_total=8000, timeout_seconds=180)
job = self.jobs.launch(worker.run("Review the diff and report risks."), name="review")
result = await job
print(result.report)
```

The worker sees a countdown and can inspect `self.budget.remaining_iterations`,
`remaining_output_tokens` and `remaining_seconds`. The final request has no tools.
Reporting starts at the last iteration, 512 remaining output tokens or 15
remaining seconds, whichever comes first. Timeouts are cooperative. Limits
apply to the worker's own CodeAct requests. An external wrapper must pass
the options through to opt in.

## Offline checks

From the repository root with the development dependencies installed, run

```bash
T=packages/nooa-atom/tests
uv run pytest -q "$T"/test_{store,session,headless_run,agent_core,child_sessions,background_work,work_manager,unified_agent,atom_prompt_budget,port}.py tests/test_sqlite*.py tests/strategies/test_codeact*.py
```

Scripted workers reproduced a warning after three identical reads, a pause
after four and a ten-request job that reported on request ten. Both Python
and shell checks failed to open the live parent database in private mode
while the worker could still copy a project file. Live model performance
and task scores remain unmeasured.
