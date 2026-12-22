# Trace review integration build

Do these changes reduce repeated work, invalid requests and failed handoffs while
preserving task quality? This draft combines the changes for experiments.
Use the full PR head SHA for a run. The branch tip can move.

| Issue | What changes | Commits in this build |
| --- | --- | --- |
| [#3](https://github.com/ryana/labs-OO-Agents/issues/3) | Warn on the third identical read, pause on the fourth and return the action to the lead. | `ffefdf27`, `fe528538` |
| [#4](https://github.com/ryana/labs-OO-Agents/issues/4) | Name the worker, parent and owner of the assignment. Label job IDs explicitly. | `065743cf`, `52f8cbd9` |
| [#5](https://github.com/ryana/labs-OO-Agents/issues/5) | Retry one blocked SQLite event save. Optionally keep headless sessions private until close. | `3d84c98d` |
| [#6](https://github.com/ryana/labs-OO-Agents/issues/6) | Allow the lead to set a worker budget, including a tool-free final report. | `c5b7106f` |
| [#7](https://github.com/ryana/labs-OO-Agents/issues/7) | Teach unattended leads to suspend when waiting. Add `await self.jobs.wait_any(timeout=120)` for in-cell updates. | `1c58f0a0`, `a07f9a0e` |
| [#9](https://github.com/ryana/labs-OO-Agents/issues/9) | Expand archive boundaries to complete tool turns. Reject ambiguous interleaved ranges before any writes. | `a8c0c04c` |
| [#10](https://github.com/ryana/labs-OO-Agents/issues/10) | Consume synchronous and asynchronous Responses streams with `stream=True`. Preserve terminal status and close on cancellation. | `16cb60a2`, `9706f5fd` |
| [#11](https://github.com/ryana/labs-OO-Agents/issues/11) | Propagate permanent provider rejections after recovery. Keep transient retries. | `cf6dbce3` |
| [#12](https://github.com/ryana/labs-OO-Agents/issues/12) | Configure image previews per model and send dimensions with each resized image. | `5ff7436c` |
| [#13](https://github.com/ryana/labs-OO-Agents/issues/13) | On explicit byte rejections, replace older inline images in the outgoing request. Remember a reported limit for that route. | `27ead4f7`, `c88c318e` |
| [#14](https://github.com/ryana/labs-OO-Agents/issues/14) | Show multiline Python over stdin once in the tool description. | `58b47723`, `efc80ead` |
| [#15](https://github.com/ryana/labs-OO-Agents/issues/15) | Show exit codes and timeouts on completed shell jobs. From #16. | `6b8e3cd4` |
| [#17](https://github.com/ryana/labs-OO-Agents/issues/17) | Read complete shell stdout with `read_stdout_bytes()` and inspect preview truncation. From #18. | `0198c064`, `efc80ead` |
| [#19](https://github.com/ryana/labs-OO-Agents/issues/19) | Reject completion after a discarded async call and preserve output for selective repair. | `dac04b16`, `dda7749b` |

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

For a solo comparison, use one lead model with the same task and model settings.
Record whether the client uses Responses streaming or [image limits](../../docs/media.md#size-and-attachment-limits).
Both features are opt-in. A solo run does not exercise worker handoffs.

CodeAct checks discarded statements on known async tools before execution. For
dynamic receivers such as a job alias it tracks discarded coroutine results in
the running cell. A skipped read or write blocks completion in that cell.
Review completed actions before repairing missing work. The runtime never
replays the cell automatically. Passing a coroutine to a scheduler or saving
it for a later await remains valid. This check does not prove that every
deferred coroutine eventually ran.

## Offline checks

From the repository root with the development dependencies installed, run

```bash
T=packages/nooa-atom/tests
uv run pytest -q "$T"/test_{store,session,headless_run,agent_core,child_sessions,background_work,work_manager,work_shell,unified_agent,atom_prompt_budget,port}.py tests/test_sqlite*.py tests/strategies/test_codeact*.py
uv run pytest -q tests/unifiedllm tests/test_event_manager.py tests/runtime/test_{image_limit_collapse,execution_namespace*}.py
```

Scripted workers reproduced a warning after three identical reads, a pause
after four and a ten-request job that reported on request ten. Both Python
and shell checks failed to open the live parent database in private mode
while the worker could still copy a project file. Live model performance
and task scores remain unmeasured.
