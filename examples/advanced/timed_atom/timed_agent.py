# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Atom extensions for time-limited rendering tasks."""

import os
from typing import Annotated

from nooa_atom.agent import AtomAgent

from nooa import hidden, no_trace
from nooa.agents.summarization import TokenBudgetSummarizer
from nooa.storage.markers import nosnapshot

from .budget import Budget, history_guidance, observe_preview
from .frame_preview import preview_batch as _preview_batch
from .gpu_probe import gpu_info
from .quality import monitor
from .rebuild import rebuild
from .scene_audit import audit
from .source_index import SourceIndex


class TimedAgent(AtomAgent):
    budget: Annotated[Budget, nosnapshot]
    sources: Annotated[SourceIndex, nosnapshot]

    _alerts: Annotated[list, hidden, nosnapshot]
    _pending: Annotated[dict, hidden, nosnapshot]

    def __init__(self, *args, instructions, **kwargs):
        self._pending = {}
        self._alerts = []
        self.budget = Budget(float(os.environ["ATOM_DEADLINE"]))
        self.sources = SourceIndex(kwargs.get("cwd", "."))
        if kwargs.get("policy") == "unattended":
            instructions += """
Start independent work concurrently. After reading the brief, identify at least two
independent workstreams if available and launch same-model workers in one cell:
a = self.jobs.launch(Subagent("a").run(brief_a), name="a")
b = self.jobs.launch(Subagent("b").run(brief_b), name="b")
Give each a clear contract, disjoint files and validation criteria. Keep the GPU
with one owner at a time. Make progress on your part before collecting results
with await a and await b. Integrate and test their work before finishing.
Before production run audit_job = self.queue_audit("your_scene.usda") on the actual
export, then print(await audit_job). Reconcile independent rigid-body counts and
constraints with your simulation. Check for ambiguous roles, especially constrained
objects with shapes like free bodies. Use clear semantic names. Repeat after edits.
While rendering, test reproducibility of CPU builds with e.g.
r = self.queue_rebuild(["python3","make.py"], ["make.py","data.txt"], ["out.usda"]).
Only use trusted scripts that read and write relative paths. This changes cwd,
not filesystem permissions. Inspect await r for SHA-256 differences. Repeat after edits.
For an ordered sequence of PNG/JPEG outputs, start a CPU quality check during
render: q = self.queue_quality(paths, job=producer, seconds=5000). Watch status
for possible isolated brightness jumps or repeated frames by zero-based list
index. Check a flagged index i with await self.preview_batch(paths[i-1:i+2],
columns=3). Inspect the images before making corrections. Quality alerts wake
wait_any early (possibly returning {}). Await q when done and check its complete
flag. For late scans you may pass reserve=90 instead of the default 180 seconds.
For upcoming images launch p = self.queue_preview(paths, job=producer, log="render.log")
and keep working. The log is optional. One owner should monitor each producer.
Status flags prolonged gaps in requested outputs (stall=90 seconds by default).
During startup this can be normal. Avoid repeated log polling. Later use pic = await p, then print(pic) if isinstance(pic, dict) else show(pic).
"""
        super().__init__(
            *args,
            instructions=instructions
            + f"""
GPU query at startup (memory and utilization can change):
{gpu_info()}
Use print(gpu_info()) for bounded diagnostics, or gpu_info("name,memory.free", timeout=5).
Check actual runtime capability with a small functional test. A slow query or
product name alone cannot establish renderer failure.

After compaction, print(self.sources.scan()) for Python file hashes and symbol
line ranges. scan(changes=True) lists edits since the previous scan. Read only
the relevant lines for unchanged files.
The status clock estimates time to the task deadline, including generation and waits.
Benchmark representative work early, compare throughput with remaining units and
adapt the implementation before committing to a long run. Keep all requirements.
print(self.budget.estimate(done, total, elapsed_seconds, reserve=180)) checks ETA.
await self.budget.wait(job, seconds, reserve=180) returns job.status at completion
or the wait limit, leaving the job intact and time to finalize and verify outputs.
Before opening an output, use await self.budget.wait_file(job, path, seconds=120).
It returns "ready" after stable writes. Pass changed=True to await replacement.
Use w = self.queue_milestone(job, "run.log", "frame") for new log text or job exit.
Do independent work until a status notice arrives. If idle, print(await
self.budget.wait_any([w, job], seconds=120)) returns finished names or an empty dict.
Only await finished handles for their results.
For images use print(await self.preview_batch(paths, width=640, columns=2)) with a
list of 1–12 paths, 1–4 columns and integer width >=64 (capped at 1280 per tile).
Pass job=job to wait for all files. Shows one fresh sheet or reports errors.
""",
            **kwargs,
        )

        # Both cached and standalone summary paths calculate a target from
        # the usable context window. Leave the compaction trigger unchanged.
        for summarizer in self._summarizers:
            if isinstance(summarizer, TokenBudgetSummarizer):
                config = summarizer.config
                guidance = (
                    "Keep the checkpoint concise. Preserve task constraints, active job "
                    "handles, latest verified results, workspace paths and unfinished work. "
                    "Condense repeated diagnostics and omit superseded progress samples."
                )
                summarizer.config = config.model_copy(
                    update={
                        "summary_window_fraction": min(config.summary_window_fraction, 0.015),
                        "summary_instructions": (config.summary_instructions or "")
                        + "\n"
                        + guidance,
                    }
                )

    @hidden
    @no_trace
    def queue_rebuild(self, argv, inputs, outputs, **kwargs):
        """Run a relative-path CPU build in a clean directory and compare outputs."""
        pending = self.jobs.launch(
            rebuild(self.sources.root, argv, inputs, outputs, self.budget, **kwargs)
        )
        self._pending[pending.name] = "clean rebuild"
        return pending

    @hidden
    @no_trace
    def queue_audit(self, path):
        """Inventory USD bodies on CPU. Root digest excludes referenced layers."""
        pending = self.jobs.launch(audit(path))
        self._pending[pending.name] = "USD audit"
        return pending

    @hidden
    @no_trace
    def queue_quality(self, paths, *, job, **kwargs):
        """Inspect new and replaced frames while their producer runs."""
        pending = self.jobs.launch(
            monitor(list(paths), job, self.budget, self.budget.quality_alerts.append, **kwargs)
        )
        self._pending[pending.name] = "quality check"
        return pending

    @hidden
    @no_trace
    def queue_preview(self, paths, *, job, seconds=300, log=None, stall=90, **kwargs):
        """Wait and decode in a tracked job, keeping the foreground available."""
        paths = list(paths)

        def work():
            return self.preview_batch(paths, job=job, seconds=seconds, display=False, **kwargs)

        def notify(message):
            self._alerts.append(f"Preview {str(paths[0])[:96]}: {message}")

        pending = self.jobs.launch(observe_preview(work, paths, notify, log=log, stall=stall))

        self._pending[pending.name] = "preview"
        return pending

    @hidden
    @no_trace
    def queue_milestone(self, job, log, marker, **kwargs):
        pending = self.jobs.launch(self.budget.watch(job, log, marker, **kwargs))
        self._pending[pending.name] = "log watch"
        return pending

    @hidden
    @no_trace
    async def preview_batch(self, paths, **kwargs):
        return await _preview_batch(paths, budget=self.budget, **kwargs)

    @hidden
    @no_trace
    def _context_usage(self):
        return history_guidance(super()._context_usage(), self.context_stats)

    @hidden
    @no_trace
    def _status(self):
        left = int(self.budget.remaining())
        lines = [f"Task time left ~{left // 60}m {left % 60}s"]
        if self.budget.quality_alerts:
            lines.extend(self.budget.quality_alerts)
            self.budget.quality_alerts.clear()
        if self._alerts:
            lines.extend(self._alerts[-4:])
            self._alerts.clear()
        if snapshot := self.sources.resume(self.events.keys(), self.jobs.list()):
            lines.append(snapshot)
        for name, kind in list(self._pending.items()):
            job = self.jobs.get(name)
            if job is None or job.status != "running":
                del self._pending[name]
                if job is not None:
                    lines.append(f"{kind} {name} {job.status}: inspect self.jobs.get({name!r})")
        lines.append(super()._status())
        return "\n".join(lines)
