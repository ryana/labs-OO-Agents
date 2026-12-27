# Atom for time-limited rendering jobs

`TimedAgent` is an opt-in subclass for headless sessions on Linux. It adds a
countdown, throughput estimates and waits that leave time for verification.
A long render can run alongside independent workers, frame inspection and a
CPU rebuild. After history compaction the agent sees recent files and job
outcomes and can look up Python symbols without reading whole modules again.

## Try it offline

Run from the repository root with the development dependencies installed.

```sh
uv run --group dev --with pillow pytest examples/advanced/timed_atom
uv run --group dev python -m examples.advanced.timed_atom.smoke_parallel
uv run --group dev --with usd-core python -m examples.advanced.timed_atom.smoke_inventory
```

The [scripted session](smoke_parallel.py) launches two workers and checks
that both results reach the lead and all three see the deadline. It uses a
fake model. The last check needs a Python build with OpenUSD bindings.

## Use in a headless session

Keep the checkout on the Python import path. Set a Unix timestamp in seconds
before creating the session so child agents inherit the same deadline.

```python
import os
import time

from nooa_atom.session.options import SessionOptions

os.environ["ATOM_DEADLINE"] = str(time.time() + 3600)
options = SessionOptions(
    workspace=workspace,
    sessions_dir=sessions_dir,
    model=model,
    agent_spec="examples.advanced.timed_atom.timed_agent:TimedAgent",
    turn_method="handle_batch",
)
```

Pass the options to `run_task` with your model factory and a host-enforced
timeout. The clock is advisory. The host remains responsible for stopping
jobs and bounding resources.

- Use `self.budget.wait_any` to collect finished jobs and `self.queue_milestone`
  to watch for new text in a log. A wait timeout leaves the producer running.
- Use `self.queue_preview` and `self.queue_quality` with Pillow installed in the
  agent interpreter. Inspect flagged frames yourself. A flash or a repeated
  image can be intentional, and an incomplete scan lists unchecked indices.
- Use `self.queue_audit` with OpenUSD bindings to count authored rigid bodies.
  The fingerprint covers the root file only. GPU diagnostics use GNU
  `timeout` and `nvidia-smi` when available.
- Use `self.queue_rebuild` only for trusted commands in an isolated environment.
  The check copies declared inputs to a temporary directory and compares output
  hashes. It inherits the host process permissions and environment.
