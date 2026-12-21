# Trace review integration build

Use the full commit SHA of `experiment/all-fixes` to reproduce a run. Record it
with the experiment settings. The branch tip can change between runs.

The baseline is `5214509273f1881f4a274ee9acf2b792a72025ce`. This first snapshot
adds only this manifest and has the same runtime as the baseline.

| Issue | Change | Feature PR | Included commit |
| --- | --- | --- | --- |
| [#3](https://github.com/ryana/labs-OO-Agents/issues/3) | Repeated reads | Pending | — |
| [#4](https://github.com/ryana/labs-OO-Agents/issues/4) | Worker identity | Pending | — |
| [#5](https://github.com/ryana/labs-OO-Agents/issues/5) | Session storage isolation | Pending | — |
| [#6](https://github.com/ryana/labs-OO-Agents/issues/6) | Worker budgets and final report | Pending | — |
| [#7](https://github.com/ryana/labs-OO-Agents/issues/7) | Waiting for background jobs | Pending | — |

## Adding a feature

1. Keep the feature PR based on `main`. Merge its reviewed head into the
   integration branch and record the PR and full feature SHA in the same snapshot.
2. Check that each listed commit is an ancestor of the integration tip and run
   the affected tests before pinning the new tip.
3. Preserve earlier pins by appending commits. To omit a feature for a comparison,
   branch from the same baseline and merge only the desired feature commits.

Keep the integration PR in draft. Merge feature PRs individually into `main`.
