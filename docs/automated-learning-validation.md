# Automated learning implementation verification

November 28, 2026. Branch: `codex/automated-learning`.

The approved design is implemented for the repository's **0 A.D.** environment. This record concerns implementation correctness and local verification. It establishes no new policy performance, Age of Empires transfer, GPU throughput or cloud deployment result. No paid model calls, games or cloud launch ran during this work.

## Local checks

- Final host-compatible Python suite: **1,818 passed, 6 skipped, 12 deselected** in 181.83 seconds. The two excluded existing modules are explained below.
- Campaign configuration, analyst, controller, recovery, integration and launcher dry runs: **39 passed**.
- Independent whole-change review, followed by its focused campaign/promotion/league/credit suite: **166 passed**, with no material findings remaining.
- Tiny CPU learner, lean path, anchor, strict groups and v2 pipeline: **162 passed**. The reused environment has Torch 2.15.0, Transformers 5.23.0 and PEFT 0.21.3. This environment differs from the GPU image. The two-rank test needed localhost socket permission; its initial sandbox failure passed when rerun with that permission.
- Ruff over `src`, `trainer` and `tests`, Python compilation, shell syntax for the changed wrappers, and `git diff --check`: passed.
- Campaign example `check` and `plan`: passed. Preview artifacts were written to `/private/tmp/zeroad-campaign-final-preview`. The preview reserves 57 hours and projects $696.93 cumulative spend from the supplied $99 starting total and configured $10.49/hour input.

The broad verification command uses the original dependency environment and changed source:

```bash
PYTHONPATH=src /Users/alec.gutmanstein/Code/agentenv-0ad-plugin/.venv/bin/python \
  -m pytest -q --ignore=tests/test_live_scripts.py --ignore=tests/test_hygiene.py
```

Those two existing modules have host-dependent failures. The unfiltered run was interrupted after **7 failures, 541 passes and 5 skips**: two Linux process-start checks, four bootstrap dry-run timeouts, and one Bash empty-array failure in the pilot script. The Linux checks, pilot failure and bootstrap timeout also reproduce on the unchanged original branch. The compatible suite includes all newly added campaign launcher tests. Engine and paid live tests remain deselected by the repository's default pytest configuration.

## Behavior verified

The tests exercise real result and manifest files through a fake subprocess boundary. Both trained arms use one parent, equal allowances and identical recorded seeds. Development selection and fresh confirmation each persist one decision; completed subprocesses and durable analyst proposals survive owner interruptions without being repeated. Exhausted budget prevents resumed analysis, and external requests book one durable conservative charge before dispatch, including failed calls.

Panel validation requires every registered start and retry ordinal, reads the actual trainable seat's outcome and measured adapter version, and refuses missing games, invalid final states or mixed identities. Frozen policy adapters remain pinned across panel restart and are released after completion. Both experiment arms use the same execution limits.

Strict learner tests cover complete group publication/admission, zero-row member versions, malformed or partial groups, probe reservation, stale/future rejection and indivisible minibatches. League tests cover reproducible bags and repeated starts, training-only observations, exploration/probe floors, bounded weight changes and the combined 20% frozen-policy cap. Final upload checks include campaign state, provenance, manifests, analyst proposals, phase receipts and champion metadata.

The remaining live verification is a bounded campaign on the configured existing box. Its endpoint/model behavior, engine integrity, serving/learning throughput, uploads and actual win-rate improvement need measurement there before relying on a newly promoted policy. See [the runbook](automated-learning.md) for configuration, preview, launch and recovery commands.
