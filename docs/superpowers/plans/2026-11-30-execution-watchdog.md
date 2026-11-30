# Execution Watchdog Correction Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this correction inline. Steps use checkbox syntax for tracking.

**Goal:** Prevent premature rejection stops and incorrect checkpoint serving during autonomous training.

**Architecture:** Keep per-version raw execution evidence and final promotion limits unchanged. Use a conservative sequential Bernoulli KL boundary only for the training rejection watchdog; failed calls and unusable evidence retain immediate stops. Allocate the runtime boundary across both rejection streams, all nonnegative policy versions, and all sample counts.

Adapter versions are reused across campaign phases. A failed unload of a previous phase's adapter must keep that version unavailable and increment the existing serving failure alarm; an "already loaded" response cannot establish the new phase's identity.

**Tech Stack:** Python standard library, pytest, existing AWS SSM deployment.

**Spec:** `docs/superpowers/specs/2026-11-28-automated-learning-design.md`; this is a launch-blocking correction within the already authorized implementation and campaign.

## Global Constraints

- Preserve v50, base model/tokenizer pins, source accounting, and the cumulative $920 ceiling.
- Preserve raw 2% promotion rejection limits and zero failed calls.
- Preserve strict complete four-game training groups.
- Never reuse the failed smoke root or treat its stop as a pass.
- The watchdog boundary assumes conditional Bernoulli error probabilities; correlated gameplay is not a basis for claiming promotion confidence.

## Review Focus

- The observed 1/21 rejection must not stop training.
- A severely broken fresh policy must still stop promptly.
- Repeated checks and new policy versions must not reuse an unadjusted fixed confidence threshold.
- Zero-tolerance settings, failed calls, and missing engine evidence must retain immediate enforcement.
- Final promotion must continue comparing raw shares with its frozen limits.
- A failed unload must prevent wrong-root weights from serving, and a later successful retry must restore the intended identity.

### Task 1: Correct and validate the training watchdog

**Files:** `train/execution.py`, `train/orchestrate.py`, `train/serving.py`, `tests/test_execution_watchdog.py`, `tests/test_serving_identity.py`, `tests/test_campaign_integration.py`, `tests/test_campaign_scripts.py`.

**Interface:** `rejection_limit_exceeded(rejected: int, total: int, limit: float, version: int) -> bool`.

- [x] Write real orchestrator regression cases for 1/21, severe rejection, failed calls, missing engine commands, zero tolerance, and version isolation; run and confirm the small-sample case fails.
- [x] Implement the boundary using `n * KL(rate || limit) > log(2/0.001) + log(v+1) + log(v+2) + log(n) + log(n+1)`, only when the observed rate exceeds the limit. Keep raw failed-call comparison and promotion code unchanged.
- [x] Reproduce failed wrong-root unload through real Fleet methods, keep still-misrooted versions out of the load loop, and count wanted unload failures. Verify recovery after a successful unload.
- [x] Keep the shell flag-forwarding test on the actual configuration and script, using its existing Python interpreter rather than downloading another dependency environment.
- [x] Run focused execution/orchestrator/promotion tests, lint, and review; commit the verified correction.
- [ ] Deploy only the exact verified source files, check hashes, update runtime code provenance, and install a fresh bounded smoke config immutably.
- [ ] Require complete groups, finite changed weights beyond v50, normal bounded termination and final upload before starting the campaign under a fresh budget check and automatic stop.

Verification on November 30, 2026: the two original failure cases were reproduced before their fixes. The final focused suite passed268tests; the host-compatible suite passed1844tests with6skips and12deselected. Ruff and git diff --check passed. Independent review found no remaining launch blocker. The broad suite uses the pre-existing exclusions for tests/test_live_scripts.py and tests/test_hygiene.py; the changed campaign shell checks are included.
