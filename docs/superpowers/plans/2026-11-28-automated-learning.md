# Automated Learning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a bounded, resumable 0 A.D. learning campaign that trains without human demonstrations, manages opponents and experiments, and promotes policies through full-game outcomes.

**Architecture:** Preserve the existing learner and orchestrator. Add focused league, complete-credit-group, promotion, analysis, and campaign modules. Use a single campaign owner and existing box accounting, with reproducible control/proposal arms and one final confirmation.

**Tech Stack:** Python 3.11+, dataclasses, httpx, existing numpy training extra, pytest, Bash, existing vLLM/PyTorch deployment.

**Spec:** `docs/superpowers/specs/2026-11-28-automated-learning-design.md`

## Global Constraints

- No human gameplay, demonstrations, or strategy labels are required.
- Preserve v2, Qwen3-8B PPO/LoRA, same-start leave-one-out credit, and single-box serving/learning.
- Frozen-policy sampling share is at most 20%; default pool has at most three non-base versions.
- Repeated starts preserve opponent/version, civs, map, seeds, slot, and horizon for all four games.
- Initial evaluation horizon is 45 minutes; horizon stops are unresolved for promotion.
- Initial minimum paired conquest win-rate improvement is five percentage points.
- Both trained experiment arms start from the same parent with the same recorded seeds and equal training allowances.
- Development and one-use confirmation manifests are disjoint; all scheduled games and quotas are required.
- Shared budget/box-time accounting is authoritative; never reset it or automatically provision more boxes.
- Invalid agent proposals are logged and stopped or replaced only by an explicitly recorded predeclared control.
- Implementation and local tests do not start paid training.

## Review Focus

- A restart after a subprocess completes but before campaign state is saved must not train or charge another statistical look twice.
- Served model aliases reused across roots must resolve to the selected adapter path/hash before analysis or games.
- A missing/duplicated/retried evaluation game must not produce a successful complete panel.
- Probe reservation and row-validation failures must not split a four-game credit group.
- Confirmation capacity and existing shared spend must be reserved before either experiment arm starts.

## Files and interfaces

- `train/league.py`, `config.py`, `mix.py`: validated league settings, performance windows, bounded matchmaking, frozen opponents, seed propagation.
- `train/groups.py`, `credit.py`, `trainer/learner.py`: atomic complete credit artifacts and strict whole-group consumption.
- `train/execution.py`, `train/promotion.py`: real order/call health and complete paired conquest evaluation.
- `train/analysis.py`: bounded evidence packet, strict proposal validation and budgeted model calls.
- `train/campaign_config.py`: strict campaign settings, immutable manifests/plan, one-factor proposal controls.
- `train/campaign.py`: persisted control/proposal trials, subprocess runner, reservations, confirmation and champion.
- `train/orchestrate.py`, `live/box/train-run.sh`: integrate group publication, league observations/retention, strict panels and learner seeds.
- `live/box/campaign-run.sh`, `live/box/campaign.sh`, `live/campaign.example.toml`, `docs/automated-learning.md`: operable single-unit launcher, offline checks/preview and runbook.

## Task 1: Complete paired conquest evaluation

**Files:** Create `train/execution.py`, `train/promotion.py`, `tests/test_promotion.py`.

**Interfaces:** `write_manifest(path: Path, specs: Sequence[GameSpec]) -> str` freezes JSONL specs and returns their hash. `evaluate_panel(manifest: Path, folder: Path) -> dict` reads completed results and returns completeness, outcomes, health and evidence. `compare_panels(manifest: Path, baseline_dir: Path, candidate_dir: Path, *, alpha: float, min_win_gain: float, max_loss_regression: float, max_rejected_share: float, max_failed_call_share: float) -> dict` returns `passed`, `reasons`, counts, gain and exact paired p-value. `execution_health(results: Mapping, slots: Sequence[str] | None = None) -> dict` aggregates actual order/call counts and shares.

- [x] Write tests for missing/duplicate/wrong-start games, failed retries, stale final state, cap lead unresolved, real conquest, actual rejected orders, exact discordant-win significance and effect threshold.
- [x] Run the new tests and observe failures caused by missing behavior.
- [x] Implement immutable manifests, exact start/seat identity matching and retry handling using existing ledger conventions; count all manifest entries, not just intersections.
- [x] Implement stable exact paired binomial significance and practical/loss/integrity gates with explicit JSON results.
- [x] Run `PYTHONPATH=src BASE_PYTHON -m pytest -q tests/test_promotion.py`; expect all pass; review/commit owned files.

## Task 2: Atomic and strict credit groups

**Files:** Create `train/groups.py`; modify `credit.py`, `trainer/learner.py`; create `tests/test_credit_groups.py` and extend relevant learner tests.

**Interfaces:** `write_credit_groups(inbox: Path, rows: Sequence[dict], *, strict: bool = False) -> int` publishes complete groups atomically. `CreditConfig.strict_groups` and learner `--strict-groups` default false for compatibility. Strict group artifacts include expected member IDs/count, row counts and versions. Existing row schema remains available for old runs.

- [x] Write tests for polling between publications, incomplete/timed-out groups, malformed member rows, whole-group probes, whole-group staleness and legacy compatibility.
- [x] Observe the intended failures before implementation.
- [x] Strict credit drops timed-out partial groups, marks complete group membership, and atomically publishes a group manifest with its rows.
- [x] Strict learner validates a whole artifact before admission, applies probe/staleness by group, and counts complete-group rejection separately.
- [x] Run the credit/learner tests; expect new behaviors pass and legacy tests remain valid; review/commit owned files.

## Task 3: Reproducible opponent league

**Files:** Create `train/league.py`, `tests/test_league.py`; modify `config.py`, `mix.py`.

**Interfaces:** `RunConfig.league: LeagueConfig` defaults disabled; `RunConfig.learner_seed: int | None` defaults to the run seed. `GameFactory.observe(results: Mapping) -> None` observes training results. `GameFactory.select_snapshot(version: int) -> None` registers a frozen version. `GameFactory.required_versions() -> set[int]` includes selected/bag/unfinished-group opponents. Factory persistence includes league state. Opponent names are `snapshot-N`; versions are immutable.

- [x] Write tests for legacy fixed bags, invalid weights/settings, exclusion of panels/invalid results, floors and snapshot-share cap, signal-free opponents, held-out exclusion, group identity and restart reproducibility.
- [x] Observe failures, then implement validated settings and bounded windows/weights using completed training outcomes and same-start reward dispersion.
- [x] Change matchmaking only at bag boundaries; support frozen opponent seats and retain all queued/group versions.
- [x] Emit the configured learner seed through the existing config shell output.
- [x] Run `tests/test_league.py` and existing mix/config tests; expect all pass; review/commit owned files.

## Task 4: Integrate reliability and league lifecycle

**Files:** Modify `orchestrate.py`, `live/box/train-run.sh`; extend orchestrator and shell tests.

**Consumes:** Tasks 1–3 interfaces.

- [x] Write tests for failed panels remaining incomplete, exact-start bounded retries, every local seat being pinned, snapshot retention, actual rejection health, and strict learner flags/seed forwarding.
- [x] Observe failures, then wire group publication and league observations into finished training games only.
- [x] Pin/release every local adapter seat; include unfinished groups and league snapshots in serving and pruning. Persist observations and per-version execution health; enforce configured execution limits in league runs.
- [x] Separate drained panel attempts from successful completion; exhausted attempts stop with an incomplete reason.
- [x] Pass seed/strict-group flags through the box wrapper, preserving historical modes.
- [x] Run affected orchestrator, credit, mix, model-client and shell suites; expect pass.

## Task 5: Campaign configuration and bounded analyst

**Files:** Create `campaign_config.py`, `analysis.py`, their tests; modify `llm.py` only to preserve completion status.

**Interfaces:** `CampaignConfig.from_dict(raw: Mapping, base_dir: Path) -> CampaignConfig`; `load_campaign(path: Path) -> CampaignConfig`; `plan_campaign(cfg: CampaignConfig, caller_budget: float, output: Path | None = None) -> dict`. `Proposal` holds hypothesis/evidence/control/value/predicted metric. `validate_proposal(raw: Mapping, cfg: CampaignConfig, parent_recipe: Mapping) -> Proposal`. `build_evidence(game_dirs: Sequence[Path], health_paths: Sequence[Path], *, limit: int = 8) -> dict`. `Analyst.propose(evidence: Mapping, recipe: Mapping) -> Proposal` uses existing model client and spend guard.

- [x] Write tests for strict settings, finite bounds, disjoint/fresh manifests, budget ceiling, one-factor changes, oversized evidence, invalid/truncated responses, API accounting and local-root identity.
- [x] Observe failures, then implement validated campaign settings and immutable content-hashed preview artifacts.
- [x] Preserve model completion/incomplete status without changing game action parsing.
- [x] Implement bounded losing-game summaries and a strict proposal tool schema; validate values rather than execute model-generated commands. Record exact local policy identity or external request metadata.
- [x] Run configuration/analysis/model-client tests; expect pass.

## Task 6: Resumable campaign controller

**Files:** Create `campaign.py`, `tests/test_campaign.py`.

**Consumes:** Tasks 1–5. `Campaign.run(*, resume: bool) -> dict` is driven by injected runner/analyst/accounting/clock for local fake integration. Production runner invokes `train-run.sh` directly with arguments as arrays.

- [x] Write an integration test where the real controller trains both arms through a fake subprocess boundary, reads real result files, selects a candidate and confirms it exactly once.
- [x] Add failures for an exhausted budget, invalid proposal, failed arm, incomplete confirmation, conflicting fingerprints, and restart at every phase boundary.
- [x] Observe failures, then implement phase persistence, immutable per-trial records and reservations including control/proposal/parent evaluation plus final confirmation.
- [x] Import policies with old opponents below the parent ID; verify hashes and source lineage. Run the initial fixed-versus-league experiment and later one-factor agent proposals.
- [x] Allocate development alpha over both arms/all trials, keep provisional selection separate from release promotion, and atomically write champion only after complete fresh confirmation.
- [x] Handle subprocess completion markers, signals, model/box spend and upload/teardown without double launch or resetting shared accounting.
- [x] Run campaign fake integration and all affected tests; expect pass.

## Task 7: Launchers, example and documentation

**Files:** Create box campaign wrappers, campaign example TOML, runbook; update README with commands.

- [x] Write executable dry-run tests for one campaign owner unit, direct train-run invocation, explicit budget/deadline, and no secret output.
- [x] Observe failures, implement wrappers using existing lib/key/budget/poweroff conventions; expose check/plan/run/resume.
- [x] Provide explicit reserved map-seed domains, training/evaluation allowances and one-use confirmation in the example; configured prices are accounting inputs.
- [x] Document artifacts, analyst control bounds, unresolved outcomes, resume behavior and how to use a previously trained adapter.
- [x] Run the example check/plan and shell syntax/dry-run checks; expect no model calls, cloud starts or training.

## Task 8: Final verification and review

- [x] Run the project's Python suite, report optional dependency skips and any baseline failure accurately, run the optional learner suite in the existing isolated torch environment when available.
- [x] Run ruff, Python compile checks, shell syntax checks and the campaign example preview.
- [x] Dispatch an independent whole-branch reviewer with the approved spec, plan and diff; resolve material issues with regression tests.
- [x] Verify the final changes again, commit the reviewed implementation, and leave the feature branch/worktree ready for review. Do not push, merge, or start paid training without launch scope/budget.

## Execution record

The user approved the design and explicitly requested implementation. Proceed without another plan approval. Independent promotion, credit-group and league components have disjoint file ownership and can be implemented concurrently under the parallel-agent skill; the controller performs dependent integration sequentially. All tasks use test-first behavior checks and an independent final review.

Local commands use `BASE_PYTHON=/Users/alec.gutmanstein/Code/agentenv-0ad-plugin/.venv/bin/python` with `PYTHONPATH=src` in the feature worktree so dependencies are reused while imports resolve to changed code.

Completed November 28, 2026. The final compatible Python suite passed 1,818 tests (6 skips, 12 deselected), and the optional CPU learner suite passed 162. The independent reviewer passed 166 focused tests and reported no remaining material findings. Ruff, compilation, shell syntax and the offline example preview passed. See `docs/automated-learning-validation.md` for existing host-dependent exclusions and the limits of local verification. No paid campaign, push or merge ran.
