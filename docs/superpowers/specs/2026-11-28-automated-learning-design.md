# Automated game learning and experiment management

Date: November 28, 2026
Status: implemented and locally verified; paid campaign not launched

## Intent and user decisions

The user wants the agent to learn to win RTS games without the user playing games,
teaching strategies, or supplying demonstrations. They selected the proposed approach:
preserve outcome-driven reinforcement learning, add an automated opponent league, use
an agent to investigate failures and propose controlled experiments, and promote
policies through measured game outcomes.

The implementation targets the existing 0 A.D. environment. It does not claim transfer
to Age of Empires. It preserves the v2 macro interface, scripted executor, Qwen3-8B
LoRA/PPO learner, same-start leave-one-out credit, and single-box serving/learning split.
The measured Run 1 adapter is a usable starting policy, not proof of optimality.

## Approaches considered

1. Extend the existing learner with a league and experiment controller. This retains
   the successful training path and makes the surrounding learning process automated.
   This is the approach the user selected with “lets change to this.”
2. Replace the policy/controller architecture. This introduces several untested changes
   at once and discards the existing measured baseline. Leave it for a separately
   evaluated architecture experiment.
3. Add replay reflection and strategy memory alone. This can help analysis but would
   omit the requested weight updates and measured policy promotion.

## Goals and scope

- A documented command can check, preview, run, and resume a bounded learning campaign.
- Gameplay, data collection, failure analysis, experiment proposal, training, evaluation,
  and final candidate selection require no human gameplay or strategy labels.
- Training samples bots, Petra, and a bounded pool of frozen policy versions. It adjusts
  matchmaking from completed training games while preserving reproducible starts.
- An LLM analyst proposes a change to an allowlisted training control and records its
  hypothesis, supporting observations, and expected test outcome.
- The controller executes and compares proposals automatically within the campaign's
  explicit budget, duration, and trial limits.
- Conquest outcomes determine promotion. Net worth remains a training/diagnostic signal.
- Every result can be traced to a config, policy, seed, opponent, and manifest.

The initial analyst can vary matchmaking mode/weights or the share of longer training
games, one factor per experiment. It cannot change the evaluation objective, its own
budget, test manifests, arbitrary shell commands, or executor source. It can identify
executor problems in its report. Arbitrary autonomous code modification is a separate
extension; it is not necessary for fully automated gameplay learning.

## Existing behavior and affected components

`train/config.py` validates TOML and holds run, game, panel, and server settings.
`train/mix.py` deals balanced opponent bags and repeats each start four times for credit.
`train/orchestrate.py` schedules games, pins the current adapter, feeds credit, manages
servers, runs panels, and enforces budget/stop conditions. `train/serving.py` hot-loads
versioned adapters. `live/box/train-run.sh` starts the learner and orchestrator.

The existing S2 sequence includes calibration, distillation, and a fixed Run 1 schedule.
It remains available for reproducing historical runs. The new campaign entry point
starts directly from a supplied policy or the base model and does not require SFT.

The process audit found incomplete-panel acceptance, an execution-rejection monitoring
gap, non-atomic same-start publication, evaluation reuse, and missing learner seed
propagation. Repair the relevant paths as part of the automated campaign rather than
building selection on top of those gaps.

## Campaign configuration and entry points

Add a campaign TOML and a Python command under `agentenv_zeroad.train`. Its public
operations are `check`, `plan`, and `run`, with `run --resume` continuing persisted state.
Exact module and helper names are implementation choices.

Required campaign settings include:

- campaign ID/root, existing run template, and optional initial adapter path;
- an explicit shared spending ceiling, configured instance rate, maximum elapsed hours,
  maximum paired experiments, and per-arm training/evaluation time allowances;
- separate game-stream, learner, and analyst/sampler seeds;
- a fixed development manifest and a separate one-use confirmation manifest;
- minimum paired game count and per-opponent quotas, minimum win-rate improvement,
  statistical level, maximum execution-failure rate, and maximum loss-rate regression;
- analyst endpoint/model, response/token limit, timeout, and an explicit API spend cap
  when the analyst uses an external model;
- allowed experiment controls and bounds; league retention and snapshot-share limits.

Keep the configured infrastructure rate as a supplied accounting input. Do not represent
it as a newly verified AWS price. The campaign ceiling must not exceed a caller-supplied
budget. `budget_usd` is the absolute ceiling against the existing shared ledger and
box-time counter, including spending before this campaign since the last reset. Record
starting spend and report incremental campaign spend separately. The actual box ledger
and box-time counter remain authoritative; campaign estimates reserve capacity before
launch but never replace actual accounting.

`check` reads/validates files and produces no games or model calls. `plan` writes a
reviewable execution schedule and immutable manifests with estimates, without starting
AWS instances or training. `run` operates on the existing configured training box. It
does not provision more boxes or enlarge the budget automatically.

Provide a box wrapper compatible with the existing environment/key handling and a
ready-to-edit campaign example/runbook. Code changes and local verification do not
launch a paid campaign. A concrete launch uses the explicit campaign budget and box
deadline; stale historical deadlines are not carried forward as fresh time allowances.

## Opponent league

### Pool and retention

Use the scripted bot, configured Petra rungs, frozen base, initial champion, and selected
historical snapshots. Start with at most three non-base frozen policy opponents and a
combined frozen-policy sampling share no greater than 20%. These are implementation
defaults, not user-provided hyperparameters.

Snapshot versions are immutable. A game pins every local adapter seat, including its
opponent. Retention protects active games, unfinished repeated-start groups, evaluation
panels, campaign champions, and selected league members. Pruning never removes an
adapter still needed by any of these consumers.

Within a run, imported historical policies receive version IDs below the initial policy's
ID. The learner starts above that initial ID. This preserves the existing assumption
that the highest published version is the latest learner policy. Store original source
references and hashes so imported IDs are unambiguous. Do not import an opponent with
a high version ID that serving would mistake for a new learner policy.

### Matchmaking and credit signal

Update matchmaking at opponent-bag boundaries. Preserve the current repeated start
through any update: its opponent, frozen opponent version, civs, map, seeds, slot, and
cap must remain fixed for all four games. Preserve the old exact fixed mix when league
mode is disabled.

Estimate opponent performance from a bounded rolling window of completed, valid,
training games. Track conquest wins/losses, cap outcomes, and within-start reward
dispersion. Exclude evaluation and voided games. Give unknown opponents a probe share;
retain exploration floors for easy and hard opponents. Allocate the remaining share
using measured challenge and available leave-one-out signal, with bounded changes per
update. An opponent that produces identical rewards across all four games must not
absorb the budget merely because its win rate is low.

Log the counts, estimates, pool, chosen weights, and policy-version window. Persist the
rolling observations, random state, current bag, and unfinished group. Restarts continue
the same stream. Fail explicitly if required league adapters cannot be served.

## Reliable training data and execution monitoring

Publish a complete same-start credit group as one atomic inbox artifact, with group ID,
member IDs/count, and policy versions. New campaigns enable strict group admission:
validate the complete artifact and every row before admission, reserve probe data at
the group boundary, and apply staleness/future-version decisions to the whole group.
Drop and count incomplete timeout groups and malformed groups atomically. Preserve
legacy per-row behavior behind an explicit compatibility mode for historical runs.

Propagate actual game-order acceptance/rejection and model-call failures into a separate
execution-health record. Keep malformed-inbox rejection as its own metric. Use rolling
execution health for campaign trip conditions and promotion eligibility. Exercise the
entire path with a syntactically valid policy whose orders are rejected by the executor.

Pass the configured learner seed into `learner.py`; record game, learner, and sampler
seeds, code SHA, effective configuration, and adapter/source hashes. Record available
base/tokenizer/runtime provenance without inventing missing hashes. Continue using
atomic adapter publication and checkpoint-preserving resume.

## Automated failure analysis and experiment proposal

After a trial, produce a bounded evidence packet from its development games and training
logs. Include opponent/phase outcome summaries, actual order failures, game horizons,
credit/reward dispersion, policy-version and throughput information, and a small sample
of losing trajectory excerpts. Separate observed facts from explanatory hypotheses.

The analyst receives this packet and a strict tool/JSON schema for one proposal:
hypothesis, evidence references, control to change, allowed value, and predicted metric.
Use the existing model-client conventions, timeouts, key handling, and spend ledger.
Log completion status; an incomplete or malformed proposal is unusable.

Prefer the local served policy for zero API spend when configured. Before local analysis,
reconcile the chosen policy against its actual source root and verify its loaded alias,
source hash, and path. Run analysis before changing serving roots for another arm. The
campaign wrapper owns one transient unit and invokes `train-run.sh` directly; do not
nest another `zeroad-train` unit whose teardown could stop the campaign. External analyst
models are optional and require an explicit API allowance counted against the campaign
budget. The analyst does not grade wins. If its request fails or its proposal is invalid,
record the failure and either execute a predeclared control/replication trial or stop
when no valid budgeted trial remains. Never invent an agent-authored hypothesis.

Freeze the proposal, parent adapter hash, seeds, factor delta, training allowance, and
development manifest before a trial starts. One trial is a paired experiment: clone the
same parent into a fixed-recipe control arm and the proposal arm, use the same recorded
game/learner seeds and equal training allowances, and evaluate both on identical starts.
`max_trials` counts these paired experiments. Reserve both arms and their panels before
either starts. The first pair compares fixed matchmaking with the adaptive league;
later pairs compare the selected parent's recipe with one allowlisted proposed change.
Report proposal-versus-control results separately from each arm's gain over its parent.
Do not attribute additional-training gains to the proposed change. No arm gets extra
compute because its early results look favorable.

## Evaluation and policy promotion

### Manifests and isolation

Use deterministic manifests containing complete game-start identities and opponent
quotas. The incumbent and challenger play identical starts, sides, rules, and opponents.
Generated positions use reserved map-seed ranges above the previous training generator's
maximum; the campaign validates exclusion from its own training stream and records
manifest hashes. Development outcomes are available to the analyst. Confirmation
outcomes are read only after final candidate selection, once per campaign.

Initially use the verified mainland map. Additional maps require a real-engine bot
preflight before inclusion; do not advertise an untested map as confirmed coverage.
The design supports multiple validated maps and stores map-specific results.

### Conquest objective and finite game horizons

Evaluation permits a configured longer horizon, initially 45 minutes. Count conquest
wins, conquest losses, and unresolved horizon stops separately. A net-worth lead at a
safety stop is unresolved for promotion. It is never silently converted into a victory.
Report resolution rate and the fraction of 30-minute leads that convert to conquest.

The primary promotion endpoint is paired conquest win-rate improvement. Require the
entire predeclared manifest, unique exact starts, all opponent quotas, valid final state,
no unexplained missing games, and identical conditions across arms. Failed games retry
their exact start under the same bounded retry policy; exhausted retries make the panel
incomplete. Exhausted attempts are not successful panel completion.

Use an exact one-sided paired binary test (discordant conquest wins) and require a
predeclared practical improvement, initially five percentage points. Also require the
configured loss-rate regression and execution-integrity limits. Store unresolved games
as unresolved; report them alongside the primary result.

Development selections have a fixed maximum number of looks and a statistical allowance
allocated across both arms and all planned trials. Each arm is compared with the
predeclared parent baseline; arm-versus-arm comparisons are descriptive unless included
in the predeclared allowance. They update a provisional campaign candidate, not the
released champion. After the trial budget, play the selected candidate and campaign
starting champion on the fresh one-use confirmation manifest. Only a passing complete
confirmation promotes the release champion. A failed or incomplete confirmation keeps
the starting release champion and records the reason.

Write champion references atomically with policy/source hash, trial lineage, manifest,
effect, statistical result, horizon outcomes, and integrity checks. The learner's newest
checkpoint is not automatically the released champion.

## Controller state, budget, and recovery

Persist a phase machine: checked/planned, analyzing, proposed, training, development
evaluation, selecting, confirmation, complete/stopped. Store a trial ledger and immutable
per-trial directories. Resume verifies the campaign/config/manifest fingerprints, reads
completed results, and continues the pending phase without replaying finished trials or
charging another statistical look. Stop on conflicting artifacts rather than merging
unrelated histories.

Before each training/evaluation/model-call phase, reserve enough budget and time for the
phase and its required completion work. Actual cumulative spend still determines stops.
Reserve confirmation capacity before accepting another trial. If it cannot be afforded,
stop with the existing release champion. Handle SIGTERM and failures through the existing
learner stop, adapter persistence, upload, and final-stop routines. Do not reset the
shared spending ledger to make a campaign fit.

## Validation and delivery

Meaningful local tests cover:

- legacy fixed-mix behavior and strict new config validation;
- league snapshot availability, all-seat pinning, retention, and opponent identity across
  a four-game group;
- reproducible matchmaking after restart and exclusion of evaluation observations;
- atomic group publication/admission and execution-health propagation;
- rejection of incomplete, duplicate, mismatched, or quota-deficient panels;
- conquest-only scoring, unresolved outcomes, exact paired significance, minimum effect,
  and bounded development looks;
- invalid/incomplete analyst replies, API/total budget accounting, and one-factor limits;
- campaign resume, no double execution/promotion, and atomic champion writes;
- end-to-end controller behavior against fake games, learner, model client, and ledger;
- shell dry runs and configured learner seed forwarding.

Run the affected Python suites, lint, compile checks, and box-wrapper dry runs. A local
fake integration establishes wiring and state transitions; it does not establish GPU
learning or real-engine map transfer. Report these limits explicitly. Leave a runnable
campaign configuration, a command preview, and a runbook explaining artifacts and budget.

## Choices left to the implementer

The implementer may choose module boundaries, JSON helper types, local file layout,
rolling-window size, smoothing, probe-floor values, snapshot cadence, and exact CLI
option names. Defaults must be explicit, validated, logged, and bounded. Do not replace
the selected learning objective or extend scope to arbitrary autonomous code editing,
multi-box provisioning, or human demonstration collection.
