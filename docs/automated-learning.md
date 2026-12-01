# Automated learning campaigns

This implements the approved autonomous learning design for **0 A.D.**, the engine in this repository. It requires no human games, demonstrations, strategy labels or SFT dataset. Winning in another game, including Age of Empires, still requires an adapter for that game's observations/actions and a separate evaluation. No campaign can be described as optimal before its experiments demonstrate improvement.

The existing Qwen3-8B PPO/LoRA learner and v2 macro orders remain the training interface. The campaign manages bounded experiments and evaluates conquest outcomes independently of the training reward. It runs on one already provisioned training box, with serving on two GPUs and learning on two GPUs.

## What happens automatically

1. Freeze development and confirmation manifests with separate map and AI seed domains above the previous training range. The initial map is Mainland. Each panel balances bot and Petra difficulties 1, 2 and 3, both policy positions, and two held-out civilization pairs.
2. Train the control and proposed recipe from the same parent, with the same game and learner seeds and equal training allowances. The first registered experiment compares fixed matchmaking with the bounded league. Later experiments use the selected policy as the local analyst, or an explicitly configured external analyst, to change only matchmaking mode or the uncapped training share (15–50%).
3. Publish complete four-game leave-one-out credit groups atomically. Reject malformed or partial artifacts before admitting any rows. Probe reservation, staleness rejection and minibatches preserve whole groups.
4. Observe completed training games to adjust league weights at bag boundaries. Keep probes for unfamiliar opponents; bound weight movement and cap the combined frozen base/snapshot share at 20%. The default pool holds at most three non-base versions. Persist the stream, bags and unfinished groups and retain their referenced adapters.
5. Evaluate both trained arms against their parent on the same development starts. Record the proposal-versus-control effect descriptively, as well as each arm's comparison with its parent. Development alpha is divided across both arms and all registered trials. Select a provisional policy only after completeness, practical gain, exact paired significance, loss-regression and execution checks pass.
6. Use confirmation once, after development selection ends, comparing the selected policy with the campaign's starting champion. Publish `champion.json` only after this fresh comparison passes.

Evaluation has a 45-minute game horizon. Conquest wins and losses are counted separately from unresolved horizon stops. A net-worth lead at the horizon is unresolved for promotion. The initial practical gate is at least five percentage points of conquest win-rate gain, with at most two percentage points of loss regression. Reports include lead-at-30-minute conversion where timeline observations support it.

## Offline checks and preview

From the repository checkout, these commands read configuration or write preview artifacts only. They start no models, games, boxes or API calls:

```bash
PYTHONPATH=src uv run --no-sync python -m agentenv_zeroad.train.campaign check \
  --config live/campaign.example.toml --starting-spend 99
PYTHONPATH=src uv run --no-sync python -m agentenv_zeroad.train.campaign plan \
  --config live/campaign.example.toml --starting-spend 99 \
  --output /tmp/zeroad-campaign-preview
```

The example reserves 57 hours: two trials of two 8-hour training arms, three development evaluations per trial, two confirmation evaluations, and one hour for completion. Its hourly price is the template's configured accounting input, not a current market-price assertion. At the example's $10.49/hour, this reserves $597.93 plus any explicit external analyst cap. With a supplied starting total of $99 the projected shared total is $696.93, below the example's $920 ceiling.

`--starting-spend` is an offline input. Real execution reads the shared box-hours and model ledger. `budget_usd` is the cumulative ceiling since the existing accounting reset, including spending before this campaign. The controller never resets accounting, raises the ceiling, extends a box deadline or provisions a box.

## Running on the existing box

Update the installed repository and live scripts first. Put the campaign config and its run template in stable locations on the box. Relative template paths resolve against the campaign config directory. Copy the example and review these explicit settings:

- `root` must be under the template's `train_root` (normally `/var/lib/zeroad-live/train`), which vLLM mounts at `/train`.
- `run_template` must name a real v2/start_loo/group-of-four PPO run configuration with the box's actual endpoint URLs and hourly rate. Configure its S3 prefix for durable upload.
- `budget_usd` must match the authorized shared ceiling and the value passed to the launcher. The existing power-off deadline must leave enough time for every remaining phase. The launcher checks the actual budget and deadline again on resume.
- `initial_adapter`, if set, names a measured adapter directory with `adapter_config.json`, weight files and its publication manifest. A previously trained policy is sufficient; no demonstrations are required. Its source root must be inside the box's serving mount for local analysis. Imported historical IDs stay below the parent ID, so importing history cannot accidentally become the initial learner policy.
- `shutdown=true` powers off after the final campaign upload succeeds. A manual stop uploads and leaves the box up. Failed uploads leave it up for recovery.

```bash
/opt/zeroad-live/box/campaign.sh check /path/to/campaign.toml
/opt/zeroad-live/box/campaign.sh start /path/to/campaign.toml --budget 920
/opt/zeroad-live/box/campaign.sh status /path/to/campaign.toml
/opt/zeroad-live/box/campaign.sh stop
/opt/zeroad-live/box/campaign.sh start /path/to/campaign.toml --budget 920 --resume
```

One `zeroad-campaign` systemd unit owns the controller. Its subprocess runner invokes `train-run.sh` directly. It never starts nested `zeroad-train` units. The launcher refuses concurrent campaign, S2 or standalone training owners. Secrets are read from the existing private environment files and are not embedded in config, command arguments or result artifacts.

## Analyst controls and evidence

The default analyst is `local/selected`: the controller reconciles the selected adapter against its original source root and verifies the served alias/path and the weights hash before asking it for a proposal. It does this before importing or serving the next arm. The packet contains bounded training outcomes, phases, execution counts, reward-group dispersion, credit/learner counters, development summaries, and at most eight losing or unresolved excerpts. Confirmation outcomes never enter this packet.

The analyst emits exactly one tool call with a hypothesis, known evidence references, one allowlisted control/value and a predicted conquest metric. Missing completion metadata, truncation, unknown references and invalid controls stop by default. `invalid_policy="control"` permits only an explicitly recorded predeclared control fallback; it never invents a replacement agent hypothesis.

To opt into an external analyst, configure its model, endpoint, secret environment variable and positive `external_cap_usd`, and ensure the existing `with-model.sh` environment provides that variable. The request's conservative upper-bound charge is booked durably in the **shared ledger before dispatch**, so a killed or failed request cannot disappear from accounting. Actual usage is retained separately. Booked bounds can overestimate actual charges. The cap is never refreshed on resume.

## Recovery and artifacts

`state.json` holds starting and provisional policy references, recipes, active phase and completed receipts. `plan/` holds immutable manifest JSONL, SHA-256 sidecars and the configuration/template fingerprint. `provenance.json` records the Git SHA/dirty status, actual source hashes, available cached base/tokenizer identities and owner runtime versions; unavailable hashes are null. `trials/N/{parent,control,proposal}/` contains run configs, request receipts, subprocess logs, real game artifacts and completion receipts. `trials/N/analysis/` records bounded evidence, replies and proposals. `decisions/` holds persisted statistical decisions; `confirmation/` holds the final paired games. `champion.json` includes the adapter hash, source root, lineage, manifest identity, gain and p-value.

A completed child with a missing owner receipt is recovered from its durable orchestrator result rather than launched again. An end-panel resume runs in play-only mode and binds completion to the version actually evaluated. An interrupted game is recorded before its exact-start retry, with a bounded retry count. Exhausted or unavailable games remain incomplete; a drained queue alone is never successful completion. Wrong starts, duplicate completions, stale final states, hidden forfeits and missing retry ordinals reject the panel.

An analyst reply durably saved before an interruption is reused. An ambiguous attempted call without a valid saved proposal stops rather than sending another call. Resume also verifies configuration, manifests and adapter hashes. Keep the same campaign config and source policies in place; use a new campaign ID/root for another experiment.

Local verification uses fake subprocesses with real result files and existing HTTP/model mocks. Real GPU throughput and engine evaluations still need a separately authorized live campaign. A completed implementation is not evidence that a new policy wins more games.
