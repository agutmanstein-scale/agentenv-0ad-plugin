"""Complete immutable panels, conquest-only outcomes, and exact paired promotion gates."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentenv_zeroad import grading
from agentenv_zeroad.train.execution import execution_health, health_shares
from agentenv_zeroad.train.results import CAP_ENDS, NET_WORTH_STALE_MAX, player_id, version_of
from agentenv_zeroad.train.spec import GameSpec, load_specs


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _start(spec: GameSpec) -> str:
    raw = spec.to_json()
    raw.pop("game_id")
    raw.pop("group", None)
    for seat in raw["seats"]:
        if seat["kind"] == "llm" and (seat.get("model") or "").startswith("local/"):
            seat.pop("base_url", None)
        if seat.get("trainable"):
            seat.pop("model", None)
    return _json(raw)


def _validate_specs(specs: Sequence[GameSpec]) -> None:
    if not specs:
        raise ValueError("an evaluation manifest cannot be empty")
    if len({spec.game_id for spec in specs}) != len(specs):
        raise ValueError("manifest game IDs must be unique")
    if len({_start(spec) for spec in specs}) != len(specs):
        raise ValueError("manifest game starts must be unique")
    for spec in specs:
        if len(spec.seats) != 2 or sum(seat.trainable for seat in spec.seats) != 1:
            raise ValueError("paired evaluation requires one trainable policy in a 1v1 game")
        if any(seat.trainable and seat.kind != "llm" for seat in spec.seats):
            raise ValueError("the trainable evaluation seat must be an LLM policy")


def _freeze(path: Path, payload: bytes) -> None:
    """Publish an entire artifact atomically; an existing different artifact is a conflict."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"immutable artifact conflicts with existing file: {path}") from None
    finally:
        temporary.unlink(missing_ok=True)


def write_manifest(path: Path, specs: Sequence[GameSpec]) -> str:
    """Freeze canonical JSONL plus a SHA-256 sidecar; repeated identical writes are harmless."""
    _validate_specs(specs)
    payload = ("\n".join(_json(spec.to_json()) for spec in specs) + "\n").encode()
    digest = hashlib.sha256(payload).hexdigest()
    _freeze(path.with_suffix(path.suffix + ".sha256"), (digest + "\n").encode())
    _freeze(path, payload)
    return digest


def _manifest(path: Path) -> tuple[list[GameSpec], str]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.with_suffix(path.suffix + ".sha256").read_text().strip() != digest:
        raise ValueError("manifest fingerprint changed")
    specs = load_specs(path)
    _validate_specs(specs)
    return specs, digest


def _attempt_id(game_id: str, specs: Sequence[GameSpec], folder: Path) -> tuple[str, str, int] | None:
    # The runner uses source IDs; the orchestrator prefixes PANEL-vN- and uses -rN retries.
    matches = []
    for spec in specs:
        pattern = rf"((?:{re.escape(folder.name)}-v\d+-)?{re.escape(spec.game_id)})(?:-r([1-9]\d*))?"
        if match := re.fullmatch(pattern, game_id):
            matches.append((spec.game_id, match.group(1), int(match.group(2) or 0)))
    return matches[0] if len(matches) == 1 else None


def _runtime_identity(data: Mapping[str, Any], played: GameSpec) -> None:
    seats = data.get("seats") or {}
    if set(seats) != {str(i) for i in range(1, len(played.seats) + 1)}:
        raise ValueError("runtime seats do not match the game spec")
    for i, expected in enumerate(played.seats, 1):
        actual, plan = seats[str(i)], expected.plan(i)
        for key, value in {
            "player": i,
            "kind": plan.kind,
            "civ": expected.civ,
            "interface": expected.interface,
            "name": plan.name,
        }.items():
            if actual.get(key) != value:
                raise ValueError(f"runtime seat {i} {key} differs from its spec")
        if expected.kind == "petra":
            if actual.get("ai_difficulty") != expected.difficulty or actual.get("ai_behavior") != expected.behaviour:
                raise ValueError(f"runtime Petra seat {i} settings differ from its spec")
        if expected.kind == "llm":
            if actual.get("model") != expected.model:
                raise ValueError(f"runtime model in seat {i} differs from its spec")
            if any(turn.get("model") != expected.model for turn in actual.get("turns") or []):
                raise ValueError(f"runtime turn model in seat {i} differs from its spec")
    expected_rule = grading.resolve_score_rule(
        played.score_rule, (seat.interface for seat in played.seats if seat.kind == "llm")
    )
    fields = {
        "map": {"name": played.map, "seed": played.seed, "size": played.size},
        "time_cap_s": played.time_cap_s,
        "ai_seed": played.ai_seed,
        "score_rule": expected_rule,
        "ceasefire_minutes": played.ceasefire_minutes,
    }
    if any(data.get(key) != value for key, value in fields.items()):
        raise ValueError("runtime game-start metadata differs from its spec")
    if (data.get("lockstep") or {}).get("latency_ms") != played.latency_ms:
        raise ValueError("runtime lockstep latency differs from its spec")


def _outcome(data: Mapping[str, Any], slot: str) -> str:
    _json(data)  # JSON parsers accept NaN/Infinity; immutable evidence must not.
    if data.get("status") != "finished":
        raise ValueError("game is not finished")
    if data.get("tick_errors") != 0:
        raise ValueError("game has tick errors or no tick-error record")
    seats = data["seats"]
    for seat_id, seat in seats.items():
        if seat.get("forfeited") is not False:
            raise ValueError("game has a forfeited seat or missing forfeit evidence")
        if seat.get("kind") == "agent":
            health = execution_health(data, [seat_id])
            moves = seat.get("moves") or {}
            missed, made = moves.get("missed", 0), moves.get("made", 0)
            if health["calls"] == 0 or health["failed_call_share"] > 0.5 or missed > made:
                raise ValueError("agent seat call logs show a forfeit or no successful model calls")
        if seat.get("state") not in ("active", "won", "defeated"):
            raise ValueError("game has missing or invalid final player states")
        if seat.get("state_stale") or data.get("final_state_stale"):
            raise ValueError("final state is stale")
        stale = (seat.get("score") or {}).get("net_worth_stale", 0)
        if stale > NET_WORTH_STALE_MAX:
            raise ValueError("final score/state reading is stale")
    states = {key: seat["state"] for key, seat in seats.items()}
    if data.get("ended_by") == "conquest":
        expected = grading.conquest_outcomes(states)
        if expected is None or expected != {key: seat.get("outcome") for key, seat in seats.items()}:
            raise ValueError("conquest outcome contradicts final player states")
        return {"won": "win", "lost": "loss", "drawn": "unresolved"}[expected[slot]]
    if data.get("ended_by") in CAP_ENDS:
        if grading.conquest_outcomes(states) is not None:
            raise ValueError("horizon outcome contradicts resolved final player states")
        return "unresolved"
    raise ValueError("game has an unsupported ending")


def _empty_panel() -> dict[str, Any]:
    return {
        "complete": False,
        "reasons": [],
        "expected": 0,
        "completed": 0,
        "missing": [],
        "manifest_hash": None,
        "outcomes": {},
        "counts": {"wins": 0, "losses": 0, "unresolved": 0},
        "health": execution_health({"seats": {}}),
        "games": {},
        "attempts": [],
        "opponents": {},
        "resolution_rate": 0.0,
        "lead_conversion": {"leads_at_30_minutes": 0, "conquest_wins": 0, "fraction": None},
    }


def validate_game(expected: GameSpec, data: Mapping[str, Any]) -> str:
    """Validate a strict panel result before declaring its attempt successful."""
    played = GameSpec.from_json(data["spec"])
    if played.game_id != expected.game_id or _start(played) != _start(expected):
        raise ValueError("played start differs from scheduled game")
    _runtime_identity(data, expected)
    slot = next(str(i) for i, seat in enumerate(expected.seats, 1) if seat.trainable)
    return _outcome(data, slot)


def evaluate_panel(manifest: Path, folder: Path) -> dict[str, Any]:
    """Read all attempts; completeness requires exactly one valid completion per immutable start."""
    report = _empty_panel()
    try:
        specs, digest = _manifest(manifest)
    except (OSError, ValueError, TypeError) as error:
        report["reasons"].append(f"manifest_invalid: {error}")
        return report
    report.update(expected=len(specs), manifest_hash=digest, missing=[spec.game_id for spec in specs])
    by_id = {spec.game_id: spec for spec in specs}
    counts = Counter({key: 0 for key, value in report["health"].items() if isinstance(value, int)})
    records: dict[str, dict[str, Any]] = {}
    try:
        lines = (folder / "games.jsonl").read_text().splitlines()
    except FileNotFoundError:
        lines = []
    for number, raw in enumerate(lines, 1):
        try:
            line = json.loads(raw)
            if not isinstance(line, dict) or not isinstance(line.get("game_id"), str):
                raise ValueError("ledger entry lacks a game ID")
            game_id = line["game_id"]
            if game_id in records:
                report["reasons"].append(f"duplicate_attempt: {game_id}")
            records[game_id] = line
        except (ValueError, TypeError) as error:
            report["reasons"].append(f"ledger_invalid: line {number}: {error}")
    for path in sorted(folder.glob("*/results.json")):
        if path.parent.name not in records:
            report["reasons"].append(f"unrecorded_results: {path.parent.name}")
    for game_id, line in records.items():
        matched = _attempt_id(game_id, specs, folder)
        if matched is None:
            report["reasons"].append(f"unexpected_attempt: {game_id}")
            continue
        source_id, base_id, attempt = matched
        evidence = {
            "game_id": game_id,
            "source_id": source_id,
            "base_id": base_id,
            "attempt": attempt,
            "valid": False,
            "reason": None,
        }
        report["attempts"].append(evidence)
        try:
            data = json.loads((folder / game_id / "results.json").read_text())
        except (OSError, ValueError) as error:
            evidence["reason"] = f"results_unusable: {error}"
            failed = line.get("failed_calls", 0)
            if isinstance(failed, int) and not isinstance(failed, bool) and failed > 0:
                counts["failed_calls"] += failed
                counts["calls"] += max(failed, line.get("calls", failed))
            continue
        try:
            played = GameSpec.from_json(data["spec"])
            if played.game_id != game_id or _start(played) != _start(by_id[source_id]):
                raise ValueError("attempt differs from the manifest's exact start or opponent")
            if any(seat.trainable and version_of(seat.model) is None for seat in played.seats):
                raise ValueError("trainable seat does not name a concrete local policy")
            _runtime_identity(data, played)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            evidence["reason"] = f"identity_mismatch: {error}"
            report["reasons"].append(f"identity_mismatch: {game_id}: {error}")
            continue
        try:
            health = execution_health(data)
            counts.update({key: health[key] for key in counts})
            if line.get("status") != "finished" or "void" in line or "error" in line:
                raise ValueError("ledger marks attempt failed, voided, or unusable")
            if line.get("ended_by") is not None and line["ended_by"] != data.get("ended_by"):
                raise ValueError("ledger ending differs from final results")
            if line.get("outcomes") is not None and line["outcomes"] != {
                slot: seat.get("outcome") for slot, seat in data["seats"].items()
            }:
                raise ValueError("ledger outcomes differ from final results")
            slot = next(str(i) for i, seat in enumerate(played.seats, 1) if seat.trainable)
            outcome = _outcome(data, slot)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            evidence["reason"] = f"invalid_attempt: {error}"
            continue
        evidence.update(valid=True, outcome=outcome)
        if source_id in report["games"]:
            report["reasons"].append(f"duplicate_completion: {source_id}")
            continue
        opponent = player_id(data, "2" if slot == "1" else "1")
        report["games"][source_id] = {
            **evidence,
            "opponent": opponent,
            "map": played.map,
            "policy_slot": slot,
            "policy_model": played.seats[int(slot) - 1].model,
            "ended_by": data["ended_by"],
            "game_time_s": data.get("game_time_s"),
            "health": health,
        }
        report["outcomes"][source_id] = outcome
        _observe_lead(report, data, slot, outcome)
    report["health"] = health_shares(dict(counts))
    _validate_attempt_chains(report)
    report["completed"] = len(report["games"])
    report["missing"] = [spec.game_id for spec in specs if spec.game_id not in report["games"]]
    if report["missing"]:
        report["reasons"].append("missing_games: " + ", ".join(report["missing"]))
    for spec in specs:
        dummy = {"spec": spec.to_json(), "seats": {str(i): {} for i in range(1, 3)}}
        slot = next(str(i) for i, seat in enumerate(spec.seats, 1) if not seat.trainable)
        opponent = player_id(dummy, slot)
        bucket = report["opponents"].setdefault(
            opponent, {"expected": 0, "completed": 0, "wins": 0, "losses": 0, "unresolved": 0}
        )
        bucket["expected"] += 1
        if outcome := report["outcomes"].get(spec.game_id):
            bucket["completed"] += 1
            bucket[{"win": "wins", "loss": "losses", "unresolved": "unresolved"}[outcome]] += 1
    outcomes = Counter(report["outcomes"].values())
    report["counts"] = {"wins": outcomes["win"], "losses": outcomes["loss"], "unresolved": outcomes["unresolved"]}
    report["resolution_rate"] = (outcomes["win"] + outcomes["loss"]) / len(specs)
    report["complete"] = not report["reasons"] and report["completed"] == len(specs)
    return report


def _validate_attempt_chains(report: dict[str, Any]) -> None:
    chains: dict[str, list[dict[str, Any]]] = {}
    for evidence in report["attempts"]:
        chains.setdefault(evidence["source_id"], []).append(evidence)
    models = {game["policy_model"] for game in report["games"].values()}
    if len(models) > 1:
        report["reasons"].append("mixed_policy_versions")
    for source_id, attempts in chains.items():
        bases = {attempt["base_id"] for attempt in attempts}
        numbers = sorted(attempt["attempt"] for attempt in attempts)
        if len(bases) != 1 or numbers != list(range(numbers[-1] + 1)):
            report["reasons"].append(f"invalid_retry_chain: {source_id}")
        if game := report["games"].get(source_id):
            if game["attempt"] != numbers[-1]:
                report["reasons"].append(f"attempt_after_completion: {source_id}")
            prefix = re.fullmatch(r".+-v(\d+)-" + re.escape(source_id), game["base_id"])
            if prefix and int(prefix.group(1)) != version_of(game["policy_model"]):
                report["reasons"].append(f"prefix_policy_mismatch: {source_id}")


def _observe_lead(report: dict[str, Any], data: Mapping[str, Any], slot: str, outcome: str) -> None:
    rows = [row for row in data.get("timeline") or [] if row.get("t_ms", 0) <= 1_800_000]
    if not rows or rows[-1].get("t_ms", 0) < 1_800_000 - 60_000:
        return
    players = rows[-1].get("players") or {}
    opponent = "2" if slot == "1" else "1"
    mine, theirs = players.get(slot) or {}, players.get(opponent) or {}
    if any(
        score.get("net_worth") is None or score.get("net_worth_stale", 0) > NET_WORTH_STALE_MAX
        for score in (mine, theirs)
    ):
        return
    if mine["net_worth"] > theirs["net_worth"]:
        leads = report["lead_conversion"]
        leads["leads_at_30_minutes"] += 1
        leads["conquest_wins"] += outcome == "win"
        leads["fraction"] = leads["conquest_wins"] / leads["leads_at_30_minutes"]


def paired_p_value(candidate_only_wins: int, baseline_only_wins: int) -> float:
    """Exact upper tail of Binomial(discordant pairs, 1/2), using integer arithmetic."""
    n = candidate_only_wins + baseline_only_wins
    if n == 0:
        return 1.0
    term = math.comb(n, candidate_only_wins)
    tail = term
    for k in range(candidate_only_wins, n):
        term = term * (n - k) // (k + 1)
        tail += term
    return tail / (1 << n)


def compare_panels(
    manifest: Path,
    baseline_dir: Path,
    candidate_dir: Path,
    *,
    alpha: float,
    min_win_gain: float,
    max_loss_regression: float,
    max_rejected_share: float,
    max_failed_call_share: float,
) -> dict[str, Any]:
    """Require complete identical panels, practical conquest gain, significance, and integrity."""
    if not 0 < alpha <= 1 or any(
        not math.isfinite(value) or value < 0
        for value in (min_win_gain, max_loss_regression, max_rejected_share, max_failed_call_share)
    ):
        raise ValueError("promotion thresholds must be finite and non-negative, with 0 < alpha <= 1")
    baseline, candidate = evaluate_panel(manifest, baseline_dir), evaluate_panel(manifest, candidate_dir)
    reasons = [
        f"{name}_incomplete"
        for name, panel in (("baseline", baseline), ("candidate", candidate))
        if not panel["complete"]
    ]
    paired = sorted(set(baseline["outcomes"]) & set(candidate["outcomes"]))
    candidate_only = sum(
        candidate["outcomes"][game] == "win" and baseline["outcomes"][game] != "win" for game in paired
    )
    baseline_only = sum(baseline["outcomes"][game] == "win" and candidate["outcomes"][game] != "win" for game in paired)
    n = baseline["expected"]
    gain = (candidate["counts"]["wins"] - baseline["counts"]["wins"]) / n if n else 0.0
    loss_regression = (candidate["counts"]["losses"] - baseline["counts"]["losses"]) / n if n else 0.0
    p_value = paired_p_value(candidate_only, baseline_only)
    if gain < min_win_gain:
        reasons.append("minimum_win_gain")
    if p_value > alpha:
        reasons.append("statistical_significance")
    if loss_regression > max_loss_regression:
        reasons.append("loss_regression")
    for panel in (baseline, candidate):
        if max(panel["health"]["rejected_share"], panel["health"]["engine_rejected_share"]) > max_rejected_share:
            reasons.append("rejected_share")
        if panel["health"]["failed_call_share"] > max_failed_call_share:
            reasons.append("failed_call_share")
    return {
        "passed": not reasons,
        "reasons": list(dict.fromkeys(reasons)),
        "manifest_hash": baseline["manifest_hash"],
        "expected_games": n,
        "paired_games": len(paired),
        "baseline": baseline,
        "candidate": candidate,
        "counts": {"baseline": baseline["counts"], "candidate": candidate["counts"]},
        "win_gain": gain,
        "loss_regression": loss_regression,
        "p_value": p_value,
        "alpha": alpha,
        "discordant": {"candidate_only_wins": candidate_only, "baseline_only_wins": baseline_only},
    }
