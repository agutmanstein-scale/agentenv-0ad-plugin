"""Promotion consumes real runner artifacts and refuses partial or incompatible evidence."""

import hashlib
import importlib
import importlib.util
import json
from dataclasses import replace

import pytest

from agentenv_zeroad.llm import StrategistModel
from agentenv_zeroad.spend import SpendGuard
from agentenv_zeroad.train.spec import GameSpec, SeatSpec


def promotion():
    assert importlib.util.find_spec("agentenv_zeroad.train.promotion"), "paired promotion is not implemented"
    return importlib.import_module("agentenv_zeroad.train.promotion")


def health(results, slots=None):
    assert importlib.util.find_spec("agentenv_zeroad.train.execution"), "execution health is not implemented"
    return importlib.import_module("agentenv_zeroad.train.execution").execution_health(results, slots)


def sampler_stats(successes, failures):
    model = StrategistModel("local/qwen-base", "http://unused.invalid", "unused", SpendGuard("fixture"))
    model.stats.update({"calls": successes, "failed_calls": failures})
    return model.sampler_stats()


def spec(game_id="g0", seed=1, opponent=None):
    policy = SeatSpec(
        "llm", "athen", model="local/qwen-base", base_url="http://localhost:8000/v1", api_key_env="KEY", trainable=True
    )
    return GameSpec(
        game_id, (policy, opponent or SeatSpec("petra", "spart", difficulty=3)), seed=seed, time_cap_minutes=45
    )


def result(game, outcome="won", ended_by="conquest"):
    seats = {}
    for i, source in enumerate(game.seats, 1):
        plan = source.plan(i)
        won = (i == 1) == (outcome == "won")
        seats[str(i)] = {
            "player": i,
            "kind": plan.kind,
            "civ": plan.civ,
            "name": plan.name,
            "interface": plan.interface,
            "model": source.model,
            "state": "active" if won or ended_by != "conquest" else "defeated",
            "outcome": "won" if won else "lost",
            "forfeited": False,
            "score": {"net_worth": 1000 if won else 100, "net_worth_stale": 0, "total": 20 if won else 10},
            "moves": {"made": int(source.kind == "llm"), "missed": 0},
            "brain_calls": [],
            "rejections": 0,
            "actions": [],
            "turns": [{"model": source.model, "orders": [{"tool": "hold", "status": "accepted"}]}]
            if source.kind == "llm"
            else [],
        }
        if source.kind == "petra":
            seats[str(i)].update(ai_difficulty=source.difficulty, ai_behavior=source.behaviour)
    return {
        "spec": game.to_json(),
        "status": "finished",
        "ended_by": ended_by,
        "game_time_s": 2700,
        "map": {"name": game.map, "seed": game.seed, "size": game.size},
        "ai_seed": game.ai_seed,
        "time_cap_s": game.time_cap_s,
        "score_rule": "net_worth",
        "ceasefire_minutes": game.ceasefire_minutes,
        "lockstep": {"latency_ms": game.latency_ms},
        "tick_errors": 0,
        "seats": seats,
        "timeline": [],
        "sampler": {str(i): sampler_stats(1, 0) for i, seat in enumerate(game.seats, 1) if seat.kind == "llm"},
        "commands": {},
    }


def put(folder, data, *, ledger=None):
    game_id = data["spec"]["game_id"]
    target = folder / game_id
    target.mkdir(parents=True, exist_ok=True)
    (target / "results.json").write_text(json.dumps(data))
    line = {
        "game_id": game_id,
        "status": data["status"],
        "ended_by": data["ended_by"],
        "outcomes": {slot: seat["outcome"] for slot, seat in data["seats"].items()},
    }
    line.update(ledger or {})
    with (folder / "games.jsonl").open("a") as stream:
        stream.write(json.dumps(line) + "\n")


def panel(tmp_path, games):
    manifest = tmp_path / "manifest.jsonl"
    promotion().write_manifest(manifest, games)
    return manifest, tmp_path / "panel"


def compare(manifest, base, candidate, **kw):
    limits = {
        "alpha": 0.05,
        "min_win_gain": 0.05,
        "max_loss_regression": 0.05,
        "max_rejected_share": 0.1,
        "max_failed_call_share": 0.1,
    }
    return promotion().compare_panels(manifest, base, candidate, **(limits | kw))


def test_manifest_is_immutable_and_returns_hash_of_written_bytes(tmp_path):
    manifest, _ = panel(tmp_path, [spec()])
    original = manifest.read_bytes()
    assert promotion().write_manifest(manifest, [spec()]) == hashlib.sha256(original).hexdigest()
    with pytest.raises(ValueError):
        promotion().write_manifest(manifest, [spec(seed=2)])
    assert manifest.read_bytes() == original


@pytest.mark.parametrize("games", [[spec(), spec()], [spec(), spec("other")], []])
def test_manifest_rejects_duplicate_ids_duplicate_starts_and_empty_panels(tmp_path, games):
    with pytest.raises(ValueError):
        promotion().write_manifest(tmp_path / "manifest.jsonl", games)


def test_missing_games_count_against_the_full_manifest(tmp_path):
    manifest, folder = panel(tmp_path, [spec(), spec("g1", 2)])
    put(folder, result(spec()))
    report = promotion().evaluate_panel(manifest, folder)
    assert report["complete"] is False
    assert report["expected"] == 2 and report["completed"] == 1
    assert report["missing"] == ["g1"]


def test_duplicate_completion_invalidates_a_panel(tmp_path):
    manifest, folder = panel(tmp_path, [spec()])
    put(folder, result(spec()))
    put(folder, result(spec()))
    assert promotion().evaluate_panel(manifest, folder)["complete"] is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", 2),
        ("ai_seed", 19),
        ("biome", "generic/alpine"),
        ("latency_ms", 9000),
        ("time_cap_minutes", 30),
        ("placement", "groupedLines"),
    ],
)
def test_same_id_with_a_changed_game_start_is_not_matched(tmp_path, field, value):
    manifest, folder = panel(tmp_path, [spec()])
    put(folder, result(replace(spec(), **{field: value})))
    report = promotion().evaluate_panel(manifest, folder)
    assert report["complete"] is False and report["completed"] == 0


def test_policy_alias_and_local_endpoint_can_change_without_changing_opponent_version(tmp_path):
    opponent = SeatSpec("llm", "spart", model="local/policy-v4", base_url="http://localhost:8000/v1", api_key_env="KEY")
    game = spec(opponent=opponent)
    manifest, folder = panel(tmp_path, [game])
    played = replace(
        game,
        seats=(
            replace(game.seats[0], model="local/policy-v8", base_url="http://other/v1"),
            replace(opponent, base_url="http://other/v1"),
        ),
    )
    put(folder, result(played))
    assert promotion().evaluate_panel(manifest, folder)["complete"] is True


def test_repinning_a_frozen_opponent_invalidates_the_panel(tmp_path):
    opponent = SeatSpec("llm", "spart", model="local/policy-v4", base_url="http://localhost:8000/v1", api_key_env="KEY")
    game = spec(opponent=opponent)
    manifest, folder = panel(tmp_path, [game])
    put(folder, result(replace(game, seats=(game.seats[0], replace(opponent, model="local/policy-v5")))))
    assert promotion().evaluate_panel(manifest, folder)["complete"] is False


def test_runtime_opponent_model_must_match_the_recorded_spec(tmp_path):
    opponent = SeatSpec("llm", "spart", model="local/policy-v4", base_url="http://localhost:8000/v1", api_key_env="KEY")
    manifest, folder = panel(tmp_path, [spec(opponent=opponent)])
    data = result(spec(opponent=opponent))
    data["seats"]["2"]["turns"][0]["model"] = "local/policy-v5"
    put(folder, data)
    assert promotion().evaluate_panel(manifest, folder)["complete"] is False


def test_failed_exact_start_retry_then_success_completes_one_manifest_entry(tmp_path):
    manifest, folder = panel(tmp_path, [spec()])
    failed = result(spec())
    failed["status"] = "failed"
    put(folder, failed)
    put(folder, result(replace(spec(), game_id="g0-r1")))
    report = promotion().evaluate_panel(manifest, folder)
    assert report["complete"] is True and report["completed"] == 1
    assert report["games"]["g0"]["game_id"] == "g0-r1"


def test_orchestrator_version_prefix_and_retry_match_source_game_id(tmp_path):
    manifest, folder = panel(tmp_path, [spec()])
    source = spec()
    played = replace(source, seats=(replace(source.seats[0], model="local/policy-v8"), source.seats[1]))
    failed = result(replace(played, game_id="panel-v8-g0"))
    failed["status"] = "failed"
    put(folder, failed)
    put(folder, result(replace(played, game_id="panel-v8-g0-r1")))
    assert promotion().evaluate_panel(manifest, folder)["complete"] is True


def test_retry_cannot_replace_a_failure_with_a_different_start(tmp_path):
    manifest, folder = panel(tmp_path, [spec()])
    failed = result(spec())
    failed["status"] = "failed"
    put(folder, failed)
    put(folder, result(replace(spec(), game_id="g0-r1", seed=9)))
    assert promotion().evaluate_panel(manifest, folder)["complete"] is False


def test_exhausted_or_voided_attempts_are_not_completion(tmp_path):
    manifest, folder = panel(tmp_path, [spec()])
    put(folder, result(spec()), ledger={"void": "server failed"})
    put(folder, result(replace(spec(), game_id="g0-r1")), ledger={"error": "results unusable"})
    assert promotion().evaluate_panel(manifest, folder)["complete"] is False


@pytest.mark.parametrize("bad", ["tick", "forfeit", "missing_state", "stale", "contradictory_state", "runtime_seed"])
def test_bad_final_evidence_invalidates_completion(tmp_path, bad):
    manifest, folder = panel(tmp_path, [spec()])
    data = result(spec())
    if bad == "tick":
        data["tick_errors"] = 1
    elif bad == "forfeit":
        data["seats"]["2"]["forfeited"] = True
    elif bad == "missing_state":
        del data["seats"]["1"]["state"]
    elif bad == "stale":
        data["seats"]["1"]["score"]["net_worth_stale"] = 6
    elif bad == "contradictory_state":
        data["seats"]["2"]["state"] = "active"
    else:
        data["map"]["seed"] = 2
    put(folder, data)
    assert promotion().evaluate_panel(manifest, folder)["complete"] is False


@pytest.mark.parametrize("ended_by", ["time_cap", "safety_cap"])
def test_cap_net_worth_leads_are_unresolved(tmp_path, ended_by):
    manifest, folder = panel(tmp_path, [spec()])
    put(folder, result(spec(), ended_by=ended_by))
    report = promotion().evaluate_panel(manifest, folder)
    assert report["complete"] is True
    assert report["outcomes"] == {"g0": "unresolved"}
    assert report["counts"] == {"wins": 0, "losses": 0, "unresolved": 1}
    assert report["resolution_rate"] == 0
    json.dumps(report, allow_nan=False)


def test_real_conquest_is_counted_from_verified_engine_states(tmp_path):
    manifest, folder = panel(tmp_path, [spec(), spec("g1", 2)])
    put(folder, result(spec()))
    put(folder, result(spec("g1", 2), "lost"))
    report = promotion().evaluate_panel(manifest, folder)
    assert report["complete"] is True
    assert report["counts"] == {"wins": 1, "losses": 1, "unresolved": 0}
    assert report["opponents"]["petra-3"]["expected"] == 2


def test_mutated_manifest_cannot_be_evaluated(tmp_path):
    manifest, folder = panel(tmp_path, [spec()])
    put(folder, result(spec()))
    manifest.write_text(json.dumps(spec(seed=2).to_json()) + "\n")
    assert promotion().evaluate_panel(manifest, folder)["complete"] is False


def test_orders_and_calls_use_logged_counts_with_slot_filtering():
    data = result(spec())
    data["seats"]["1"]["turns"][0]["orders"] = [
        {"tool": "hold", "status": "accepted"},
        {"tool": "build", "status": "rejected"},
        {"tool": "build", "status": "rejected"},
    ]
    data["sampler"]["1"] = sampler_stats(4, 1)
    data["seats"]["1"]["brain_calls"] = [{"seconds": 1}]
    data["seats"]["2"]["turns"] = [{"orders": [{"status": "rejected"}]}]
    report = health(data, ["1"])
    assert report["orders"] == 3 and report["rejected_orders"] == 2
    assert report["rejected_share"] == pytest.approx(2 / 3)
    assert report["calls"] == 5 and report["failed_calls"] == 1 and report["failed_call_share"] == 0.2
    assert health(data)["orders"] == 4
    json.dumps(report, allow_nan=False)


def test_engine_rejections_are_visible_with_a_command_denominator():
    data = result(spec())
    data["seats"]["1"]["rejections"] = 1
    data["commands"] = {"0": [[1, {"type": "construct"}], [1, {"type": "walk"}], [2, {"type": "walk"}]]}
    report = health(data, ["1"])
    assert report["engine_commands"] == 2 and report["engine_rejections"] == 1
    assert report["engine_rejected_share"] == 0.5


def test_call_fallback_uses_brain_errors_and_timeout_misses():
    data = result(spec())
    data.pop("sampler")
    data["seats"]["1"]["brain_calls"] = [{"seconds": 1}, {"seconds": 1, "error": "unavailable"}]
    report = health(data, ["1"])
    assert report["calls"] == 2 and report["failed_calls"] == 1


def test_empty_health_has_finite_zero_shares():
    report = health({"seats": {}})
    assert report["orders"] == 0 and report["calls"] == 0
    assert report["rejected_share"] == 0 and report["failed_call_share"] == 0
    json.dumps(report, allow_nan=False)


def paired(tmp_path, n=6):
    games = [spec(f"g{i}", i + 1) for i in range(n)]
    manifest, _ = panel(tmp_path, games)
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    for game in games:
        put(baseline, result(game, "lost"))
        put(candidate, result(game, "won"))
    return manifest, baseline, candidate


def test_six_discordant_conquest_wins_pass_exact_paired_gate(tmp_path):
    manifest, baseline, candidate = paired(tmp_path)
    report = compare(manifest, baseline, candidate)
    assert report["passed"] is True and report["reasons"] == []
    assert report["win_gain"] == 1 and report["p_value"] == 0.015625
    assert report["discordant"] == {"candidate_only_wins": 6, "baseline_only_wins": 0}
    json.dumps(report, allow_nan=False)


def test_three_discordant_wins_fail_statistical_significance(tmp_path):
    manifest, baseline, candidate = paired(tmp_path, 3)
    report = compare(manifest, baseline, candidate)
    assert report["passed"] is False and report["p_value"] == 0.125
    assert "statistical_significance" in report["reasons"]


def test_statistically_significant_gain_below_effect_threshold_is_rejected(tmp_path):
    manifest, baseline, candidate = paired(tmp_path)
    report = compare(manifest, baseline, candidate, min_win_gain=1.01)
    assert report["passed"] is False and "minimum_win_gain" in report["reasons"]


def test_partial_panels_cannot_pass_using_their_shared_intersection(tmp_path):
    manifest, baseline, candidate = paired(tmp_path)
    (candidate / "g5" / "results.json").unlink()
    report = compare(manifest, baseline, candidate)
    assert report["passed"] is False and report["paired_games"] == 5
    assert "candidate_incomplete" in report["reasons"]


@pytest.mark.parametrize("failure", ["orders", "calls", "engine"])
def test_execution_failure_rates_prevent_promotion(tmp_path, failure):
    manifest, baseline, candidate = paired(tmp_path)
    for path in candidate.glob("*/results.json"):
        data = json.loads(path.read_text())
        if failure == "orders":
            data["seats"]["1"]["turns"][0]["orders"][0]["status"] = "rejected"
        elif failure == "calls":
            data["sampler"]["1"] = sampler_stats(4, 1)
        else:
            data["seats"]["1"]["rejections"] = 1
            data["commands"] = {"0": [[1, {"type": "construct"}]]}
        path.write_text(json.dumps(data))
    report = compare(manifest, baseline, candidate)
    assert report["passed"] is False
    assert ("failed_call_share" if failure == "calls" else "rejected_share") in report["reasons"]


def test_loss_regression_is_gated_independently_of_more_wins(tmp_path):
    games = [spec(f"g{i}", i + 1) for i in range(7)]
    manifest, _ = panel(tmp_path, games)
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    for i, game in enumerate(games):
        put(baseline, result(game, ended_by="time_cap"))
        put(candidate, result(game, "won" if i < 6 else "lost"))
    report = compare(manifest, baseline, candidate)
    assert report["p_value"] == 0.015625 and report["passed"] is False
    assert "loss_regression" in report["reasons"]


def test_no_discordant_wins_produces_p_value_one(tmp_path):
    manifest, baseline, candidate = paired(tmp_path, 1)
    data = result(spec("g0", 1), "lost")
    (candidate / "g0" / "results.json").write_text(json.dumps(data))
    # Keep the runner ledger consistent with the changed fixture.
    (candidate / "games.jsonl").write_text(json.dumps({"game_id": "g0", "status": "finished"}) + "\n")
    report = compare(manifest, baseline, candidate)
    assert report["p_value"] == 1 and report["passed"] is False


def test_retry_without_recorded_predecessors_cannot_complete_a_panel(tmp_path):
    manifest, folder = panel(tmp_path, [spec()])
    put(folder, result(replace(spec(), game_id="g0-r2")))
    assert promotion().evaluate_panel(manifest, folder)["complete"] is False


def test_one_panel_cannot_mix_different_policy_versions(tmp_path):
    games = [spec(), spec("g1", 2)]
    manifest, folder = panel(tmp_path, games)
    put(folder, result(games[0]))
    changed = replace(games[1], seats=(replace(games[1].seats[0], model="local/policy-v7"), games[1].seats[1]))
    put(folder, result(changed))
    assert promotion().evaluate_panel(manifest, folder)["complete"] is False


def test_recorded_prefix_policy_version_must_match_played_policy(tmp_path):
    manifest, folder = panel(tmp_path, [spec()])
    put(folder, result(replace(spec(), game_id="panel-v8-g0")))
    assert promotion().evaluate_panel(manifest, folder)["complete"] is False


def test_30_minute_lead_conversion_distinguishes_conquest_from_unresolved(tmp_path):
    games = [spec(), spec("g1", 2)]
    manifest, folder = panel(tmp_path, games)
    for game, ending in zip(games, ["conquest", "time_cap"], strict=True):
        data = result(game, ended_by=ending)
        data["timeline"] = [
            {
                "t_ms": 1_800_000,
                "players": {
                    "1": {"net_worth": 1000, "net_worth_stale": 0},
                    "2": {"net_worth": 100, "net_worth_stale": 0},
                },
            }
        ]
        put(folder, data)
    report = promotion().evaluate_panel(manifest, folder)
    assert report["lead_conversion"] == {"leads_at_30_minutes": 2, "conquest_wins": 1, "fraction": 0.5}


def test_paired_binomial_tail_with_both_discordant_directions_is_exact():
    # P[X >= 5], X ~ Binomial(6, 1/2), is (6 + 1) / 64.
    assert promotion().paired_p_value(5, 1) == 0.109375
    assert promotion().paired_p_value(1, 5) == 0.984375
    # A large central tail stays stable without floating-point binomial coefficients.
    assert promotion().paired_p_value(1000, 1000) == pytest.approx(0.5089195055729272)


@pytest.mark.parametrize("successes,failures", [(-1, 0), (0, -1), (0.5, 0), (0, 0.5)])
def test_execution_health_rejects_negative_or_fractional_sampler_counts(successes, failures):
    data = result(spec())
    data["sampler"]["1"] = sampler_stats(successes, failures)
    with pytest.raises(ValueError):
        health(data)


@pytest.mark.parametrize("bad", ["nonfinite_time", "nonfinite_score", "hidden_forfeit"])
def test_malformed_numeric_or_call_evidence_is_not_accepted(tmp_path, bad):
    manifest, folder = panel(tmp_path, [spec()])
    data = result(spec())
    if bad == "nonfinite_time":
        data["game_time_s"] = float("nan")
    elif bad == "nonfinite_score":
        data["seats"]["1"]["score"]["net_worth"] = float("inf")
    else:
        data["sampler"]["1"] = sampler_stats(0, 3)
    put(folder, data)
    report = promotion().evaluate_panel(manifest, folder)
    assert report["complete"] is False
    json.dumps(report, allow_nan=False)


def test_execution_health_does_not_count_non_order_brief_reads_as_orders():
    data = result(spec())
    data["seats"]["1"]["turns"][0]["orders"] = [
        {"tool": "get_brief", "status": "ok"},
        {"tool": "hold", "status": "accepted"},
        {"tool": "build", "status": "rejected"},
    ]
    report = health(data, ["1"])
    assert report["orders"] == 2 and report["rejected_share"] == 0.5


def test_invalid_final_attempt_can_be_retried_on_the_exact_start(tmp_path):
    manifest, folder = panel(tmp_path, [spec()])
    data = result(spec())
    data["tick_errors"] = 1
    put(folder, data)
    put(folder, result(replace(spec(), game_id="g0-r1")))
    report = promotion().evaluate_panel(manifest, folder)
    assert report["complete"] is True and report["counts"]["wins"] == 1
    assert report["health"]["calls"] == 2


def test_a_missing_results_failure_can_retry_using_the_runner_ledger(tmp_path):
    manifest, folder = panel(tmp_path, [spec()])
    folder.mkdir()
    (folder / "games.jsonl").write_text(json.dumps({"game_id": "g0", "status": "failed"}) + "\n")
    put(folder, result(replace(spec(), game_id="g0-r1")))
    assert promotion().evaluate_panel(manifest, folder)["complete"] is True


@pytest.mark.parametrize("marker", [{"void": None}, {"error": ""}])
def test_ledger_failure_marker_presence_is_unusable_even_when_its_value_is_empty(tmp_path, marker):
    manifest, folder = panel(tmp_path, [spec()])
    put(folder, result(spec()), ledger=marker)
    assert promotion().evaluate_panel(manifest, folder)["complete"] is False


@pytest.mark.parametrize(
    "successes,failures,total,share",
    [
        (4, 1, 5, 0.2),
        (0, 3, 3, 1.0),
        (1, 2, 3, 2 / 3),
    ],
)
def test_sampler_successes_and_failures_are_disjoint_attempt_counts(successes, failures, total, share):
    data = result(spec())
    data["sampler"]["1"] = sampler_stats(successes, failures)
    report = health(data, ["1"])
    assert report["calls"] == total
    assert report["failed_calls"] == failures
    assert report["failed_call_share"] == share


def test_move_fallback_already_counts_successes_plus_failures():
    data = result(spec())
    data.pop("sampler")
    data["seats"]["1"]["moves"] = {"made": 4, "missed": 1}
    report = health(data, ["1"])
    assert report["calls"] == 5 and report["failed_calls"] == 1 and report["failed_call_share"] == 0.2


def test_failed_sampler_attempts_are_aggregated_across_retries(tmp_path):
    manifest, folder = panel(tmp_path, [spec()])
    failed = result(spec())
    failed["status"] = "failed"
    failed["sampler"]["1"] = sampler_stats(0, 3)
    put(folder, failed)
    succeeded = result(replace(spec(), game_id="g0-r1"))
    succeeded["sampler"]["1"] = sampler_stats(4, 1)
    put(folder, succeeded)
    report = promotion().evaluate_panel(manifest, folder)
    assert report["complete"] is True
    assert report["health"]["calls"] == 8 and report["health"]["failed_calls"] == 4
    assert report["health"]["failed_call_share"] == 0.5
