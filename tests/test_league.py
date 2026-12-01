"""League contracts: valid training data, bounded matchmaking and replayable frozen starts."""

import json
from collections import Counter

import pytest

from agentenv_zeroad.train import config as config_module
from agentenv_zeroad.train.config import MixConfig
from agentenv_zeroad.train.mix import BLOCK, GameFactory, repin
from tests.test_train_orchestrate import HOSTS, config, start_of
from tests.train_fakes import results


def league_factory(tmp_path, **changes):
    league = {"enabled": True, **changes.pop("league", {})}
    return GameFactory(config(tmp_path, games={"seed_group": 4}, league=league, **changes))


def outcome(opponent, index, reward_outcome="won", *, group=None, ended_by="conquest", margin=2000):
    if opponent == "bot":
        other = {"kind": "bot", "civ": "pers"}
    elif opponent == "base":
        other = {"kind": "llm", "civ": "pers"}
    else:
        other = {"kind": "petra", "civ": "pers", "difficulty": int(opponent.split("-")[1]), "behaviour": "balanced"}
    data = results(
        f"r1-g{index:06d}",
        opponent=other,
        ended_by=ended_by,
        outcomes=(reward_outcome, {"won": "lost", "lost": "won", "drawn": "drawn"}.get(reward_outcome, "unknown")),
        net_worth=(5000 + margin, 5000),
        rows=[],
        model_2="local/qwen-base",
    )
    data["spec"].update(group=group or f"r1-s{index // 4:06d}", map="mainland", seed=index // 4 + 1, ai_seed=100)
    return data


def fill_outcomes(factory, opponent, start=0, *, varied=True, loss=False, groups=4):
    for i in range(groups * 4):
        result = "lost" if loss or (varied and i % 2) else "won"
        factory.observe(outcome(opponent, start + i, result, group=f"r1-s{start + i // 4:06d}"))


def exhaust_bag(factory):
    for _ in range(BLOCK * factory.cfg.games.seed_group):
        factory.next(7, HOSTS[0])


@pytest.mark.parametrize("initial", [0, 7])
def test_disabling_league_preserves_the_full_legacy_stream(tmp_path, initial):
    legacy = GameFactory(config(tmp_path, games={"seed_group": 4}, seed=83, init_version=initial))
    explicit = GameFactory(
        config(tmp_path, games={"seed_group": 4}, seed=83, init_version=initial, league={"enabled": False})
    )
    assert [legacy.next(i, HOSTS[i % 2]) for i in range(812)] == [explicit.next(i, HOSTS[i % 2]) for i in range(812)]
    assert "league" not in explicit.state_dict()


@pytest.mark.parametrize("weight", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_mix_weights_are_rejected(weight):
    with pytest.raises(ValueError, match="finite"):
        MixConfig(weights={"bot": weight})


@pytest.mark.parametrize(
    "setting",
    [
        {"window_games": 0},
        {"window_games": 2.5},
        {"minimum_games": 0},
        {"minimum_games": 401},
        {"max_snapshots": -1},
        {"snapshot_every_versions": 0},
        {"snapshots": [0]},
        {"snapshots": [1, 1]},
        {"snapshots": [1, 2, 3, 4]},
        {"snapshot_share_cap": 1.01},
        {"snapshot_share_cap": float("nan")},
        {"exploration_floor": -0.1},
        {"probe_floor": float("inf")},
        {"signal_free_cap": 0.01},
        {"max_share_change": 0.001},
        {"smoothing": 0},
        {"dispersion_scale": float("nan")},
        {"snapshot_share_cap": 0.10},
        {"max_rejected_share": float("nan")},
        {"max_failed_call_share": -0.1},
        {"max_engine_rejected_share": 1.1},
    ],
)
def test_invalid_league_settings_fail_at_config_load(tmp_path, setting):
    with pytest.raises(ValueError, match=r"league\."):
        config(tmp_path, league={"enabled": True, **setting})


def test_snapshot_mix_requires_enabled_registered_versions(tmp_path):
    with pytest.raises(ValueError, match="league"):
        config(tmp_path, mix={"bot": 0.9, "snapshot-2": 0.1})
    with pytest.raises(ValueError, match="snapshot"):
        config(tmp_path, mix={"bot": 0.9, "snapshot-2": 0.1}, league={"enabled": True})
    factory = league_factory(tmp_path, mix={"bot": 0.9, "snapshot-2": 0.1}, league={"snapshots": [2]})
    assert factory.required_versions() == {2}


def test_only_valid_completed_training_outcomes_enter_the_window(tmp_path):
    factory = league_factory(tmp_path)
    valid = outcome("bot", 0)
    factory.observe(valid)
    factory.observe(valid)  # delivery replay must not bias the estimate
    for index, mutate in enumerate(
        [
            lambda r: r.update(status="aborted"),
            lambda r: r.update(voided=True),
            lambda r: r.update(phase="evaluation"),
            lambda r: r["spec"].update(game_id="r1-panel-g000003"),
            lambda r: r.update(ended_by="engine_error"),
            lambda r: r["seats"]["1"].update(outcome="unknown"),
            lambda r: r["spec"]["seats"][0].update(trainable=False),
            lambda r: r["seats"]["2"].update(outcome="won"),
        ],
        1,
    ):
        data = outcome("bot", index)
        mutate(data)
        factory.observe(data)
    assert factory.league.summary()["opponents"]["bot"]["games"] == 1


def test_cap_outcomes_and_policy_version_window_are_reported(tmp_path):
    factory = league_factory(tmp_path)
    for i in range(4):
        factory.observe(
            outcome(
                "bot", i, "won" if i % 2 == 0 else "lost", ended_by="time_cap", margin=2000 if i % 2 == 0 else -2000
            )
        )
    metrics = factory.league.summary()["opponents"]["bot"]
    assert metrics["cap_wins"] == metrics["cap_losses"] == 2
    assert metrics["conquest_wins"] == metrics["conquest_losses"] == 0
    assert metrics["complete_groups"] == 1
    assert metrics["reward_dispersion"] > 0.5
    assert factory.league.summary()["policy_versions"] == [3]


def test_windows_are_bounded_and_evicted_games_stop_affecting_estimates(tmp_path):
    factory = league_factory(tmp_path, league={"window_games": 8, "minimum_games": 4})
    fill_outcomes(factory, "bot", groups=2, varied=False)
    fill_outcomes(factory, "bot", start=100, groups=2, varied=False, loss=True)
    summary = factory.league.summary()
    assert summary["opponents"]["bot"]["games"] == 8
    assert summary["opponents"]["bot"]["conquest_wins"] == 0
    assert len(factory.state_dict()["league"]["observations"]) == 8


def test_dispersion_needs_complete_identical_starts(tmp_path):
    factory = league_factory(tmp_path)
    for i in range(4):
        data = outcome("bot", i, "won" if i % 2 == 0 else "lost")
        data["spec"]["seed"] = i + 1  # one group ID is not evidence of an identical start
        factory.observe(data)
    assert factory.league.summary()["opponents"]["bot"]["complete_groups"] == 0
    assert factory.league.summary()["opponents"]["bot"]["reward_dispersion"] is None


def test_matchmaking_changes_only_after_the_current_bag(tmp_path):
    factory = league_factory(tmp_path)
    factory.next(7, HOSTS[0])
    before = dict(factory.league.summary()["weights"])
    fill_outcomes(factory, "petra-1", varied=False, loss=True)
    fill_outcomes(factory, "petra-2", start=100)
    factory.next(8, HOSTS[1])
    assert factory.league.summary()["weights"] == before
    for _ in range(BLOCK * 4 - 2):
        factory.next(8, HOSTS[0])
    factory.next(8, HOSTS[0])
    after = factory.league.summary()["weights"]
    assert after["petra-2"] > after["petra-1"]
    assert max(abs(after[k] - before[k]) for k in before) <= factory.cfg.league.max_share_change + 1e-9


def test_signal_free_opponents_are_capped_and_every_opponent_keeps_a_floor(tmp_path):
    factory = league_factory(tmp_path)
    fill_outcomes(factory, "petra-1", varied=False, loss=True)
    fill_outcomes(factory, "petra-2", start=100)
    fill_outcomes(factory, "petra-3", start=200, varied=False)
    for _ in range(7):
        exhaust_bag(factory)
    metrics = factory.league.summary()
    weights = metrics["weights"]
    assert weights["petra-1"] <= 0.10 + 1e-9
    assert weights["petra-3"] <= 0.10 + 1e-9
    assert weights["petra-2"] > weights["petra-1"]
    assert min(weights.values()) >= 0.02
    assert weights["bot"] >= 0.05  # unknown opponents remain probed
    assert metrics["opponents"]["petra-1"]["signal_free"] is True


def test_snapshot_limits_hold_in_actual_bags_and_selected_pool(tmp_path):
    factory = league_factory(tmp_path)
    for version in [1, 2, 3, 4]:
        factory.select_snapshot(version)
    assert factory.required_versions() == {2, 3, 4}
    counts = Counter()
    for i in range(BLOCK * 4):
        spec = factory.next(9, HOSTS[0])
        if i % 4 == 0:
            other = next(s for s in spec.seats if not s.trainable)
            counts[other.name or other.kind] += 1
    assert sum(n for name, n in counts.items() if name.startswith("snapshot-")) <= 20
    assert all(counts[f"snapshot-{v}"] >= 5 for v in [2, 3, 4])
    assert factory.league.summary()["snapshots"] == [2, 3, 4]


def test_base_and_snapshots_share_one_frozen_policy_budget(tmp_path):
    factory = league_factory(tmp_path, league={"snapshots": [1, 2, 3]})
    frozen = Counter()
    for i in range(BLOCK * 4):
        spec = factory.next(9, HOSTS[0])
        if i % 4 == 0:
            other = next(seat for seat in spec.seats if not seat.trainable)
            if other.kind == "llm":
                frozen[other.name or "base"] += 1
    assert sum(frozen.values()) <= 20
    assert all(frozen[name] >= 5 for name in ["base", "snapshot-1", "snapshot-2", "snapshot-3"])
    weights = factory.league.summary()["weights"]
    assert sum(weight for name, weight in weights.items() if name == "base" or name.startswith("snapshot-")) <= 0.20


def test_frozen_policy_cap_validation_includes_the_bases_probe_reserve(tmp_path):
    with pytest.raises(ValueError, match=r"league\."):
        config(tmp_path, league={"enabled": True, "snapshot_share_cap": 0.15})


def test_a_base_only_mix_cannot_fill_a_capped_league_bag(tmp_path):
    with pytest.raises(ValueError, match=r"league\."):
        config(tmp_path, mix={"base": 1}, league={"enabled": True})


def test_snapshot_selection_preserves_the_queued_bag_and_frozen_group(tmp_path):
    factory = league_factory(tmp_path, league={"max_snapshots": 1, "snapshots": [2]})
    while True:
        first = factory.next(7, HOSTS[0])
        other = next(s for s in first.seats if not s.trainable)
        if other.name == "snapshot-2":
            break
    factory.select_snapshot(3)
    assert {2, 3} <= factory.required_versions()
    rest = [factory.next(8 + i, HOSTS[i % 2]) for i in range(3)]
    assert len({start_of(s) for s in [first, *rest]}) == 1
    assert [next(s for s in spec.seats if not s.trainable).model for spec in [first, *rest]] == ["local/policy-v2"] * 4
    moved = repin(first, 22, HOSTS[1])
    assert next(s for s in moved.seats if not s.trainable).model == "local/policy-v2"
    for _ in range(BLOCK * 8):
        factory.next(10, HOSTS[0])
    assert factory.required_versions() == {3}


def test_league_restart_replays_bags_observations_and_group_identity(tmp_path):
    factory = league_factory(tmp_path, league={"snapshots": [2, 3]})
    fill_outcomes(factory, "petra-1", loss=True)
    fill_outcomes(factory, "petra-2", start=100)
    for _ in range(23):
        factory.next(7, HOSTS[0])
    saved = json.loads(json.dumps(factory.state_dict(), allow_nan=False))
    resumed = GameFactory(factory.cfg)
    resumed.load_state_dict(saved)
    factory.select_snapshot(4)
    resumed.select_snapshot(4)
    assert [factory.next(i, HOSTS[i % 2]) for i in range(900)] == [resumed.next(i, HOSTS[i % 2]) for i in range(900)]
    assert factory.league.summary() == resumed.league.summary()


def test_league_training_never_draws_or_learns_held_out_starts(tmp_path):
    factory = league_factory(
        tmp_path,
        held_out={"civ_pairs": [["rome", "pers"]], "seeds": [3], "seed_ranges": [[10, 30]], "maps": ["tundra"]},
    )
    factory.select_snapshot(2)
    for _ in range(420):
        spec = factory.next(7, HOSTS[0])
        assert not factory.cfg.held_out.is_held_seed(spec.seed)
        assert not factory.cfg.held_out.is_held_seed(spec.ai_seed)
        assert {s.civ for s in spec.seats} != {"rome", "pers"}
    data = outcome("bot", 0)
    factory.observe(data)  # held-out civ pair
    assert factory.league.summary()["opponents"]["bot"]["games"] == 0


def test_learner_seed_defaults_and_shell_forwarding(tmp_path, monkeypatch, capsys):
    cfg = config(tmp_path, seed=37)
    assert cfg.learner_seed == 37
    explicit = config(tmp_path, seed=37, learner_seed=82)
    monkeypatch.setattr(config_module, "load_config", lambda path: explicit)
    assert config_module.main(["unused.toml"]) == 0
    assert "TRAIN_LEARNER_SEED=82" in capsys.readouterr().out.splitlines()


def test_first_bag_can_normalize_a_sparse_mix_without_a_previous_bag(tmp_path):
    mix = {"bot": 10000, **{f"petra-{i}": 1 for i in range(1, 6)}, "base": 1}
    factory = league_factory(tmp_path, mix=mix)
    factory.next(7, HOSTS[0])
    weights = factory.league.summary()["weights"]
    assert min(weights.values()) >= 0.05
    assert sum(weights.values()) == pytest.approx(1)


def test_fully_signal_free_pool_relaxes_caps_instead_of_failing(tmp_path):
    mix = {"bot": 1, **{f"petra-{i}": 1 for i in range(1, 6)}, "base": 1}
    factory = league_factory(tmp_path, mix=mix, league={"snapshots": [1, 2, 3]})
    for index, name in enumerate(mix):
        fill_outcomes(factory, name, start=index * 100, loss=True)
    exhaust_bag(factory)
    summary = factory.league.summary()
    assert summary["caps_relaxed"] is True
    assert sum(summary["weights"].values()) == pytest.approx(1)
    assert (
        sum(w for name, w in summary["weights"].items() if name == "base" or name.startswith("snapshot-"))
        <= 0.20 + 1e-9
    )
    assert len({round(summary["weights"][name], 8) for name in mix if name != "base"}) == 1


def test_initial_champion_is_selected_without_changing_current_policy_version(tmp_path):
    factory = league_factory(tmp_path, init_version=7)
    assert factory.required_versions() == {7}
    spec = factory.next(9, HOSTS[0])
    assert next(seat for seat in spec.seats if seat.trainable).model == "local/policy-v9"


def test_remaining_group_alone_retains_an_evicted_snapshot(tmp_path):
    factory = league_factory(tmp_path, league={"max_snapshots": 1, "snapshots": [2]})
    while True:
        spec = factory.next(7, HOSTS[0])
        if next(seat for seat in spec.seats if not seat.trainable).name == "snapshot-2":
            break
    state = json.loads(json.dumps(factory.state_dict()))
    state["opponents"] = []  # restored at the last start of a bag
    factory.load_state_dict(state)
    factory.select_snapshot(3)
    assert factory.required_versions() == {2, 3}
    for _ in range(3):
        factory.next(8, HOSTS[1])
    assert factory.required_versions() == {3}


@pytest.mark.parametrize("version", [0, -1, 1.5, True])
def test_dynamic_snapshot_selection_refuses_invalid_version_ids(tmp_path, version):
    factory = league_factory(tmp_path)
    with pytest.raises(ValueError, match="snapshot"):
        factory.select_snapshot(version)


def test_expiring_many_opponent_windows_preserves_probe_floors_and_change_bound(tmp_path):
    mix = {"bot": 1, **{f"petra-{i}": 1 for i in range(1, 6)}, "base": 1}
    factory = league_factory(tmp_path, mix=mix, league={"window_games": 80, "minimum_games": 4})
    for i, name in enumerate(mix):
        fill_outcomes(factory, name, start=i * 100, groups=2, loss=name != "bot")
    for _ in range(10):
        exhaust_bag(factory)
    before = dict(factory.league.summary()["weights"])
    fill_outcomes(factory, "bot", start=10000, groups=25)
    exhaust_bag(factory)
    after = factory.league.summary()["weights"]
    assert all(after[name] >= 0.05 for name in mix if name != "bot")
    assert max(abs(after[name] - before[name]) for name in mix) <= 0.10 + 1e-9


def test_fractional_probe_floors_are_rounded_up_in_actual_snapshot_bags(tmp_path):
    factory = league_factory(
        tmp_path,
        mix={"bot": 20, "petra-1": 9, "petra-2": 12, "petra-3": 17, "petra-4": 1, "petra-5": 15, "base": 8},
        league={"probe_floor": 0.025, "max_share_change": 0.10, "snapshots": [1, 2, 3]},
    )
    counts = Counter()
    for i in range(BLOCK * 4):
        spec = factory.next(9, HOSTS[0])
        if i % 4 == 0:
            other = next(seat for seat in spec.seats if not seat.trainable)
            counts[other.name or other.kind] += 1
    assert all(counts[f"snapshot-{version}"] >= 3 for version in [1, 2, 3])


def test_config_rejects_bounds_that_cannot_fit_an_integer_snapshot_bag(tmp_path):
    with pytest.raises(ValueError, match=r"league\."):
        config(tmp_path, league={"enabled": True, "probe_floor": 0.051, "snapshot_share_cap": 0.155})
