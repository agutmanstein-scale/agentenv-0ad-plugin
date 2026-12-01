import asyncio
import json
from dataclasses import replace

import pytest

from agentenv_zeroad.train.orchestrate import Game
from agentenv_zeroad.train.spec import GameSpec, SeatSpec
from tests.test_train_orchestrate import HOSTS, make, publish, settle

pytestmark = pytest.mark.anyio


def panel_spec(path):
    p = path / "specs.jsonl"
    s = GameSpec(
        "one",
        (
            SeatSpec(
                "llm", "rome", model="local/qwen-base", base_url=HOSTS[0], api_key_env="VLLM_API_KEY", trainable=True
            ),
            SeatSpec("bot", "pers"),
        ),
    )
    p.write_text(json.dumps(s.to_json()) + "\n")
    return p


async def test_exhausted_failed_panel_cannot_report_complete(tmp_path, monkeypatch):
    p = panel_spec(tmp_path)
    env = make(
        tmp_path,
        monkeypatch,
        panels_only=True,
        stop_when_done=True,
        max_requeues=1,
        panels=[dict(name="eval", at_hours=0, specs=str(p))],
    )
    env.play.status = "failed"
    await env.orch.refresh_serving()
    env.orch.start_due_panels()
    for _ in range(2):
        env.orch.fill()
        await settle(env.orch)
    assert len(env.play.specs) == 2
    assert env.play.specs[0].seed == env.play.specs[1].seed
    assert env.play.specs[1].game_id.endswith("-r1")
    assert not env.orch.panels_finished()
    env.orch.check_done()
    assert env.orch.stop_reason.startswith("incomplete panels")
    await env.http.aclose()


async def test_every_frozen_local_seat_is_pinned_and_released(tmp_path, monkeypatch):
    env = make(tmp_path, monkeypatch)
    publish(env.root, 2)
    publish(env.root, 5)
    await env.orch.refresh_serving()
    env.play.gate = asyncio.Event()
    policy = SeatSpec(
        "llm", "rome", model="local/policy-v5", base_url=HOSTS[0], api_key_env="VLLM_API_KEY", trainable=True
    )
    other = replace(policy, civ="pers", model="local/policy-v2", trainable=False)
    env.orch._launch(Game(GameSpec("frozen", (policy, other)), "train", 5, HOSTS[0]))
    assert env.orch.adapters.pins[2] == env.orch.adapters.pins[5] == 1
    env.play.gate.set()
    await settle(env.orch)
    assert not env.orch.adapters.pins
    await env.http.aclose()


async def test_panel_restart_retains_its_frozen_opponent_until_completion(tmp_path, monkeypatch):
    p = panel_spec(tmp_path)
    spec = json.loads(p.read_text())
    spec["seats"][1] = {**spec["seats"][0], "civ": "pers", "model": "local/policy-v2", "trainable": False}
    p.write_text(json.dumps(spec) + "\n")
    settings = dict(panels_only=True, panels=[dict(name="frozen", at_hours=0, version=5, specs=str(p))])
    env = make(tmp_path, monkeypatch, **settings)
    publish(env.root, 2)
    publish(env.root, 5)
    env.orch.start_due_panels()
    env.orch.save_state()
    restored = make(tmp_path, monkeypatch, **settings)
    assert restored.orch.adapters.pins == {2: 1, 5: 1}
    await restored.orch.refresh_serving()
    assert all({2, 5} <= instance.loaded for instance in restored.orch.fleet.instances)
    restored.orch.fill()
    await settle(restored.orch)
    assert restored.orch.panels_finished()
    assert not restored.orch.adapters.pins
    await env.http.aclose()
    await restored.http.aclose()


async def test_matchmaking_receives_only_training_results(tmp_path, monkeypatch):
    env = make(tmp_path, monkeypatch)
    seen = []
    env.orch.factory.observe = lambda data: seen.append(data["spec"]["game_id"])
    await env.orch.refresh_serving()
    env.orch.fill()
    await settle(env.orch)
    assert len(seen) == env.cfg.concurrency
    assert (env.orch.odir / "execution.json").is_file()
    await env.http.aclose()


async def test_strict_panel_retries_invalid_result_before_completion(tmp_path, monkeypatch):
    from agentenv_zeroad.train.promotion import evaluate_panel, write_manifest
    from agentenv_zeroad.train.runner import GameOutcome
    from agentenv_zeroad.train.spec import load_specs
    from tests.test_promotion import result

    manifest = panel_spec(tmp_path)
    write_manifest(tmp_path / "strict.jsonl", load_specs(manifest))
    manifest = tmp_path / "strict.jsonl"
    env = make(
        tmp_path,
        monkeypatch,
        panels_only=True,
        max_requeues=1,
        panels=[dict(name="strict", at_hours=0, specs=str(manifest))],
    )
    calls = []

    async def play(game, folder, model_for):
        data = result(game)
        if not calls:
            data["final_state_stale"] = True
        calls.append(game)
        p = folder / game.game_id
        p.mkdir(parents=True)
        (p / "results.json").write_text(json.dumps(data))
        return GameOutcome(game.game_id, "finished", "conquest")

    env.orch.play = play
    await env.orch.refresh_serving()
    env.orch.start_due_panels()
    for _ in range(2):
        env.orch.fill()
        await settle(env.orch)
    assert len(calls) == 2
    assert env.orch.panels_finished()
    assert evaluate_panel(manifest, env.root / "panels/strict")["complete"]
    await env.http.aclose()


async def test_hard_crash_records_missing_attempt_before_strict_retry(tmp_path, monkeypatch):
    from agentenv_zeroad.train.mix import repin
    from agentenv_zeroad.train.promotion import evaluate_panel, write_manifest
    from agentenv_zeroad.train.runner import GameOutcome
    from agentenv_zeroad.train.spec import load_specs
    from tests.test_promotion import result

    p = panel_spec(tmp_path)
    manifest = tmp_path / "strict.jsonl"
    write_manifest(manifest, load_specs(p))
    settings = dict(panels_only=True, max_requeues=1, panels=[dict(name="strict", at_hours=0, specs=str(manifest))])
    env = make(tmp_path, monkeypatch, **settings)
    env.orch.start_due_panels()
    pending = env.orch.panel_queue.popleft()
    spec = repin(pending.spec, 0, HOSTS[0], game_id=pending.game_id)
    env.orch.in_flight[spec.game_id] = Game(spec, "panel", 0, HOSTS[0], pending=pending, panel="strict")
    env.orch.save_state()
    restored = make(tmp_path, monkeypatch, **settings)

    async def play(game, folder, model_for):
        target = folder / game.game_id
        target.mkdir(parents=True)
        (target / "results.json").write_text(json.dumps(result(game)))
        return GameOutcome(game.game_id, "finished", "conquest")

    restored.orch.play = play
    await restored.orch.refresh_serving()
    restored.orch.fill()
    await settle(restored.orch)
    panel = evaluate_panel(manifest, env.root / "panels/strict")
    assert panel["complete"], panel["reasons"]
    await env.http.aclose()
    await restored.http.aclose()


def test_fixed_strict_training_enforces_the_same_execution_limits(tmp_path, monkeypatch):
    env = make(
        tmp_path, monkeypatch, credit={"strict_groups": True}, league={"enabled": False, "max_failed_call_share": 0.25}
    )
    env.orch.cfg = replace(env.orch.cfg, credit={"strict_groups": True})
    env.orch._observe_execution(0, {"seats": {"1": {"turns": []}}, "sampler": {"1": {"calls": 2, "failed_calls": 1}}})
    assert env.orch.stop_reason == "execution health limit exceeded"


@pytest.mark.parametrize("league_enabled", [False, True])
def test_single_rejected_order_does_not_abort_a_fresh_policy(tmp_path, monkeypatch, league_enabled):
    env = make(tmp_path, monkeypatch, league={"enabled": league_enabled})
    env.orch.cfg = replace(env.orch.cfg, credit={"strict_groups": True})
    env.orch._observe_execution(
        51,
        {
            "seats": {
                "1": {"turns": [{"orders": [{"status": "rejected"}, *[{"status": "accepted"} for _ in range(20)]]}]}
            },
            "sampler": {"1": {"calls": 8, "failed_calls": 0}},
        },
    )
    assert env.orch.stop_reason is None
    assert env.orch.execution["51"]["rejected_orders"] == 1


def test_severely_broken_fresh_policy_still_stops(tmp_path, monkeypatch):
    env = make(tmp_path, monkeypatch)
    env.orch.cfg = replace(env.orch.cfg, credit={"strict_groups": True})
    env.orch._observe_execution(
        51,
        {
            "seats": {
                "1": {
                    "turns": [
                        {
                            "orders": [
                                *[{"status": "rejected"} for _ in range(10)],
                                *[{"status": "accepted"} for _ in range(11)],
                            ]
                        }
                    ]
                }
            },
        },
    )
    assert env.orch.stop_reason == "execution health limit exceeded"


def test_missing_command_logs_cannot_hide_an_engine_rejection(tmp_path, monkeypatch):
    env = make(tmp_path, monkeypatch)
    env.orch.cfg = replace(env.orch.cfg, credit={"strict_groups": True})
    env.orch._observe_execution(51, {"seats": {"1": {"rejections": 1}}})
    assert env.orch.stop_reason == "execution health limit exceeded"


def test_zero_failed_call_limit_still_stops_on_one_failure(tmp_path, monkeypatch):
    env = make(tmp_path, monkeypatch)
    env.orch.cfg = replace(env.orch.cfg, credit={"strict_groups": True})
    env.orch._observe_execution(51, {"seats": {"1": {}}, "sampler": {"1": {"calls": 1000, "failed_calls": 1}}})
    assert env.orch.stop_reason == "execution health limit exceeded"


def test_healthy_old_policy_cannot_mask_a_broken_new_policy(tmp_path, monkeypatch):
    env = make(tmp_path, monkeypatch)
    env.orch.cfg = replace(env.orch.cfg, credit={"strict_groups": True})
    env.orch._observe_execution(
        50,
        {
            "seats": {"1": {"turns": [{"orders": [{"status": "accepted"} for _ in range(10000)]}]}},
        },
    )
    env.orch._observe_execution(
        51,
        {
            "seats": {"1": {"turns": [{"orders": [{"status": "rejected"} for _ in range(21)]}]}},
        },
    )
    assert env.orch.stop_reason == "execution health limit exceeded"
