from pathlib import Path

import pytest

from agentenv_zeroad.train.campaign_config import CampaignConfig, plan_campaign, render_toml
from agentenv_zeroad.train.spec import load_specs


def raw(tmp_path):
    template = Path(__file__).resolve().parents[1] / "live/s2/run1.toml"
    return dict(
        campaign_id="test",
        root=str(tmp_path / "campaign"),
        run_template=str(template),
        budget_usd=920,
        max_hours=70,
        max_trials=2,
        train_hours=8,
        evaluation_hours=3,
        completion_hours=1,
        development_games=32,
        confirmation_games=32,
    )


@pytest.mark.parametrize(
    "change",
    [
        dict(budget_usd=float("nan")),
        dict(max_trials=0),
        dict(unrestricted="yes"),
        dict(development_seed_low=900001),
        dict(confirmation_seed_low=1100000),
        dict(evaluation_horizon_minutes=30),
        dict(development_games=3),
    ],
)
def test_invalid_campaign_settings_are_refused(tmp_path, change):
    with pytest.raises(ValueError):
        CampaignConfig.from_dict({**raw(tmp_path), **change}, tmp_path)


def test_plan_reserves_both_arms_and_confirmation_without_creating_runs(tmp_path):
    cfg = CampaignConfig.from_dict(raw(tmp_path), tmp_path)
    plan = plan_campaign(cfg, caller_budget=99, output=cfg.root / "plan")
    assert plan["required_hours"] == 57
    assert plan["starting_total_usd"] == 99
    assert plan["projected_total_usd"] == pytest.approx(99 + 57 * 10.49)
    assert not (cfg.root / "trials").exists()
    dev = load_specs(cfg.root / "plan/development.jsonl")
    confirm = load_specs(cfg.root / "plan/confirmation.jsonl")
    assert len(dev) == len(confirm) == 32
    assert {s.seed for s in dev}.isdisjoint({s.seed for s in confirm})
    assert all(s.seed >= 1000000 and s.ai_seed >= 1000000 for s in dev + confirm)
    assert all(s.time_cap_minutes == 45 for s in dev + confirm)
    assert len({s.game_id for s in dev + confirm}) == 64
    assert all(s.seats[0].trainable != s.seats[1].trainable for s in dev)
    assert plan == plan_campaign(cfg, caller_budget=99, output=cfg.root / "plan")
    with pytest.raises(ValueError, match="budget"):
        plan_campaign(cfg, caller_budget=919)
    (cfg.root / "plan/development.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="immutable"):
        plan_campaign(cfg, caller_budget=99, output=cfg.root / "plan")


def test_rendered_run_config_preserves_nested_types(tmp_path):
    import tomllib

    value = {
        "root": "hello",
        "train_hours": 8.0,
        "games": {"maps": ["mainland"]},
        "panels": [{"name": "dev", "at_hours": 8, "specs": "/a.jsonl"}],
    }
    assert tomllib.loads(render_toml(value)) == value
