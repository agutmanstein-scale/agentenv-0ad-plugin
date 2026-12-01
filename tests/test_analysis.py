import json
from types import SimpleNamespace

import pytest

from agentenv_zeroad.llm import Reply, ToolCall
from agentenv_zeroad.train.analysis import Analyst, build_evidence, validate_proposal
from agentenv_zeroad.train.campaign_config import CampaignConfig
from tests.test_campaign_config import raw


@pytest.fixture
def cfg(tmp_path):
    return CampaignConfig.from_dict(raw(tmp_path), tmp_path)


def proposal(**changes):
    return {
        "hypothesis": "Longer games convert leads into conquest",
        "evidence": ["training:summary"],
        "control": "no_cap_share",
        "value": 0.30,
        "predicted_metric": "conquest_win_rate",
        **changes,
    }


def test_proposals_change_exactly_one_allowlisted_factor(cfg):
    p = validate_proposal(proposal(), cfg, {"matchmaking": "fixed", "no_cap_share": 0.15})
    assert p.control == "no_cap_share" and p.value == 0.30
    for change in [
        dict(control="reward"),
        dict(value=1),
        dict(value=float("nan")),
        dict(shell="touch x"),
        dict(evidence=[]),
        dict(predicted_metric="cap_score"),
        dict(value=0.15),
    ]:
        with pytest.raises(ValueError):
            validate_proposal(proposal(**change), cfg, {"matchmaking": "fixed", "no_cap_share": 0.15})


def test_evidence_is_bounded_and_uses_training_only(tmp_path):
    for i in range(20):
        d = tmp_path / "games" / str(i)
        d.mkdir(parents=True)
        (d / "results.json").write_text(
            json.dumps(
                {
                    "spec": {"game_id": str(i)},
                    "winner": "2",
                    "seats": {"1": {"brain_calls": [{}] * 5}},
                    "turns": [{"orders": ["x" * 20000]}] * 100,
                }
            )
        )
    packet = build_evidence([tmp_path / "games"], [], limit=8)
    assert len(packet["loss_excerpts"]) <= 8
    assert len(json.dumps(packet)) < 40000
    assert packet["refs"] == ["training:summary"] + [x["ref"] for x in packet["loss_excerpts"]]
    with pytest.raises(ValueError, match="confirmation"):
        build_evidence([tmp_path / "confirmation"], [])


@pytest.mark.anyio
async def test_truncated_or_unverifiable_analysis_never_becomes_a_proposal(cfg, tmp_path):
    class Model:
        guard = SimpleNamespace(spent_usd=0)

        async def call(self, *args):
            return Reply(
                "", [ToolCall("propose_experiment", proposal())], 0.1, 0, complete=False, completion_status="length"
            )

    analyst = Analyst(cfg, model=Model(), log_dir=tmp_path / "analysis")
    with pytest.raises(ValueError, match="incomplete"):
        await analyst.propose({"refs": ["training:summary"]}, {"matchmaking": "fixed", "no_cap_share": 0.15})
    assert json.loads((tmp_path / "analysis/response.json").read_text())["complete"] is False


@pytest.mark.anyio
async def test_completed_proposal_still_requires_known_evidence(cfg, tmp_path):
    class Model:
        guard = SimpleNamespace(spent_usd=0)

        async def call(self, *args):
            return Reply(
                "",
                [ToolCall("propose_experiment", proposal(evidence=["fabricated"]))],
                0.1,
                0,
                complete=True,
                completion_status="tool_calls",
            )

    with pytest.raises(ValueError, match="evidence"):
        await Analyst(cfg, model=Model(), log_dir=tmp_path).propose(
            {"refs": ["training:summary"]}, {"matchmaking": "fixed", "no_cap_share": 0.15}
        )


def test_actual_game_seat_outcomes_are_used_for_evidence(tmp_path):
    from tests.test_promotion import result, spec

    for name, outcome in [("winning", "won"), ("losing", "lost")]:
        game = spec(name)
        path = tmp_path / "games" / name
        path.mkdir(parents=True)
        (path / "results.json").write_text(json.dumps(result(game, outcome)))
    packet = build_evidence([tmp_path / "games"], [])
    assert packet["counts"]["win"] == packet["counts"]["loss"] == 1
    assert [row["game_id"] for row in packet["loss_excerpts"]] == ["losing"]
