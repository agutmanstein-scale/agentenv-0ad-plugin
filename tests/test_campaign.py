import json
from dataclasses import replace
from pathlib import Path

import pytest

from agentenv_zeroad.train.campaign import Campaign, policy_hash
from agentenv_zeroad.train.campaign_config import CampaignConfig
from agentenv_zeroad.train.mix import repin
from agentenv_zeroad.train.spec import load_specs
from tests.test_campaign_config import raw
from tests.test_promotion import put, result


class FakeRunner:
    def __init__(self):
        self.calls = []
        self.crash = None
        self.incomplete = False

    def __call__(self, request):
        self.calls.append(request["id"])
        root = Path(request["root"])
        version = request["parent"]["version"]
        if request["kind"] == "train":
            version += 1
            p = root / "adapters" / f"v{version}"
            p.mkdir(parents=True, exist_ok=True)
            (p / "adapter_model.safetensors").write_bytes(request["id"].encode())
            (p / "adapter_config.json").write_text("{}")
            (p / "manifest.json").write_text(json.dumps({"version": version}))
        panel = root / "panels" / request["panel"]
        for i, spec in enumerate(load_specs(Path(request["manifest"]))):
            if self.incomplete and i == 0 and request["id"] == "confirm-selected":
                continue
            game = repin(spec, version, "http://test", game_id=f"{request['panel']}-v{version}-{spec.game_id}")
            won = ("proposal" in request["id"] or request["id"] == "confirm-selected") and i < 16
            data = result(game, "won", "conquest" if won else "time_cap")
            policy_slot = next(str(n) for n, s in enumerate(game.seats, 1) if s.trainable)
            if policy_slot == "2" and won:
                data["seats"]["1"]["outcome"] = "lost"
                data["seats"]["1"]["state"] = "defeated"
                data["seats"]["2"]["outcome"] = "won"
                data["seats"]["2"]["state"] = "active"
            put(panel, data)
        (root / "orchestrator").mkdir(parents=True, exist_ok=True)
        (root / "orchestrator/final.json").write_text(json.dumps({"reason": "complete", "current": version}))
        if self.crash == request["id"]:
            self.crash = None
            raise RuntimeError("simulated interruption after subprocess completion")


def config(tmp_path):
    return CampaignConfig.from_dict({**raw(tmp_path), "max_trials": 1}, tmp_path)


def test_controller_trains_equal_arms_and_confirms_conquest_once(tmp_path):
    cfg, runner = config(tmp_path), FakeRunner()
    state = Campaign(cfg, runner=runner, accounting=lambda: 99).run(resume=False)
    assert state["status"] == "complete" and state["promoted"]
    provenance = json.loads((cfg.root / "provenance.json").read_text())
    assert provenance["fingerprint"] == cfg.fingerprint
    assert len(provenance["code"]["git_sha"]) == 40
    assert isinstance(provenance["code"]["dirty"], bool)
    assert provenance["base_model"]["id"] == state["starting"]["base_model"]
    assert provenance["runtime"]["python"]
    assert runner.calls == [
        "trial-0-parent",
        "trial-0-control",
        "trial-0-proposal",
        "confirm-starting",
        "confirm-selected",
    ]
    champion = json.loads((cfg.root / "champion.json").read_text())
    assert champion["version"] == 1 and champion["sha256"] == policy_hash(Path(champion["adapter"]))
    control = json.loads((cfg.root / "trials/0/control/request.json").read_text())
    proposed = json.loads((cfg.root / "trials/0/proposal/request.json").read_text())
    assert control["seeds"] == proposed["seeds"]
    assert control["hours"] == proposed["hours"]
    assert control["parent"] == proposed["parent"]
    assert control["recipe"]["matchmaking"] == "fixed" and proposed["recipe"]["matchmaking"] == "league"
    state2 = Campaign(cfg, runner=runner, accounting=lambda: 99).run(resume=True)
    assert state2["status"] == "complete" and len(runner.calls) == 5


@pytest.mark.parametrize(
    "phase", ["trial-0-parent", "trial-0-control", "trial-0-proposal", "confirm-starting", "confirm-selected"]
)
def test_restart_recovers_completed_subprocess_without_relaunch_or_extra_look(tmp_path, phase):
    cfg, runner = config(tmp_path), FakeRunner()
    runner.crash = phase
    with pytest.raises(RuntimeError):
        Campaign(cfg, runner=runner, accounting=lambda: 99).run(resume=False)
    state = Campaign(cfg, runner=runner, accounting=lambda: 99).run(resume=True)
    assert state["promoted"]
    assert len(runner.calls) == len(set(runner.calls)) == 5
    assert len(list((cfg.root / "decisions").glob("*.json"))) == 2


def test_incomplete_confirmation_never_publishes_a_champion(tmp_path):
    cfg, runner = config(tmp_path), FakeRunner()
    runner.incomplete = True
    state = Campaign(cfg, runner=runner, accounting=lambda: 99).run(resume=False)
    assert not state["promoted"]
    assert not (cfg.root / "champion.json").exists()
    assert "incomplete" in json.dumps(state["confirmation"]).lower()


def test_budget_and_fingerprint_conflicts_stop_before_launch(tmp_path):
    cfg, runner = config(tmp_path), FakeRunner()
    with pytest.raises(ValueError, match="budget"):
        Campaign(cfg, runner=runner, accounting=lambda: 919).run(resume=False)
    assert not runner.calls
    Campaign(cfg, runner=runner, accounting=lambda: 99).run(resume=False)
    with pytest.raises(ValueError, match="fingerprint"):
        Campaign(replace(cfg, learner_seed=42), runner=runner, accounting=lambda: 99).run(resume=True)
    assert len(runner.calls) == 5


def test_warm_start_imports_history_below_parent_and_fixed_arm_runs(tmp_path):
    import tomllib

    source = tmp_path / "old/adapters"
    for v in (2, 5, 9, 12):
        p = source / f"v{v}"
        p.mkdir(parents=True)
        (p / "adapter_model.safetensors").write_bytes(str(v).encode())
        (p / "adapter_config.json").write_text("{}")
        (p / "manifest.json").write_text(json.dumps({"version": v}))
    cfg = replace(config(tmp_path), initial_adapter=source / "v12")
    runner = FakeRunner()
    state = Campaign(cfg, runner=runner, accounting=lambda: 99).run(resume=False)
    assert state["promoted"]
    control = tomllib.loads((cfg.root / "trials/0/control/run.toml").read_text())
    proposed = tomllib.loads((cfg.root / "trials/0/proposal/run.toml").read_text())
    assert control["init_version"] == proposed["init_version"] == 12
    assert control["servers"]["keep_versions"] == [2, 5, 9]
    assert control["league"]["snapshots"] == []
    assert proposed["league"]["snapshots"] == [2, 5, 9]


def test_restart_reuses_durable_agent_proposal(tmp_path, monkeypatch):
    cfg = replace(config(tmp_path), max_trials=2)
    runner = FakeRunner()
    calls = []

    def analyst(packet, recipe, selected):
        calls.append(selected["sha256"])
        assert packet["development"]
        assert "confirmation" not in json.dumps(packet)
        return {
            "hypothesis": "More uncapped training should improve finishing attacks",
            "evidence": ["training:summary"],
            "control": "no_cap_share",
            "value": 0.3,
            "predicted_metric": "conquest_win_rate",
        }

    original = Campaign._proposal

    def crash_after_proposal(self, trial):
        proposal = original(self, trial)
        if trial["index"] == 1:
            raise RuntimeError("crash after durable proposal")
        return proposal

    monkeypatch.setattr(Campaign, "_proposal", crash_after_proposal)
    with pytest.raises(RuntimeError):
        Campaign(cfg, runner=runner, analyst=analyst, accounting=lambda: 99).run(resume=False)
    monkeypatch.setattr(Campaign, "_proposal", original)
    Campaign(cfg, runner=runner, analyst=analyst, accounting=lambda: 99).run(resume=True)
    assert len(calls) == 1


def test_exhausted_budget_on_resume_stops_before_analysis_or_more_training(tmp_path, monkeypatch):
    cfg = replace(config(tmp_path), max_trials=2)
    runner = FakeRunner()
    original = Campaign._proposal

    def interrupt(self, trial):
        if trial["index"] == 1:
            raise KeyboardInterrupt
        return original(self, trial)

    monkeypatch.setattr(Campaign, "_proposal", interrupt)
    with pytest.raises(KeyboardInterrupt):
        Campaign(cfg, runner=runner, accounting=lambda: 99).run()
    monkeypatch.setattr(Campaign, "_proposal", original)
    calls = []
    with pytest.raises(ValueError, match="budget"):
        Campaign(cfg, runner=runner, analyst=lambda *args: calls.append(args), accounting=lambda: 999).run(resume=True)
    assert calls == []
    assert len(runner.calls) == 3


@pytest.mark.anyio
async def test_external_analysis_books_one_durable_bound_before_dispatch_even_on_failure(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from agentenv_zeroad.train.campaign import reference
    from agentenv_zeroad.train.campaign_config import AnalystConfig

    cfg = replace(
        config(tmp_path), analyst=AnalystConfig(model="openai/test", base_url="http://fake", external_cap_usd=10)
    )
    owner = Campaign(cfg, accounting=lambda: 99)
    ledger = tmp_path / "spend.jsonl"
    owner.run_cfg = replace(owner.run_cfg, ledger=ledger)
    owner.state = {"selected": reference(None), "starting_total_usd": 99}
    calls = []

    class FakeAnalyst:
        def __init__(self, *args, **kwargs):
            self.model = SimpleNamespace(
                model="openai/test",
                guard=SimpleNamespace(spent_usd=0),
                request=lambda *args: ("/fake", {"max_tokens": 1024}),
            )

        async def propose(self, *args):
            rows = [json.loads(line) for line in ledger.read_text().splitlines()]
            assert len(rows) == 1 and rows[0]["usd_est"] == 0.01
            assert rows[0]["accounting"] == "request_upper_bound"
            calls.append(True)
            raise RuntimeError("response interrupted")

    monkeypatch.setattr("agentenv_zeroad.train.campaign.Analyst", FakeAnalyst)
    monkeypatch.setattr("agentenv_zeroad.train.campaign.bound", lambda *args: 0.01)
    trial = {"index": 1, "control_recipe": {"matchmaking": "fixed", "no_cap_share": 0.25}}
    with pytest.raises(RuntimeError, match="response interrupted"):
        await owner._analyze({"refs": []}, trial)
    with pytest.raises(RuntimeError, match="refusing duplicate"):
        await owner._analyze({"refs": []}, trial)
    assert calls == [True]
    assert len(ledger.read_text().splitlines()) == 1


def test_completion_keeps_the_evaluated_adapter_when_newer_files_exist(tmp_path):
    class Runner(FakeRunner):
        def __call__(self, request):
            super().__call__(request)
            if request["kind"] == "train":
                p = Path(request["root"]) / "adapters/v2"
                p.mkdir(parents=True, exist_ok=True)
                (p / "adapter_model.safetensors").write_bytes(b"unevaluated")
                (p / "adapter_config.json").write_text("{}")
                (p / "manifest.json").write_text('{"version": 2}')

    cfg = config(tmp_path)
    state = Campaign(cfg, runner=Runner(), accounting=lambda: 99).run(resume=False)
    assert state["promoted"]
    assert state["selected"]["version"] == 1


def test_process_runner_resuming_end_panel_skips_learner(tmp_path, monkeypatch):
    from agentenv_zeroad.train.campaign import ProcessRunner

    root = tmp_path / "run"
    (root / "orchestrator").mkdir(parents=True)
    (root / "orchestrator/state.json").write_text('{"training_over": true}')
    commands = []

    class Child:
        def __init__(self, args, **kwargs):
            commands.append(args)

        def wait(self):
            return 0

    monkeypatch.setattr("agentenv_zeroad.train.campaign.subprocess.Popen", Child)
    ProcessRunner(Path("/train-run.sh"))(
        {
            "root": str(root),
            "kind": "train",
            "id": "phase",
            "config": "/cfg",
            "flags": ["--strict-groups", "--whole-groups"],
        }
    )
    assert commands == [["/train-run.sh", "/cfg", "--play-only"]]


@pytest.mark.anyio
async def test_final_upload_covers_campaign_owner_and_nested_phase_artifacts(tmp_path):
    from agentenv_zeroad.train.campaign import finalize_campaign
    from agentenv_zeroad.train.sync import Syncer

    commands = []

    async def run(command):
        commands.append(command)
        return 0, ""

    cfg = config(tmp_path)
    assert await finalize_campaign(cfg, Syncer(cfg.root, "s3://test/campaign", run=run))
    patterns = [commands[0][i + 1] for i, value in enumerate(commands[0]) if value == "--include"]
    for pattern in (
        "state.json",
        "provenance.json",
        "plan/*",
        "decisions/*",
        "champion.json",
        "trials/*/*/request.json",
        "trials/*/analysis/*",
        "trials/*/*/completion.json",
        "confirmation/*",
    ):
        assert pattern in patterns
