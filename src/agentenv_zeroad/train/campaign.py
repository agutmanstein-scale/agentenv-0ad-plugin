"""One persisted owner for bounded, automatic control/proposal training campaigns."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import httpx

from agentenv_zeroad.pilot.games import version_model
from agentenv_zeroad.spend import bound, ledger_total
from agentenv_zeroad.train import budget
from agentenv_zeroad.train.analysis import SYSTEM, TOOL, Analyst, build_evidence, validate_proposal
from agentenv_zeroad.train.campaign_config import (
    CampaignConfig,
    atomic_json,
    digest,
    immutable,
    load_campaign,
    plan_campaign,
    render_toml,
)
from agentenv_zeroad.train.config import RunConfig, ServerConfig
from agentenv_zeroad.train.promotion import compare_panels, evaluate_panel
from agentenv_zeroad.train.results import version_of
from agentenv_zeroad.train.serving import Fleet


def policy_hash(adapter: Path) -> str:
    """Hash actual weights and adapter settings; mutable publication manifests are excluded."""
    files = [p for p in sorted(adapter.rglob("*")) if p.is_file() and p.name != "manifest.json"]
    if not any(p.name in ("adapter_model.safetensors", "adapter_model.bin") for p in files):
        raise ValueError(f"adapter has no weights: {adapter}")
    if not (adapter / "adapter_config.json").is_file():
        raise ValueError(f"adapter has no config: {adapter}")
    h = hashlib.sha256()
    for p in files:
        h.update(str(p.relative_to(adapter)).encode() + b"\0")
        with p.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


def reference(adapter: Path | None) -> dict:
    if adapter is None:
        model = os.environ.get("ZEROAD_PILOT_MODEL", "Qwen/Qwen3-8B")
        return {
            "version": 0,
            "adapter": None,
            "source_root": None,
            "kind": "base",
            "sha256": digest({"base_model": model}),
            "base_model": model,
        }
    manifest = adapter / "manifest.json"
    version = int(json.loads(manifest.read_text()).get("version", 1)) if manifest.exists() else 1
    if version < 1:
        raise ValueError("adapter version must be positive")
    return {
        "version": version,
        "adapter": str(adapter.resolve()),
        "source_root": str(adapter.parent.parent.resolve()),
        "kind": "adapter",
        "sha256": policy_hash(adapter),
    }


def verify_reference(ref: Mapping) -> None:
    if ref["adapter"] and policy_hash(Path(ref["adapter"])) != ref["sha256"]:
        raise ValueError("policy fingerprint changed")
    if not ref["adapter"] and reference(None)["sha256"] != ref["sha256"]:
        raise ValueError("base model identity changed")


def import_policy(ref: Mapping, target: Path) -> list[int]:
    """Copy immutable history below the parent ID, keeping parent the newest initial version."""
    verify_reference(ref)
    if not ref["adapter"]:
        return []
    source, parent_version = Path(ref["adapter"]), int(ref["version"])
    older = []
    for p in source.parent.glob("v*"):
        if p.is_dir() and p.name[1:].isdigit() and int(p.name[1:]) < parent_version:
            try:
                policy_hash(p)
            except ValueError:
                continue
            older.append(p)
    older = sorted(older, key=lambda p: int(p.name[1:]))[-3:]
    for p in [*older, source]:
        v = parent_version if p == source else int(p.name[1:])
        dest = target / "adapters" / f"v{v}"
        if dest.exists():
            if policy_hash(dest) != policy_hash(p):
                raise ValueError("imported adapter fingerprint conflict")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_name(f".{dest.name}-import")
        if temp.exists():
            shutil.rmtree(temp)
        shutil.copytree(p, temp)
        atomic_json(temp / "manifest.json", {"version": v, "source": str(p), "sha256": policy_hash(p)})
        temp.replace(dest)
    return [int(p.name[1:]) for p in older]


class ProcessRunner:
    """Direct child of the campaign unit, with the existing train-run cleanup and ledger."""

    def __init__(self, script: Path):
        self.script = script

    def __call__(self, request: dict) -> None:
        log = Path(request["root"]) / "process.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        flags = request["flags"]
        state = Path(request["root"]) / "orchestrator/state.json"
        if request["kind"] == "train" and state.exists() and json.loads(state.read_text()).get("training_over"):
            flags = ["--play-only"]
        with log.open("a") as output:
            child = subprocess.Popen(
                [str(self.script), request["config"], *flags], stdout=output, stderr=subprocess.STDOUT
            )
            try:
                rc = child.wait()
            except BaseException:
                child.terminate()
                child.wait(timeout=1800)
                raise
        if rc:
            raise RuntimeError(f"phase {request['id']} exited {rc}; inspect {log}")


class Campaign:
    def __init__(
        self,
        cfg: CampaignConfig,
        *,
        runner: Callable[[dict], Any] | None = None,
        analyst: Callable[..., Any] | None = None,
        accounting: Callable[[], float] | None = None,
        now: Callable[[], float] = time.time,
    ):
        self.cfg, self.now, self.analyst = cfg, now, analyst
        self.runner = runner or ProcessRunner(
            Path(os.environ.get("ZEROAD_LIVE_HOME", "/opt/zeroad-live")) / "box/train-run.sh"
        )
        self.clock = budget.RunClock(cfg.root / "clock.json", now())
        run = RunConfig.from_dict(cfg.template())
        self.run_cfg = run
        self.accounting = accounting or (
            lambda: (
                budget.spend(
                    self.clock,
                    now(),
                    cfg.rate,
                    run.ledger_path,
                    budget.BoxTime(run.boxtime_path) if run.boxtime_path else None,
                ).total
            )
        )
        self.state: dict = {}

    def save(self):
        self.clock.save(self.now())
        self.state["updated_at"] = self.now()
        self.state["current_total_usd"] = self.accounting()
        self.state["incremental_usd"] = max(0, self.state["current_total_usd"] - self.state["starting_total_usd"])
        atomic_json(self.cfg.root / "state.json", self.state)

    def reserve(self, hours: float) -> None:
        self.state["analyst_usd"] = ledger_total(
            self.run_cfg.ledger_path, prefix=f"campaign:{self.cfg.campaign_id}:analysis:"
        )
        remaining_model = max(0, self.cfg.analyst.external_cap_usd - self.state.get("analyst_usd", 0))
        if self.accounting() + hours * self.cfg.rate + remaining_model > self.cfg.budget_usd:
            raise ValueError("budget cannot reserve remaining phases plus confirmation/completion")
        elapsed = (self.now() - self.state["started_at"]) / 3600
        if elapsed + hours > self.cfg.max_hours:
            raise ValueError("deadline cannot reserve remaining phases plus confirmation/completion")
        self.state["reserved_hours"] = hours
        self.save()

    def run(self, *, resume: bool = False) -> dict:
        self.cfg.root.mkdir(parents=True, exist_ok=True)
        with (self.cfg.root / ".campaign.lock").open("a") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as e:
                raise ValueError("another owner is already running this campaign") from e
            return self._run_locked(resume=resume)

    def _run_locked(self, *, resume: bool = False) -> dict:
        cfg = self.cfg
        path = cfg.root / "state.json"
        if path.exists():
            if not resume:
                raise ValueError("campaign exists; use resume")
            self.state = json.loads(path.read_text())
            if self.state["fingerprint"] != cfg.fingerprint:
                raise ValueError("campaign fingerprint conflicts with persisted plan")
            if json.loads((cfg.root / "provenance.json").read_text())["fingerprint"] != cfg.fingerprint:
                raise ValueError("campaign provenance conflicts with persisted plan")
            verify_reference(self.state["starting"])
            # Verify immutable manifests even on a completed resume.
            plan_campaign(cfg, self.state["starting_total_usd"], cfg.root / "plan")
            if self.state["status"] == "complete":
                return self.state
        else:
            if resume:
                raise ValueError("campaign state is missing; use run")
            starting_total = self.accounting()
            plan_campaign(cfg, starting_total, cfg.root / "plan")
            initial = reference(cfg.initial_adapter)
            provenance_path = cfg.root / "provenance.json"
            if provenance_path.exists():
                if json.loads(provenance_path.read_text())["fingerprint"] != cfg.fingerprint:
                    raise ValueError("campaign provenance conflicts with persisted plan")
            else:
                immutable(provenance_path, json.dumps(cfg.provenance(), indent=2, sort_keys=True) + "\n")
            self.state = {
                "schema": 1,
                "fingerprint": cfg.fingerprint,
                "started_at": self.now(),
                "starting_total_usd": starting_total,
                "starting": initial,
                "selected": initial,
                "recipe": {"matchmaking": "fixed", "no_cap_share": float(self.run_cfg.games.no_cap_share)},
                "trials": [],
                "completed": {},
                "status": "running",
                "promoted": False,
            }
            self.save()
        self.state["status"] = "running"
        try:
            self._trials()
            self._confirm()
            self.state["status"] = "complete"
            self.save()
            return self.state
        except BaseException as e:
            self.state["status"] = "interrupted" if isinstance(e, KeyboardInterrupt) else "failed"
            self.state["error"] = f"{type(e).__name__}: {e}"
            self.save()
            raise

    def _proposal(self, trial: dict) -> dict:
        folder = self.cfg.root / "trials" / str(trial["index"]) / "analysis"
        selection = folder / "selection.json"
        if selection.exists():
            cached = json.loads(selection.read_text())
            if cached["parent_hash"] != trial["parent"]["sha256"] or cached["recipe"] != trial["control_recipe"]:
                raise ValueError("analyst proposal fingerprint conflict")
            return cached["proposal"]

        def deliver(proposal):
            atomic_json(
                selection,
                {"parent_hash": trial["parent"]["sha256"], "recipe": trial["control_recipe"], "proposal": proposal},
            )
            return proposal

        if trial["index"] == 0:
            return deliver(
                {
                    "hypothesis": "Bounded challenge and reward dispersion matchmaking improves conquest wins",
                    "evidence": ["predeclared:first-trial"],
                    "control": "matchmaking",
                    "value": "league",
                    "predicted_metric": "conquest_win_rate",
                    "source": "predeclared",
                }
            )
        dirs = [
            self.cfg.root / "trials" / str(t["index"]) / name / "games"
            for t in self.state["trials"]
            if t.get("done")
            for name in ("control", "proposal")
        ]
        health = [p.parent / "health.jsonl" for p in dirs]
        development = [development_summary(t) for t in self.state["trials"] if t.get("done")]
        packet = build_evidence(
            dirs, health, development=development, margin_scale=float(self.run_cfg.credit.get("margin_scale", 5000))
        )
        durable = folder / "proposal.json"
        if durable.exists():
            from dataclasses import asdict

            proposal = validate_proposal(json.loads(durable.read_text()), self.cfg, trial["control_recipe"])
            if not set(proposal.evidence) <= set(packet["refs"]):
                raise ValueError("recovered analyst cited unknown evidence")
            return deliver({**asdict(proposal), "source": "agent"})
        if (folder / "attempt.json").exists():
            error = "prior analyst attempt has no valid durable proposal; refusing a duplicate call"
            if self.cfg.analyst.invalid_policy == "stop":
                raise RuntimeError(error)
            return deliver({"source": "invalid-control-fallback", "error": error, "control": None, "value": None})
        atomic_json(
            folder / "attempt.json",
            {"parent": trial["parent"], "recipe": trial["control_recipe"], "evidence_hash": digest(packet)},
        )
        try:
            if self.analyst:
                response = self.analyst(packet, trial["control_recipe"], self.state["selected"])
                if asyncio.iscoroutine(response):
                    response = asyncio.run(response)
                proposal = validate_proposal(response, self.cfg, trial["control_recipe"])
                if not set(proposal.evidence) <= set(packet["refs"]):
                    raise ValueError("unknown evidence reference")
                from dataclasses import asdict

                return deliver({**asdict(proposal), "source": "agent"})
            return deliver(asyncio.run(self._analyze(packet, trial)))
        except (ValueError, RuntimeError, httpx.HTTPError) as e:
            atomic_json(self.cfg.root / "trials" / str(trial["index"]) / "analysis/error.json", {"error": str(e)})
            if self.cfg.analyst.invalid_policy == "stop":
                raise
            return deliver({"source": "invalid-control-fallback", "error": str(e), "control": None, "value": None})

    async def _analyze(self, packet: dict, trial: dict) -> dict:
        from dataclasses import asdict

        ref = self.state["selected"]
        verify_reference(ref)
        identity = None
        if self.cfg.analyst.model.startswith("local/"):
            # Reconcile against the selected policy's original root before switching to another arm.
            source_root = Path(ref["source_root"]) if ref["source_root"] else self.cfg.root / "base-analysis"
            adapter_dir = str(Path("/train") / source_root.relative_to(Path(self.run_cfg.train_root)) / "adapters")
            server = ServerConfig(
                urls=self.run_cfg.servers.urls, api_key_env=self.run_cfg.servers.api_key_env, adapter_dir=adapter_dir
            )
            async with httpx.AsyncClient() as http:
                fleet = Fleet(server, os.environ.get(server.api_key_env, ""), http)
                await fleet.check(self.now())
                await fleet.reconcile({ref["version"]} - {0})
                await fleet.check(self.now())
                if not fleet.serving(ref["version"]):
                    raise ValueError("selected analyst adapter is unavailable or served from another root")
                # Fleet accepts absent root metadata for historical servers; analysis requires exact roots.
                url = fleet.serving(ref["version"])[0].url
                models = (
                    await http.get(
                        url + "/v1/models",
                        headers={"Authorization": "Bearer " + os.environ.get(server.api_key_env, "")},
                    )
                ).json()
                entry = next((x for x in models.get("data", []) if x.get("id") == version_model(ref["version"])), None)
                if entry is None or (ref["version"] and entry.get("root") != fleet.adapter_path(ref["version"])):
                    raise ValueError("analyst model root identity cannot be verified")
            identity = {
                "model": version_model(ref["version"]),
                "source_root": str(source_root),
                "sha256": ref["sha256"],
                "served_path": fleet.adapter_path(ref["version"]) if ref["version"] else "base",
                "base_url": url,
            }
        analyst = Analyst(
            self.cfg, log_dir=self.cfg.root / "trials" / str(trial["index"]) / "analysis", identity=identity
        )
        ledger = self.run_cfg.ledger_path
        prefix = f"campaign:{self.cfg.campaign_id}:analysis:"
        what = prefix + str(trial["index"])
        # Book the conservative request bound before dispatch. One durable shared-ledger
        # receipt covers successful, failed and interrupted requests; usage is kept separately.
        _, body = analyst.model.request(
            SYSTEM, json.dumps({"evidence": packet, "control_recipe": trial["control_recipe"]}), [TOOL]
        )
        most = bound(analyst.model.model, body, self.cfg.analyst.max_tokens)
        prior = ledger_total(ledger, prefix=prefix)
        if prior + most > self.cfg.analyst.external_cap_usd:
            raise ValueError("analyst request exceeds its remaining external cap")
        if ledger.exists() and any(
            json.loads(line).get("what") == what for line in ledger.read_text().splitlines() if line.strip()
        ):
            raise RuntimeError("prior analyst charge has no recovered proposal; refusing duplicate request")
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with ledger.open("a") as stream:
            stream.write(
                json.dumps(
                    {"what": what, "usd_est": most, "accounting": "request_upper_bound", "request_hash": digest(body)}
                )
                + "\n"
            )
            stream.flush()
            os.fsync(stream.fileno())
        analyst.model.guard.spent_usd = prior
        self.state["analyst_usd"] = prior + most
        self.save()
        try:
            proposal = await analyst.propose(packet, trial["control_recipe"])
            return {**asdict(proposal), "source": "agent"}
        finally:
            self.state["analyst_usd"] = ledger_total(ledger, prefix=prefix)
            self.save()

    def _trials(self):
        for i in range(self.cfg.max_trials):
            if i < len(self.state["trials"]) and self.state["trials"][i].get("done"):
                continue
            if i == len(self.state["trials"]):
                self.reserve(2 * self.cfg.train_hours + 3 * self.cfg.evaluation_hours + self.cfg.final_reserve_hours)
                trial = {"index": i, "parent": self.state["selected"], "control_recipe": dict(self.state["recipe"])}
                self.state["trials"].append(trial)
                self.save()
            trial = self.state["trials"][i]
            if "proposal" not in trial:
                self.reserve(
                    sum(
                        self.cfg.evaluation_hours + (self.cfg.train_hours if name != "parent" else 0)
                        for name in ("parent", "control", "proposal")
                        if f"trial-{i}-{name}" not in self.state["completed"]
                    )
                    + self.cfg.final_reserve_hours
                )
                trial["proposal"] = self._proposal(trial)
                trial["proposal_recipe"] = dict(trial["control_recipe"])
                if trial["proposal"]["control"]:
                    trial["proposal_recipe"][trial["proposal"]["control"]] = trial["proposal"]["value"]
                self.save()
            paths = {name: self.cfg.root / "trials" / str(i) / name for name in ("parent", "control", "proposal")}
            requests = [
                self._request(
                    f"trial-{i}-parent",
                    paths["parent"],
                    "eval",
                    trial["parent"],
                    trial["control_recipe"],
                    "development",
                    i,
                ),
                self._request(
                    f"trial-{i}-control",
                    paths["control"],
                    "train",
                    trial["parent"],
                    trial["control_recipe"],
                    "development",
                    i,
                ),
                self._request(
                    f"trial-{i}-proposal",
                    paths["proposal"],
                    "train",
                    trial["parent"],
                    trial["proposal_recipe"],
                    "development",
                    i,
                ),
            ]
            for j, request in enumerate(requests):
                self.reserve(
                    sum(r["hours"] for r in requests[j:] if r["id"] not in self.state["completed"])
                    + self.cfg.final_reserve_hours
                )
                self._execute(request)
            decision_path = self.cfg.root / "decisions" / f"trial-{i}.json"
            if decision_path.exists():
                decision = json.loads(decision_path.read_text())
            else:
                scores = {
                    name: self._compare(
                        "development", paths["parent"], paths[name], self.cfg.alpha / (2 * self.cfg.max_trials)
                    )
                    for name in ("control", "proposal")
                }
                eligible = [name for name in scores if scores[name]["passed"]]
                winner = max(eligible, key=lambda name: scores[name]["win_gain"]) if eligible else None
                control, proposed = scores["control"]["candidate"], scores["proposal"]["candidate"]
                n = control["expected"]
                arm_effect = {
                    "descriptive": True,
                    "expected_games": n,
                    "proposal_win_gain": (proposed["counts"]["wins"] - control["counts"]["wins"]) / n,
                    "proposal_loss_change": (proposed["counts"]["losses"] - control["counts"]["losses"]) / n,
                    "both_complete": control["complete"] and proposed["complete"],
                }
                decision = {
                    "scores": scores,
                    "selected_arm": winner,
                    "parent": trial["parent"],
                    "arm_effect": arm_effect,
                }
                atomic_json(decision_path, decision)
            winner = decision["selected_arm"]
            if winner:
                self.state["selected"] = self.state["completed"][f"trial-{i}-{winner}"]["policy"]
                self.state["recipe"] = trial[f"{winner}_recipe"]
            trial.update(done=True, decision=decision, evidence_root=str(paths[winner or "proposal"]))
            self.save()

    def _confirm(self):
        if self.state["selected"]["sha256"] == self.state["starting"]["sha256"]:
            self.state["confirmation"] = {"passed": False, "reasons": ["no development candidate qualified"]}
            return
        requests = [
            self._request(
                "confirm-starting",
                self.cfg.root / "confirmation/starting",
                "eval",
                self.state["starting"],
                self.state["recipe"],
                "confirmation",
            ),
            self._request(
                "confirm-selected",
                self.cfg.root / "confirmation/selected",
                "eval",
                self.state["selected"],
                self.state["recipe"],
                "confirmation",
            ),
        ]
        for j, request in enumerate(requests):
            self.reserve(
                sum(r["hours"] for r in requests[j:] if r["id"] not in self.state["completed"])
                + self.cfg.completion_hours
            )
            self._execute(request)
        decision_path = self.cfg.root / "decisions/confirmation.json"
        if decision_path.exists():
            decision = json.loads(decision_path.read_text())
        else:
            decision = self._compare(
                "confirmation", Path(requests[0]["root"]), Path(requests[1]["root"]), self.cfg.alpha
            )
            atomic_json(decision_path, decision)
        self.state["confirmation"] = decision
        if decision["passed"]:
            champion = {
                **self.state["selected"],
                "lineage": self.state["starting"],
                "campaign": self.cfg.campaign_id,
                "fingerprint": self.cfg.fingerprint,
                "manifest_hash": self.state["completed"]["confirm-selected"]["panel"]["manifest_hash"],
                "win_gain": decision["win_gain"],
                "p_value": decision["p_value"],
            }
            verify_reference(champion)
            atomic_json(self.cfg.root / "champion.json", champion)
            self.state["promoted"] = True

    def _compare(self, panel: str, parent: Path, candidate: Path, alpha: float) -> dict:
        return compare_panels(
            self.cfg.root / "plan" / f"{panel}.jsonl",
            parent / "panels" / panel,
            candidate / "panels" / panel,
            alpha=alpha,
            min_win_gain=self.cfg.min_win_gain,
            max_loss_regression=self.cfg.max_loss_regression,
            max_rejected_share=self.cfg.max_rejected_share,
            max_failed_call_share=self.cfg.max_failed_call_share,
        )

    def _request(
        self, phase: str, root: Path, kind: str, parent: dict, recipe: dict, panel: str, index: int = 0
    ) -> dict:
        hours = self.cfg.evaluation_hours + (self.cfg.train_hours if kind == "train" else 0)
        seeds = {
            "game": self.cfg.game_seed + index,
            "learner": self.cfg.learner_seed + index,
            "analyst": self.cfg.analyst_seed + index,
        }
        request = {
            "id": phase,
            "kind": kind,
            "root": str(root),
            "config": str(root / "run.toml"),
            "parent": parent,
            "recipe": recipe,
            "panel": panel,
            "manifest": str(self.cfg.root / "plan" / f"{panel}.jsonl"),
            "hours": hours,
            "seeds": seeds,
        }
        request["fingerprint"] = digest(request)
        return request

    def _execute(self, request: dict):
        root = Path(request["root"])
        verify_reference(request["parent"])
        prior = self.state["completed"].get(request["id"])
        if prior:
            if prior["fingerprint"] != request["fingerprint"]:
                raise ValueError("phase fingerprint changed")
            verify_reference(prior["policy"])
            return prior
        history = import_policy(request["parent"], root)
        raw = self.cfg.template()
        raw.update(
            run_id=request["id"],
            root=str(root),
            init_version=request["parent"]["version"],
            budget_usd=self.cfg.budget_usd,
            shutdown=False,
            seed=request["seeds"]["game"],
            learner_seed=request["seeds"]["learner"],
            duration_hours=request["hours"],
            panels_only=request["kind"] == "eval",
            stop_when_done=True,
        )
        raw["train_hours"] = self.cfg.train_hours if request["kind"] == "train" else None
        raw["games"].update(no_cap_share=request["recipe"]["no_cap_share"], seed_group=4)
        raw["credit"].update(strict_groups=True)
        raw["servers"]["keep_versions"] = history
        raw["servers"]["adapter_dir"] = (
            str(Path("/train") / root.relative_to(Path(raw.get("train_root", self.run_cfg.train_root))) / "adapters")
            if root.is_relative_to(Path(raw.get("train_root", self.run_cfg.train_root)))
            else "/train/" + root.name + "/adapters"
        )
        league_enabled = request["kind"] == "train" and request["recipe"]["matchmaking"] == "league"
        raw["league"] = {
            "enabled": league_enabled,
            "snapshots": history if league_enabled else [],
            "max_rejected_share": self.cfg.max_rejected_share,
            "max_failed_call_share": self.cfg.max_failed_call_share,
            "max_engine_rejected_share": self.cfg.max_rejected_share,
        }
        raw["panels"] = [
            {
                "name": request["panel"],
                "kind": "specs",
                "at_hours": self.cfg.train_hours if request["kind"] == "train" else 0,
                "specs": request["manifest"],
            }
        ]
        if raw.get("s3", {}).get("uri"):
            raw["s3"]["uri"] = self.run_cfg.s3_uri.rstrip("/") + f"/campaigns/{self.cfg.campaign_id}/{request['id']}"
        RunConfig.from_dict(raw)
        immutable(root / "run.toml", render_toml(raw))
        flags = (
            ["--play-only"]
            if request["kind"] == "eval"
            else [
                "--strict-groups",
                "--whole-groups",
                "--decisions-per-update",
                str(raw["credit"].get("decisions_per_update", 512)),
            ]
        )
        if request["kind"] == "train" and request["parent"]["adapter"]:
            flags += [
                "--init",
                str(root / "adapters" / f"v{request['parent']['version']}"),
                "--start-version",
                str(request["parent"]["version"]),
            ]
        full = {**request, "flags": flags}
        immutable(root / "request.json", json.dumps(full, indent=2, sort_keys=True) + "\n")
        self.state["active_phase"] = request["id"]
        self.save()
        marker = root / "completion.json"
        if marker.exists():
            completed = json.loads(marker.read_text())
            if completed["fingerprint"] != request["fingerprint"]:
                raise ValueError("completion fingerprint changed")
        else:
            final = root / "orchestrator/final.json"
            # Recover a child that finished before the owner saved its marker.
            if not final.exists() or json.loads(final.read_text()).get("reason") != "complete":
                self.runner(full)
            if not final.exists() or json.loads(final.read_text()).get("reason") != "complete":
                raise RuntimeError(f"phase {request['id']} did not complete")
            panel = evaluate_panel(Path(request["manifest"]), root / "panels" / request["panel"])
            measured = {version_of(game["policy_model"]) for game in panel["games"].values()}
            if len(measured) > 1 or None in measured:
                raise RuntimeError("panel measured multiple or unknown policies")
            if measured:
                version = measured.pop()
            else:
                version = int(json.loads(final.read_text()).get("current", request["parent"]["version"]))
            if request["kind"] == "train" and version <= request["parent"]["version"]:
                raise RuntimeError("training arm evaluated no new adapter")
            ref = reference(root / "adapters" / f"v{version}") if version else reference(None)
            completed = {"fingerprint": request["fingerprint"], "policy": ref, "panel": panel}
            atomic_json(marker, completed)
        self.state["completed"][request["id"]] = completed
        self.state["active_phase"] = None
        self.save()
        return completed


def development_summary(trial: Mapping) -> dict:
    decision = trial["decision"]
    summary = {
        "trial": trial["index"],
        "selected_arm": decision["selected_arm"],
        "arm_effect": decision.get("arm_effect"),
        "recipes": {"control": trial["control_recipe"], "proposal": trial["proposal_recipe"]},
        "arms": {},
    }
    for name, score in decision["scores"].items():
        panel = score["candidate"]
        summary["arms"][name] = {
            key: score[key] for key in ("passed", "reasons", "win_gain", "loss_regression", "p_value")
        }
        summary["arms"][name]["panel"] = {
            key: panel[key]
            for key in (
                "complete",
                "expected",
                "completed",
                "counts",
                "health",
                "resolution_rate",
                "lead_conversion",
                "opponents",
            )
        }
    return summary


CAMPAIGN_UPLOADS = (
    "state.json",
    "provenance.json",
    "clock.json",
    "champion.json",
    "plan/*",
    "decisions/*",
    "analyst-spend.jsonl",
    "trials/*/analysis/*",
    "trials/*/*/run.toml",
    "trials/*/*/request.json",
    "trials/*/*/completion.json",
    "trials/*/*/orchestrator/*",
    "trials/*/*/health.jsonl",
    "trials/*/*/games/*",
    "trials/*/*/panels/*",
    "trials/*/*/inbox/*",
    "trials/*/*/control/*",
    "trials/*/*/adapters/*",
    "trials/*/*/checkpoints/*",
    "confirmation/*",
)


async def finalize_campaign(cfg: CampaignConfig, syncer: Any) -> bool:
    # Shared accounting is copied for off-box recovery, never reset or replaced.
    run = RunConfig.from_dict(cfg.template())
    for path in (run.ledger_path, run.boxtime_path):
        if path and path.exists():
            shutil.copy2(path, cfg.root / ("box-" + path.name))
    for _ in range(3):
        if await syncer.sync(extra=(*CAMPAIGN_UPLOADS, "box-*")):
            return True
    return False


def remaining_hours(cfg: CampaignConfig, state: Mapping) -> float:
    if state.get("status") == "complete":
        return cfg.completion_hours
    done = state.get("completed", {})
    hours = cfg.completion_hours
    for i in range(cfg.max_trials):
        for name in ("parent", "control", "proposal"):
            if f"trial-{i}-{name}" not in done:
                hours += cfg.evaluation_hours + (cfg.train_hours if name != "parent" else 0)
    for name in ("starting", "selected"):
        if f"confirm-{name}" not in done:
            hours += cfg.evaluation_hours
    return hours


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "plan", "run", "resume", "status", "finalize"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--starting-spend", type=float, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--box-env", action="store_true")
    parser.add_argument("--resume-estimate", action="store_true")
    parser.add_argument("--no-power-off", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_campaign(args.config)
    if args.command == "finalize":
        from agentenv_zeroad.train.poweroff import power_off
        from agentenv_zeroad.train.sync import Syncer

        uri = RunConfig.from_dict(cfg.template()).s3_uri
        uploaded = asyncio.run(
            finalize_campaign(
                cfg, Syncer(cfg.root, uri.rstrip("/") + f"/campaigns/{cfg.campaign_id}/owner" if uri else None)
            )
        )
        if uploaded and cfg.shutdown and not args.no_power_off:
            power_off()
        return 0 if uploaded else 1
    if args.command == "check" and args.box_env:
        owner = Campaign(cfg)
        state_path = cfg.root / "state.json"
        if args.resume_estimate:
            state = json.loads(state_path.read_text())
            if state["fingerprint"] != cfg.fingerprint:
                raise ValueError("campaign fingerprint conflicts")
            hours = remaining_hours(cfg, state)
        else:
            if state_path.exists():
                raise ValueError("campaign exists; explicitly resume it")
            state = {"started_at": owner.now(), "analyst_usd": 0}
            hours = cfg.required_hours
        model = max(0, cfg.analyst.external_cap_usd - state.get("analyst_usd", 0))
        if owner.accounting() + hours * cfg.rate + model > cfg.budget_usd:
            raise ValueError("budget cannot reserve remaining campaign")
        if (owner.now() - state["started_at"]) / 3600 + hours > cfg.max_hours:
            raise ValueError("campaign deadline cannot reserve remaining work")
        for key, value in {
            "CAMPAIGN_BUDGET": f"{cfg.budget_usd:g}",
            "CAMPAIGN_RATE": cfg.rate,
            "CAMPAIGN_REMAINING_HOURS": hours,
            "CAMPAIGN_ANALYST_RESERVE": model,
            "CAMPAIGN_URLS": " ".join(owner.run_cfg.servers.urls),
        }.items():
            print(f"{key}={shlex.quote(str(value))}")
        return 0
    if args.command in ("check", "plan"):
        output = args.output or cfg.root / "plan"
        print(json.dumps(plan_campaign(cfg, args.starting_spend, output if args.command == "plan" else None), indent=2))
    elif args.command == "status":
        print((cfg.root / "state.json").read_text())
    else:
        print(json.dumps(Campaign(cfg).run(resume=args.command == "resume"), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
