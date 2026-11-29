"""Bounded evidence and one-factor proposals. Model output is data, never executable code."""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agentenv_zeroad.llm import StrategistModel, ToolSpec
from agentenv_zeroad.spend import SpendGuard, ledger_total
from agentenv_zeroad.train.campaign_config import CampaignConfig, atomic_json
from agentenv_zeroad.train.credit import game_reward
from agentenv_zeroad.train.execution import execution_health


@dataclass(frozen=True)
class Proposal:
    hypothesis: str
    evidence: tuple[str, ...]
    control: str
    value: str | float
    predicted_metric: str


def validate_proposal(raw: Mapping, cfg: CampaignConfig, parent_recipe: Mapping) -> Proposal:
    required = {"hypothesis", "evidence", "control", "value", "predicted_metric"}
    if set(raw) != required:
        raise ValueError("proposal must have exactly the declared fields")
    if not isinstance(raw["hypothesis"], str) or not 10 <= len(raw["hypothesis"]) <= 1000:
        raise ValueError("hypothesis must be a bounded explanation")
    evidence = raw["evidence"]
    if (
        not isinstance(evidence, list)
        or not 1 <= len(evidence) <= 8
        or any(not isinstance(ref, str) or len(ref) > 150 for ref in evidence)
    ):
        raise ValueError("proposal needs 1..8 bounded evidence references")
    control, value = raw["control"], raw["value"]
    if control == "matchmaking":
        if value not in ("fixed", "league"):
            raise ValueError("matchmaking must be fixed or league")
    elif control == "no_cap_share":
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or not 0.15 <= value <= 0.5
        ):
            raise ValueError("no_cap_share must be a finite fraction in .15.. .5")
    else:
        raise ValueError("control must be an allowlisted training factor")
    if parent_recipe.get(control) == value:
        raise ValueError("proposal must change one factor from its control")
    if raw["predicted_metric"] != "conquest_win_rate":
        raise ValueError("predicted_metric must be conquest_win_rate")
    return Proposal(raw["hypothesis"], tuple(evidence), control, value, raw["predicted_metric"])


def build_evidence(
    game_dirs: Sequence[Path],
    health_paths: Sequence[Path],
    *,
    limit: int = 8,
    development: Sequence[Mapping] = (),
    margin_scale: float = 5000,
) -> dict:
    if not 0 <= limit <= 8:
        raise ValueError("evidence excerpt limit is 0..8")
    if any("confirmation" in str(p).lower() for p in (*game_dirs, *health_paths)):
        raise ValueError("confirmation results must never enter analyst evidence")
    counts, opponents, phases = Counter(), Counter(), Counter()
    health = Counter()
    excerpts = []
    group_rewards: dict[str, list[float]] = {}
    credit = []
    for directory in game_dirs:
        for path in sorted(directory.glob("*/results.json")):
            try:
                data = json.loads(path.read_text())
            except (OSError, ValueError):
                counts["unreadable"] += 1
                continue
            if (
                data.get("status") != "finished"
                or data.get("tick_errors", 0)
                or any(seat.get("forfeited", False) for seat in (data.get("seats") or {}).values())
            ):
                counts["invalid_games"] += 1
                continue
            counts["games"] += 1
            spec = data.get("spec") or {}
            seats = spec.get("seats") or []
            slot = next((str(i) for i, s in enumerate(seats, 1) if s.get("trainable")), "1")
            seat = (data.get("seats") or {}).get(slot) or {}
            end = data.get("ended_by", "unknown")
            won = seat.get("outcome") == "won"
            label = (
                "win"
                if won and end == "conquest"
                else "loss"
                if seat.get("outcome") == "lost" and end == "conquest"
                else "unresolved"
            )
            counts[label] += 1
            if spec.get("group"):
                try:
                    group_rewards.setdefault(str(spec["group"]), []).append(game_reward(data, slot, margin_scale))
                except (ValueError, KeyError, TypeError):
                    counts["invalid_reward"] += 1
            other = next((s for s in seats if not s.get("trainable")), {})
            opponent = (
                f"petra-{other.get('difficulty')}" if other.get("kind") == "petra" else other.get("kind", "unknown")
            )
            opponents[f"{opponent}:{label}"] += 1
            for turn in seat.get("turns") or []:
                phases[str(turn.get("phase", "unknown"))[:30]] += 1
            for key, value in execution_health(data, [slot]).items():
                if isinstance(value, int):
                    health[key] += value
            if not won and len(excerpts) < limit:
                turns = seat.get("turns") or []
                excerpts.append(
                    {
                        "ref": f"training:loss:{len(excerpts)}",
                        "game_id": str(spec.get("game_id", path.parent.name))[:120],
                        "opponent": opponent,
                        "outcome": label,
                        "ended_by": end,
                        "orders": [str(t.get("orders", []))[:500] for t in turns[-3:]],
                        "last_metrics": str(seat.get("metrics") or {})[:1000],
                    }
                )
    for directory in game_dirs:
        path = directory.parent / "orchestrator/credit.json"
        if path.is_file():
            row = json.loads(path.read_text())
            credit.append(
                {
                    "root": directory.parent.name,
                    "counts": row.get("counts", {}),
                    "reward_sd": math.sqrt(max(0, row.get("sd_var", 0))),
                    "reward_samples": row.get("sd_seen", 0),
                }
            )
    recent = []
    for path in health_paths:
        if not path.is_file():
            continue
        for line in path.read_text().splitlines()[-8:]:
            try:
                row = json.loads(line)
                recent.append(
                    {
                        k: row[k]
                        for k in (
                            "version",
                            "update",
                            "rows",
                            "trained",
                            "loss",
                            "entropy",
                            "lag",
                            "throughput",
                            "seconds",
                            "seconds_per_row",
                            "inbox",
                            "update_seconds",
                        )
                        if k in row
                    }
                )
            except ValueError:
                continue
    complete = [values for values in group_rewards.values() if len(values) == 4]
    dispersions = [sum((r - sum(values) / 4) ** 2 for r in values) / 4 for values in complete]
    packet = {
        "development": list(development)[-10:],
        "credit": credit[-8:],
        "reward_dispersion": {
            "complete_groups": len(complete),
            "signal_free_groups": sum(v <= 1e-12 for v in dispersions),
            "mean_variance": sum(dispersions) / len(dispersions) if dispersions else None,
        },
        "refs": ["training:summary"] + [x["ref"] for x in excerpts],
        "counts": dict(counts),
        "opponents": dict(opponents),
        "phases": dict(phases),
        "execution": dict(health),
        "learner": recent[-8:],
        "loss_excerpts": excerpts,
    }
    if len(json.dumps(packet)) > 40000:
        raise ValueError("evidence exceeds bounded packet size")
    return packet


SYSTEM = (
    "You are an automated RTS training analyst. Use only the supplied training evidence. "
    "Call propose_experiment exactly once. Change exactly one allowed factor; predict conquest win rate. "
    "Never propose reward, source code, evaluation, spending or shell changes."
)

TOOL = ToolSpec(
    "propose_experiment",
    "Propose one bounded training change grounded in provided evidence.",
    {
        "type": "object",
        "additionalProperties": False,
        "required": ["hypothesis", "evidence", "control", "value", "predicted_metric"],
        "properties": {
            "hypothesis": {"type": "string", "maxLength": 1000},
            "evidence": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 8},
            "control": {"type": "string", "enum": ["matchmaking", "no_cap_share"]},
            "value": {
                "anyOf": [
                    {"type": "string", "enum": ["fixed", "league"]},
                    {"type": "number", "minimum": 0.15, "maximum": 0.5},
                ]
            },
            "predicted_metric": {"type": "string", "enum": ["conquest_win_rate"]},
        },
    },
)


class Analyst:
    def __init__(self, cfg: CampaignConfig, *, model: Any = None, log_dir: Path, identity: Mapping | None = None):
        self.cfg, self.log_dir, self.identity = cfg, log_dir, dict(identity or {})
        if model is not None:
            self.model = model
            return
        a = cfg.analyst
        local = a.model.startswith("local/")
        if local and not all(self.identity.get(k) for k in ("model", "source_root", "sha256", "served_path")):
            raise ValueError("local analyst requires verified source root, adapter hash and served path")
        ledger = cfg.root / "analyst-spend.jsonl"
        guard = SpendGuard(
            f"campaign:{cfg.campaign_id}:analysis",
            cap_usd=0 if local else a.external_cap_usd,
            log_path=ledger,
            spent_usd=ledger_total(ledger),
        )
        endpoint = a.base_url or self.identity.get("base_url")
        if not endpoint:
            raise ValueError("analyst endpoint is missing")
        self.model = StrategistModel(
            self.identity.get("model") if local else a.model,
            endpoint,
            os.environ.get(a.api_key_env, ""),
            guard,
            max_tokens=a.max_tokens,
            timeout_s=a.timeout_s,
            effort=None,
            extra_body={"seed": cfg.analyst_seed, "chat_template_kwargs": {"enable_thinking": False}} if local else {},
        )

    async def propose(self, evidence: Mapping, recipe: Mapping) -> Proposal:
        if len(json.dumps(evidence)) > 40000:
            raise ValueError("evidence packet too large")
        atomic_json(
            self.log_dir / "request.json",
            {"evidence": evidence, "control_recipe": recipe, "identity": self.identity, "seed": self.cfg.analyst_seed},
        )
        reply = await self.model.call(SYSTEM, json.dumps({"evidence": evidence, "control_recipe": recipe}), [TOOL])
        atomic_json(self.log_dir / "response.json", asdict(reply))
        if reply.complete is not True:
            raise ValueError(f"analyst completion is incomplete or unverifiable: {reply.completion_status}")
        if len(reply.calls) != 1 or reply.calls[0].name != TOOL.name or reply.calls[0].error:
            raise ValueError("analyst must return exactly one valid proposal tool call")
        proposal = validate_proposal(reply.calls[0].arguments, self.cfg, recipe)
        if not set(proposal.evidence) <= set(evidence.get("refs") or []):
            raise ValueError("analyst cited unknown evidence")
        atomic_json(self.log_dir / "proposal.json", asdict(proposal))
        return proposal
