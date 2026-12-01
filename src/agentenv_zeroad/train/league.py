"""Deterministic matchmaking from a bounded window of valid training outcomes.

The factory owns randomness and bag boundaries. This module owns observations and
continuous shares; recording a game never changes the bag already being played.
"""

from __future__ import annotations

import json
import logging
import math
import statistics
from collections import Counter, defaultdict, deque
from collections.abc import Mapping
from typing import Any

from agentenv_zeroad.train import results as rs
from agentenv_zeroad.train.config import OPPONENT_BAG_SIZE, RunConfig, snapshot_version

log = logging.getLogger(__name__)
OUTCOMES = {"won": "lost", "lost": "won", "drawn": "drawn"}


def _frozen(name: str) -> bool:
    return name == "base" or snapshot_version(name) is not None


def _allocate(
    scores: Mapping[str, float], lower: Mapping[str, float], upper: Mapping[str, float], total: float
) -> dict[str, float]:
    """Proportional water filling with explicit floors and ceilings."""
    if not scores:
        return {}
    if sum(lower.values()) > total + 1e-9 or sum(upper.values()) < total - 1e-9:
        raise ValueError("league allocation bounds cannot fit the bag")
    low, high = 0.0, 1.0

    def at(scale: float) -> dict[str, float]:
        return {k: min(upper[k], max(lower[k], scale * max(scores[k], 1e-12))) for k in scores}

    while sum(at(high).values()) < total - 1e-12:
        high *= 2
    for _ in range(80):
        midpoint = (low + high) / 2
        if sum(at(midpoint).values()) < total:
            low = midpoint
        else:
            high = midpoint
    allocation = at((low + high) / 2)
    remaining = total - sum(allocation.values())
    for k in allocation:
        change = min(upper[k] - allocation[k], max(lower[k] - allocation[k], remaining))
        allocation[k] += change
        remaining -= change
    return allocation


def _start_identity(spec: Mapping[str, Any]) -> str:
    """Same-start evidence includes the frozen opponent but allows a newer learner or host."""
    seats = []
    for original in spec["seats"]:
        seat = {k: v for k, v in original.items() if k not in ("base_url", "api_key_env")}
        if seat.get("trainable"):
            seat.pop("model", None)
        seats.append(seat)
    start = {k: v for k, v in spec.items() if k not in ("game_id", "group", "seats")}
    return json.dumps({**start, "seats": seats}, sort_keys=True, allow_nan=False)


class OpponentLeague:
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self.settings = cfg.league
        self.snapshots = list(self.settings.snapshots)
        self.observations: deque[dict[str, Any]] = deque(maxlen=self.settings.window_games)
        self.weights = cfg.mix.shares()
        self.updates = 0
        self.caps_relaxed = False
        if self.settings.enabled and cfg.init_version > 0 and self.settings.max_snapshots:
            self.select_snapshot(cfg.init_version)

    def select_snapshot(self, version: int) -> None:
        """Select an immutable version; an existing selection is idempotent, never renamed."""
        if type(version) is not int or version <= 0:
            raise ValueError("league snapshot version must be a positive integer")
        if not self.settings.enabled or not self.settings.max_snapshots:
            raise ValueError("league snapshots are disabled")
        if version not in self.snapshots:
            self.snapshots.append(version)
            self.snapshots = self.snapshots[-self.settings.max_snapshots :]

    def pool(self) -> list[str]:
        return [name for name in self.cfg.mix.shares() if snapshot_version(name) is None] + [
            f"snapshot-{version}" for version in self.snapshots
        ]

    def observe(self, results: Mapping[str, Any]) -> None:
        """Record one validated completed training game, ignoring delivery replays in the window."""
        if not self.settings.enabled or results.get("status") != "finished":
            return
        if results.get("voided") or results.get("valid") is False or results.get("phase", "train") != "train":
            return
        if results.get("ended_by") not in ("conquest", *rs.CAP_ENDS):
            return
        try:
            observation = self._observation(results)
        except (ValueError, KeyError, TypeError, OverflowError):
            return
        if observation and not any(row["game_id"] == observation["game_id"] for row in self.observations):
            self.observations.append(observation)

    def _observation(self, results: Mapping[str, Any]) -> dict[str, Any] | None:
        from agentenv_zeroad.train.credit import game_reward

        spec = results.get("spec") or {}
        game_id = str(spec.get("game_id", ""))
        if not game_id.startswith(f"{self.cfg.game_prefix}-g"):
            return None
        slots = rs.learner_slots(results)
        if len(slots) != 1 or len(results["seats"]) != 2:
            return None
        slot = slots[0]
        opponent = rs.other_slot(results, slot)
        outcome = results["seats"][slot].get("outcome")
        if outcome not in OUTCOMES or results["seats"][opponent].get("outcome") != OUTCOMES[outcome]:
            return None
        if self._held_out(spec):
            return None
        kind = rs.player_id(results, opponent)
        if kind.startswith("v") and kind[1:].isdigit():
            kind = "base" if kind == "v0" else f"snapshot-{int(kind[1:])}"
        if kind not in self.pool() and snapshot_version(kind) is None:
            return None
        version = rs.policy_version(results, slot)
        if version is None:
            return None
        reward = game_reward(
            results, slot, self.cfg.credit.get("margin_scale", 2000.0), self.cfg.credit.get("cap_weight", 1.0)
        )
        if not math.isfinite(reward):
            return None
        return {
            "game_id": game_id,
            "opponent": kind,
            "policy_version": version,
            "outcome": outcome,
            "ended_by": results["ended_by"],
            "reward": reward,
            "group": spec.get("group") or game_id,
            "start": _start_identity(spec),
        }

    def _held_out(self, spec: Mapping[str, Any]) -> bool:
        held = self.cfg.held_out
        if spec.get("map") in held.maps:
            return True
        if any(spec.get(key) is not None and held.is_held_seed(spec[key]) for key in ("seed", "ai_seed")):
            return True
        civs = frozenset(seat.get("civ") for seat in spec.get("seats", ()))
        return civs in {frozenset(pair) for pair in held.civ_pairs}

    def _metrics(self, name: str) -> dict[str, Any]:
        rows = [row for row in self.observations if row["opponent"] == name]
        counts = Counter((row["ended_by"] == "conquest", row["outcome"]) for row in rows)
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            groups[row["group"]].append(row)
        complete = [
            group
            for group in groups.values()
            if self.cfg.games.seed_group > 1
            and len(group) == self.cfg.games.seed_group
            and len({row["start"] for row in group}) == 1
        ]
        variance = (
            statistics.fmean(statistics.pvariance(row["reward"] for row in group) for group in complete)
            if complete
            else None
        )
        dispersion = math.sqrt(variance) if variance is not None else None
        wins = sum(row["outcome"] == "won" for row in rows)
        losses = sum(row["outcome"] == "lost" for row in rows)
        p = (wins + 0.5 * (len(rows) - wins - losses) + self.settings.smoothing) / (
            len(rows) + 2 * self.settings.smoothing
        )
        known = len(rows) >= self.settings.minimum_games and bool(complete)
        return {
            "games": len(rows),
            "conquest_wins": counts[True, "won"],
            "conquest_losses": counts[True, "lost"],
            "conquest_draws": counts[True, "drawn"],
            "cap_wins": counts[False, "won"],
            "cap_losses": counts[False, "lost"],
            "cap_draws": counts[False, "drawn"],
            "win_rate": p,
            "complete_groups": len(complete),
            "reward_dispersion": dispersion,
            "known": known,
            "signal_free": known and (dispersion <= 1e-12 or losses == len(rows)),
        }

    def update(self) -> dict[str, float]:
        """Choose new shares once, immediately before the factory shuffles its next bag."""
        pool, settings = self.pool(), self.settings
        metrics = {name: self._metrics(name) for name in pool}
        scores, floors, caps = {}, {}, {}
        base_weights = self.cfg.mix.shares()
        # Keep a probe reserve even after measurement: several windows can expire
        # together, and abruptly restoring their floors would violate the change bound.
        reserve = math.ceil(settings.probe_floor * OPPONENT_BAG_SIZE - 1e-9) / OPPONENT_BAG_SIZE
        for name, metric in metrics.items():
            floors[name] = reserve
            caps[name] = settings.signal_free_cap if metric["signal_free"] else 1.0
            if snapshot_version(name) is not None:
                caps[name] = min(caps[name], settings.max_share_change)
            challenge = 4 * metric["win_rate"] * (1 - metric["win_rate"])
            signal = min(1, (metric["reward_dispersion"] or 0) / settings.dispersion_scale)
            scores[name] = (
                0.01 + challenge * signal if metric["known"] else base_weights.get(name, settings.probe_floor)
            )
        capacity = sum(cap for name, cap in caps.items() if not _frozen(name)) + min(
            settings.snapshot_share_cap, sum(cap for name, cap in caps.items() if _frozen(name))
        )
        self.caps_relaxed = capacity < 1 - 1e-9
        if self.caps_relaxed:
            for name in pool:
                if not _frozen(name):
                    caps[name] = 1.0
                    scores[name] = base_weights.get(name, settings.probe_floor)
        lower, upper = floors, caps
        if self.updates:
            lower = {name: max(floors[name], self.weights.get(name, 0) - settings.max_share_change) for name in pool}
            upper = {
                name: max(lower[name], min(caps[name], self.weights.get(name, 0) + settings.max_share_change))
                for name in pool
            }
        self.weights = self._allocate_pool(scores, lower, upper)
        self.updates += 1
        log.info("league matchmaking %s", json.dumps(self.summary(), sort_keys=True, allow_nan=False))
        return dict(self.weights)

    def _allocate_pool(
        self, scores: Mapping[str, float], lower: Mapping[str, float], upper: Mapping[str, float]
    ) -> dict[str, float]:
        frozen = [name for name in scores if _frozen(name)]
        ordinary = [name for name in scores if not _frozen(name)]
        share = sum(scores[name] for name in frozen) / sum(scores.values())
        minimum = max(sum(lower[name] for name in frozen), 1 - sum(upper[name] for name in ordinary))
        maximum = min(
            self.settings.snapshot_share_cap,
            sum(upper[name] for name in frozen),
            1 - sum(lower[name] for name in ordinary),
        )
        share = max(minimum, min(maximum, share))
        weights = {}
        for names, total in ((frozen, share), (ordinary, 1 - share)):
            weights.update(
                _allocate(
                    {name: scores[name] for name in names},
                    {name: lower[name] for name in names},
                    {name: upper[name] for name in names},
                    total,
                )
            )
        return weights

    def bag(self, size: int) -> list[str]:
        """Quantize shares while enforcing the combined base/snapshot cap in the actual dealt bag."""
        weights = self.update()
        exact = {name: share * size for name, share in weights.items()}
        counts = {name: math.floor(value + 1e-9) for name, value in exact.items()}
        frozen_limit = math.floor(self.settings.snapshot_share_cap * size + 1e-9)
        order = sorted(exact, key=lambda name: exact[name] - counts[name], reverse=True)
        for name in order:
            if sum(counts.values()) == size:
                break
            if _frozen(name) and sum(count for key, count in counts.items() if _frozen(key)) >= frozen_limit:
                continue
            counts[name] += 1
        if sum(counts.values()) != size:
            raise ValueError("league frozen-policy cap cannot fit the quantized opponent bag")
        return [name for name, count in counts.items() for _ in range(count)]

    def summary(self) -> dict[str, Any]:
        names = dict.fromkeys([*self.pool(), *(row["opponent"] for row in self.observations)])
        return {
            "snapshots": list(self.snapshots),
            "weights": dict(self.weights),
            "updates": self.updates,
            "caps_relaxed": self.caps_relaxed,
            "policy_versions": sorted({row["policy_version"] for row in self.observations}),
            "opponents": {name: self._metrics(name) for name in names},
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema": 1,
            "snapshots": list(self.snapshots),
            "observations": list(self.observations),
            "weights": dict(self.weights),
            "updates": self.updates,
            "caps_relaxed": self.caps_relaxed,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("schema") != 1:
            raise ValueError("unsupported league state schema")
        self.snapshots = list(state["snapshots"])
        self.observations = deque((dict(row) for row in state["observations"]), maxlen=self.settings.window_games)
        self.weights = dict(state["weights"])
        self.updates = int(state["updates"])
        self.caps_relaxed = bool(state["caps_relaxed"])
