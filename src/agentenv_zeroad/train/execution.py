"""Execution health from actual policy orders, engine commands, and model-call logs."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from agentenv_zeroad.grading import BRAIN_TIMEOUT_S


def _count(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"execution count must be a non-negative integer, got {value!r}")
    return value


def execution_health(results: Mapping[str, Any], slots: Sequence[str] | None = None) -> dict[str, Any]:
    """Aggregate selected seats without counting duplicated sampler/brain-call records twice.

    Policy/tool orders and lower-level engine commands have separate denominators. A
    syntactically valid tool order can still have its engine command rejected; callers
    must gate both rejection shares. Sampler counts are authoritative when available:
    its `calls` counts successful responses and `failed_calls` counts separate failures,
    while the returned `calls` counts every attempted model call.
    """
    seats = results.get("seats") or {}
    selected = list(seats) if slots is None else list(slots)
    if len(set(selected)) != len(selected) or any(slot not in seats for slot in selected):
        raise ValueError("execution-health slots must be unique existing seat IDs")
    counts = dict.fromkeys(("orders", "rejected_orders", "calls", "failed_calls",
                            "engine_commands", "engine_rejections"), 0)
    for slot in selected:
        seat = seats[slot]
        turns = seat.get("turns") or []
        orders = [order for turn in turns for order in turn.get("orders") or []]
        if not turns:
            orders = [action for action in seat.get("actions") or [] if action.get("by") == "brain"]
        orders = [order for order in orders if order.get("status") in ("accepted", "rejected")]
        counts["orders"] += len(orders)
        counts["rejected_orders"] += sum(order.get("status") == "rejected" for order in orders)
        sampler = (results.get("sampler") or {}).get(slot)
        if sampler is not None:
            failed = _count(sampler.get("failed_calls", 0))
            calls = _count(sampler.get("calls", 0)) + failed
        elif seat.get("brain_calls"):
            logged = seat["brain_calls"]
            calls = len(logged)
            failed = sum(call.get("error") is not None or call.get("seconds", 0) > BRAIN_TIMEOUT_S
                         for call in logged)
        else:
            moves = seat.get("moves") or {}
            failed = _count(moves.get("missed", 0))
            calls = _count(moves.get("made", 0)) + failed
        if failed > calls:
            raise ValueError("failed model calls exceed total model calls")
        counts["calls"] += calls
        counts["failed_calls"] += failed
        counts["engine_rejections"] += _count(seat.get("rejections", 0))
    for commands in (results.get("commands") or {}).values():
        counts["engine_commands"] += sum(str(player) in selected for player, _ in commands)
    return health_shares(counts)


def health_shares(counts: Mapping[str, int]) -> dict[str, Any]:
    """Recompute finite rates after merging game-level execution counts."""
    return {
        **counts,
        "rejected_share": counts["rejected_orders"] / counts["orders"] if counts["orders"] else 0.0,
        "failed_call_share": counts["failed_calls"] / counts["calls"] if counts["calls"] else 0.0,
        # Missing command logs cannot hide recorded engine rejections.
        "engine_rejected_share": counts["engine_rejections"] / max(counts["engine_commands"],
                                                                    counts["engine_rejections"], 1),
    }


def rejection_limit_exceeded(rejected: int, total: int, limit: float, version: int) -> bool:
    """A conservative training watchdog; promotion still gates the raw rejection share.

    A Chernoff boundary spends 0.001 across two rejection streams, every policy
    version and every sample count within one run. The weights telescope to one;
    repeated checks therefore do not reuse a fixed confidence threshold. This
    boundary assumes conditional Bernoulli rejection probabilities and is only an
    operational watchdog, not promotion evidence for correlated gameplay orders.
    """
    rejected, total, version = _count(rejected), _count(total), _count(version)
    if rejected > total or not math.isfinite(limit) or not 0 <= limit <= 1:
        raise ValueError("unusable rejection counts or limit")
    if not rejected or limit == 1:
        return False
    if limit == 0:
        return True
    rate = rejected / total
    if rate <= limit:
        return False
    divergence = rate * math.log(rate / limit)
    if rate < 1:
        divergence += (1 - rate) * (math.log1p(-rate) - math.log1p(-limit))
    boundary = (math.log(2 / 0.001) + math.log(version + 1) + math.log(version + 2)
                + math.log(total) + math.log(total + 1))
    return total * divergence > boundary
