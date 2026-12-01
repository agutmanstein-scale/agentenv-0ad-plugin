"""The showcase's overlay: the env's overlay state plus the series header, the session table, the hold line, the
backstory card and the intermission card, served on loopback to the stream's own browser."""

import hmac
import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from agentenv_zeroad.live import overlay_html, overlay_state
from agentenv_zeroad.server import LOOPBACK
from agentenv_zeroad.showcase.plain import AREA_WORDS, POLICY_TARGET_NAME, join_trains, plain_call, target_name
from agentenv_zeroad.state import RESOURCES, clock_text

log = logging.getLogger(__name__)

POLICY_ORDERS, OTHER_ORDERS, ORDERS_READ = 4, 2, 12
OWN_BRAIN = frozenset({"strategist", "luna", "brain"})
SOLDIERS_WHERE = {"home": "at home", "rally": "at the rally point", "moving": "on the move", "engaged": "fighting"}

POLICY_LABEL = "QWEN3-8B + 8 h RL"
BACKSTORY: tuple[str, ...] = (
    "RUN 1: 8 h on one box",
    "vs Petra  37.8% → 72.4% won",
    "vs Opus 13-3 · Astra 9-7",
    "43.7M of 8.2B weights trained (0.5%)",
    "50 updates · 1,462 games",
)


@dataclass(frozen=True)
class PanelContext:
    """What the side panel needs of the game's seats that the overlay state does not carry: `names` (slot -> board name,
    every seat), the policy's slot and tag, and each LLM seat's decision interval in game ms."""

    names: Mapping[str, str]
    policy_slot: str
    tag: str
    every_ms: Mapping[str, int] = field(default_factory=dict)


class SessionView(Protocol):
    """What the overlay reads of the session."""

    rows: Sequence[Any]  # each has `.result` ("win" | "loss" | "draw" | "no_result") and `.reason` (str | None)

    def table(self) -> list[dict]: ...


def hold_of(match: Any, names: Mapping[str, str] | None = None) -> dict | None:
    """The seat the lockstep clock is holding for: its name on the board (`names` maps slot to it: never a raw model id)
    and how long the hold has lasted."""
    holding = getattr(getattr(match, "lockstep", None), "holding", None)
    if not holding:
        return None
    name = (names or {}).get(str(holding["slot"]))
    return {"name": name, "waited_s": round(max(0.0, match.now() - holding["since"]), 1)}


def _latest_no_result_reason(session: SessionView) -> str | None:
    for row in reversed(list(session.rows)):
        if row.result == "no_result":
            return row.reason
    return None


def _last_game(last: dict) -> dict:
    """The last game's card line. `result` is win (default), draw or no_result; a win names `winner`, `loser`, `how`."""
    result = last.get("result", "win")
    if result == "draw":
        headline = "Draw · net worth tied at 30:00"
    elif result == "no_result":
        headline = f"No result · {last.get('reason') or 'the game could not be scored'}"
    else:
        verb = f"{last['winner']} beat {last['loser']}" if last.get("loser") else f"{last['winner']} won"
        headline = f"{verb} · {last['how']}"
    return {**last, "headline": headline}


def showcase_state(
    session: SessionView,
    match: Any,
    *,
    phase: str,
    opponent: str,
    game_no: int,
    round_no: int,
    hold: dict | None,
    mode: str,
    played_at: str | None,
    intermission: dict | None,
    dropped: Sequence[str] = (),
    base: dict[str, Any] | None = None,
    seats: PanelContext | None = None,
) -> dict[str, Any]:
    """`overlay_state(match)` (or `base`, a replay's game block, or nothing) plus the showcase's blocks, and with
    `seats` the side panel's `panels`. Never holds a secret."""
    state: dict[str, Any] = overlay_state(match) if match is not None else dict(base or {})
    table = session.table()
    state["phase"] = phase
    state["series"] = {
        "policy": POLICY_LABEL,
        "opponent": opponent,
        "game": game_no,
        "round": round_no,
        "clock": state.get("clock", "00:00"),
    }
    notes = [f"{name} skipped for the rest of the session (2 no-results in a row)" for name in dropped]
    state["session"] = {"table": table, "no_result_reason": _latest_no_result_reason(session), "dropped": notes}
    state["backstory"] = BACKSTORY
    state["hold"] = hold
    state["intermission"] = (
        {**intermission, "last": _last_game(intermission["last"]), "table": intermission.get("table", table)}
        if intermission
        else None
    )
    label = (played_at or "").removesuffix(" ET")
    state["replay"] = {"played_at": f"{label} ET"} if mode == "replay" and label else None
    if seats is not None:
        state["panels"] = panels_of(state, match, seats)
        state["scoreboard"] = [
            {**entry, "name": seats.names.get(str(entry["slot"])) or entry["name"]}
            for entry in state.get("scoreboard") or []
        ]
    return state


# ---- the side panel --------------------------------------------------------------------------------------------------
def panels_of(state: Mapping[str, Any], match: Any, ctx: PanelContext) -> list[dict[str, Any]]:
    """One panel per seat of `state["seats"]`, the policy's first, then the others in slot order. A seat's live extras
    (`now`, `decision`, its orders) are read from objects the game loop is mutating, so a failed read leaves that seat's
    extras empty for this poll."""
    seats = sorted(state.get("seats") or [], key=lambda seat: str(seat["slot"]) != ctx.policy_slot)
    players = {
        int(seat["player"]): POLICY_TARGET_NAME if str(seat["slot"]) == ctx.policy_slot else _name(seat, ctx)
        for seat in seats
    }
    return [_panel(seat, match, ctx, players) for seat in seats]


def _name(seat: Mapping[str, Any], ctx: PanelContext) -> str:
    return ctx.names.get(str(seat["slot"])) or str(seat.get("name") or "")


def _panel(seat: Mapping[str, Any], match: Any, ctx: PanelContext, players: Mapping[int, str]) -> dict[str, Any]:
    slot = str(seat["slot"])
    policy = slot == ctx.policy_slot
    live = getattr(match, "seats", {}).get(slot) if match is not None else None
    book = _guarded(slot, "book", lambda: live.executor.book) if live is not None and live.executor else None
    phase = seat.get("phase") if book is not None and book.advance_phase else None
    if live is not None:
        orders = _guarded(slot, "orders", lambda: _live_orders(live, policy, players, phase)) or []
    else:
        orders = _replayed_orders(seat, policy)
    said = seat.get("say")
    return {
        "slot": slot,
        "name": _name(seat, ctx),
        "tag": ctx.tag if policy else None,
        "color": seat.get("color"),
        "civ_name": seat.get("civ_name"),
        "kind": seat.get("kind"),
        "state": seat.get("state") or "active",
        "policy": policy,
        "now": _guarded(slot, "now", lambda: _now(live, players)) if live is not None else None,
        "economy": _guarded(slot, "economy", lambda: _economy(book)) if book is not None else None,
        "decision": _guarded(slot, "decision", lambda: _decision(match, slot, ctx)) if live is not None else None,
        "resources": seat.get("resources"),
        "pop": seat.get("pop"),
        "pop_cap": seat.get("pop_cap"),
        "army": seat.get("army"),
        "phase": seat.get("phase"),
        "orders": orders,
        "say": said["text"] if said else None,
    }


def _guarded(slot: str, what: str, read: Callable[[], Any]) -> Any:
    try:
        return read()
    except Exception:  # noqa: BLE001 - the game loop mutates what is read; this poll shows nothing for it
        log.debug("panel of seat %s: could not read %s", slot, what, exc_info=True)
        return None


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _headline(posture: Any, players: Mapping[int, str]) -> str | None:
    action = posture.action
    if action in ("attack", "raid"):
        return f"{'Attacking' if action == 'attack' else 'Raiding'} {target_name(posture.target, players)}"
    if action == "scout":
        return f"Scouting {'the map' if posture.target in AREA_WORDS else target_name(posture.target, players)}"
    return {"defend": "Defending its base", "retreat": "Pulling back home", "gather": "Growing its economy"}.get(action)


def _now(live: Any, players: Mapping[int, str]) -> dict[str, Any] | None:
    executor = live.executor
    if executor is None or executor.last_seat is None:
        return None
    book = executor.book
    headline = _headline(book.army, players)
    if headline is None:
        return None
    report = executor.army.report(executor, executor.last_seat)
    detail: list[str] = []
    if book.army.action in ("attack", "raid"):
        if alive := sum(a for a, _ in report.waves):
            detail.append(f"{_plural(alive, 'soldier')} {'fighting' if report.where == 'engaged' else 'on the move'}")
        if report.forming:
            detail.append(f"{report.forming} forming the next wave")
    elif (n := sum(report.soldiers.values())) and report.where in SOLDIERS_WHERE:
        detail.append(f"{_plural(n, 'soldier')} {SOLDIERS_WHERE[report.where]}")
    if ordered := sum(t.remaining for t in book.train if t.role != "villager"):
        detail.append(f"{ordered} more ordered")
    return {"headline": headline, "detail": detail}


def _economy(book: Any) -> str | None:
    shares = [f"{book.split[r]}% {r}" for r in RESOURCES if book.split.get(r, 0) > 0]
    return "workers " + " · ".join(shares) if shares else None


def _decision(match: Any, slot: str, ctx: PanelContext) -> dict[str, Any] | None:
    every = ctx.every_ms.get(slot)
    lockstep = getattr(match, "lockstep", None)
    if every is None or lockstep is None:
        return None
    if (pending := lockstep.in_flight().get(slot)) is not None:
        return {"phase": "deciding", "lands_ms": pending[1]}
    frozen = [int(d["frozen_ms"]) for d in list(lockstep.decisions) if str(d["slot"]) == slot]
    return {"phase": "waiting", "next_ms": max(frozen) + every, "every_ms": every} if frozen else None


def _order(at: str, who: str | None, status: str, text: str, train: bool) -> dict[str, Any]:
    return {"at": at, "text": text, "status": status, "who": who, "train": train and text.startswith("Train ")}


def _merged(items: Sequence[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """`items` oldest first; the trains of one decision (same time, who and status) become one line. Newest first, at
    most `limit`."""
    groups: list[list[dict[str, Any]]] = []
    for item in items:
        if groups and item["train"] and groups[-1][0]["train"]:
            head = groups[-1][0]
            if all(head[k] == item[k] for k in ("at", "who", "status")):
                groups[-1].append(item)
                continue
        groups.append([item])
    lines = [
        {k: v for k, v in g[0].items() if k != "train"}
        | {"text": join_trains([i["text"] for i in g]) if g[1:] else g[0]["text"]}
        for g in groups
    ]
    return lines[::-1][:limit]


def _live_orders(live: Any, policy: bool, players: Mapping[int, str], phase: str | None) -> list[dict[str, Any]]:
    items = []
    for a in list(live.actions)[-ORDERS_READ:]:
        if a.kind == "say":
            continue  # the quote under the panel shows it
        who = None if live.who(a) in OWN_BRAIN else live.label(a)
        text = a.line or plain_call(a.what, names=players, phase=phase)
        items.append(_order(clock_text(a.game_ms), who, a.status, text, a.kind == "train" and a.line is None))
    return _merged(items, POLICY_ORDERS if policy else OTHER_ORDERS)


def _replayed_orders(seat: Mapping[str, Any], policy: bool) -> list[dict[str, Any]]:
    items = [
        _order(
            o["at"], None if o.get("who") in OWN_BRAIN else o.get("who"), o.get("status") or "accepted", o["line"], True
        )
        for o in reversed(seat.get("recent") or [])
        if not str(o["line"]).startswith("say(")
    ]
    return _merged(items, POLICY_ORDERS if policy else OTHER_ORDERS)


class OverlayServer:
    """The overlay page and its state on loopback, for the stream's browser alone."""

    def __init__(
        self, state: Callable[[], dict[str, Any]], token: str, host: str = "127.0.0.1", port: int = 18766
    ) -> None:
        self._state = state
        self._token = token
        self._server = uvicorn.Server(uvicorn.Config(self.app(), host=host, port=port, log_level="warning"))
        self._thread: threading.Thread | None = None

    def app(self) -> Starlette:
        return Starlette(routes=[Route("/live", self._page), Route("/live/state.json", self._state_json)])

    async def _page(self, request: Request) -> HTMLResponse:
        return HTMLResponse(overlay_html())

    async def _state_json(self, request: Request) -> JSONResponse:
        host = request.client.host if request.client is not None else ""
        token = request.query_params.get("token", "")
        if host not in LOOPBACK or not hmac.compare_digest(token.encode(), self._token.encode()):
            message = "the overlay's data goes only to the stream's own browser"
            return JSONResponse({"ok": False, "error": {"code": "forbidden", "message": message}}, status_code=403)
        return JSONResponse(self._state(), headers={"Cache-Control": "no-store"})

    def start(self) -> None:
        self._thread = threading.Thread(target=self._server.run, daemon=True, name="showcase-overlay")
        self._thread.start()
        deadline = time.monotonic() + 10
        while not self._server.started and self._thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not self._server.started:
            raise RuntimeError("the overlay server did not start")

    def stop(self) -> None:
        self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=10)
