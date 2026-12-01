"""The showcase panel's wording: an order as a commentator would say it, and where an army is headed.

Every function here is total: an order that does not fit its shape comes back as the raw text the caller holds, never as
an exception, so one odd order cannot blank a panel.
"""

import ast
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from agentenv_zeroad.state import RESOURCES

POLICY_TARGET_NAME = "Qwen"
ROLE_WORDS = {
    "villager": ("villager", "villagers"),
    "infantry_melee": ("melee infantry", "melee infantry"),
    "infantry_ranged": ("ranged infantry", "ranged infantry"),
    "cavalry": ("cavalry", "cavalry"),
    "siege": ("siege engine", "siege engines"),
    "champion": ("champion", "champions"),
}
AREA_WORDS = {"center": "the map centre", "front": "the front", "home": "home"}
NEXT_PHASE = {"village": "town", "town": "city"}
PLAYER_RE = re.compile(r"^(?:player_)?(\d+)$")
TOWARD_RE = re.compile(r"^toward_(?:player_)?(\d+)$")
NEAR_RE = re.compile(r"^near_(\w+)$")


def raw_text(kind: str, args: Mapping[str, Any]) -> str:
    return f"{kind}({json.dumps(dict(args), separators=(',', ':'), default=str)})"


def target_name(target: str, names: Mapping[int, str], *, unknown_player: str | None = None) -> str:
    """A target of an army order: a player is its board name, an area its plain name."""
    if target in AREA_WORDS:
        return AREA_WORDS[target]
    found = PLAYER_RE.match(target)
    if found is None:
        return target
    player = int(found.group(1))
    return names.get(player) or unknown_player or f"player {player}"


def plain_order(
    kind: str,
    args: Mapping[str, Any],
    *,
    names: Mapping[int, str],
    phase: str | None = None,
    raw: str | None = None,
) -> str:
    """The order in English. `raw` is what the caller shows when the order is not one this knows or its arguments do not
    fit (default: the call with its arguments as JSON)."""
    try:
        text = _WORDERS[kind](args, names, phase)
    except (KeyError, TypeError, ValueError, AttributeError):
        text = None
    return text if text is not None else (raw if raw is not None else raw_text(kind, args))


def _economy(args: Mapping[str, Any], names: Mapping[int, str], phase: str | None) -> str | None:
    shares = [f"{int(args[r])}% {r}" for r in RESOURCES if int(args.get(r) or 0) > 0]
    if not shares:
        return None
    text = "Workers: " + " · ".join(shares)
    villagers = args.get("villagers")
    return text if villagers is None else f"{text} · {int(villagers)} villagers"


def _train(args: Mapping[str, Any], names: Mapping[int, str], phase: str | None) -> str | None:
    count = args["count"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        return None
    one, many = ROLE_WORDS[args["role"]]
    return f"Train {count} {one if count == 1 else many}"


def _place(where: str, names: Mapping[int, str]) -> str | None:
    if where in ("base", "front"):
        return f"at the {where}"
    if (near := NEAR_RE.match(where)) is not None:
        return f"by the {near.group(1)}"
    if (toward := TOWARD_RE.match(where)) is not None:
        player = int(toward.group(1))
        return f"toward {names.get(player) or f'player {player}'}"
    return None


def _build(args: Mapping[str, Any], names: Mapping[int, str], phase: str | None) -> str | None:
    structure = str(args["structure"]).replace("_", " ").strip()
    place = _place(str(args.get("where") or "base"), names)
    if not structure or place is None:
        return None
    article = "an" if structure[0].lower() in "aeiou" else "a"
    return f"Build {article} {structure} {place}"


def _research(args: Mapping[str, Any], names: Mapping[int, str], phase: str | None) -> str | None:
    words = str(args["tech"]).replace("_", " ").split()
    if not words:
        return None
    return "Research " + " ".join(words[1:] if len(words) > 1 else words)


def _advance(args: Mapping[str, Any], names: Mapping[int, str], phase: str | None) -> str | None:
    return f"Advance to the {NEXT_PHASE[phase]} phase" if phase in NEXT_PHASE else "Advance to the next phase"


def _army(args: Mapping[str, Any], names: Mapping[int, str], phase: str | None) -> str | None:
    action = args["action"]
    target = target_name(str(args.get("target") or "home"), names)
    text = {
        "attack": f"Army: attack {target}",
        "raid": f"Army: raid {target}",
        "defend": "Army: defend the base",
        "retreat": "Army: pull back home",
        "scout": f"Army: scout {target}",
        "gather": "Army: back to work",
    }[action]
    min_size = args.get("min_size")
    return text if min_size is None else f"{text} in waves of {int(min_size)}"


def _hold(args: Mapping[str, Any], names: Mapping[int, str], phase: str | None) -> str | None:
    return "Keep the standing orders"


_WORDERS = {
    "set_economy": _economy,
    "train": _train,
    "build": _build,
    "research": _research,
    "advance_phase": _advance,
    "army": _army,
    "hold": _hold,
}


def parse_call(what: str) -> tuple[str, dict[str, Any]] | None:
    """`orders.call_text`'s `kind(k=v, k='str')` as (kind, arguments); None for anything else."""
    try:
        tree = ast.parse(what.strip(), mode="eval")
        call = tree.body
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.args:
            return None
        return call.func.id, {k.arg: ast.literal_eval(k.value) for k in call.keywords if k.arg is not None}
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        return None


def plain_call(what: str, *, names: Mapping[int, str], phase: str | None = None) -> str:
    """An action's `what` in English; the text itself when it is not one order of the vocabulary."""
    parsed = parse_call(what)
    if parsed is None:
        return what
    return plain_order(parsed[0], parsed[1], names=names, phase=phase, raw=what)


def join_trains(lines: Sequence[str]) -> str:
    """The trains of one decision as one line; three or more read `A, B and C`. When every part is infantry, the word
    comes once at the end: `Train 10 melee and 10 ranged infantry`."""
    parts = [line.removeprefix("Train ") for line in lines]
    if len(parts) > 1 and all(p.endswith(" infantry") for p in parts):
        parts = [p.removesuffix(" infantry") for p in parts]
        suffix = " infantry"
    else:
        suffix = ""
    joined = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return f"Train {joined}{suffix}"
