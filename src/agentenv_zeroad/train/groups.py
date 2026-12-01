"""Atomic same-start inbox artifacts and their dependency-free validation contract."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import uuid
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

GROUP_SCHEMA = "credit_group/v1"
GROUP_METADATA = "_credit_group"


class GroupRejected(ValueError):
    """An artifact cannot prove complete, valid source membership."""


def _integer(value: Any, minimum: int = 0) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _versions(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(_integer(v) for v in value) and value == sorted(set(value))


def validate_credit_group(obj: Any) -> list[dict[str, Any]]:
    """Validate manifest membership, counts, versions and all RL rows before admitting any member.

    Member IDs name source games; each row's group_member names that game and game_id names its seat-game.
    Zero-row members remain in member_rows and member_versions, so they still affect version admission.
    """
    if not isinstance(obj, dict) or obj.get("schema") != GROUP_SCHEMA:
        raise GroupRejected("group_schema")
    group, ids, count = obj.get("group"), obj.get("member_ids"), obj.get("member_count")
    if (
        not isinstance(group, str)
        or not group
        or not isinstance(ids, list)
        or not ids
        or not all(isinstance(member, str) and member for member in ids)
        or len(set(ids)) != len(ids)
        or not _integer(count, 1)
        or count != len(ids)
    ):
        raise GroupRejected("group_members")
    member_rows, member_versions = obj.get("member_rows"), obj.get("member_versions")
    if (
        not isinstance(member_rows, dict)
        or set(member_rows) != set(ids)
        or not all(_integer(n) for n in member_rows.values())
        or not isinstance(member_versions, dict)
        or set(member_versions) != set(ids)
        or not all(_versions(v) for v in member_versions.values())
    ):
        raise GroupRejected("member_metadata")
    versions, rows, row_count = obj.get("versions"), obj.get("rows"), obj.get("row_count")
    if (
        not _versions(versions)
        or versions != sorted({v for values in member_versions.values() for v in values})
        or not isinstance(rows, list)
        or not _integer(row_count, 1)
        or row_count != len(rows)
        or row_count != sum(member_rows.values())
    ):
        raise GroupRejected("group_counts")
    observed: Counter[str] = Counter()
    for row in rows:
        member = row.get("group_member") if isinstance(row, dict) else None
        if (
            not isinstance(member, str)
            or member not in member_rows
            or row.get("group") != group
            or not isinstance(row.get("game_id"), str)
            or not row["game_id"].startswith(member + ":")
            or row["game_id"] == member + ":"
            or not _integer(row.get("version"))
            or row["version"] not in member_versions[member]
            or row.get("sft") is True
        ):
            raise GroupRejected("member_row")
        _validate_row(row)
        observed[member] += 1
    if any(observed[member] != member_rows[member] for member in ids):
        raise GroupRejected("member_row_count")
    return rows


def _validate_row(row: dict[str, Any]) -> None:
    for field in ("prompt_token_ids", "token_ids"):
        ids = row.get(field)
        if not isinstance(ids, list) or not ids or not all(_integer(token) for token in ids):
            raise GroupRejected("token_ids")
    logprobs = row.get("logprobs")
    if (
        not isinstance(logprobs, list)
        or len(logprobs) != len(row["token_ids"])
        or not all(_finite(value) for value in logprobs)
        or not _finite(row.get("advantage"))
    ):
        raise GroupRejected("row_values")
    mask = row.get("loss_mask")
    if mask is not None and (
        not isinstance(mask, list) or len(mask) != len(row["token_ids"]) or not all(_finite(value) for value in mask)
    ):
        raise GroupRejected("loss_mask")


def _finite(value: Any) -> bool:
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _artifact(group: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    metadata = rows[0].get(GROUP_METADATA)
    if not isinstance(metadata, dict) or any(row.get(GROUP_METADATA) != metadata for row in rows):
        raise GroupRejected("missing_group_metadata")
    obj = {
        **metadata,
        "schema": GROUP_SCHEMA,
        "group": group,
        "rows": [{key: value for key, value in row.items() if key != GROUP_METADATA} for row in rows],
    }
    validate_credit_group(obj)
    return obj


def _publish(inbox: Path, name: str, obj: dict[str, Any]) -> None:
    encoded = json.dumps(obj, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=".credit-", suffix=".tmp", dir=inbox)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, inbox / name)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_credit_groups(inbox: Path, rows: Sequence[dict], *, strict: bool = False) -> int:
    """Publish rows; return the number of decision rows, not artifact or source-game count.

    Strict mode validates every proposed artifact first, then renames one complete group into *.jsonl at a time.
    Legacy mode emits one JSON row per file. Incomplete/malformed strict input raises GroupRejected without writes.
    """
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    artifacts = []
    if strict:
        for row in rows:
            group = row.get("group") if isinstance(row, dict) else None
            if not isinstance(group, str) or not group:
                raise GroupRejected("missing_group")
            grouped[group].append(row)
        for group, members in grouped.items():
            digest = hashlib.sha256(group.encode()).hexdigest()
            artifacts.append((f"group-{digest}.jsonl", _artifact(group, members)))
    else:
        artifacts = [(f"row-{uuid.uuid4().hex}.jsonl", dict(row)) for row in rows]
    inbox.mkdir(parents=True, exist_ok=True)
    for name, obj in artifacts:
        _publish(inbox, name, obj)
    return len(rows)
