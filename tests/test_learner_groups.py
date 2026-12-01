"""Inbox group behavior, with real production definitions loaded without optional GPU dependencies."""

import ast
import json
import sys
import types
from copy import deepcopy
from pathlib import Path

import pytest


def load_inbox():
    path = Path(__file__).resolve().parents[1] / "trainer" / "learner.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    names = {"LearnerConfig", "ToolCall", "Decision", "RowRejected", "parse_row", "Inbox", "parse", "Learner"}
    excluded = {"torch", "peft", "safetensors", "transformers"}
    body = [
        node
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        and node.name in names
        or isinstance(node, ast.Import)
        and all(alias.name.split(".")[0] not in excluded for alias in node.names)
        or isinstance(node, ast.ImportFrom)
        and (node.module or "").split(".")[0] not in excluded
    ]
    module = types.ModuleType("strict_group_inbox_tests")
    module.TOOL_CALL_OPEN, module.TOOL_CALL_CLOSE = 151657, 151658
    sys.modules[module.__name__] = module
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), module.__dict__)
    return module


L = load_inbox()


def row(member, group="s", version=3):
    return {
        "game_id": f"{member}:1",
        "group_member": member,
        "group": group,
        "version": version,
        "prompt_token_ids": [1, 2],
        "token_ids": [3, 4],
        "logprobs": [-0.5, -0.5],
        "advantage": 1.0,
    }


def artifact(group="s", versions=(3, 3)):
    return {
        "schema": "credit_group/v1",
        "group": group,
        "member_ids": ["a", "b"],
        "member_count": 2,
        "member_rows": {"a": 1, "b": 1},
        "member_versions": {"a": [versions[0]], "b": [versions[1]]},
        "versions": sorted(set(versions)),
        "row_count": 2,
        "rows": [row("a", group, versions[0]), row("b", group, versions[1])],
    }


def inbox(tmp_path, **values):
    return L.Inbox(L.LearnerConfig(base="unused", root=tmp_path, strict_groups=True, decisions_per_update=1, **values))


def publish(pool, obj, filename="group.jsonl"):
    (pool.cfg.inbox / filename).write_text(json.dumps(obj) + "\n")


def test_poll_between_complete_publications_never_exposes_some_members_of_one_group(tmp_path):
    from tests.test_credit_groups import complete_rows, writer

    pool = inbox(tmp_path)
    assert pool.poll() == 0 and pool.pool == []
    assert writer()(pool.cfg.inbox, complete_rows(), strict=True) == 2
    assert pool.poll() == 2
    assert {value.game_id for value in pool.pool} == {"a:1", "b:1"}
    assert len(pool.take(3)) == 2 and pool.pool == []


@pytest.mark.parametrize("broken", ["bad_row", "missing_member", "wrong_count", "wrong_version", "wrong_identity"])
def test_one_bad_member_rejects_every_row_of_the_complete_artifact(tmp_path, broken):
    pool = inbox(tmp_path)
    value = artifact()
    if broken == "bad_row":
        value["rows"][1]["logprobs"] = []
    elif broken == "missing_member":
        value["rows"].pop()
    elif broken == "wrong_count":
        value["member_count"] = 3
    elif broken == "wrong_version":
        value["rows"][1]["version"] = 9
    else:
        value["rows"][1]["group_member"] = "unknown"
    publish(pool, value)
    assert pool.poll() == 0 and pool.pool == [] and pool.probe == []
    assert pool.counts["groups_rejected:malformed"] == 1
    assert pool.counts["accepted"] == 0


def test_strict_reader_drops_raw_rl_rows_but_legacy_reader_accepts_them(tmp_path):
    strict = inbox(tmp_path / "strict")
    publish(strict, row("a"))
    assert strict.poll() == 0 and not strict.pool
    legacy = L.Inbox(L.LearnerConfig(base="unused", root=tmp_path / "legacy"))
    publish(legacy, row("a"))
    assert legacy.poll() == 1 and legacy.pool[0].game_id == "a:1"


@pytest.mark.parametrize(("versions", "reason"), [((0, 9), "future_version"), ((0, 3), "stale")])
def test_one_invalid_policy_version_rejects_the_entire_group(tmp_path, versions, reason):
    pool = inbox(tmp_path, max_staleness=1)
    publish(pool, artifact(versions=versions))
    assert pool.poll() == 2
    assert pool.take(3) is None and pool.pool == []
    assert pool.counts[f"groups_rejected:{reason}"] == 1
    assert pool.counts["rejected:future_version" if reason == "future_version" else "stale"] == 2


def test_zero_row_member_versions_participate_in_group_staleness(tmp_path):
    pool = inbox(tmp_path, max_staleness=1)
    value = artifact(versions=(0, 3))
    value["rows"] = value["rows"][1:]
    value["member_rows"]["a"] = 0
    value["row_count"] = 1
    publish(pool, value)
    assert pool.poll() == 1
    assert pool.take(3) is None and pool.counts["groups_rejected:stale"] == 1


def test_probe_reserves_all_rows_of_one_group_even_when_the_target_is_smaller(tmp_path):
    pool = inbox(tmp_path, probe_rows=1)
    # Hash(seed=0, group=s1) is in the reserved quarter; neither member's game hash determines selection.
    publish(pool, artifact(group="s1"))
    assert pool.poll() == 2
    assert pool.take(3) is None and pool.pool == []
    assert {value.game_id for value in pool.probe} == {"a:1", "b:1"}
    assert pool.counts["probe_rows"] == 2 and pool.counts["probe_groups"] == 1
    assert len(pool.take_probe()) == 2


def test_stale_group_cannot_be_reserved_for_the_probe(tmp_path):
    pool = inbox(tmp_path, probe_rows=1, max_staleness=1)
    publish(pool, artifact(group="s1", versions=(0, 3)))
    pool.poll()
    assert pool.take(3) is None and pool.probe == []
    assert pool.counts["groups_rejected:stale"] == 1


def test_duplicate_group_artifact_cannot_add_rows_to_an_already_admitted_group(tmp_path):
    pool = inbox(tmp_path)
    publish(pool, artifact())
    assert pool.poll() == 2
    publish(pool, deepcopy(artifact()), "repeat.jsonl")
    assert pool.poll() == 0 and len(pool.pool) == 2
    assert pool.counts["groups_rejected:duplicate"] == 1


def test_strict_groups_flag_is_passed_by_the_real_argument_parser(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["learner.py", "--base", "unused", "--root", "/tmp/run", "--strict-groups"])
    assert L.parse().strict_groups is True


def test_strict_minibatches_never_split_a_group_when_there_are_fewer_groups_than_minibatches(tmp_path):
    learner = L.Learner.__new__(L.Learner)
    learner.cfg = L.LearnerConfig(base="unused", root=tmp_path, strict_groups=True, minibatches=2)
    learner.version = 3
    rows = [L.parse_row(value, 8192) for value in artifact()["rows"]]
    batches = learner._minibatches(rows)
    assert len(batches) == 1
    assert {value.game_id for value in batches[0]} == {"a:1", "b:1"}


def test_one_row_over_the_learner_limit_rejects_the_entire_group(tmp_path):
    pool = inbox(tmp_path, max_len=4)
    value = artifact()
    value["rows"][1]["prompt_token_ids"].append(99)
    publish(pool, value)
    assert pool.poll() == 0 and pool.pool == []
    assert pool.counts["groups_rejected:malformed"] == 1


@pytest.mark.parametrize("field", ["token_ids", "logprobs", "advantage", "member_versions"])
def test_strict_group_rejects_invalid_values_even_when_other_members_are_valid(tmp_path, field):
    pool = inbox(tmp_path)
    value = artifact()
    if field == "member_versions":
        value[field]["b"] = [True]
    else:
        value["rows"][1][field] = {
            "token_ids": [False, 4],
            "logprobs": [float("nan"), -0.5],
            "advantage": float("inf"),
        }[field]
    publish(pool, value)
    assert pool.poll() == 0 and not pool.pool
    assert pool.counts["groups_rejected:malformed"] == 1
