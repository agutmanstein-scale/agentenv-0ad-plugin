"""Strict credit preserves complete source membership before atomically publishing rows."""

import json
from pathlib import Path

import pytest

from agentenv_zeroad.train.credit import Credit, CreditConfig
from tests.train_fakes import results, turn


def game(member, group="start", *, empty=False, version=3):
    value = results(member, turns={"1": [] if empty else [turn(0, model=f"local/policy-v{version}")]},
                    model_1=f"local/policy-v{version}")
    value["spec"]["group"] = group
    return value


def strict_credit(**overrides):
    return Credit(CreditConfig(baseline="start_loo", group_size=2, strict_groups=True,
                               decisions=(1, 1), **overrides))


def complete_rows():
    credit = strict_credit()
    assert credit.rows(game("a")) == []
    return credit.rows(game("b"))


def writer():
    from agentenv_zeroad.train.groups import write_credit_groups
    return write_credit_groups


def test_strict_timeout_drops_every_present_member_without_emitting_partial_credit():
    credit = strict_credit(group_timeout_games=2)
    credit.rows(game("a", "incomplete"))
    credit.rows(game("b", "other"))
    assert credit.rows(game("c", "third")) == []
    assert "incomplete" not in credit.held
    assert credit.counts["strict_incomplete_groups"] == 1
    assert credit.counts["strict_dropped_games"] == 1
    assert credit.counts["strict_dropped_rows"] == 1
    assert credit.counts["loo_ema_fallback_games"] == 0


def test_complete_group_keeps_zero_row_source_member_and_its_policy_version(tmp_path):
    credit = strict_credit()
    credit.rows(game("a", empty=True, version=1))
    rows = credit.rows(game("b", version=3))
    assert writer()(tmp_path, rows, strict=True) == 1
    artifact = json.loads(next(tmp_path.glob("*.jsonl")).read_text())
    assert artifact["member_ids"] == ["a", "b"]
    assert artifact["member_count"] == 2
    assert artifact["member_rows"] == {"a": 0, "b": 1}
    assert artifact["member_versions"] == {"a": [1], "b": [3]}
    assert artifact["versions"] == [1, 3]
    assert artifact["row_count"] == 1


def test_strict_all_empty_group_is_counted_without_publishing_an_unusable_artifact(tmp_path):
    credit = strict_credit()
    credit.rows(game("a", empty=True))
    rows = credit.rows(game("b", empty=True))
    assert rows == [] and writer()(tmp_path, rows, strict=True) == 0
    assert credit.counts["strict_unusable_groups"] == 1
    assert credit.counts["strict_dropped_games"] == 2


def test_writer_exposes_no_partial_jsonl_while_a_group_is_being_published(tmp_path, monkeypatch):
    import os
    write = writer()
    rows = complete_rows()
    real_replace = os.replace
    observed = []

    def replace(source, destination):
        observed.append(list(tmp_path.glob("*.jsonl")))
        assert json.loads(Path(source).read_text())["row_count"] == 2
        real_replace(source, destination)

    monkeypatch.setattr(os, "replace", replace)
    assert write(tmp_path, rows, strict=True) == 2
    assert observed == [[]]
    assert len(list(tmp_path.glob("*.jsonl"))) == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_strict_writer_rejects_missing_members_without_publishing_any_rows(tmp_path):
    rows = complete_rows()[:1]
    with pytest.raises(ValueError):
        writer()(tmp_path, rows, strict=True)
    assert list(tmp_path.iterdir()) == []


def test_strict_writer_rejects_rows_without_complete_group_metadata(tmp_path):
    rows = [{"game_id": "legacy:1", "group": "legacy", "version": 1}]
    with pytest.raises(ValueError):
        writer()(tmp_path, rows, strict=True)
    assert list(tmp_path.iterdir()) == []


def test_legacy_writer_keeps_independent_row_files(tmp_path):
    rows = [{"game_id": "g:1", "group": "s", "version": 1}, {"game_id": "h:1", "version": 2}]
    assert writer()(tmp_path, rows) == 2
    assert sorted(json.loads(path.read_text())["version"] for path in tmp_path.glob("*.jsonl")) == [1, 2]


def test_strict_duplicate_member_cannot_complete_a_same_start_group():
    credit = strict_credit()
    credit.rows(game("a"))
    assert credit.rows(game("a")) == []
    assert credit.counts["strict_duplicate_games"] == 1
    assert len(credit.rows(game("b"))) == 2


def test_strict_held_members_survive_a_json_restart_with_zero_row_version_metadata(tmp_path):
    first = strict_credit()
    first.rows(game("a", empty=True, version=1))
    resumed = strict_credit()
    resumed.load_state_dict(json.loads(json.dumps(first.state_dict())))
    rows = resumed.rows(game("b"))
    writer()(tmp_path, rows, strict=True)
    value = json.loads(next(tmp_path.glob("*.jsonl")).read_text())
    assert value["member_versions"] == {"a": [1], "b": [3]}


def test_legacy_held_members_without_strict_membership_are_dropped_safely_on_mode_change():
    first = Credit(CreditConfig(baseline="start_loo", group_size=2, decisions=(1, 1)))
    first.rows(game("a"))
    resumed = strict_credit()
    resumed.load_state_dict(json.loads(json.dumps(first.state_dict())))
    assert resumed.rows(game("b")) == []
    assert resumed.counts["strict_malformed_groups"] == 1
    assert resumed.counts["strict_dropped_games"] == 2


def test_writer_cleans_hidden_staging_file_when_publication_fails(tmp_path, monkeypatch):
    import os

    def fail(source, destination):
        raise OSError("controlled filesystem failure")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        writer()(tmp_path, complete_rows(), strict=True)
    assert list(tmp_path.iterdir()) == []
