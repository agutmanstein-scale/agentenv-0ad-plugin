# Imported pytest fixtures must retain their names for registration and injection.
# ruff: noqa: F401, F811
from tests.test_live_scripts import box_stubs, run_box, stubs


def test_campaign_dry_run_uses_one_owner_and_explicit_budget_deadline(box_stubs):
    out = run_box(
        box_stubs,
        "campaign.sh",
        "start",
        "/config.toml",
        "--budget",
        "920",
        DRY_RUN="1",
        ZEROAD_BOX_USD_PER_HOUR="10.49",
    )
    assert out.returncode == 0, out.stderr
    assert "--unit zeroad-campaign" in out.stdout
    assert "campaign-run.sh" in out.stdout
    assert "--unit zeroad-train" not in out.stdout
    assert "deadline" in out.stdout and "budget.sh check" in out.stdout
    missing = run_box(box_stubs, "campaign.sh", "start", "/config.toml", DRY_RUN="1")
    assert missing.returncode != 0 and "budget" in missing.stderr


def test_campaign_owner_loads_keys_privately_and_never_starts_nested_units(box_stubs):
    out = run_box(box_stubs, "campaign-run.sh", "/config.toml", "run", DRY_RUN="1")
    assert out.returncode == 0, out.stderr
    assert "agentenv_zeroad.train.campaign run --config /config.toml" in out.stdout
    assert "systemd-run" not in out.stdout
    assert "never printed" in out.stdout
    assert "spend reset" not in out.stdout


def test_strict_groups_and_recorded_seed_reach_learner_container(box_stubs):
    import sys

    from tests.test_live_scripts import TRAIN_CONFIG, write_exe

    # Exercise the real config and shell wrapper in the existing interpreter;
    # dependency downloads are outside this flag-forwarding test's boundary.
    write_exe(
        box_stubs["bin"] / "uv",
        f"""#!{sys.executable}
import os,sys
args=sys.argv[1:]
start=args.index('python')
os.execv(sys.executable,[sys.executable,*args[start+1:]])
""",
    )

    out = run_box(box_stubs, "train-run.sh", str(TRAIN_CONFIG), "--strict-groups", DRY_RUN="1")
    assert out.returncode == 0, out.stderr
    assert "--strict-groups" in out.stdout and "--seed" in out.stdout
    assert "PYTHONPATH=/repo/src" in out.stdout and ":/repo/src:ro" in out.stdout
