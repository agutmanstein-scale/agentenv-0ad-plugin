import pytest

from agentenv_zeroad.train import execution


@pytest.mark.parametrize(
    "rejected,total,limit,version,want",
    [
        (0, 0, 0.02, 51, False),
        (1, 21, 0.02, 51, False),
        (10, 21, 0.02, 51, True),
        (100, 1000, 0.02, 51, True),
        (20, 1000, 0.02, 51, False),
        (1, 10000, 0.02, 51, False),
        (1, 21, 0.0, 51, True),
        (21, 21, 1.0, 51, False),
        (21, 21, 0.02, 51, True),
        (0, 21, 0.0, 51, False),
        (8, 21, 0.02, 0, True),
        (8, 21, 0.02, 51, False),
    ],
)
def test_watchdog_requires_evidence_beyond_its_sequential_boundary(rejected, total, limit, version, want):
    assert execution.rejection_limit_exceeded(rejected, total, limit, version) is want


@pytest.mark.parametrize(
    "rejected,total,limit,version",
    [
        (-1, 10, 0.02, 0),
        (True, 10, 0.02, 0),
        (2, 1, 0.02, 0),
        (0, -1, 0.02, 0),
        (0, 10, float("nan"), 0),
        (0, 10, 1.1, 0),
        (0, 10, 0.02, -1),
    ],
)
def test_watchdog_refuses_unusable_counts_or_limits(rejected, total, limit, version):
    with pytest.raises(ValueError):
        execution.rejection_limit_exceeded(rejected, total, limit, version)
