from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest
from anydataset.store import MaterializationStatus

from scripts._materialization import FollowOptions, FollowTarget, follow, follow_many


def test_follow_produces_backlog_and_final_seal_without_duplicate_paths(
    tmp_path: Path,
) -> None:
    upstream = _Statuses(
        MaterializationStatus(tmp_path / "source", 2, 2, sealed=True)
    )
    derived = _Statuses(
        MaterializationStatus(tmp_path / "view", 2, 0, sealed=False)
    )
    produced: list[int] = []
    events: list[Mapping[str, object]] = []

    def produce(samples: int) -> MaterializationStatus:
        produced.append(samples)
        if derived.value.completed_samples == 0:
            derived.value = MaterializationStatus(
                tmp_path / "view", 2, 2, sealed=False
            )
        else:
            derived.value = MaterializationStatus(
                tmp_path / "view", 2, 2, sealed=True
            )
        return derived.value

    result = follow(
        upstream_status=upstream,
        derived_status=derived,
        produce=produce,
        event_fields={"branch": "zh-en"},
        options=FollowOptions(poll_interval=0.01),
        emit=events.append,
        sleep=lambda _seconds: None,
    )

    assert produced == [2, 1]
    assert result.status.sealed
    assert result.iterations == 2
    assert [event["requested_samples"] for event in events] == [2, 0]
    after = [event["after"] for event in events]
    assert all(isinstance(value, Mapping) for value in after)
    assert all("output_dir" not in value for value in after if isinstance(value, Mapping))


def test_follow_keeps_only_bounded_recent_events(tmp_path: Path) -> None:
    upstream = _Statuses(
        MaterializationStatus(tmp_path / "source", 4, 4, sealed=True)
    )
    derived = _Statuses(
        MaterializationStatus(tmp_path / "view", 4, 0, sealed=False)
    )

    def produce(_samples: int) -> MaterializationStatus:
        completed = derived.value.completed_samples + 1
        derived.value = MaterializationStatus(
            tmp_path / "view", 4, completed, sealed=completed == 4
        )
        return derived.value

    result = follow(
        upstream_status=upstream,
        derived_status=derived,
        produce=produce,
        event_fields={},
        options=FollowOptions(once=False, poll_interval=0.01, recent_events=2),
        emit=lambda _event: None,
        sleep=lambda _seconds: None,
    )

    assert result.iterations == 4
    assert len(result.recent_events) == 2


def test_follow_rejects_coverage_inversion_and_no_progress(tmp_path: Path) -> None:
    upstream = _Statuses(
        MaterializationStatus(tmp_path / "source", 1, 1, sealed=False)
    )
    ahead = _Statuses(
        MaterializationStatus(tmp_path / "view", 2, 2, sealed=False)
    )

    with pytest.raises(RuntimeError, match="exceeds upstream"):
        follow(
            upstream_status=upstream,
            derived_status=ahead,
            produce=lambda _samples: ahead.value,
            event_fields={},
            options=FollowOptions(once=True),
            emit=lambda _event: None,
        )

    stalled = _Statuses(
        MaterializationStatus(tmp_path / "view", 1, 0, sealed=False)
    )
    with pytest.raises(RuntimeError, match="made no progress"):
        follow(
            upstream_status=upstream,
            derived_status=stalled,
            produce=lambda _samples: stalled.value,
            event_fields={},
            options=FollowOptions(once=True),
            emit=lambda _event: None,
        )


def test_follow_many_round_robins_independent_bindings(tmp_path: Path) -> None:
    calls: list[tuple[str, int]] = []

    def target(name: str) -> FollowTarget:
        upstream = _Statuses(
            MaterializationStatus(tmp_path / name / "source", 4, 4, sealed=True)
        )
        derived = _Statuses(
            MaterializationStatus(tmp_path / name / "view", 4, 0, sealed=False)
        )

        def produce(samples: int) -> MaterializationStatus:
            calls.append((name, samples))
            completed = min(4, derived.value.completed_samples + samples)
            derived.value = MaterializationStatus(
                tmp_path / name / "view",
                4,
                completed,
                sealed=completed == 4,
            )
            return derived.value

        return FollowTarget(name, upstream, derived, produce)

    result = follow_many(
        (target("left"), target("right")),
        step_samples=2,
        options=FollowOptions(poll_interval=0.01),
        emit=lambda _event: None,
        sleep=lambda _seconds: None,
    )

    assert calls == [("left", 2), ("right", 2), ("left", 2), ("right", 2)]
    assert result.requested_samples == 8
    assert result.iterations == 2
    assert all(status.sealed for status in result.statuses.values())

class _Statuses:
    def __init__(self, value: MaterializationStatus) -> None:
        self.value = value

    def __call__(self) -> MaterializationStatus:
        return self.value
