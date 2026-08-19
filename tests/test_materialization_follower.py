from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest
from anydataset.filter import DecisionStatus
from anydataset.store import MaterializationStatus

from scripts._materialization import (
    FollowCancelled,
    FollowOptions,
    FollowTarget,
    follow,
    follow_decisions,
    follow_many,
)


def test_follow_produces_backlog_and_final_seal_without_duplicate_paths(
    tmp_path: Path,
) -> None:
    upstream = _Statuses(MaterializationStatus(tmp_path / "source", 2, 2, sealed=True))
    derived = _Statuses(MaterializationStatus(tmp_path / "view", 2, 0, sealed=False))
    produced: list[int] = []
    events: list[Mapping[str, object]] = []

    def produce(samples: int) -> MaterializationStatus:
        produced.append(samples)
        if derived.value.completed_samples == 0:
            derived.value = MaterializationStatus(tmp_path / "view", 2, 2, sealed=False)
        else:
            derived.value = MaterializationStatus(tmp_path / "view", 2, 2, sealed=True)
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
    upstream = _Statuses(MaterializationStatus(tmp_path / "source", 4, 4, sealed=True))
    derived = _Statuses(MaterializationStatus(tmp_path / "view", 4, 0, sealed=False))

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
    upstream = _Statuses(MaterializationStatus(tmp_path / "source", 1, 1, sealed=False))
    ahead = _Statuses(MaterializationStatus(tmp_path / "view", 2, 2, sealed=False))

    with pytest.raises(RuntimeError, match="exceeds upstream"):
        follow(
            upstream_status=upstream,
            derived_status=ahead,
            produce=lambda _samples: ahead.value,
            event_fields={},
            options=FollowOptions(once=True),
            emit=lambda _event: None,
        )

    stalled = _Statuses(MaterializationStatus(tmp_path / "view", 1, 0, sealed=False))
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
        upstream = _Statuses(MaterializationStatus(tmp_path / name / "source", 4, 4, sealed=True))
        derived = _Statuses(MaterializationStatus(tmp_path / name / "view", 4, 0, sealed=False))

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


def test_follow_decisions_uses_upstream_watermark_and_seal(tmp_path: Path) -> None:
    upstream = _Statuses(MaterializationStatus(tmp_path / "source", 3, 3, sealed=True))
    before = DecisionStatus(3, 1, {"accept": 1, "reject": 0})
    after = DecisionStatus(3, 3, {"accept": 2, "reject": 1})
    statuses = iter((before, after))
    produced: list[bool] = []

    result = follow_decisions(
        upstream_status=upstream,
        derived_status=lambda: next(statuses),
        produce=lambda: produced.append(True) or after,
        event_fields={"branch": "zh-en"},
        options=FollowOptions(poll_interval=0.01),
        emit=lambda _event: None,
        sleep=lambda _seconds: None,
    )

    assert produced == [True]
    assert result.status == after
    assert result.published_samples == 2
    assert result.upstream_status.sealed
    assert result.recent_events[-1]["sealed"] is True


def test_follow_decisions_refreshes_upstream_after_production(
    tmp_path: Path,
) -> None:
    upstream_statuses = iter(
        (
            MaterializationStatus(tmp_path / "source", 3, 2, sealed=False),
            MaterializationStatus(tmp_path / "source", 3, 3, sealed=False),
        )
    )
    before = DecisionStatus(2, 1, {"accept": 1})
    after = DecisionStatus(3, 3, {"accept": 3})
    events: list[Mapping[str, object]] = []

    result = follow_decisions(
        upstream_status=lambda: next(upstream_statuses),
        derived_status=lambda: before,
        produce=lambda: after,
        event_fields={},
        options=FollowOptions(once=True),
        emit=events.append,
    )

    assert result.upstream_status.completed_samples == 3
    assert result.status == after
    upstream_event = events[0]["upstream"]
    assert isinstance(upstream_event, Mapping)
    assert upstream_event["completed_samples"] == 3
    assert events[0]["caught_up"] is True


def test_follow_decisions_accepts_empty_derived_catalog_on_cold_start(
    tmp_path: Path,
) -> None:
    upstream = _Statuses(MaterializationStatus(tmp_path / "source", 2, 2, sealed=True))
    produced = DecisionStatus(2, 2, {"accept": 2})

    result = follow_decisions(
        upstream_status=upstream,
        derived_status=lambda: DecisionStatus(2, 0, {}),
        produce=lambda: produced,
        event_fields={},
        options=FollowOptions(once=True),
        emit=lambda _event: None,
    )

    assert result.status.completed_samples == 2
    assert result.status.total_samples == 2


def test_follow_decisions_stops_cooperatively() -> None:
    status = MaterializationStatus(Path("source"), 1, 0, sealed=False)
    with pytest.raises(FollowCancelled):
        follow_decisions(
            upstream_status=lambda: status,
            derived_status=lambda: DecisionStatus(0, 0, {}),
            produce=lambda: pytest.fail("cancelled follower produced work"),
            event_fields={},
            options=FollowOptions(once=True),
            emit=lambda _event: None,
            stop_requested=lambda: True,
        )


class _Statuses:
    def __init__(self, value: MaterializationStatus) -> None:
        self.value = value

    def __call__(self) -> MaterializationStatus:
        return self.value
