"""Bounded follower loop for workspace-derived materializations."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite

from anydataset.filter import DecisionStatus
from anydataset.store import MaterializationStatus


class FollowCancelled(RuntimeError):
    """Raised when a cooperative follower stop is requested."""


@dataclass(frozen=True)
class FollowOptions:
    """Execution policy for one upstream-to-derived follower."""

    max_new_samples: int | None = None
    once: bool = False
    poll_interval: float = 30.0
    recent_events: int = 16

    def __post_init__(self) -> None:
        if self.max_new_samples is not None and (
            isinstance(self.max_new_samples, bool)
            or not isinstance(self.max_new_samples, int)
            or self.max_new_samples <= 0
        ):
            raise ValueError("max_new_samples must be positive or None.")
        if not isinstance(self.once, bool):
            raise TypeError("once must be a boolean.")
        if (
            isinstance(self.poll_interval, bool)
            or not isinstance(self.poll_interval, (int, float))
            or not isfinite(self.poll_interval)
            or self.poll_interval <= 0
        ):
            raise ValueError("poll_interval must be positive.")
        if (
            isinstance(self.recent_events, bool)
            or not isinstance(self.recent_events, int)
            or self.recent_events <= 0
        ):
            raise ValueError("recent_events must be positive.")


@dataclass(frozen=True)
class FollowResult:
    """Bounded summary of one follower run."""

    status: MaterializationStatus
    iterations: int
    elapsed_seconds: float
    recent_events: tuple[Mapping[str, object], ...]


@dataclass(frozen=True)
class DecisionFollowResult:
    """Bounded summary of a decision follower over a growing source."""

    upstream_status: MaterializationStatus
    status: DecisionStatus
    iterations: int
    published_samples: int
    elapsed_seconds: float
    recent_events: tuple[Mapping[str, object], ...]


@dataclass(frozen=True)
class FollowTarget:
    """One independently committed upstream-to-derived binding."""

    key: str
    upstream_status: Callable[[], MaterializationStatus] = field(repr=False)
    derived_status: Callable[[], MaterializationStatus] = field(repr=False)
    produce: Callable[[int], MaterializationStatus] = field(repr=False)
    event_fields: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("follow target key must be a non-empty string.")
        if not callable(self.upstream_status):
            raise TypeError("follow target upstream_status must be callable.")
        if not callable(self.derived_status):
            raise TypeError("follow target derived_status must be callable.")
        if not callable(self.produce):
            raise TypeError("follow target produce must be callable.")
        if not isinstance(self.event_fields, Mapping):
            raise TypeError("follow target event_fields must be a mapping.")


@dataclass(frozen=True)
class MultiFollowResult:
    """Bounded summary of one fair multi-binding follower run."""

    statuses: Mapping[str, MaterializationStatus]
    iterations: int
    requested_samples: int
    elapsed_seconds: float
    recent_events: tuple[Mapping[str, object], ...]


def follow(
    *,
    upstream_status: Callable[[], MaterializationStatus],
    derived_status: Callable[[], MaterializationStatus],
    produce: Callable[[int], MaterializationStatus],
    event_fields: Mapping[str, object],
    options: FollowOptions,
    emit: Callable[[Mapping[str, object]], None],
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    stop_requested: Callable[[], bool] | None = None,
) -> FollowResult:
    """Follow committed upstream coverage without retaining an unbounded log."""

    started = clock()
    recent: deque[Mapping[str, object]] = deque(maxlen=options.recent_events)
    iteration = 0
    while True:
        _raise_if_stopped(stop_requested)
        iteration += 1
        upstream = upstream_status()
        before = derived_status()
        available = upstream.completed_samples - before.completed_samples
        if available < 0:
            raise RuntimeError(
                "derived coverage exceeds upstream coverage: "
                f"{before.completed_samples} > {upstream.completed_samples}."
            )
        requested = (
            min(available, options.max_new_samples)
            if options.max_new_samples is not None
            else available
        )
        should_seal = upstream.sealed and not before.sealed and requested == 0
        after = produce(requested if requested > 0 else 1) if requested or should_seal else before
        _raise_if_stopped(stop_requested)
        if requested > 0 and after.completed_samples <= before.completed_samples:
            raise RuntimeError(
                "derived materialization made no progress: "
                f"completed_samples stayed at {before.completed_samples}."
            )
        if should_seal and not after.sealed:
            raise RuntimeError("derived materialization did not seal after sealed upstream.")

        event = {
            **event_fields,
            "iteration": iteration,
            "upstream": status_value(upstream),
            "before": status_value(before),
            "after": status_value(after),
            "requested_samples": requested,
        }
        recent.append(event)
        emit(event)

        if after.sealed or options.once or options.max_new_samples is not None:
            return FollowResult(
                status=after,
                iterations=iteration,
                elapsed_seconds=clock() - started,
                recent_events=tuple(recent),
            )
        sleep(options.poll_interval)


def follow_many(
    targets: Sequence[FollowTarget],
    *,
    step_samples: int,
    options: FollowOptions,
    emit: Callable[[Mapping[str, object]], None],
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    stop_requested: Callable[[], bool] | None = None,
) -> MultiFollowResult:
    """Fairly follow independent bindings without coupling their index spaces."""

    selected = tuple(targets)
    if not selected:
        raise ValueError("follow_many requires at least one target.")
    keys = tuple(target.key for target in selected)
    if len(set(keys)) != len(keys):
        raise ValueError("follow target keys must be unique.")
    if isinstance(step_samples, bool) or not isinstance(step_samples, int) or step_samples <= 0:
        raise ValueError("step_samples must be positive.")

    started = clock()
    recent: deque[Mapping[str, object]] = deque(maxlen=options.recent_events)
    statuses: dict[str, MaterializationStatus] = {}
    requested_total = 0
    iteration = 0
    while True:
        _raise_if_stopped(stop_requested)
        iteration += 1
        made_progress = False
        statuses = {}
        for target in selected:
            remaining = (
                None
                if options.max_new_samples is None
                else max(options.max_new_samples - requested_total, 0)
            )
            after, requested, target_progress, event = _follow_many_target(
                target,
                step_samples=step_samples,
                remaining=remaining,
                iteration=iteration,
                stop_requested=stop_requested,
            )
            requested_total += requested
            made_progress = made_progress or target_progress
            statuses[target.key] = after
            recent.append(event)
            emit(event)

        if all(status.sealed for status in statuses.values()):
            break
        if options.once:
            break
        if options.max_new_samples is not None and (
            requested_total >= options.max_new_samples or not made_progress
        ):
            break
        if not made_progress:
            sleep(options.poll_interval)

    return MultiFollowResult(
        statuses=statuses,
        iterations=iteration,
        requested_samples=requested_total,
        elapsed_seconds=clock() - started,
        recent_events=tuple(recent),
    )


def _follow_many_target(
    target: FollowTarget,
    *,
    step_samples: int,
    remaining: int | None,
    iteration: int,
    stop_requested: Callable[[], bool] | None,
) -> tuple[MaterializationStatus, int, bool, Mapping[str, object]]:
    """Advance one target by at most one fair scheduling quantum."""

    _raise_if_stopped(stop_requested)
    upstream = target.upstream_status()
    before = target.derived_status()
    available = upstream.completed_samples - before.completed_samples
    if available < 0:
        raise RuntimeError(
            f"derived coverage for {target.key!r} exceeds upstream coverage: "
            f"{before.completed_samples} > {upstream.completed_samples}."
        )

    requested = min(available, step_samples)
    if remaining is not None:
        requested = min(requested, remaining)
    should_seal = upstream.sealed and not before.sealed and available == 0
    after = (
        target.produce(requested if requested > 0 else 1)
        if requested or should_seal
        else before
    )
    _raise_if_stopped(stop_requested)
    if requested > 0 and after.completed_samples <= before.completed_samples:
        raise RuntimeError(
            f"derived materialization for {target.key!r} made no progress: "
            f"completed_samples stayed at {before.completed_samples}."
        )
    if should_seal and not after.sealed:
        raise RuntimeError(
            f"derived materialization for {target.key!r} did not seal "
            "after sealed upstream."
        )

    event = {
        **target.event_fields,
        "target": target.key,
        "iteration": iteration,
        "upstream": status_value(upstream),
        "before": status_value(before),
        "after": status_value(after),
        "requested_samples": requested,
    }
    return after, requested, requested > 0 or should_seal, event


def follow_decisions(
    *,
    upstream_status: Callable[[], MaterializationStatus],
    derived_status: Callable[[], DecisionStatus],
    produce: Callable[[], DecisionStatus],
    event_fields: Mapping[str, object],
    options: FollowOptions,
    emit: Callable[[Mapping[str, object]], None],
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    stop_requested: Callable[[], bool] | None = None,
) -> DecisionFollowResult:
    """Follow decisions using a source watermark and exact coverage match."""

    started = clock()
    recent: deque[Mapping[str, object]] = deque(maxlen=options.recent_events)
    iteration = 0
    published_samples = 0
    previous_upstream: MaterializationStatus | None = None
    previous_derived: DecisionStatus | None = None

    while True:
        _raise_if_stopped(stop_requested)
        iteration += 1
        upstream = upstream_status()
        if (
            previous_upstream is not None
            and upstream.completed_samples < previous_upstream.completed_samples
        ):
            raise RuntimeError(
                "upstream coverage regressed: "
                f"{upstream.completed_samples} < {previous_upstream.completed_samples}."
            )
        before = derived_status()

        _validate_decision_coverage(before, upstream, phase="before")
        if (
            previous_derived is not None
            and before.completed_samples < previous_derived.completed_samples
        ):
            raise RuntimeError(
                "decision coverage regressed: "
                f"{before.completed_samples} < {previous_derived.completed_samples}."
            )
        available = upstream.completed_samples - before.completed_samples
        remaining = (
            None
            if options.max_new_samples is None
            else max(options.max_new_samples - published_samples, 0)
        )
        should_produce = available > 0 and (remaining is None or remaining > 0)
        after = before
        if should_produce:
            after = produce()
            _raise_if_stopped(stop_requested)
            # A live source may commit more samples while the producer is
            # running. Re-read its watermark before deciding whether this
            # iteration caught up or sealed the lineage.
            latest_upstream = upstream_status()
            if latest_upstream.completed_samples < upstream.completed_samples:
                raise RuntimeError(
                    "upstream coverage regressed during decision production: "
                    f"{latest_upstream.completed_samples} < "
                    f"{upstream.completed_samples}."
                )
            upstream = latest_upstream
            _validate_decision_coverage(after, None, phase="after")
            if after.completed_samples <= before.completed_samples:
                raise RuntimeError(
                    "decision materialization made no progress: "
                    f"completed_samples stayed at {before.completed_samples}."
                )
            published_samples += after.completed_samples - before.completed_samples

        previous_upstream = upstream
        previous_derived = after

        caught_up = (
            after.completed_samples == after.total_samples
            and after.total_samples == upstream.completed_samples
        )
        sealed = upstream.sealed and caught_up
        event = {
            **event_fields,
            "iteration": iteration,
            "upstream": status_value(upstream),
            "before": decision_status_value(before),
            "after": decision_status_value(after),
            "published_samples": after.completed_samples - before.completed_samples,
            "caught_up": caught_up,
            "sealed": sealed,
        }
        recent.append(event)
        emit(event)

        budget_exhausted = (
            options.max_new_samples is not None and published_samples >= options.max_new_samples
        )
        if sealed or options.once or budget_exhausted:
            return DecisionFollowResult(
                upstream_status=upstream,
                status=after,
                iterations=iteration,
                published_samples=published_samples,
                elapsed_seconds=clock() - started,
                recent_events=tuple(recent),
            )
        if caught_up:
            sleep(options.poll_interval)


def _validate_decision_coverage(
    status: DecisionStatus,
    upstream: MaterializationStatus | None,
    *,
    phase: str,
) -> None:
    if status.total_samples < 0 or status.completed_samples < 0:
        raise RuntimeError(f"decision {phase} status contains negative coverage.")
    if status.completed_samples > status.total_samples:
        raise RuntimeError(
            f"decision {phase} coverage exceeds its visible universe: "
            f"{status.completed_samples} > {status.total_samples}."
        )
    if upstream is not None and status.completed_samples > upstream.completed_samples:
        raise RuntimeError(
            f"decision {phase} coverage exceeds upstream coverage: "
            f"{status.completed_samples} > {upstream.completed_samples}."
        )


def _raise_if_stopped(stop_requested: Callable[[], bool] | None) -> None:
    if stop_requested is not None and stop_requested():
        raise FollowCancelled("follower cancellation requested.")


def status_value(status: MaterializationStatus) -> dict[str, object]:
    """Project public coverage fields without leaking a physical path."""

    return {
        "expected_samples": status.expected_samples,
        "completed_samples": status.completed_samples,
        "sealed": status.sealed,
    }


def decision_status_value(status: DecisionStatus) -> dict[str, object]:
    """Project decision coverage without exposing mapping implementation details."""

    return {
        "expected_samples": status.total_samples,
        "completed_samples": status.completed_samples,
        "counts": dict(status.counts),
    }


__all__ = [
    "DecisionFollowResult",
    "FollowOptions",
    "FollowCancelled",
    "FollowResult",
    "FollowTarget",
    "MultiFollowResult",
    "follow",
    "follow_decisions",
    "follow_many",
    "decision_status_value",
    "status_value",
]
