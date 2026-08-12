"""Bounded follower loop for workspace-derived materializations."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isfinite

from anydataset.store import MaterializationStatus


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
) -> FollowResult:
    """Follow committed upstream coverage without retaining an unbounded log."""

    started = clock()
    recent: deque[Mapping[str, object]] = deque(maxlen=options.recent_events)
    iteration = 0
    while True:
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


def status_value(status: MaterializationStatus) -> dict[str, object]:
    """Project public coverage fields without leaking a physical path."""

    return {
        "expected_samples": status.expected_samples,
        "completed_samples": status.completed_samples,
        "sealed": status.sealed,
    }


__all__ = ["FollowOptions", "FollowResult", "follow", "status_value"]
