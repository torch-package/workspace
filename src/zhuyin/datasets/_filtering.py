"""Compose immutable workspace resources with committed decision selections.

The helpers in this module keep filter execution separate from physical
transform factories. Every rule binds to the complete fixed input prefix
through ``FilterRule.bind()``; loading only joins already committed decisions
and accumulates ordered selection intersections at the returned boundary.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from anydataset.dataset import MapStyleABC
from anydataset.filter import FilterLabel, FilterRule

DatasetFactory = Callable[[], Any]


@dataclass(frozen=True)
class FilterBinding:
    """One immutable rule and its selected labels."""

    rule: FilterRule
    labels: tuple[FilterLabel, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.rule, FilterRule):
            raise TypeError("filter rule must be an anydataset FilterRule.")


@dataclass(frozen=True)
class OpenedDatasetFactory:
    """Narrow single-process factory for the next decision stage."""

    dataset: MapStyleABC

    def __call__(self) -> MapStyleABC:
        return self.dataset


@dataclass(frozen=True)
class FilteredFactory:
    """Open a base universe and attach fixed committed decision prefixes."""

    dataset_factory: DatasetFactory
    filters: tuple[FilterBinding, ...]

    def __call__(self) -> MapStyleABC:
        dataset = self.dataset_factory()
        if not isinstance(dataset, MapStyleABC):
            raise TypeError("filtered workspace resources require a map-style dataset.")
        for binding in self.filters:
            decisions = binding.rule.bind(
                dataset_factory=OpenedDatasetFactory(dataset),
                labels=binding.labels,
            )
            dataset = decisions.open()
        return dataset


def bind_filter(
    rule: FilterRule,
    labels: FilterLabel | Sequence[FilterLabel] | None,
) -> FilterBinding:
    return FilterBinding(rule, normalized_labels(labels))


def normalized_labels(
    labels: FilterLabel | Sequence[FilterLabel] | None,
) -> tuple[FilterLabel, ...] | None:
    if labels is None:
        return None
    values = (labels,) if isinstance(labels, (bool, str, Enum)) else tuple(labels)
    if not values:
        raise ValueError("filter labels must not be empty.")
    return values


def selection_factory(
    dataset_factory: DatasetFactory,
    filters: tuple[FilterBinding, ...],
) -> FilteredFactory | None:
    if not filters:
        return None
    return FilteredFactory(dataset_factory, filters)


__all__ = [
    "FilterBinding",
    "FilteredFactory",
    "bind_filter",
    "normalized_labels",
    "selection_factory",
]
