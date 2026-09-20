"""Open the published model_v2 filter-generation accept set.

Decision catalogs are the current public path for ``Filter.MODEL_V2``. The full
zh-en model_v2 run that already exists under ``cache/filters/.../generations``
pre-dates that catalog format. This module rebinds that complete generation as a
lazy ``SelectionView`` over the pinned raw WMT19 universe so training can read
``accept`` without re-running Bicleaner.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from typing import TYPE_CHECKING

from anydataset.dataset import DatasetUniverse, SelectionView
from anydataset.filter._selection import selected_index
from anydataset.filter.cache.identity import filter_identity, filter_path, metadata
from anydataset.filter.cache.ready import ready_filter_generation
from anydataset.filter.cache.storage import read_partitions

from ._filter_policy import DEFAULT_FILTER_LABEL
from ._quality import model_v2_rule

if TYPE_CHECKING:
    from anydataset.dataset import MapStyleABC
    from anydataset.filter.types import _Index

    from .wmt19 import WMT19


class _PartitionIndexSelection:
    """Lazy Selection backed by a filter-generation partition index."""

    __slots__ = ("_allow_scan", "_index", "_universe")

    def __init__(
        self,
        universe: DatasetUniverse,
        index: _Index,
        *,
        allow_scan: bool = True,
    ) -> None:
        if not isinstance(universe, DatasetUniverse):
            raise TypeError("universe must be a DatasetUniverse.")
        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        self._universe = universe
        self._index = index
        self._allow_scan = allow_scan

    @property
    def universe(self) -> DatasetUniverse:
        return self._universe

    def contains(self, universe_index: int) -> bool:
        position = int(universe_index)
        if position < 0:
            position += len(self._universe)
        if position < 0 or position >= len(self._universe):
            raise IndexError("selection index out of range")
        offset = bisect_left(self._index, position)
        return offset < len(self._index) and int(self._index[offset]) == position

    def selected_index(self, position: int) -> int:
        count = len(self._index)
        index = int(position)
        if index < 0:
            index += count
        if index < 0 or index >= count:
            raise IndexError("selection index out of range")
        return int(self._index[index])

    def __len__(self) -> int:
        return len(self._index)

    def rebase(self, universe: DatasetUniverse) -> _PartitionIndexSelection:
        if universe is self._universe:
            return self
        raise ValueError("legacy model_v2 partition selection cannot rebase across universes.")


def open_legacy_model_v2(
    resource: WMT19,
    *,
    labels: Sequence[str] | str = DEFAULT_FILTER_LABEL,
) -> MapStyleABC:
    """Open selected labels from the ready model_v2 filter generation."""

    selected = (labels,) if isinstance(labels, str) else tuple(str(label) for label in labels)
    if not selected:
        raise ValueError("legacy model_v2 labels must be non-empty.")
    dataset = resource._dataset_factory()()
    dataset.prepare()
    rule = model_v2_rule()
    identity = filter_identity(dataset)
    expected = metadata(identity, len(dataset), rule)
    generation, reason = ready_filter_generation(
        filter_path(rule, identity),
        expected,
        metrics=True,
    )
    if generation is None:
        raise FileNotFoundError(
            f"legacy model_v2 filter generation is not ready: {reason or 'unknown reason'}"
        )
    try:
        partitions = read_partitions(generation.path)
        missing = [label for label in selected if label not in partitions]
        if missing:
            raise FileNotFoundError(
                "legacy model_v2 generation is missing partition labels: " + ", ".join(missing)
            )
        index = selected_index(partitions, selected)
        universe = DatasetUniverse(dataset)
        selection = _PartitionIndexSelection(universe, index, allow_scan=True)
        return SelectionView(
            universe,
            (selection,),
            resources=(generation,),
            allow_scan=True,
        )
    except BaseException:
        generation.lease.close()
        raise


__all__ = ["open_legacy_model_v2"]
