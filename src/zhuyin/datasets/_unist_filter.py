"""Deterministic CPU filtering rules for the UniST source rows."""

from __future__ import annotations

import operator
from collections.abc import Mapping
from typing import Any

from anydataset.dataset import MapStyleABC

UNIST_FILTER_REVISION = "target-bicodec-nonempty-v1"


def target_bicodec_nonempty(row: Mapping[str, Any]) -> bool:
    """Return whether one raw UniST row has target BiCodec semantic codes."""

    value = row.get("target_bicodec")
    return value is not None and len(value) > 0


def filter_rows(dataset: Any) -> list[int]:
    """Return accepted raw row indexes without changing the source cache."""

    return [
        index
        for index in range(len(dataset))
        if target_bicodec_nonempty(dataset[index])
    ]


class LazyFilteredView(MapStyleABC):
    """Map-style view that computes accepted raw indexes on first access."""

    def __init__(self, dataset: MapStyleABC) -> None:
        self._dataset = dataset
        self._indices: tuple[int, ...] | None = None
        self._closed = False

    @property
    def dataset(self) -> MapStyleABC:
        self._ensure_open()
        return self._dataset

    @property
    def indices(self) -> tuple[int, ...]:
        self._ensure_indices()
        assert self._indices is not None
        return self._indices

    def __getattr__(self, name: str) -> Any:
        return getattr(self._dataset, name)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Any:
        position = operator.index(index)
        indices = self.indices
        if position < 0:
            position += len(indices)
        if position < 0 or position >= len(indices):
            raise IndexError("UniST filtered view index out of range")
        return self._dataset[indices[position]]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._dataset, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> LazyFilteredView:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def _ensure_indices(self) -> None:
        self._ensure_open()
        if self._indices is None:
            self._indices = tuple(filter_rows(self._dataset.dataset))

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("UniST filtered view is closed.")


__all__ = [
    "LazyFilteredView",
    "UNIST_FILTER_REVISION",
    "filter_rows",
    "target_bicodec_nonempty",
]
