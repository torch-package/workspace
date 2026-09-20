from __future__ import annotations

import pytest
from anydataset.dataset import DatasetUniverse, MapStyleABC
from anydataset.types import Sample

from zhuyin.datasets.wmt19._legacy_model_v2 import _PartitionIndexSelection


class _Universe(MapStyleABC):
    """Minimal universe stub carrying the sample lineage the canonical API needs."""

    def __len__(self) -> int:
        return 10

    def __getitem__(self, index: int) -> Sample:
        raise IndexError(index)

    def sample_id(self, index: int) -> str:
        return f"sample-{index}"


def test_partition_index_selection_membership() -> None:
    universe = DatasetUniverse(_Universe())
    selection = _PartitionIndexSelection(universe, (1, 3, 4))

    assert len(selection) == 3
    assert selection.contains(1)
    assert not selection.contains(2)
    assert selection.selected_index(1) == 3
    assert selection.selected_index(-1) == 4


def test_open_legacy_model_v2_rejects_empty_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zhuyin.datasets.wmt19 import wmt19 as module

    with pytest.raises(ValueError, match="labels must be non-empty"):
        module.load_legacy_model_v2(labels=())
