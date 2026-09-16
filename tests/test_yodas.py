from __future__ import annotations

import inspect
from dataclasses import FrozenInstanceError
from unittest import mock

import pytest
from anydataset import AnyDataset, Source
from anydataset.presets import YODAS as YODASPreset

from zhuyin.datasets import yodas


def test_default_resource_is_frozen_and_pinned() -> None:
    resource = yodas.YODAS()
    dataset = resource.load()

    assert resource.revision == yodas.DEFAULT_REVISION
    assert resource.languages == ()
    assert resource.subset == "all"
    assert resource.caption == "all"
    assert isinstance(dataset, AnyDataset)
    assert dataset.spec.source is Source.HF
    assert dataset.spec.load_options == {
        "decode_audio": False,
        "data_files": {
            "train": (
                "hf://datasets/espnet/yodas"
                f"@{yodas.DEFAULT_REVISION}/data/*/audio/*.tar.gz",
            )
        },
        "revision": yodas.DEFAULT_REVISION,
    }
    with pytest.raises(FrozenInstanceError):
        resource.caption = "manual"  # type: ignore[misc]


def test_public_resource_exposes_only_logical_selection() -> None:
    assert set(inspect.signature(yodas.YODAS).parameters) == {
        "split",
        "languages",
        "subset",
        "caption",
        "revision",
    }
    assert not hasattr(yodas, "load")


def test_catalog_delegates_to_pinned_anydataset_contract() -> None:
    sentinel = object()
    resource = yodas.YODAS(
        languages=("en", "zh"),
        caption="manual",
        revision="b" * 40,
    )
    with mock.patch.object(YODASPreset, "catalog", return_value=sentinel) as catalog:
        assert resource.catalog() is sentinel

    catalog.assert_called_once_with(
        languages=("en", "zh"),
        subset="all",
        caption="manual",
        revision="b" * 40,
    )
