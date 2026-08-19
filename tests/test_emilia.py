from __future__ import annotations

import inspect
from dataclasses import FrozenInstanceError

import pytest
from anydataset import AnyDataset, Lang, Source

from zhuyin.datasets import emilia


def test_default_resource_is_frozen_and_excludes_yodas() -> None:
    resource = emilia.Emilia()
    dataset = resource.load()

    assert resource.split == "train"
    assert resource.languages == (Lang.EN, Lang.ZH)
    assert isinstance(dataset, AnyDataset)
    assert dataset.spec.source is Source.HF
    assert dataset.spec.path == "amphion/Emilia-Dataset"
    assert dataset.spec.split == "train"
    assert dataset.spec.load_options == {
        "data_files": {
            "train": (
                "Emilia/EN/*.tar",
                "Emilia/ZH/*.tar",
            )
        },
        "streaming": False,
    }
    with pytest.raises(FrozenInstanceError):
        resource.split = "test"  # type: ignore[misc]


def test_public_resource_keeps_yodas_and_streaming_private() -> None:
    assert set(inspect.signature(emilia.Emilia).parameters) == {
        "split",
        "languages",
        "revision",
    }


def test_resource_can_select_one_language() -> None:
    dataset = emilia.Emilia(languages=("en",)).load()

    assert dataset.spec.load_options["data_files"] == {
        "train": ("Emilia/EN/*.tar",)
    }
