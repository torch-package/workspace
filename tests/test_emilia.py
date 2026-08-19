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
    assert resource.language is None
    assert resource.subset == "emilia"
    assert isinstance(dataset, AnyDataset)
    assert dataset.spec.source is Source.HF
    assert dataset.spec.path == "amphion/Emilia-Dataset"
    assert dataset.spec.split == "train"
    assert dataset.spec.load_options == {
        "data_files": {
            "train": ("Emilia/**/*.tar",)
        },
        "streaming": False,
    }
    with pytest.raises(FrozenInstanceError):
        resource.split = "test"  # type: ignore[misc]


def test_public_resource_keeps_yodas_and_streaming_private() -> None:
    assert set(inspect.signature(emilia.Emilia).parameters) == {
        "split",
        "language",
        "subset",
        "revision",
    }


def test_resource_keeps_split_and_language_independent() -> None:
    dataset = emilia.Emilia(
        split="validation",
        language=Lang.EN,
        subset="emilia",
        revision="revision-1",
    ).load()

    assert dataset.spec.split == "validation"
    assert dataset.spec.load_options == {
        "data_files": {"validation": ("Emilia/EN/*.tar",)},
        "revision": "revision-1",
        "streaming": False,
    }
