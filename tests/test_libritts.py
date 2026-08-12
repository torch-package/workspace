from __future__ import annotations

import inspect
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, cast

import pytest
from anydataset import AnyDataset, Lang, Source, Spec
from anydataset.dataset.source import huggingface as hf_source
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextView,
)

from zhuyin.datasets import libritts


def _row() -> dict[str, Any]:
    return {
        "audio": {"array": [0.0, -0.25], "sampling_rate": 24_000},
        "text_normalized": "How quickly he disappeared!",
        "text_original": "How quickly he disappeared!",
        "speaker_id": "3081",
        "path": "sample.wav",
        "chapter_id": "166546",
        "id": "3081_166546_000028_000002",
    }


def _audio(sample: Sample) -> AudioItem:
    return cast(AudioItem, sample[Role.DEFAULT, Modality.AUDIO])


def _text(sample: Sample) -> TextItem:
    return cast(TextItem, sample[Role.DEFAULT, Modality.TEXT])


def test_default_resource_is_frozen_and_constructs_pinned_lazy_dataset() -> None:
    resource = libritts.LibriTTS()
    dataset = resource.load()

    assert resource.split == "dev-clean"
    assert resource.revision == libritts.DEFAULT_DATASET_REVISION
    assert isinstance(dataset, AnyDataset)
    assert dataset.spec.source is Source.HF
    assert dataset.spec.path == "mythicinfinity/libritts"
    assert dataset.spec.split == "dev.clean"
    assert dataset.spec.load_options == {
        "config_name": "dev",
        "revision": libritts.DEFAULT_DATASET_REVISION,
    }
    with pytest.raises(FrozenInstanceError):
        resource.split = "test-clean"  # type: ignore[misc]


def test_public_resource_does_not_expose_hugging_face_load_options() -> None:
    assert set(inspect.signature(libritts.LibriTTS).parameters) == {
        "split",
        "revision",
    }
    assert not hasattr(libritts, "load")


def test_default_parser_returns_canonical_tts_sample_with_duration() -> None:
    sample = libritts.LibriTTS().load().parse_fn(_row())

    assert set(sample) == {
        (Role.DEFAULT, Modality.AUDIO),
        (Role.DEFAULT, Modality.TEXT),
    }
    audio = _audio(sample)
    text = _text(sample)
    assert audio.views[AudioView.WAVEFORM] == ([0.0, -0.25], 24_000)
    assert audio.meta == {
        AudioMeta.DURATION: 2 / 24_000,
        AudioMeta.SPEAKER_ID: "3081",
    }
    assert text.views == {TextView.TEXT: "How quickly he disappeared!"}
    assert text.meta == {TextMeta.LANG: Lang.EN}


@pytest.mark.parametrize(
    ("split", "hf_split", "config_name"),
    [
        ("dev-clean", "dev.clean", "dev"),
        ("dev-other", "dev.other", "other"),
        ("test-clean", "test.clean", "clean"),
        ("test-other", "test.other", "other"),
        ("train-clean-100", "train.clean.100", "clean"),
        ("train-clean-360", "train.clean.360", "clean"),
        ("train-other-500", "train.other.500", "other"),
    ],
)
def test_resource_maps_every_official_split(
    split: str,
    hf_split: str,
    config_name: str,
) -> None:
    dataset = libritts.LibriTTS(split=split).load()

    assert dataset.spec.split == hf_split
    assert dataset.spec.load_options["config_name"] == config_name


def test_first_index_access_prepares_hugging_face_source_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[tuple[Spec, Path]] = []

    def prepare(spec: Spec, cache_path: Path) -> list[dict[str, Any]]:
        calls.append((spec, cache_path))
        return [_row()]

    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path))
    monkeypatch.setattr(hf_source, "_prepare_hf", prepare)
    dataset = libritts.LibriTTS().load()

    assert calls == []
    assert _text(dataset[0]).views[TextView.TEXT].startswith("How")
    assert _text(dataset[0]).views[TextView.TEXT].startswith("How")
    assert len(calls) == 1
    assert calls[0][0] is dataset.spec
    assert calls[0][1].is_dir()


@pytest.mark.parametrize("split", ["dev.clean", "train", "", 3])
def test_resource_rejects_invalid_split(split: object) -> None:
    error = TypeError if not isinstance(split, str) else ValueError
    with pytest.raises(error, match="LibriTTS split"):
        libritts.LibriTTS(split=split).load()  # type: ignore[arg-type]


@pytest.mark.parametrize("revision", ["", "   ", 3])
def test_resource_rejects_invalid_revision(revision: object) -> None:
    error = TypeError if not isinstance(revision, str) else ValueError
    with pytest.raises(error, match="LibriTTS revision"):
        libritts.LibriTTS(revision=revision).load()  # type: ignore[arg-type]
