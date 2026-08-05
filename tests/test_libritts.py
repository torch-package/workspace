from __future__ import annotations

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
    return cast(AudioItem, sample[(Role.DEFAULT, Modality.AUDIO)])


def _text(sample: Sample) -> TextItem:
    return cast(TextItem, sample[(Role.DEFAULT, Modality.TEXT)])


def test_load_constructs_lazy_default_anydataset() -> None:
    dataset = libritts.load()

    assert isinstance(dataset, AnyDataset)
    assert dataset.spec.source is Source.HF
    assert dataset.spec.path == "mythicinfinity/libritts"
    assert dataset.spec.split == "dev.clean"
    assert dataset.spec.load_options == {
        "config_name": "dev",
        "revision": libritts.DEFAULT_DATASET_REVISION,
    }


def test_default_parser_returns_canonical_tts_sample() -> None:
    sample = libritts.load().parse_fn(_row())

    assert set(sample) == {
        (Role.DEFAULT, Modality.AUDIO),
        (Role.DEFAULT, Modality.TEXT),
    }
    audio = _audio(sample)
    text = _text(sample)
    assert audio.views[AudioView.WAVEFORM] == ([0.0, -0.25], 24_000)
    assert audio.meta[AudioMeta.SPEAKER_ID] == "3081"
    assert text.views[TextView.TEXT] == "How quickly he disappeared!"
    assert text.meta[TextMeta.LANG] is Lang.EN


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
def test_load_maps_official_split_to_minimal_hugging_face_config(
    split: str,
    hf_split: str,
    config_name: str,
) -> None:
    dataset = libritts.load(split=split)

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
    dataset = libritts.load()

    assert calls == []
    assert _text(dataset[0]).views[TextView.TEXT].startswith("How")
    assert _text(dataset[0]).views[TextView.TEXT].startswith("How")
    assert len(calls) == 1
    assert calls[0][0] is dataset.spec
    assert calls[0][1].is_dir()


@pytest.mark.parametrize("split", ["dev.clean", "train", "", 3])
def test_load_rejects_invalid_split(split: object) -> None:
    error = TypeError if not isinstance(split, str) else ValueError
    with pytest.raises(error, match="LibriTTS split"):
        libritts.load(split=split)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "name",
    [
        "cache_dir",
        "config_name",
        "data_dir",
        "data_files",
        "name",
        "streaming",
        "trust_remote_code",
    ],
)
def test_load_rejects_reserved_hugging_face_options(name: str) -> None:
    options: dict[str, Any] = {name: False}
    with pytest.raises(ValueError, match=name):
        libritts.load(**options)


@pytest.mark.parametrize("revision", ["", "   "])
def test_load_rejects_empty_revision(revision: str) -> None:
    with pytest.raises(ValueError, match="revision"):
        libritts.load(revision=revision)


def test_load_rejects_non_string_revision() -> None:
    with pytest.raises(TypeError, match="revision"):
        libritts.load(revision=3)  # type: ignore[arg-type]
