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

from zhuyin.datasets import emilia


def _row() -> dict[str, Any]:
    return {
        "__key__": "EN_B00000_S00000_W000000",
        "__url__": "Emilia/EN/EN-B00000.tar",
        "mp3": {
            "path": "EN_B00000_S00000_W000000.mp3",
            "array": [0.0, 0.25],
            "sampling_rate": 24_000,
        },
        "json": {
            "id": "EN_B00000_S00000_W000000",
            "wav": "EN_B00000/mp3/EN_B00000_S00000_W000000.mp3",
            "text": "The railroad is not finished yet.",
            "duration": 6.264,
            "speaker": "EN_B00000_S00000",
            "language": "en",
            "dnsmos": 3.2927,
        },
    }


def _audio(sample: Sample) -> AudioItem:
    return cast(AudioItem, sample[Role.DEFAULT, Modality.AUDIO])


def _text(sample: Sample) -> TextItem:
    return cast(TextItem, sample[Role.DEFAULT, Modality.TEXT])


def test_default_resource_is_frozen_and_constructs_upstream_lazy_dataset() -> None:
    resource = emilia.Emilia()
    dataset = cast("AnyDataset", resource.load())

    assert resource.split == "train"
    assert resource.language is None
    assert resource.subset == "all"
    assert resource.revision is None
    assert isinstance(dataset, AnyDataset)
    assert dataset.spec.source is Source.HF
    assert dataset.spec.path == "amphion/Emilia-Dataset"
    assert dataset.spec.split == "train"
    assert dataset.spec.load_options == {"streaming": False}
    with pytest.raises(FrozenInstanceError):
        resource.language = Lang.EN  # type: ignore[misc]


def test_public_resource_hides_hugging_face_load_options() -> None:
    assert set(inspect.signature(emilia.Emilia).parameters) == {
        "split",
        "language",
        "subset",
        "revision",
        "filters",
    }
    assert not hasattr(emilia, "load")


def test_resource_selects_language_edition_and_revision() -> None:
    dataset = emilia.Emilia(
        language="DE",
        subset="emilia",
        revision="revision-1",
    ).load()

    assert cast("AnyDataset", dataset).spec.load_options == {
        "streaming": False,
        "data_files": {"train": ("Emilia/DE/*.tar",)},
        "revision": "revision-1",
    }


def test_default_parser_returns_canonical_speech_sample() -> None:
    sample = cast("AnyDataset", emilia.Emilia().load()).parse_fn(_row())

    assert set(sample) == {
        (Role.DEFAULT, Modality.AUDIO),
        (Role.DEFAULT, Modality.TEXT),
    }
    audio = _audio(sample)
    text = _text(sample)
    assert audio.views[AudioView.WAVEFORM] == ([0.0, 0.25], 24_000)
    assert audio.meta == {
        AudioMeta.DURATION: 6.264,
        AudioMeta.SPEAKER_ID: "EN_B00000_S00000",
    }
    assert text.views == {TextView.TEXT: "The railroad is not finished yet."}
    assert text.meta == {TextMeta.LANG: Lang.EN}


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
    dataset = cast("AnyDataset", emilia.Emilia(language=Lang.EN, subset="emilia").load())

    assert calls == []
    assert _text(dataset[0]).views[TextView.TEXT].startswith("The railroad")
    assert _text(dataset[0]).views[TextView.TEXT].startswith("The railroad")
    assert len(calls) == 1
    assert calls[0][0] is dataset.spec
    assert calls[0][1].is_dir()


@pytest.mark.parametrize("split", ["", " ", 3])
def test_resource_rejects_invalid_split(split: object) -> None:
    error = TypeError if not isinstance(split, str) else ValueError
    with pytest.raises(error, match="Emilia split"):
        emilia.Emilia(split=split).load()  # type: ignore[arg-type]


@pytest.mark.parametrize("revision", ["", " ", 3])
def test_resource_rejects_invalid_revision(revision: object) -> None:
    error = TypeError if not isinstance(revision, str) else ValueError
    with pytest.raises(error, match="Emilia revision"):
        emilia.Emilia(revision=revision).load()  # type: ignore[arg-type]


def test_resource_rejects_invalid_language_and_subset() -> None:
    with pytest.raises(ValueError, match="unsupported Emilia language"):
        emilia.Emilia(language="es").load()
    with pytest.raises(ValueError, match="Emilia subset"):
        emilia.Emilia(subset="unknown").load()
