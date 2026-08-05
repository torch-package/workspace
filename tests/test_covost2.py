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

from zhuyin.datasets import covost2


def _row() -> dict[str, Any]:
    return {
        "audio": {"array": [0.0, 0.25], "sampling_rate": 16_000},
        "client_id": "speaker-7",
        "file": "clip.mp3",
        "sentence": "你好",
        "translation": "Hello",
        "id": "sample-1",
    }


def _audio(sample: Sample, role: Role = Role.SOURCE) -> AudioItem:
    return cast(AudioItem, sample[(role, Modality.AUDIO)])


def _text(sample: Sample, role: Role) -> TextItem:
    return cast(TextItem, sample[(role, Modality.TEXT)])


def test_load_constructs_lazy_default_anydataset() -> None:
    dataset = covost2.load()

    assert isinstance(dataset, AnyDataset)
    assert dataset.spec.source is Source.HF
    assert dataset.spec.path == "fixie-ai/covost2"
    assert dataset.spec.split == "validation"
    assert dataset.spec.load_options == {
        "config_name": "zh-CN_en",
        "revision": covost2.DEFAULT_DATASET_REVISION,
    }


def test_default_parser_returns_canonical_s2tt_sample() -> None:
    sample = covost2.load().parse_fn(_row())

    assert set(sample) == {
        (Role.SOURCE, Modality.AUDIO),
        (Role.SOURCE, Modality.TEXT),
        (Role.TARGET, Modality.TEXT),
    }
    audio = _audio(sample)
    source = _text(sample, Role.SOURCE)
    target = _text(sample, Role.TARGET)
    assert audio.views[AudioView.WAVEFORM] == ([0.0, 0.25], 16_000)
    assert audio.meta[AudioMeta.SPEAKER_ID] == "speaker-7"
    assert source.views[TextView.TEXT] == "你好"
    assert source.meta[TextMeta.LANG] is Lang.ZH
    assert target.views[TextView.TEXT] == "Hello"
    assert target.meta[TextMeta.LANG] is Lang.EN


def test_load_normalizes_reverse_language_pair() -> None:
    dataset = covost2.load(source_lang="EN", target_lang="zh_CN")
    sample = dataset.parse_fn(_row())

    assert dataset.spec.load_options["config_name"] == "en_zh-CN"
    assert _text(sample, Role.SOURCE).meta[TextMeta.LANG] is Lang.EN
    assert _text(sample, Role.TARGET).meta[TextMeta.LANG] is Lang.ZH


def test_load_normalizes_regional_covost_language() -> None:
    dataset = covost2.load(source_lang=Lang.SV, target_lang=Lang.EN)

    assert dataset.spec.load_options["config_name"] == "sv-SE_en"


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
    dataset = covost2.load()

    assert calls == []
    assert _text(dataset[0], Role.TARGET).views[TextView.TEXT] == "Hello"
    assert _text(dataset[0], Role.TARGET).views[TextView.TEXT] == "Hello"
    assert len(calls) == 1
    assert calls[0][0] is dataset.spec
    assert calls[0][1].is_dir()


def test_load_rejects_nonexistent_language_pair() -> None:
    with pytest.raises(ValueError, match="unsupported CoVoST2 language pair"):
        covost2.load(source_lang=Lang.ZH, target_lang=Lang.DE)


def test_load_rejects_upstream_language_missing_from_canonical_lang() -> None:
    with pytest.raises(ValueError, match="cannot be represented"):
        covost2.load(source_lang="cy", target_lang=Lang.EN)


@pytest.mark.parametrize("split", ["dev", "", 3])
def test_load_rejects_invalid_split(split: object) -> None:
    error = TypeError if not isinstance(split, str) else ValueError
    with pytest.raises(error, match="CoVoST2 split"):
        covost2.load(split=split)  # type: ignore[arg-type]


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
        covost2.load(**options)


@pytest.mark.parametrize("revision", ["", "   "])
def test_load_rejects_empty_revision(revision: str) -> None:
    with pytest.raises(ValueError, match="revision"):
        covost2.load(revision=revision)


def test_load_rejects_non_string_revision() -> None:
    with pytest.raises(TypeError, match="revision"):
        covost2.load(revision=3)  # type: ignore[arg-type]
