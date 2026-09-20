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

from zhuyin import env
from zhuyin.datasets import covost2
from zhuyin.datasets._tokenization import TokenizedView


def _row() -> dict[str, Any]:
    return {
        "audio": {"array": [0.0, 0.25], "sampling_rate": 16_000},
        "client_id": "speaker-7",
        "file": "clip.mp3",
        "sentence": "你好",
        "translation": "Hello",
        "id": "sample-1",
    }


def _audio(sample: Sample) -> AudioItem:
    return cast(AudioItem, sample[Role.SOURCE, Modality.AUDIO])


def _text(sample: Sample, role: Role) -> TextItem:
    return cast(TextItem, sample[role, Modality.TEXT])


def test_default_resource_is_frozen_and_constructs_pinned_lazy_dataset() -> None:
    resource = covost2.CoVoST2()
    dataset = resource.load()

    assert resource.split == "validation"
    assert resource.source_lang is Lang.ZH
    assert resource.target_lang is Lang.EN
    assert resource.revision == covost2.DEFAULT_DATASET_REVISION
    assert isinstance(dataset, AnyDataset)
    assert dataset.spec.source is Source.HF
    assert dataset.spec.path == "fixie-ai/covost2"
    assert dataset.spec.split == "validation"
    assert dataset.spec.load_options == {
        "config_name": "zh-CN_en",
        "revision": covost2.DEFAULT_DATASET_REVISION,
    }
    with pytest.raises(FrozenInstanceError):
        resource.split = "test"  # type: ignore[misc]


def test_public_resource_does_not_expose_hugging_face_load_options() -> None:
    assert set(inspect.signature(covost2.CoVoST2).parameters) == {
        "split",
        "source_lang",
        "target_lang",
        "revision",
    }
    assert not hasattr(covost2, "load")


def test_default_parser_returns_canonical_s2tt_sample_with_duration() -> None:
    sample = covost2.CoVoST2().load().parse_fn(_row())

    assert set(sample) == {
        (Role.SOURCE, Modality.AUDIO),
        (Role.SOURCE, Modality.TEXT),
        (Role.TARGET, Modality.TEXT),
    }
    audio = _audio(sample)
    source = _text(sample, Role.SOURCE)
    target = _text(sample, Role.TARGET)
    assert audio.views[AudioView.WAVEFORM] == ([0.0, 0.25], 16_000)
    assert audio.meta == {
        AudioMeta.DURATION: 2 / 16_000,
        AudioMeta.SPEAKER_ID: "speaker-7",
    }
    assert source.views[TextView.TEXT] == "你好"
    assert source.meta[TextMeta.LANG] is Lang.ZH
    assert target.views[TextView.TEXT] == "Hello"
    assert target.meta[TextMeta.LANG] is Lang.EN


def test_resource_normalizes_reverse_language_pair() -> None:
    dataset = covost2.CoVoST2(source_lang="EN", target_lang="zh_CN").load()
    sample = dataset.parse_fn(_row())

    assert dataset.spec.load_options["config_name"] == "en_zh-CN"
    assert _text(sample, Role.SOURCE).meta[TextMeta.LANG] is Lang.EN
    assert _text(sample, Role.TARGET).meta[TextMeta.LANG] is Lang.ZH


def test_resource_normalizes_regional_covost_language() -> None:
    dataset = covost2.CoVoST2(source_lang=Lang.SV, target_lang=Lang.EN).load()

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
    dataset = covost2.CoVoST2().load()

    assert calls == []
    assert _text(dataset[0], Role.TARGET).views[TextView.TEXT] == "Hello"
    assert _text(dataset[0], Role.TARGET).views[TextView.TEXT] == "Hello"
    assert len(calls) == 1
    assert calls[0][0] is dataset.spec
    assert calls[0][1].is_dir()


def test_resource_rejects_nonexistent_language_pair() -> None:
    with pytest.raises(ValueError, match="unsupported CoVoST2 language pair"):
        covost2.CoVoST2(source_lang=Lang.ZH, target_lang=Lang.DE).load()


def test_resource_rejects_upstream_language_missing_from_canonical_lang() -> None:
    with pytest.raises(ValueError, match="cannot be represented"):
        covost2.CoVoST2(source_lang="cy", target_lang=Lang.EN).load()


@pytest.mark.parametrize("split", ["dev", "", 3])
def test_resource_rejects_invalid_split(split: object) -> None:
    error = TypeError if not isinstance(split, str) else ValueError
    with pytest.raises(error, match="CoVoST2 split"):
        covost2.CoVoST2(split=split).load()  # type: ignore[arg-type]


@pytest.mark.parametrize("revision", ["", "   ", 3])
def test_resource_rejects_invalid_revision(revision: object) -> None:
    error = TypeError if not isinstance(revision, str) else ValueError
    with pytest.raises(error, match="CoVoST2 revision"):
        covost2.CoVoST2(revision=revision).load()  # type: ignore[arg-type]


def test_tokenize_binds_s2tt_keep_schema_under_covost2_tokenized_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("STATIC_HOME", str(tmp_path))
    resource = covost2.CoVoST2(split="test")
    view = resource.tokenize("bicodec")

    assert isinstance(view, TokenizedView)
    assert resource.config_name == "zh-CN_en"
    binding = view._binding()
    assert binding.output_dir == (
        tmp_path / "datasets" / "covost2_tokenized" / "bicodec" / "zh-CN_en" / "test"
    )
    # Staging is declared on the scratch side, so it follows the asset
    # declaration instead of the published root's home.
    assert binding.staging_dir == (
        env.asset_root("covost2/tokenized/staging") / "bicodec" / "zh-CN_en" / "test"
    )
    assert binding.dataset_id == "zh-CN_en-test"
    assert binding.split == "test"
    assert set(binding.keep_schema or ()) == {
        (Role.SOURCE, Modality.TEXT),
        (Role.TARGET, Modality.TEXT),
    }
    assert binding.schema is not None
    assert set(binding.schema) == {
        (Role.SOURCE, Modality.AUDIO),
        (Role.SOURCE, Modality.TEXT),
        (Role.TARGET, Modality.TEXT),
    }
    assert AudioView.BICODEC in binding.schema[Role.SOURCE, Modality.AUDIO].views
