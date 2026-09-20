from __future__ import annotations

import inspect
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, cast

import pytest
import torch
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
from zhuyin.datasets import seed_tts
from zhuyin.datasets._tokenization import TokenizedView


def _row() -> dict[str, Any]:
    return {
        "id": "common_voice_zh-CN_123",
        "prompt_text": "这是参考文本。",
        "prompt_audio": {"array": [0.0, -0.25], "sampling_rate": 16_000},
        "target_text": "这是待合成文本。",
    }


def _source_audio(sample: Sample) -> AudioItem:
    return cast(AudioItem, sample[Role.SOURCE, Modality.AUDIO])


def _source_text(sample: Sample) -> TextItem:
    return cast(TextItem, sample[Role.SOURCE, Modality.TEXT])


def _target_text(sample: Sample) -> TextItem:
    return cast(TextItem, sample[Role.TARGET, Modality.TEXT])


def test_default_resource_is_frozen_and_constructs_pinned_lazy_dataset() -> None:
    resource = seed_tts.SeedTTS()
    dataset = resource.load()

    assert resource.split == "test_zh"
    assert resource.revision == seed_tts.DEFAULT_DATASET_REVISION
    assert isinstance(dataset, AnyDataset)
    assert dataset.spec.source is Source.HF
    assert dataset.spec.path == "yuekai/seed_tts"
    assert dataset.spec.split == "test_zh"
    assert dataset.spec.load_options == {
        "revision": seed_tts.DEFAULT_DATASET_REVISION,
        "trust_remote_code": True,
    }
    with pytest.raises(FrozenInstanceError):
        resource.split = "test_en"  # type: ignore[misc]


def test_public_resource_does_not_expose_hugging_face_load_options() -> None:
    assert set(inspect.signature(seed_tts.SeedTTS).parameters) == {
        "split",
        "revision",
    }
    assert not hasattr(seed_tts, "load")


def test_default_parser_returns_prompt_and_target_without_target_audio() -> None:
    sample = seed_tts.SeedTTS().load().parse_fn(_row())

    assert set(sample) == {
        (Role.SOURCE, Modality.AUDIO),
        (Role.SOURCE, Modality.TEXT),
        (Role.TARGET, Modality.TEXT),
    }
    audio = _source_audio(sample)
    prompt = _source_text(sample)
    target = _target_text(sample)
    waveform, sample_rate = audio.views[AudioView.WAVEFORM]
    # The canonical AnyDataset HF parser decodes audio columns to plain lists.
    assert torch.equal(torch.tensor(waveform), torch.tensor([0.0, -0.25]))
    assert sample_rate == 16_000
    assert audio.meta == {AudioMeta.DURATION: 2 / 16_000}
    assert prompt.views == {TextView.TEXT: "这是参考文本。"}
    assert prompt.meta == {TextMeta.LANG: Lang.ZH}
    assert target.views == {TextView.TEXT: "这是待合成文本。"}
    assert target.meta == {TextMeta.LANG: Lang.ZH}


@pytest.mark.parametrize(
    ("split", "language"),
    [
        ("test_en", Lang.EN),
        ("test_zh", Lang.ZH),
        ("test_hard", Lang.ZH),
        ("wenetspeech4tts", Lang.ZH),
    ],
)
def test_resource_maps_every_official_split(split: str, language: Lang) -> None:
    dataset = seed_tts.SeedTTS(split=split).load()

    assert dataset.spec.split == split
    sample = dataset.parse_fn(_row())
    assert _source_text(sample).meta == {TextMeta.LANG: language}
    assert _target_text(sample).meta == {TextMeta.LANG: language}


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
    dataset = seed_tts.SeedTTS().load()

    assert calls == []
    assert _target_text(dataset[0]).views[TextView.TEXT].startswith("这是待合成")
    assert _target_text(dataset[0]).views[TextView.TEXT].startswith("这是待合成")
    assert len(calls) == 1
    assert calls[0][0] is dataset.spec
    assert calls[0][1].is_dir()


@pytest.mark.parametrize("split", ["test.en", "train", "", 3])
def test_resource_rejects_invalid_split(split: object) -> None:
    error = TypeError if not isinstance(split, str) else ValueError
    with pytest.raises(error, match="Seed-TTS split"):
        seed_tts.SeedTTS(split=split).load()  # type: ignore[arg-type]


@pytest.mark.parametrize("revision", ["", "   ", 3])
def test_resource_rejects_invalid_revision(revision: object) -> None:
    error = TypeError if not isinstance(revision, str) else ValueError
    with pytest.raises(error, match="Seed-TTS revision"):
        seed_tts.SeedTTS(revision=revision).load()  # type: ignore[arg-type]


def test_tokenize_binds_prompt_keep_schema_under_seed_tts_tokenized_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("STATIC_HOME", str(tmp_path))
    resource = seed_tts.SeedTTS(split="test_en")
    view = resource.tokenize("longcat")

    assert isinstance(view, TokenizedView)
    binding = view._binding()
    assert binding.output_dir == (
        tmp_path / "datasets" / "seed_tts_tokenized" / "longcat" / "test_en"
    )
    # Staging is declared on the scratch side, so it follows the asset
    # declaration instead of the published root's home.
    assert binding.staging_dir == (
        env.asset_root("seed_tts/tokenized/staging") / "longcat" / "test_en"
    )
    assert binding.dataset_id == "seed-tts-test_en"
    assert binding.split == "test_en"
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
    assert AudioView.LONGCAT in binding.schema[Role.SOURCE, Modality.AUDIO].views
    assert AudioMeta.DURATION in binding.schema[Role.SOURCE, Modality.AUDIO].meta
    assert AudioMeta.SPEAKER_ID not in binding.schema[Role.SOURCE, Modality.AUDIO].meta
