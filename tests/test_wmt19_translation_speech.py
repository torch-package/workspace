from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from anydataset import Lang
from anydataset.dataset import MapStyleABC
from anydataset.dataset.speaker import speaker_for_index
from anydataset.provider import TranslationProviderFactory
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

from zhuyin.datasets.wmt19 import translation as translation_module
from zhuyin.datasets.wmt19 import translation_speech_dataset, translations
from zhuyin.datasets.wmt19.translation_speech import (
    DEFAULT_SPEAKER_SEED,
    WMT19TranslationSpeech,
)


class _Pairs(MapStyleABC):
    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> Sample:
        return {
            (Role.SOURCE, Modality.TEXT): _text(f"zh-{index}", Lang.ZH),
            (Role.TARGET, Modality.TEXT): _text(f"en-{index}", Lang.EN),
        }

    def sample_id(self, index: int) -> str:
        return f"pair-{index}"


@dataclass(frozen=True)
class _TranslationBackendFactory:
    def __call__(self, _device: str) -> _TranslationBackend:
        return _TranslationBackend()


@dataclass(frozen=True)
class _TranslationBackend:
    def translate(
        self,
        texts: Sequence[str],
        source_languages: Sequence[Lang],
        target_languages: Sequence[Lang],
    ) -> Sequence[str]:
        assert len(texts) == len(source_languages) == len(target_languages)
        return tuple(
            f"{target.value}:{text}" for text, target in zip(texts, target_languages, strict=True)
        )


@dataclass(frozen=True)
class _SpeechProviderFactory:
    output = AudioView.WAVEFORM
    provider_id = "test-qwen-speech-v1"

    def __call__(self, _device: str) -> _SpeechProvider:
        return _SpeechProvider()


@dataclass(frozen=True)
class _SpeechProvider:
    output = AudioView.WAVEFORM

    def __call__(self, views: Mapping[Any, Any]) -> AudioItem:
        text = views[TextView.TEXT]
        speaker = views[TextView.SPEAKERS]
        assert isinstance(text, str)
        assert isinstance(speaker, str)
        waveform = torch.tensor([[float(len(text))]], dtype=torch.float32)
        return AudioItem(
            views={AudioView.WAVEFORM: (waveform, 24_000)},
            meta={
                AudioMeta.DURATION: 1 / 24_000,
                AudioMeta.SPEAKER_ID: speaker,
            },
        )


class _LoadedDirection(MapStyleABC):
    def __init__(self, branch_id: str) -> None:
        self.branch_id = branch_id
        self.closed = False

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> Sample:
        if index not in {0, -1}:
            raise IndexError(index)
        return _Pairs()[0]

    def sample_id(self, index: int) -> str:
        if index not in {0, -1}:
            raise IndexError(index)
        return "row-0"

    def close(self) -> None:
        self.closed = True


def test_translation_speech_grows_by_committed_branch_segments(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    monkeypatch.setattr(translation_module.wmt19, "raw", lambda **_options: _Pairs())
    resource = translations(
        root=tmp_path / "translation",
        staging_dir=tmp_path / "translation-staging",
        split="train[:2]",
        filter=None,
    )
    translation_source = resource.bind(
        TranslationProviderFactory(_TranslationBackendFactory()),
        batch_size=1,
        fragment_samples=1,
    )
    branch = translation_source.branch("zh-en")
    branch.produce(device="cpu", max_new_samples=1)

    speech = (
        resource.language(Lang.EN)
        .synthesize(
            root=tmp_path / "speech",
            staging_dir=tmp_path / "speech-staging",
            speaker_ids=("Vivian", "Ryan"),
        )
        .bind(_SpeechProviderFactory())
    )
    expected_speakers = tuple(
        speaker_for_index(
            index,
            ("Vivian", "Ryan"),
            "random",
            seed=DEFAULT_SPEAKER_SEED,
        )
        for index in range(2)
    )
    first = speech.produce(
        device="cpu",
        max_new_samples=1,
        batch_size=1,
        fragment_samples=1,
    )
    assert first.completed_samples == 1
    assert not first.sealed

    live = speech.open_live(timeout=2.0, poll_interval=0.01)
    try:
        assert len(live) == 1
        assert live.sample_id(0) == "pair-0"
        _assert_pair(live[0], speaker=expected_speakers[0])

        branch.produce(device="cpu", max_new_samples=1)
        second = speech.produce(
            device="cpu",
            max_new_samples=1,
            batch_size=1,
            fragment_samples=1,
        )

        assert second.completed_samples == 2
        assert second.sealed
        assert len(live) == 2
        assert live.sample_id(1) == "pair-1"
        _assert_pair(live[1], speaker=expected_speakers[1])
    finally:
        live.close()

    status = speech.status()
    assert status.expected_samples == 2
    assert status.completed_samples == 2
    assert status.sealed

    fixed = speech.load()
    try:
        assert len(fixed) == 2
        _assert_pair(fixed[1], speaker=expected_speakers[1])
    finally:
        fixed.close()


def test_translation_directions_have_independent_speech_roots(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    monkeypatch.setattr(translation_module.wmt19, "raw", lambda **_options: _Pairs())
    resource = translations(
        root=tmp_path / "translation",
        staging_dir=tmp_path / "translation-staging",
        split="train[:2]",
        filter=None,
    )
    source = resource.bind(
        TranslationProviderFactory(_TranslationBackendFactory()),
        batch_size=2,
        fragment_samples=1,
    )
    source.branch("zh-en").produce(device="cpu", max_new_samples=2)
    source.branch("en-zh").produce(device="cpu", max_new_samples=2)

    english = resource.language(Lang.EN).synthesize(root=tmp_path / "speech")
    chinese = resource.language(Lang.ZH).synthesize(root=tmp_path / "speech")

    assert english.output_dir == tmp_path / "speech/branches/zh-en"
    assert chinese.output_dir == tmp_path / "speech/branches/en-zh"
    assert english.output_dir != chinese.output_dir


def test_translation_speech_seed_changes_input_identity(tmp_path) -> None:
    resource = translations(
        root=tmp_path / "translation",
        staging_dir=tmp_path / "translation-staging",
        split="train[:2]",
        filter=None,
    ).language(Lang.EN)

    first = resource.synthesize(root=tmp_path / "speech", speaker_seed=7)
    repeated = resource.synthesize(root=tmp_path / "speech", speaker_seed=7)
    changed = resource.synthesize(root=tmp_path / "speech", speaker_seed=8)

    assert first._input_id() == repeated._input_id()
    assert first._input_id() != changed._input_id()


def test_translation_speech_dataset_combines_fixed_directions(
    tmp_path,
    monkeypatch,
) -> None:
    opened: list[_LoadedDirection] = []

    def load(resource: WMT19TranslationSpeech) -> MapStyleABC:
        dataset = _LoadedDirection(resource.source.branch_id)
        opened.append(dataset)
        return dataset

    monkeypatch.setattr(WMT19TranslationSpeech, "load", load)
    resource = translation_speech_dataset(
        root=tmp_path / "speech",
        translation_root=tmp_path / "translation",
        target_languages=(Lang.ZH, Lang.EN),
    )

    dataset = resource.load()
    assert len(dataset) == 2
    assert dataset.sample_id(0) == "en-zh:row-0"
    assert dataset.sample_id(1) == "zh-en:row-0"
    assert dataset[-1] == dataset[1]

    dataset.close()
    assert all(branch.closed for branch in opened)


def _assert_pair(sample: Sample, *, speaker: str) -> None:
    for role in (Role.SOURCE, Role.TARGET):
        text = sample[role, Modality.TEXT]
        audio = sample[role, Modality.AUDIO]
        assert isinstance(text, TextItem)
        assert isinstance(audio, AudioItem)
        assert TextView.SPEAKERS not in text.views
        assert AudioView.WAVEFORM in audio.views
        assert audio.meta[AudioMeta.SPEAKER_ID] == speaker


def _text(value: str, language: Lang) -> TextItem:
    return TextItem(
        views={TextView.TEXT: value},
        meta={TextMeta.LANG: language},
    )
