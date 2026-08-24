from __future__ import annotations

import sys
import wave
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, cast

import pytest
import torch
from anydataset import FilterRule, Lang
from anydataset.dataset import (
    AudioWaveformView,
    CostBatching,
    MapStyleABC,
    MissingSampleIdsError,
    SampleIdentity,
    select_sample_ids,
)
from anydataset.dataset.speaker import speaker_for_index
from anydataset.filter import DecisionSource, FilterDecision, FilterPipeline
from anydataset.provider import TranslationProviderFactory
from anydataset.store import (
    MaterializedModalityBinding,
    MaterializedSampleBinding,
    MaterializedViewAccess,
    ViewMaterializationOptions,
)
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    FileBytes,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextView,
)

from zhuyin.datasets.speech_quality import (
    SpeechLengthFactory,
    SpeechQualityFactory,
    SpeechQualityProfile,
    evaluator_identity,
    evaluator_payload,
    profile_payload,
    rule_payload,
    speech_length_rule,
    speech_quality_pipeline,
    speech_quality_rule,
)
from zhuyin.datasets.wmt19 import translation as translation_module
from zhuyin.datasets.wmt19 import translation_speech as translation_speech_module
from zhuyin.datasets.wmt19 import translation_speech_dataset, translations
from zhuyin.datasets.wmt19._cosyvoice import CosyVoiceProviderFactory
from zhuyin.datasets.wmt19._filter_policy import Execution, Stage
from zhuyin.datasets.wmt19._moss import MossProviderFactory
from zhuyin.datasets.wmt19._qwen_translation_speech import (
    DEFAULT_PROVIDER_ID as QWEN_PROVIDER_ID,
)
from zhuyin.datasets.wmt19._qwen_translation_speech import (
    QwenOmniSpeechProviderFactory,
    QwenSpeechPromptCost,
    _QwenPromptEstimator,
)
from zhuyin.datasets.wmt19._spark import SparkProviderFactory
from zhuyin.datasets.wmt19.translation_speech import (
    DEFAULT_SPEAKER_SEED,
    QWEN_PROMPT_MODEL,
    QWEN_PROMPT_MODEL_REVISION,
    WMT19TranslationSpeech,
    _speech_audio_seconds,
    _speech_codec_token_equivalent,
)
from zhuyin.models import QWEN_TTS


class _Pairs(MapStyleABC):
    def __init__(self, samples: int = 2) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return self.samples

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
    output: AudioView = AudioView.FILE
    provider_id: str = QWEN_PROVIDER_ID
    texts: list[str] | None = None

    def __call__(self, _device: str) -> _SpeechProvider:
        return _SpeechProvider(self.texts)


@dataclass(frozen=True)
class _SpeechProvider:
    texts: list[str] | None = None

    output = AudioView.FILE

    def __call__(self, views: Mapping[Any, Any]) -> AudioItem:
        text = views[TextView.TEXT]
        speaker = views[TextView.SPEAKERS]
        assert isinstance(text, str)
        assert isinstance(speaker, str)
        if self.texts is not None:
            self.texts.append(text)
        return AudioItem(
            views={AudioView.FILE: _wav_file()},
            meta={
                AudioMeta.DURATION: 1 / 24_000,
                AudioMeta.SPEAKER_ID: speaker,
            },
        )


@dataclass(frozen=True)
class _LongCatTokenizerFactory:
    def __call__(self, _device: str) -> _LongCatTokenizer:
        return _LongCatTokenizer()


@dataclass(frozen=True)
class _LongCatTokenizer:
    output: AudioView = AudioView.LONGCAT

    def __call__(self, views: Mapping[AudioView, Any]) -> dict[str, torch.Tensor]:
        waveform, _sample_rate = views[AudioView.WAVEFORM]
        frames = torch.as_tensor(waveform).shape[-1]
        semantic = torch.ones((frames, 1), dtype=torch.int64)
        return {"semantic": semantic, "acoustic": semantic.repeat(1, 3)}


@dataclass(frozen=True)
class _SourceTextFilterFactory:
    accepted: frozenset[str]
    metrics: bool = False

    def __call__(self) -> _SourceTextFilter:
        return _SourceTextFilter(self.accepted, metrics=self.metrics)


@dataclass(frozen=True)
class _SourceTextFilter:
    accepted: frozenset[str]
    metrics: bool = False

    def __call__(self, sample: Sample) -> bool | FilterDecision:
        source = sample[Role.SOURCE, Modality.TEXT]
        assert isinstance(source, TextItem)
        accepted = source.text() in self.accepted
        if not self.metrics:
            return accepted
        return FilterDecision(
            label="accept" if accepted else "reject",
            metrics={"source": source.text()},
        )


@dataclass
class _MossSpeechProvider:
    source_role: Role
    target_role: Role
    calls: list[tuple[str, str, int]]

    output = AudioView.WAVEFORM

    def __call__(self, sample: Sample) -> Sample:
        source = sample[self.source_role, Modality.TEXT]
        target = sample[self.target_role, Modality.TEXT]
        assert isinstance(source, TextItem)
        assert isinstance(target, TextItem)
        assert TextView.SPEAKERS not in source.views
        assert TextView.SPEAKERS not in target.views
        source_text = source.views[TextView.TEXT]
        target_text = target.views[TextView.TEXT]
        assert isinstance(source_text, str)
        assert isinstance(target_text, str)
        source_marker = len(source_text)
        self.calls.append((source_text, target_text, source_marker))
        return {
            (self.source_role, Modality.AUDIO): _audio(source_marker),
            (self.target_role, Modality.AUDIO): _audio(source_marker + len(target_text)),
        }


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


class _PromptEstimator:
    def __init__(self) -> None:
        self.texts: list[str] = []
        self.identity = "qwen-prompt-test-v1"

    def estimate(self, text: str) -> int:
        self.texts.append(text)
        return len(text) + 10


@pytest.mark.parametrize(
    ("qwen_lineage", "speaker_mode"),
    (("cycle_v1", "cycle"), ("random_v2", "random")),
)
def test_translation_speech_grows_by_committed_branch_segments(
    tmp_path,
    monkeypatch,
    qwen_lineage: str,
    speaker_mode: Literal["cycle", "random"],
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

    speech = resource.direction(source=Lang.ZH, target=Lang.EN).synthesize(
        "qwen",
        root=tmp_path / "speech",
        staging_dir=tmp_path / "speech-staging",
        speaker_ids=("Vivian", "Ryan"),
        qwen_lineage=qwen_lineage,
    )
    monkeypatch.setattr(
        WMT19TranslationSpeech,
        "_canonical_provider",
        lambda _self, **_options: _SpeechProviderFactory(),
    )
    expected_speakers = tuple(
        speaker_for_index(
            index,
            ("Vivian", "Ryan"),
            speaker_mode,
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
        assert isinstance(live, SampleIdentity)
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
        _close(live)

    status = speech.status()
    assert status.expected_samples == 2
    assert status.completed_samples == 2
    assert status.sealed

    fixed = speech.load()
    try:
        assert len(fixed) == 2
        _assert_pair(fixed[1], speaker=expected_speakers[1])
    finally:
        _close(fixed)


def test_cycle_v2_physically_materializes_only_translation_accept_rows(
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
    resource.bind(
        TranslationProviderFactory(_TranslationBackendFactory()),
        batch_size=1,
        fragment_samples=1,
    ).branch("zh-en").produce(device="cpu", max_new_samples=2)
    stage = Stage(
        key="model_v2",
        rule=FilterRule(
            "test-translation-model-v2-selected-input",
            _SourceTextFilterFactory(frozenset({"zh-0"})),
            content_id="test-translation-model-v2-selected-input",
        ),
        labels=("accept",),
        metrics=False,
        execution=Execution.MODEL,
    )
    monkeypatch.setattr(
        translation_speech_module,
        "_translation_filter_stage",
        lambda: stage,
    )
    speech = resource.direction(source=Lang.ZH, target=Lang.EN).synthesize(
        "qwen",
        root=tmp_path / "speech",
        staging_dir=tmp_path / "speech-staging",
        qwen_lineage="cycle_v2",
    )
    monkeypatch.setattr(
        WMT19TranslationSpeech,
        "_canonical_provider",
        lambda _self, **_options: _SpeechProviderFactory(),
    )
    decisions = translation_speech_module._translation_filter_decisions(speech.source)
    for _segment in range(2):
        decisions.produce(
            device="cpu",
            batch_size=1,
            commit_samples=2,
            num_workers=0,
            write_workers=0,
        )

    input_status = speech.production_input_status()
    assert input_status.expected_samples == input_status.completed_samples == 1
    assert input_status.sealed

    status = speech.produce(
        device="cpu",
        max_new_samples=2,
        batch_size=1,
        fragment_samples=1,
        write_workers=0,
    )

    assert status.expected_samples == status.completed_samples == 1
    assert status.sealed
    selected = speech.load()
    try:
        assert isinstance(selected, SampleIdentity)
        assert len(selected) == 1
        assert selected.sample_id(0) == "pair-0"
    finally:
        _close(selected)


def test_cycle_v2_interleaves_sparse_filter_tts_and_token_materialization(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    monkeypatch.setattr(translation_module.wmt19, "raw", lambda **_options: _Pairs(6))
    resource = translations(
        root=tmp_path / "translation",
        staging_dir=tmp_path / "translation-staging",
        split="train[:6]",
        filter=None,
    )
    branch = resource.bind(
        TranslationProviderFactory(_TranslationBackendFactory()),
        batch_size=1,
        fragment_samples=1,
    ).branch("zh-en")
    stage = Stage(
        key="model_v2",
        rule=FilterRule(
            "test-growing-translation-model-v2",
            _SourceTextFilterFactory(frozenset({"zh-1", "zh-5"})),
            content_id="test-growing-translation-model-v2",
        ),
        labels=("accept",),
        metrics=False,
        execution=Execution.MODEL,
    )
    monkeypatch.setattr(
        translation_speech_module,
        "_translation_filter_stage",
        lambda: stage,
    )
    speech = resource.direction(source=Lang.ZH, target=Lang.EN).synthesize(
        "qwen",
        root=tmp_path / "speech",
        staging_dir=tmp_path / "speech-staging",
        qwen_lineage="cycle_v2",
    )
    provider_texts: list[str] = []
    monkeypatch.setattr(
        WMT19TranslationSpeech,
        "_canonical_provider",
        lambda _self, **_options: _SpeechProviderFactory(texts=provider_texts),
    )
    monkeypatch.setattr(
        "zhuyin.datasets._tokenization.audio_tokenizer_factory",
        lambda _tokenizer: _LongCatTokenizerFactory(),
    )
    decisions = translation_speech_module._translation_filter_decisions(speech.source)
    catalog_id = branch.segment_catalog_id()
    assert catalog_id is not None
    assert decisions.source == DecisionSource.segment_catalog(catalog_id)
    tokens = speech.tokenize("longcat", root=tmp_path / "tokens")
    live: MapStyleABC | None = None
    try:
        for source_index in range(6):
            branch.produce(device="cpu", max_new_samples=1)
            decision_status = decisions.produce(
                device="cpu",
                batch_size=1,
                commit_samples=1,
                num_workers=0,
                write_workers=0,
            )
            speech_status = speech.produce(
                device="cpu",
                max_new_samples=1,
                batch_size=1,
                fragment_samples=1,
                write_workers=0,
            )
            token_status = tokens.produce(
                device="cpu",
                max_new_samples=1,
                batch_size=1,
                commit_samples=1,
                write_workers=0,
            )
            expected_indexes = tuple(index for index in (1, 5) if index <= source_index)
            expected_ids = tuple(f"pair-{index}" for index in expected_indexes)
            expected_texts = sorted(
                text for index in expected_indexes for text in (f"zh-{index}", f"en:zh-{index}")
            )

            assert decision_status.total_samples == source_index + 1
            assert decision_status.completed_samples == source_index + 1
            assert speech_status.expected_samples == len(expected_ids)
            assert speech_status.completed_samples == len(expected_ids)
            assert speech_status.sealed is (source_index == 5)
            assert token_status.expected_samples == len(expected_ids)
            assert token_status.completed_samples == len(expected_ids)
            assert token_status.sealed is (source_index == 5)
            assert sorted(provider_texts) == expected_texts

            if live is None:
                live = speech.open_live(timeout=2.0, poll_interval=0.01)
                assert isinstance(live, SampleIdentity)
            assert tuple(live.sample_id(index) for index in range(len(live))) == expected_ids
    finally:
        _close(live)

    physical = speech.load()
    try:
        assert isinstance(physical, SampleIdentity)
        assert tuple(physical.sample_id(index) for index in range(len(physical))) == (
            "pair-1",
            "pair-5",
        )
        missing_ids = ("pair-2", "pair-3", "pair-4")
        with pytest.raises(MissingSampleIdsError) as raised:
            select_sample_ids(physical, missing_ids)
        assert raised.value.sample_ids == missing_ids
        assert all(sample_id in str(raised.value) for sample_id in missing_ids)
    finally:
        _close(physical)

    tokenized = tokens.load()
    try:
        assert isinstance(tokenized, SampleIdentity)
        assert tuple(tokenized.sample_id(index) for index in range(len(tokenized))) == (
            "pair-1",
            "pair-5",
        )
        with pytest.raises(MissingSampleIdsError) as raised:
            select_sample_ids(tokenized, ("pair-2", "pair-3", "pair-4"))
        assert raised.value.sample_ids == ("pair-2", "pair-3", "pair-4")
    finally:
        _close(tokenized)


def test_selected_input_speech_quality_keeps_sparse_physical_ids(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    monkeypatch.setattr(translation_module.wmt19, "raw", lambda **_options: _Pairs())
    complete = translations(
        root=tmp_path / "translation",
        staging_dir=tmp_path / "translation-staging",
        split="train[:2]",
        filter=None,
    )
    branch = complete.bind(
        TranslationProviderFactory(_TranslationBackendFactory()),
        batch_size=1,
        fragment_samples=1,
    ).branch("zh-en")
    branch.produce(device="cpu", max_new_samples=2)

    translation_stage = Stage(
        key="model_v2",
        rule=FilterRule(
            "test-sparse-translation-model-v2",
            _SourceTextFilterFactory(frozenset({"zh-1"})),
            content_id="test-sparse-translation-model-v2",
        ),
        labels=("accept",),
        metrics=False,
        execution=Execution.MODEL,
    )
    speech_rule = FilterRule(
        "test-sparse-speech-quality",
        _SourceTextFilterFactory(frozenset({"zh-1"}), metrics=True),
        content_id="test-sparse-speech-quality",
    )
    monkeypatch.setattr(
        translation_speech_module,
        "_translation_filter_stage",
        lambda: translation_stage,
    )
    monkeypatch.setattr(
        translation_speech_module,
        "speech_quality_pipeline",
        lambda _profile: FilterPipeline().append(speech_rule, metrics=True),
    )
    monkeypatch.setattr(
        WMT19TranslationSpeech,
        "_canonical_provider",
        lambda _self, **_options: _SpeechProviderFactory(),
    )
    speech = (
        translations(
            root=tmp_path / "translation",
            staging_dir=tmp_path / "translation-staging",
            split="train[:2]",
            filter="model_v2",
        )
        .direction(source=Lang.ZH, target=Lang.EN)
        .synthesize(
            "qwen",
            root=tmp_path / "speech",
            staging_dir=tmp_path / "speech-staging",
            qwen_lineage="cycle_v2",
        )
    )
    quality = speech.quality_decisions("generated")
    translation = translation_speech_module._translation_filter_decisions(speech.source)
    for _segment in range(2):
        translation.produce(
            device="cpu",
            batch_size=1,
            commit_samples=1,
            num_workers=0,
            write_workers=0,
        )

    speech_status = speech.produce(
        device="cpu",
        max_new_samples=2,
        batch_size=1,
        fragment_samples=1,
        write_workers=0,
    )
    assert speech_status.completed_samples == 1
    physical = speech.load()
    try:
        assert isinstance(physical, SampleIdentity)
        assert physical.sample_id(0) == "pair-1"
    finally:
        _close(physical)

    quality_status = quality.produce(
        device="cpu",
        batch_size=1,
        commit_samples=1,
        num_workers=0,
        write_workers=0,
    )
    assert quality_status.total_samples == 1
    assert quality_status.completed_samples == 1
    assert dict(quality_status.counts) == {"accept": 1, "reject": 0}
    assert tuple(row.sample_id for row in quality.iter_metrics()) == ("pair-1",)


def test_selected_speech_identity_does_not_move_translation_decision_binding(
    tmp_path,
    monkeypatch,
) -> None:
    source = translations(
        root=tmp_path / "translation",
        split="train[:2]",
        filter=None,
    ).direction(source=Lang.ZH, target=Lang.EN)
    speech = source.synthesize(
        "qwen",
        root=tmp_path / "speech",
        qwen_lineage="cycle_v2",
    )

    def stage(content_id: str) -> Stage:
        return Stage(
            key="model_v2",
            rule=FilterRule(
                "test-selected-speech-identity",
                _SourceTextFilterFactory(frozenset({"zh-0"})),
                content_id=content_id,
            ),
            labels=("accept",),
            metrics=False,
            execution=Execution.MODEL,
        )

    monkeypatch.setattr(
        translation_speech_module,
        "_translation_filter_stage",
        lambda: stage("selection-a"),
    )
    first = speech.input_id
    decisions = translation_speech_module._translation_filter_decisions(source)
    assert decisions.input_id is None
    assert decisions.source is None

    monkeypatch.setattr(
        translation_speech_module,
        "_translation_filter_stage",
        lambda: stage("selection-b"),
    )
    second = speech.input_id

    assert first != second
    decisions = translation_speech_module._translation_filter_decisions(source)
    assert decisions.input_id is None
    assert decisions.source is None


def test_quality_gated_longcat_projects_shared_full_token_store(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    monkeypatch.setattr(translation_module.wmt19, "raw", lambda **_options: _Pairs())
    resource = translations(
        root=tmp_path / "translation",
        staging_dir=tmp_path / "translation-staging",
        split="train[:2]",
        filter=None,
    )
    source = resource.bind(
        TranslationProviderFactory(_TranslationBackendFactory()),
        batch_size=1,
        fragment_samples=1,
    )
    branch = source.branch("zh-en")
    speech = resource.direction(source=Lang.ZH, target=Lang.EN).synthesize(
        "qwen",
        root=tmp_path / "speech",
        staging_dir=tmp_path / "speech-staging",
        qwen_lineage="cycle_v1",
    )
    model_stage = Stage(
        key="model_v2",
        rule=FilterRule(
            "test-translation-model-v2",
            _SourceTextFilterFactory(frozenset({"zh-0", "zh-1"})),
            content_id="test-translation-model-v2",
        ),
        labels=("accept",),
        metrics=False,
        execution=Execution.MODEL,
    )
    speech_rule = FilterRule(
        "test-speech-quality",
        _SourceTextFilterFactory(frozenset({"zh-0"}), metrics=True),
        content_id="test-speech-quality",
    )
    monkeypatch.setattr(
        WMT19TranslationSpeech,
        "_canonical_provider",
        lambda _self, **_options: _SpeechProviderFactory(),
    )
    monkeypatch.setattr(
        translation_speech_module,
        "_translation_filter_stage",
        lambda: model_stage,
    )
    monkeypatch.setattr(
        translation_speech_module,
        "speech_quality_pipeline",
        lambda _profile: FilterPipeline().append(speech_rule, metrics=True),
    )
    monkeypatch.setattr(
        "zhuyin.datasets._tokenization.audio_tokenizer_factory",
        lambda _tokenizer: _LongCatTokenizerFactory(),
    )
    physical = speech.tokenize("longcat")

    branch.produce(device="cpu", max_new_samples=1)
    first_speech = speech.produce(
        device="cpu",
        max_new_samples=1,
        batch_size=1,
        fragment_samples=1,
        write_workers=0,
    )
    first_tokens = physical.produce(
        device="cpu",
        max_new_samples=1,
        batch_size=1,
        commit_samples=1,
        write_workers=0,
    )
    assert first_speech.completed_samples == first_tokens.completed_samples == 1
    assert not first_tokens.sealed

    branch.produce(device="cpu", max_new_samples=1)
    second_speech = speech.produce(
        device="cpu",
        max_new_samples=1,
        batch_size=1,
        fragment_samples=1,
        write_workers=0,
    )
    second_tokens = physical.produce(
        device="cpu",
        max_new_samples=1,
        batch_size=1,
        commit_samples=1,
        write_workers=0,
    )
    assert second_speech.completed_samples == second_tokens.completed_samples == 2
    assert second_tokens.sealed

    quality_decisions = speech.quality_decisions("generated")
    quality_decisions.produce(
        device="cpu",
        batch_size=1,
        commit_samples=1,
        num_workers=0,
        write_workers=0,
    )
    quality_status = quality_decisions.produce(
        device="cpu",
        batch_size=1,
        commit_samples=1,
        num_workers=0,
        write_workers=0,
    )
    assert quality_status.completed_samples == quality_status.total_samples == 2
    assert physical.status().completed_samples == 2

    selected_status = speech.quality("generated").selection_status()
    assert selected_status.expected_samples == selected_status.completed_samples == 1
    assert selected_status.sealed

    quality_tokens = speech.quality("generated").tokenize("longcat")
    quality_token_status = quality_tokens.produce(
        device="cpu",
        batch_size=1,
        commit_samples=1,
        num_workers=0,
        write_workers=0,
    )
    assert quality_token_status.completed_samples == 2
    assert quality_token_status.sealed
    assert quality_tokens._binding().output_dir == physical._binding().output_dir
    assert quality_tokens._binding().staging_dir == physical._binding().staging_dir
    assert quality_tokens._binding().dataset_id == physical._binding().dataset_id
    assert quality_tokens._binding().input_id == physical._binding().input_id

    selected = quality_tokens.load()
    try:
        assert isinstance(selected, SampleIdentity)
        assert len(selected) == 1
        assert selected.sample_id(0) == "pair-0"
        sample = selected[0]
        for role in (Role.SOURCE, Role.TARGET):
            item = sample[role, Modality.AUDIO]
            assert isinstance(item, AudioItem)
            codes = item.tokenizer_codes(AudioView.LONGCAT, frame_aligned=True)
            assert isinstance(codes, dict)
            semantic = codes["semantic"]
            acoustic = codes["acoustic"]
            assert semantic.ndim == acoustic.ndim == 2
            assert semantic.shape == (1, 1)
            assert acoustic.shape == (1, 3)
    finally:
        _close(selected)


@pytest.mark.parametrize(
    ("output", "provider_id"),
    (
        (AudioView.WAVEFORM, QWEN_PROVIDER_ID),
        (AudioView.FILE, "test-qwen-speech-v1"),
        (AudioView.FILE, QWEN_PROVIDER_ID),
    ),
)
def test_translation_speech_rejects_bound_qwen_factory_with_wrong_contract(
    tmp_path,
    output: AudioView,
    provider_id: str,
) -> None:
    @dataclass(frozen=True)
    class _WrongFactory:
        output: AudioView
        provider_id: str

        def __call__(self, _device: str) -> object:
            return object()

    speech = (
        translations(
            root=tmp_path / "translation",
            staging_dir=tmp_path / "translation-staging",
            split="train[:2]",
            filter=None,
        )
        .direction(source=Lang.ZH, target=Lang.EN)
        .synthesize("qwen", root=tmp_path / "speech")
    )

    with pytest.raises(ValueError, match="canonical provider contract"):
        speech.bind(_WrongFactory(output, provider_id))


def test_translation_speech_revalidates_bound_provider_before_use(
    tmp_path,
    monkeypatch,
) -> None:
    speech = (
        translations(
            root=tmp_path / "translation",
            split="train[:2]",
            filter=None,
        )
        .direction(source=Lang.ZH, target=Lang.EN)
        .synthesize("qwen", root=tmp_path / "speech")
    )
    canonical = speech._canonical_provider()
    assert isinstance(canonical, QwenOmniSpeechProviderFactory)
    bound = replace(canonical, cache_dir=tmp_path / "cache")
    speech = speech.bind(bound)

    assert speech._provider() is bound

    changed = replace(canonical, provider_id="changed-provider")
    monkeypatch.setattr(
        WMT19TranslationSpeech,
        "_canonical_provider",
        lambda _self, **_options: changed,
    )
    with pytest.raises(ValueError, match="canonical provider contract"):
        speech._provider()


def test_cycle_v3_selects_the_vllm_omni_provider(tmp_path) -> None:
    speech = (
        translations(root=tmp_path / "translation", split="train[:2]", filter=None)
        .direction(source=Lang.ZH, target=Lang.EN)
        .synthesize("qwen", root=tmp_path / "speech", qwen_lineage="cycle_v3")
    )

    assert isinstance(speech._canonical_provider(), QwenOmniSpeechProviderFactory)
    assert speech._batch_size(None) == 4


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

    zh_en = resource.direction(source=Lang.ZH, target=Lang.EN).synthesize(
        "qwen", root=tmp_path / "speech"
    )
    en_zh = resource.direction(source=Lang.EN, target=Lang.ZH).synthesize(
        "qwen", root=tmp_path / "speech"
    )

    assert zh_en.output_dir == tmp_path / "speech/branches/zh-en"
    assert en_zh.output_dir == tmp_path / "speech/branches/en-zh"
    assert zh_en.output_dir != en_zh.output_dir


def test_quality_token_projection_keeps_growing_after_decisions_catch_up(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    monkeypatch.setattr(translation_module.wmt19, "raw", lambda **_options: _Pairs())
    resource = translations(
        root=tmp_path / "translation",
        staging_dir=tmp_path / "translation-staging",
        split="train[:2]",
        filter=None,
    )
    branch = resource.bind(
        TranslationProviderFactory(_TranslationBackendFactory()),
        batch_size=1,
        fragment_samples=1,
    ).branch("zh-en")
    speech = resource.direction(source=Lang.ZH, target=Lang.EN).synthesize(
        "qwen",
        root=tmp_path / "speech",
        staging_dir=tmp_path / "speech-staging",
        qwen_lineage="cycle_v1",
    )
    speech_rule = FilterRule(
        "test-growing-speech-quality",
        _SourceTextFilterFactory(frozenset({"zh-0", "zh-1"}), metrics=True),
        content_id="test-growing-speech-quality",
    )
    monkeypatch.setattr(
        WMT19TranslationSpeech,
        "_canonical_provider",
        lambda _self, **_options: _SpeechProviderFactory(),
    )
    monkeypatch.setattr(
        translation_speech_module,
        "speech_quality_pipeline",
        lambda _profile: FilterPipeline().append(speech_rule, metrics=True),
    )
    monkeypatch.setattr(
        "zhuyin.datasets._tokenization.audio_tokenizer_factory",
        lambda _tokenizer: _LongCatTokenizerFactory(),
    )
    quality_tokens = speech.quality("generated").tokenize("longcat")
    decisions = speech.quality_decisions("generated")

    branch.produce(device="cpu", max_new_samples=1)
    first_speech = speech.produce(
        device="cpu",
        max_new_samples=1,
        batch_size=1,
        fragment_samples=1,
        write_workers=0,
    )
    assert not first_speech.sealed
    decisions.produce(
        device="cpu",
        batch_size=1,
        commit_samples=1,
        num_workers=0,
        write_workers=0,
    )
    first_tokens = quality_tokens.produce(
        device="cpu",
        max_new_samples=1,
        batch_size=1,
        commit_samples=1,
        write_workers=0,
    )

    assert first_tokens.completed_samples == 1
    assert not first_tokens.sealed
    first_dataset = quality_tokens.load()
    try:
        assert isinstance(first_dataset, SampleIdentity)
        first_id = first_dataset.sample_id(0)
    finally:
        _close(first_dataset)

    branch.produce(device="cpu", max_new_samples=1)
    second_speech = speech.produce(
        device="cpu",
        max_new_samples=1,
        batch_size=1,
        fragment_samples=1,
        write_workers=0,
    )
    assert second_speech.sealed
    decisions.produce(
        device="cpu",
        batch_size=1,
        commit_samples=1,
        num_workers=0,
        write_workers=0,
    )
    second_tokens = quality_tokens.produce(
        device="cpu",
        max_new_samples=1,
        batch_size=1,
        commit_samples=1,
        write_workers=0,
    )

    assert second_tokens.completed_samples == 2
    assert second_tokens.sealed
    selected = quality_tokens.load()
    try:
        assert isinstance(selected, SampleIdentity)
        assert selected.sample_id(0) == first_id == "pair-0"
        assert selected.sample_id(1) == "pair-1"
    finally:
        _close(selected)


def test_translation_speech_tokenizer_views_share_one_aligned_input(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    resource = translations(
        root=tmp_path / "translation",
        staging_dir=tmp_path / "translation-staging",
        split="train[:2]",
        filter="default",
    ).direction(source=Lang.ZH, target=Lang.EN)
    speech = resource.synthesize(
        "qwen",
        root=tmp_path / "speech",
        staging_dir=tmp_path / "speech-staging",
    )

    bicodec = speech.tokenize("bicodec")._binding()
    glm4 = speech.tokenize("glm4")._binding()

    assert bicodec.output_dir == (tmp_path / "speech/tokenizer/bicodec/branches/zh-en")
    assert glm4.output_dir == tmp_path / "speech/tokenizer/glm4/branches/zh-en"
    assert bicodec.input_id == glm4.input_id
    assert bicodec.dataset_id == glm4.dataset_id == ("wmt19-qwen-translation-speech-v4:zh-en")
    assert bicodec.output is AudioView.BICODEC
    assert glm4.output is AudioView.GLM4
    assert bicodec.identity_ignore_keys == frozenset()
    assert glm4.identity_ignore_keys == frozenset()
    assert bicodec.selection_factory is None
    assert glm4.selection_factory is None
    assert cast(Any, bicodec.dataset_factory).source.source.resource.filter_revision is None
    assert cast(Any, glm4.dataset_factory).source.source.resource.filter_revision is None
    for role in (Role.SOURCE, Role.TARGET):
        assert bicodec.schema[role, Modality.AUDIO].views == frozenset({AudioView.BICODEC})
        assert glm4.schema[role, Modality.AUDIO].views == frozenset({AudioView.GLM4})


def test_quality_tokenizer_reuses_full_physical_input_identity(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    speech = (
        translations(
            root=tmp_path / "translation",
            split="train[:2]",
            filter=None,
        )
        .direction(source=Lang.ZH, target=Lang.EN)
        .synthesize("qwen", root=tmp_path / "speech", qwen_lineage="cycle_v1")
    )

    raw = speech.tokenize("bicodec")._binding()
    quality = speech.quality("generated")
    selected = quality.tokenize("bicodec")._binding()

    assert quality.source.resource.filter_revision is None
    assert quality.quality_profile == "generated"
    assert raw.input_id == selected.input_id
    assert raw.dataset_id == selected.dataset_id
    assert raw.output_dir == selected.output_dir
    assert raw.staging_dir == selected.staging_dir
    raw_factory = cast(Any, raw.dataset_factory)
    selected_factory = cast(Any, selected.dataset_factory)
    assert raw_factory.source.quality_profile is None
    assert selected_factory.source.quality_profile is None
    assert raw_factory == selected_factory
    assert raw.selection_factory is None
    assert isinstance(
        selected.selection_factory,
        translation_speech_module._TranslationSpeechQualitySelectionFactory,
    )


def test_quality_tokenizer_selection_factory_projects_generated_translation_decisions(
    tmp_path,
    monkeypatch,
) -> None:
    speech = (
        translations(
            root=tmp_path / "translation",
            split="train[:2]",
            filter="model_v2",
        )
        .direction(source=Lang.ZH, target=Lang.EN)
        .synthesize("qwen", root=tmp_path / "speech", qwen_lineage="cycle_v1")
        .quality("generated")
    )
    expected = object()
    opened: list[object] = []

    class _TranslationSelection:
        def project_prefix(self, universe: object) -> object:
            assert isinstance(universe, translation_speech_module.DatasetUniverse)
            opened.append(universe)
            return expected

        def close(self) -> None:
            pytest.fail("projected translation selection ownership was not transferred")

    class _Decisions:
        def open(self) -> _TranslationSelection:
            return _TranslationSelection()

    monkeypatch.setattr(
        translation_speech_module,
        "_TranslationSpeechFactory",
        lambda _source: lambda: _Pairs(),
    )
    monkeypatch.setattr(
        translation_speech_module,
        "_translation_filter_decisions",
        lambda _source: _Decisions(),
    )

    result = translation_speech_module._TranslationSpeechQualityInputFactory(speech)()

    assert result is expected
    assert len(opened) == 1


def test_speech_quality_without_translation_filter_reads_physical_store_directly(
    tmp_path,
    monkeypatch,
) -> None:
    speech = (
        translations(
            root=tmp_path / "translation",
            split="train[:2]",
            filter=None,
        )
        .direction(source=Lang.ZH, target=Lang.EN)
        .synthesize("qwen", root=tmp_path / "speech", qwen_lineage="cycle_v1")
    )
    expected = object()

    monkeypatch.setattr(
        translation_speech_module,
        "_TranslationSpeechFactory",
        lambda _source: lambda: expected,
    )
    monkeypatch.setattr(
        translation_speech_module,
        "_translation_filter_stage",
        lambda: pytest.fail("speech quality must not add a translation filter"),
    )

    factory = translation_speech_module._TranslationSpeechQualityInputFactory(speech)
    assert factory() is expected


def test_published_speech_quality_decisions_own_rule_and_input_identity(
    tmp_path,
) -> None:
    speech = (
        translations(
            root=tmp_path / "translation",
            split="train[:2]",
            filter=None,
        )
        .direction(source=Lang.ZH, target=Lang.EN)
        .synthesize("qwen", root=tmp_path / "speech", qwen_lineage="cycle_v1")
    )

    expected_source = DecisionSource.dataset(
        AudioWaveformView,
        catalog_id=speech.quality_input_id,
    )

    decisions = speech.quality_decisions("generated")

    expected = speech_quality_pipeline(SpeechQualityProfile.GENERATED).stages
    assert tuple(stage.rule for stage in decisions.stages) == tuple(
        stage.rule for stage in expected
    )
    assert all(stage.input_id == speech.quality_input_id for stage in decisions.stages)
    assert all(stage.labels == ("accept",) for stage in decisions.stages)
    assert all(stage.metrics for stage in decisions.stages)
    assert decisions.pipeline.source == expected_source
    assert all(stage.source == expected_source for stage in decisions.stages)
    assert all(
        stage.max_new_samples == translation_speech_module.SPEECH_DECISION_SAMPLES
        for stage in decisions.stages
    )


def test_speech_quality_decisions_bind_before_waveform_catalog_exists(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    speech = (
        translations(
            root=tmp_path / "translation",
            split="train[:2]",
            filter=None,
        )
        .direction(source=Lang.ZH, target=Lang.EN)
        .synthesize("qwen", root=tmp_path / "speech", qwen_lineage="cycle_v1")
    )

    decisions = speech.quality_decisions("generated")

    assert decisions.pipeline.source == DecisionSource.dataset(
        AudioWaveformView,
        catalog_id=speech.quality_input_id,
    )
    status = decisions.status()
    assert status.total_samples == 0
    assert status.completed_samples == 0
    assert dict(status.counts) == {"accept": 0, "reject": 0}


def test_published_generated_speech_quality_pipeline_reuses_general_quality() -> None:
    pipeline = speech_quality_pipeline(SpeechQualityProfile.GENERATED)
    quality, length = pipeline.stages

    assert quality.rule == speech_quality_rule()
    assert isinstance(quality.rule.factory, SpeechQualityFactory)
    assert quality.rule.name == "workspace_speech_quality_v2"
    assert quality.rule.rule_id == "workspace_speech_quality"
    assert quality.rule.version == "2"
    assert quality.rule.content_id == (
        "speech-quality-v2:15368af13e2b3f4100156cbc49363cdba00b6daf76b732b768d4bb59eb49b2f3"
    )
    assert length.rule == speech_length_rule()
    assert isinstance(length.rule.factory, SpeechLengthFactory)
    assert length.rule.name == "workspace_speech_length_v1"
    assert length.rule.rule_id == "workspace_speech_length"
    assert length.rule.version == "1"
    assert length.rule.content_id == (
        "speech-length-v1:c1d105e32de6c7d31bbe9fa19b8384b2877edffe71ef564fd47000591f6eb782"
    )
    assert all(stage.labels == ("accept",) for stage in pipeline.stages)
    assert all(stage.metrics for stage in pipeline.stages)
    profile = profile_payload(SpeechQualityProfile.GENERATED)
    assert profile["max_duration_seconds"] == 60.0
    assert profile["max_seconds_per_text_unit"] == 1.0
    assert rule_payload(SpeechQualityProfile.GENERATED) == {
        "stages": (
            {
                "content_id": quality.rule.content_id,
                "labels": ("accept",),
                "metrics": True,
                "name": quality.rule.name,
                "rule_id": quality.rule.rule_id,
                "version": quality.rule.version,
            },
            {
                "content_id": length.rule.content_id,
                "labels": ("accept",),
                "metrics": True,
                "name": length.rule.name,
                "rule_id": length.rule.rule_id,
                "version": length.rule.version,
            },
        )
    }


def test_generated_speech_length_rule_rejects_metadata_only_outlier() -> None:
    sample = {
        (Role.SOURCE, Modality.TEXT): _text("a short sentence", Lang.EN),
        (Role.SOURCE, Modality.AUDIO): AudioItem(
            views={},
            meta={AudioMeta.DURATION: 102.0},
        ),
    }

    decision = SpeechLengthFactory()()(sample)

    assert decision.label == "reject"
    assert decision.metrics["flags"] == [
        "source_duration_high",
        "source_duration_per_text_unit_high",
    ]
    assert decision.metrics["items"] == [
        {
            "role": "source",
            "reference_text": "a short sentence",
            "duration_seconds": 102.0,
            "text_units": 3,
            "seconds_per_text_unit": 34.0,
            "flags": ["duration_high", "duration_per_text_unit_high"],
        }
    ]


def test_speech_quality_input_identity_includes_provider_contract(tmp_path) -> None:
    source = translations(
        root=tmp_path / "translation",
        split="train[:2]",
        filter=None,
    ).direction(source=Lang.ZH, target=Lang.EN)
    first = source.synthesize(
        "moss",
        root=tmp_path / "speech-a",
        reference_seconds=3.0,
    )
    relocated = source.synthesize(
        "moss",
        root=tmp_path / "speech-b",
        reference_seconds=3.0,
    )
    changed = source.synthesize(
        "moss",
        root=tmp_path / "speech-a",
        reference_seconds=4.0,
    )

    assert first.quality_input_id == relocated.quality_input_id
    assert first.quality_input_id != changed.quality_input_id


def test_published_speech_quality_rule_rejects_unknown_profile() -> None:
    with pytest.raises(ValueError, match="unsupported speech-quality profile"):
        _ = speech_quality_rule("experiment-specific")


def test_published_speech_quality_reports_anytrain_semantics() -> None:
    from anytrain.evaluator.speech import SpeechEvaluatorConfig

    config = SpeechEvaluatorConfig()

    assert evaluator_identity() == config.semantic_id()
    assert evaluator_payload() == config.semantic_payload()


def test_translation_speech_tokenizer_root_is_exact_and_path_isolated(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    speech = (
        translations(
            root=tmp_path / "translation",
            split="train[:2]",
            filter=None,
        )
        .direction(source=Lang.EN, target=Lang.ZH)
        .synthesize("qwen", root=tmp_path / "speech")
    )
    output = tmp_path / "custom/glm4"

    binding = speech.tokenize("glm4", root=output)._binding()

    assert binding.output_dir == output
    assert binding.staging_dir is not None
    staging_dir = Path(binding.staging_dir)
    assert staging_dir.parent.name == "train--2"
    assert staging_dir.parent.parent.name == "glm4"
    assert staging_dir.parent.parent.parent.name == "tokenizer"
    assert staging_dir.parent.parent.parent.parent.name == "cycle-v3"
    assert staging_dir.name.startswith("root-")
    assert binding.selection_factory is None


def test_translation_speech_switches_all_supported_backends(tmp_path) -> None:
    resource = translations(
        root=tmp_path / "translation",
        staging_dir=tmp_path / "translation-staging",
        split="train[:2]",
        filter=None,
    )
    qwen = resource.direction(source=Lang.ZH, target=Lang.EN).synthesize(
        "qwen",
        root=tmp_path / "speech",
        staging_dir=tmp_path / "speech-staging",
    )
    moss = resource.direction(source=Lang.ZH, target=Lang.EN).synthesize(
        "moss",
        root=tmp_path / "speech",
        staging_dir=tmp_path / "speech-staging",
        reference_seconds=3.0,
    )
    spark = resource.direction(source=Lang.ZH, target=Lang.EN).synthesize(
        "spark",
        root=tmp_path / "speech",
        staging_dir=tmp_path / "speech-staging",
        reference_audio=tmp_path / "reference.wav",
        reference_text="reference transcript",
        reference_id="spark-reference-v1",
    )
    cosyvoice2 = resource.direction(source=Lang.ZH, target=Lang.EN).synthesize(
        "cosyvoice2",
        root=tmp_path / "speech",
        staging_dir=tmp_path / "speech-staging",
        reference_audio=tmp_path / "reference.wav",
        reference_text="reference transcript",
        reference_id="seed-v1",
        reference_seconds=3.0,
        load_vllm=True,
        max_concurrency=4,
    )
    cosyvoice3 = resource.direction(source=Lang.ZH, target=Lang.EN).synthesize(
        root=tmp_path / "speech",
        staging_dir=tmp_path / "speech-staging",
        reference_audio=tmp_path / "reference.wav",
        reference_text="reference transcript",
    )

    assert qwen.output_dir == tmp_path / "speech/branches/zh-en"
    assert moss.output_dir == tmp_path / "speech/moss/branches/zh-en"
    assert spark.output_dir == tmp_path / "speech/spark/branches/zh-en"
    assert cosyvoice2.output_dir == tmp_path / "speech/cosyvoice2/branches/zh-en"
    assert cosyvoice3.output_dir == tmp_path / "speech/cosyvoice3/branches/zh-en"
    assert qwen.output_dir != moss.output_dir
    assert spark.output_dir not in {qwen.output_dir, moss.output_dir}
    qwen_binding = qwen._binding(
        MaterializedViewAccess.READ,
        provider=qwen._provider(),
    )
    assert isinstance(qwen_binding, MaterializedModalityBinding)
    assert qwen_binding.roles == frozenset({Role.SOURCE, Role.TARGET})
    assert qwen_binding.identity_ignore_keys == frozenset({"dataset_id"})
    moss_provider = moss._provider()
    assert isinstance(moss_provider, MossProviderFactory)
    assert moss_provider.reference_seconds == 3.0
    assert moss_provider.source_role is Role.SOURCE
    assert moss_provider.target_role is Role.TARGET
    binding = moss._binding(MaterializedViewAccess.READ, provider=moss_provider)
    assert isinstance(binding, MaterializedSampleBinding)
    assert binding.identity_ignore_keys == frozenset()
    for role in (Role.SOURCE, Role.TARGET):
        requirement = binding.schema[role, Modality.AUDIO]
        assert requirement.meta == frozenset({AudioMeta.DURATION})
    spark_provider = spark._provider()
    assert isinstance(spark_provider, SparkProviderFactory)
    assert spark_provider.reference_audio == tmp_path / "reference.wav"
    assert spark_provider.reference_text == "reference transcript"
    assert spark_provider.reference_id == "spark-reference-v1"
    spark_binding = spark._binding(MaterializedViewAccess.READ, provider=spark_provider)
    assert isinstance(spark_binding, MaterializedSampleBinding)
    for role in (Role.SOURCE, Role.TARGET):
        requirement = spark_binding.schema[role, Modality.AUDIO]
        assert requirement.meta == frozenset({AudioMeta.DURATION})
    cosyvoice_provider = cosyvoice2._provider()
    assert isinstance(cosyvoice_provider, CosyVoiceProviderFactory)
    assert cosyvoice_provider.provider == "cosyvoice2"
    assert cosyvoice_provider.reference_seconds == 3.0
    assert cosyvoice_provider.prompt_audio_path == tmp_path / "reference.wav"
    assert cosyvoice_provider.prompt_text == "reference transcript"
    assert cosyvoice_provider.prompt_id == "seed-v1"
    assert cosyvoice_provider.load_vllm
    assert cosyvoice_provider.max_concurrency == 4
    assert cosyvoice2._batch_size(None) == 4
    assert cosyvoice_provider.source_role is Role.SOURCE
    assert cosyvoice_provider.target_role is Role.TARGET
    assert isinstance(
        cosyvoice2._binding(MaterializedViewAccess.READ, provider=cosyvoice_provider),
        MaterializedSampleBinding,
    )
    assert cosyvoice3.provider == "cosyvoice3"
    assert cosyvoice3._input_id().startswith("wmt19-translation-cosyvoice3-speech-v2:")


def test_spark_translation_speech_uses_v3_resource_and_reference_identity(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    resource = translations(
        root=tmp_path / "translation",
        staging_dir=tmp_path / "translation-staging",
        split="train",
        filter=None,
    ).direction(source=Lang.ZH, target=Lang.EN)
    first = resource.synthesize(
        "spark",
        reference_audio=tmp_path / "machine-a/reference.wav",
        reference_text="reference transcript",
        reference_id="speaker-a-v1",
    )
    relocated = resource.synthesize(
        "spark",
        reference_audio=tmp_path / "machine-b/reference.wav",
        reference_text="reference transcript",
        reference_id="speaker-a-v1",
    )
    changed = resource.synthesize(
        "spark",
        reference_audio=tmp_path / "machine-a/reference.wav",
        reference_text="reference transcript",
        reference_id="speaker-b-v1",
    )

    assert first.output_dir == (
        tmp_path / "static/datasets/wmt19/spark_tts/machine_translation/"
        "qwen3-0.6b-reference-v3/waveform/train/branches/zh-en"
    )
    assert first._dataset_id() == "wmt19-spark-translation-speech-v3"
    assert first._input_schema() == "workspace-wmt19-translation-spark-speech-input-v3"
    assert first._input_id().startswith("wmt19-translation-spark-speech-v3:")
    assert first._input_id() == relocated._input_id()
    assert first._input_id() != changed._input_id()
    first_provider = first._provider()
    relocated_provider = relocated._provider()
    changed_provider = changed._provider()
    assert isinstance(first_provider, SparkProviderFactory)
    assert isinstance(relocated_provider, SparkProviderFactory)
    assert isinstance(changed_provider, SparkProviderFactory)
    assert first_provider.provider_id == relocated_provider.provider_id
    assert first_provider.provider_id != changed_provider.provider_id


def test_moss_translation_speech_uses_reverse_branch_roles(tmp_path) -> None:
    speech = (
        translations(
            root=tmp_path / "translation",
            staging_dir=tmp_path / "translation-staging",
            split="train[:2]",
            filter=None,
        )
        .direction(source=Lang.EN, target=Lang.ZH)
        .synthesize("moss", root=tmp_path / "speech")
    )

    provider = speech._provider()

    assert isinstance(provider, MossProviderFactory)
    assert provider.source_role is Role.TARGET
    assert provider.target_role is Role.SOURCE
    assert speech._input_id().startswith("wmt19-translation-moss-speech-v2:")


def test_moss_translation_speech_materializes_reverse_pair_atomically(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    monkeypatch.setattr(translation_module.wmt19, "raw", lambda **_options: _Pairs())
    calls: list[tuple[str, str, int]] = []
    monkeypatch.setattr(
        MossProviderFactory,
        "__call__",
        lambda factory, _device: _MossSpeechProvider(
            factory.source_role,
            factory.target_role,
            calls,
        ),
    )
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
    translation_source.branch("en-zh").produce(device="cpu", max_new_samples=1)
    stage = Stage(
        key="model_v2",
        rule=FilterRule(
            "test-translation-model-v2-accept-all",
            _SourceTextFilterFactory(frozenset({"zh:en-0"})),
            content_id="test-translation-model-v2-accept-all",
        ),
        labels=("accept",),
        metrics=False,
        execution=Execution.MODEL,
    )
    monkeypatch.setattr(
        translation_speech_module,
        "_translation_filter_stage",
        lambda: stage,
    )
    speech = resource.direction(source=Lang.EN, target=Lang.ZH).synthesize(
        "moss",
        root=tmp_path / "speech",
        staging_dir=tmp_path / "speech-staging",
    )
    translation_speech_module._translation_filter_decisions(speech.source).produce(
        device="cpu",
        batch_size=1,
        commit_samples=1,
        num_workers=0,
        write_workers=0,
    )

    status = speech.produce(
        device="cpu",
        max_new_samples=1,
        fragment_samples=1,
        write_workers=0,
    )

    assert status.completed_samples == 1
    assert calls == [("en-0", "zh:en-0", len("en-0"))]
    dataset = speech.load()
    try:
        sample = dataset[0]
        source_audio = sample[Role.TARGET, Modality.AUDIO]
        target_audio = sample[Role.SOURCE, Modality.AUDIO]
        assert isinstance(source_audio, AudioItem)
        assert isinstance(target_audio, AudioItem)
        assert AudioMeta.SPEAKER_ID not in source_audio.meta
        assert AudioMeta.SPEAKER_ID not in target_audio.meta
    finally:
        _close(dataset)


def test_translation_speech_rejects_backend_specific_option_mixing(tmp_path) -> None:
    resource = translations(
        root=tmp_path / "translation",
        staging_dir=tmp_path / "translation-staging",
        split="train[:2]",
        filter=None,
    ).direction(source=Lang.ZH, target=Lang.EN)

    with pytest.raises(
        ValueError,
        match="available providers: qwen, moss, spark, cosyvoice2, cosyvoice3",
    ):
        resource.synthesize("other")
    with pytest.raises(ValueError, match="does not accept speaker options"):
        resource.synthesize("moss", speaker_ids=("vivian",))
    with pytest.raises(ValueError, match="does not accept qwen_lineage"):
        resource.synthesize("moss", qwen_lineage="cycle_v1")
    with pytest.raises(ValueError, match="does not accept reference_seconds"):
        resource.synthesize("qwen", reference_seconds=1.0)
    with pytest.raises(ValueError, match="does not accept speaker_seed"):
        resource.synthesize("qwen", qwen_lineage="cycle_v1", speaker_seed=0)
    with pytest.raises(ValueError, match="unsupported Qwen translation speech lineage"):
        resource.synthesize("qwen", qwen_lineage="unknown")
    with pytest.raises(ValueError, match="requires reference_audio"):
        resource.synthesize("spark", reference_text="reference")
    with pytest.raises(TypeError, match="requires string reference_text"):
        resource.synthesize(
            "spark",
            reference_audio=tmp_path / "reference.wav",
        )
    with pytest.raises(ValueError, match="does not accept speaker options"):
        resource.synthesize(
            "spark",
            reference_audio=tmp_path / "reference.wav",
            reference_text="reference",
            speaker_ids=("vivian",),
        )
    with pytest.raises(ValueError, match="does not accept reference_seconds"):
        resource.synthesize(
            "spark",
            reference_audio=tmp_path / "reference.wav",
            reference_text="reference",
            reference_seconds=1.0,
        )
    with pytest.raises(ValueError, match="reference_id must be non-empty"):
        resource.synthesize(
            "spark",
            reference_audio=tmp_path / "reference.wav",
            reference_text="reference",
            reference_id="",
        )
    with pytest.raises(ValueError, match="requires load_vllm=True"):
        resource.synthesize("cosyvoice3", max_concurrency=2)
    qwen_vllm = resource.synthesize(
        "qwen",
        qwen_lineage="cycle_v2",
        load_vllm=True,
        max_concurrency=2,
    )
    assert qwen_vllm.load_vllm is True
    assert qwen_vllm.max_concurrency == 2


@pytest.mark.parametrize("provider", ["moss", "cosyvoice3"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_translation_speech_rejects_non_finite_reference_seconds(
    tmp_path: Path,
    provider: str,
    value: float,
) -> None:
    resource = translations(
        root=tmp_path / "translation",
        split="train[:2]",
        filter=None,
    ).direction(source=Lang.ZH, target=Lang.EN)

    with pytest.raises(ValueError, match="finite and positive"):
        resource.synthesize(provider, reference_seconds=value)


def test_translation_speech_seed_changes_input_identity(tmp_path) -> None:
    resource = translations(
        root=tmp_path / "translation",
        staging_dir=tmp_path / "translation-staging",
        split="train[:2]",
        filter=None,
    ).direction(source=Lang.ZH, target=Lang.EN)

    first = resource.synthesize(
        "qwen",
        root=tmp_path / "speech",
        qwen_lineage="random_v2",
        speaker_seed=7,
    )
    repeated = resource.synthesize(
        "qwen",
        root=tmp_path / "speech",
        qwen_lineage="random_v2",
        speaker_seed=7,
    )
    changed = resource.synthesize(
        "qwen",
        root=tmp_path / "speech",
        qwen_lineage="random_v2",
        speaker_seed=8,
    )

    assert first._input_id() == repeated._input_id()
    assert first._input_id() != changed._input_id()


def test_qwen_translation_speech_uses_canonical_lineage_default(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.delenv("LOCATION", raising=False)
    monkeypatch.setattr(
        translation_speech_module,
        "datasets_home",
        lambda: tmp_path / "datasets",
    )
    monkeypatch.setattr(
        translation_speech_module,
        "dynamic_home",
        lambda: tmp_path / "dynamic",
    )
    speech = (
        translations(root=tmp_path / "translation", split="train", filter=None)
        .direction(source=Lang.ZH, target=Lang.EN)
        .synthesize("qwen")
    )

    assert speech._qwen_resource().lineage == "cycle_v3"
    assert speech.output_dir == (
        tmp_path / "datasets/wmt19/machine_translation/qwen3-0.6b/"
        "model-v2-selection-v1/branches/zh-en/"
        "text_to_speech/qwen/cycle-v3/waveform/train"
    )
    tokenized = speech.tokenize("bicodec")._binding()
    assert tokenized.output_dir == (
        tmp_path / "datasets/wmt19/machine_translation/qwen3-0.6b/"
        "model-v2-selection-v1/branches/zh-en/"
        "text_to_speech/qwen/cycle-v3/tokenizer/bicodec/train"
    )
    assert tokenized.staging_dir == (
        tmp_path / "dynamic/anydataset/materialize/wmt19/machine_translation/"
        "qwen3-0.6b/model-v2-selection-v1/branches/zh-en/"
        "text_to_speech/qwen/cycle-v3/tokenizer/bicodec/train"
    )
    quality_tokenized = speech.quality("generated").tokenize("bicodec")._binding()
    assert quality_tokenized.output_dir == tokenized.output_dir
    assert quality_tokenized.staging_dir == tokenized.staging_dir
    assert speech._dataset_id() == "wmt19-qwen-translation-speech-v4"
    assert speech._input_id().startswith("wmt19-translation-speech-v4:")
    input_factory = cast(Any, speech._input_factory())
    assert input_factory.speaker_mode == "cycle"
    assert input_factory.speaker_seed is None
    assert input_factory.selected_input is True


def test_explicit_qwen_lineage_is_independent_of_physical_root(tmp_path) -> None:
    language = translations(
        root=tmp_path / "translation",
        split="train",
        filter=None,
    ).direction(source=Lang.ZH, target=Lang.EN)
    root = tmp_path / "speech"
    cycle = language.synthesize("qwen", root=root, qwen_lineage="cycle_v1")
    random = language.synthesize("qwen", root=root, qwen_lineage="random_v2")

    assert cycle.output_dir == random.output_dir
    assert cycle._dataset_id() == "wmt19-qwen-translation-speech-v1"
    assert random._dataset_id() == "wmt19-qwen-translation-speech-v2"
    assert cycle._input_id() != random._input_id()


def test_cosyvoice_reference_id_changes_input_identity(tmp_path) -> None:
    resource = translations(
        root=tmp_path / "translation",
        staging_dir=tmp_path / "translation-staging",
        split="train[:2]",
        filter=None,
    ).direction(source=Lang.ZH, target=Lang.EN)

    first = resource.synthesize("cosyvoice3", reference_id="seed-v1")
    repeated = resource.synthesize("cosyvoice3", reference_id="seed-v1")
    changed = resource.synthesize("cosyvoice3", reference_id="seed-v2")

    assert first._input_id() == repeated._input_id()
    assert first._input_id() != changed._input_id()


def test_qwen_speech_prompt_cost_uses_larger_role_prompt() -> None:
    cost = QwenSpeechPromptCost()
    estimator = _PromptEstimator()
    cost._estimator = estimator

    value = cost(
        {
            (Role.SOURCE, Modality.TEXT): _text("short", Lang.ZH),
            (Role.TARGET, Modality.TEXT): _text("a longer target", Lang.EN),
        }
    )

    assert value == len("a longer target") + 10
    assert estimator.texts == ["short", "a longer target"]
    assert cost.identity == estimator.identity


def test_qwen_speech_prompt_identity_does_not_ensure_artifact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        type(QWEN_TTS),
        "ensure",
        lambda *_args, **_kwargs: pytest.fail("identity ensured the model artifact"),
    )

    assert QwenSpeechPromptCost().identity


def test_qwen_prompt_estimator_matches_anytrain_semantics(
    tmp_path: Path,
) -> None:
    from anytrain.tts.qwen import QwenCustomVoicePromptEstimator

    calls: list[dict[str, object]] = []

    class Processor:
        def __call__(self, **kwargs: object) -> dict[str, torch.Tensor]:
            calls.append(kwargs)
            return {"input_ids": torch.arange(6).reshape(1, 6)}

    workspace_estimator = _QwenPromptEstimator(tmp_path)
    delegate = QwenCustomVoicePromptEstimator(
        model=QWEN_PROMPT_MODEL,
        revision=QWEN_PROMPT_MODEL_REVISION,
    )
    delegate._processor = Processor()
    workspace_estimator._estimator = delegate
    anytrain_estimator = QwenCustomVoicePromptEstimator(
        model=QWEN_PROMPT_MODEL,
        revision=QWEN_PROMPT_MODEL_REVISION,
    )

    assert workspace_estimator.estimate("hello") == 6
    assert workspace_estimator.identity == anytrain_estimator.identity
    assert calls == [
        {
            "text": "<|im_start|>assistant\nhello<|im_end|>\n<|im_start|>assistant\n",
            "return_tensors": "pt",
            "padding": True,
        }
    ]
    for value in (123, "  "):
        with pytest.raises((TypeError, ValueError)) as workspace_error:
            workspace_estimator.estimate(value)  # type: ignore[arg-type]
        anytrain_estimator._processor = Processor()
        with pytest.raises(type(workspace_error.value)) as anytrain_error:
            anytrain_estimator.estimate(value)  # type: ignore[arg-type]
        assert str(workspace_error.value) == str(anytrain_error.value)


def test_qwen_prompt_estimator_loads_processor_from_artifact_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    class Processor:
        def __call__(self, **_kwargs: object) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.arange(4).reshape(1, 4)}

    class AutoProcessor:
        @staticmethod
        def from_pretrained(source: str, **kwargs: object) -> Processor:
            calls.append((source, kwargs))
            return Processor()

    estimator = _QwenPromptEstimator(tmp_path / "artifact")
    transformers = ModuleType("transformers")
    transformers.AutoProcessor = AutoProcessor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    assert estimator.estimate("hello") == 4
    assert estimator.estimate("again") == 4
    assert calls == [
        (
            str(tmp_path / "artifact"),
            {"fix_mistral_regex": True, "local_files_only": True},
        )
    ]


def test_translation_speech_exposes_prompt_costs_only_for_qwen(tmp_path) -> None:
    language = translations(
        root=tmp_path / "translation",
        split="train[:2]",
        filter=None,
    ).direction(source=Lang.ZH, target=Lang.EN)
    qwen = language.synthesize("qwen", root=tmp_path / "speech")

    costs = qwen.prompt_costs(
        cache_dir=tmp_path / "cache",
        local_files_only=False,
    )

    assert isinstance(costs, QwenSpeechPromptCost)
    assert QWEN_PROMPT_MODEL == "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    assert QWEN_PROMPT_MODEL_REVISION == "0c0e3051f131929182e2c023b9537f8b1c68adfe"
    assert costs.cache_dir == tmp_path / "cache"
    assert not costs.local_files_only
    with pytest.raises(ValueError, match="only available for Qwen"):
        language.synthesize("moss").prompt_costs()


def test_translation_speech_work_metrics_sum_role_audio() -> None:
    sample = {
        (Role.SOURCE, Modality.AUDIO): AudioItem(
            views={AudioView.WAVEFORM: (torch.zeros(1, 30_000), 24_000)},
            meta={AudioMeta.DURATION: 1.25},
        ),
        (Role.TARGET, Modality.AUDIO): AudioItem(
            views={AudioView.WAVEFORM: (torch.zeros(1, 48_000), 24_000)},
            meta={AudioMeta.DURATION: 2.0},
        ),
    }

    assert _speech_audio_seconds(sample) == 3.25
    assert _speech_codec_token_equivalent(sample) == 39


def test_translation_speech_produce_forwards_cost_options(tmp_path, monkeypatch) -> None:
    captured: dict[str, Any] = {}
    expected = object()

    class _Binding:
        def produce(
            self,
            options: ViewMaterializationOptions,
            **kwargs: Any,
        ) -> object:
            captured["options"] = options
            captured["produce"] = kwargs
            return expected

    def binding(
        _self: WMT19TranslationSpeech,
        access: MaterializedViewAccess,
        *,
        provider: object,
        provider_factory: object | None = None,
        selection: bool = False,
    ) -> _Binding:
        assert not selection
        captured["access"] = access
        captured["provider"] = provider
        captured["provider_factory"] = provider_factory
        return _Binding()

    monkeypatch.setattr(WMT19TranslationSpeech, "_binding", binding)
    monkeypatch.setattr(
        WMT19TranslationSpeech,
        "_canonical_provider",
        lambda _self, **_options: _SpeechProviderFactory(),
    )
    speech = (
        translations(
            root=tmp_path / "translation",
            staging_dir=tmp_path / "translation-staging",
            split="train[:2]",
            filter=None,
        )
        .direction(source=Lang.ZH, target=Lang.EN)
        .synthesize("qwen", root=tmp_path / "speech")
    )
    costs = (13, 21)
    cost_batching = CostBatching(
        cost_aggregation="padded_max",
        planning_window=64,
        max_padding_ratio=0.1,
        oldest_pending_policy="include",
    )

    result = speech.produce(
        device="cpu",
        max_new_samples=2,
        batch_size=32,
        fragment_samples=2,
        costs=costs,
        max_batch_memory=512,
        cost_batching=cost_batching,
    )

    assert result is expected
    options = captured["options"]
    assert isinstance(options, ViewMaterializationOptions)
    assert options.batch_size == 32
    assert options.fragment_samples == 2
    assert options.num_workers == 0
    assert options.prefetch_factor is None
    assert options.write_workers == 1
    assert options.write_prefetch is None
    assert options.costs == costs
    assert options.cost_name == "qwen_pair_max_prompt_tokens"
    assert options.max_batch_memory == 512
    assert options.cost_batching == cost_batching
    assert captured["access"] is MaterializedViewAccess.WRITE
    assert captured["provider_factory"] is captured["provider"]


def test_translation_speech_defaults_include_only_for_qwen_cost_batches(
    tmp_path,
    monkeypatch,
) -> None:
    captured: dict[str, Any] = {}

    class _Binding:
        def produce(
            self,
            options: ViewMaterializationOptions,
            **kwargs: Any,
        ) -> object:
            captured["options"] = options
            captured["produce"] = kwargs
            return object()

    def binding(
        _self: WMT19TranslationSpeech,
        _access: MaterializedViewAccess,
        *,
        provider: object,
        provider_factory: object | None = None,
        selection: bool = False,
    ) -> _Binding:
        assert not selection
        captured["provider"] = provider
        captured["provider_factory"] = provider_factory
        return _Binding()

    monkeypatch.setattr(WMT19TranslationSpeech, "_binding", binding)
    monkeypatch.setattr(
        WMT19TranslationSpeech,
        "_canonical_provider",
        lambda _self, **_options: _SpeechProviderFactory(),
    )
    speech = (
        translations(
            root=tmp_path / "translation",
            staging_dir=tmp_path / "translation-staging",
            split="train[:2]",
            filter=None,
        )
        .direction(source=Lang.ZH, target=Lang.EN)
        .synthesize("qwen", root=tmp_path / "speech")
    )

    speech.produce(
        max_new_samples=2,
        costs=(13, 21),
        max_batch_memory=800,
    )

    options = captured["options"]
    assert isinstance(options, ViewMaterializationOptions)
    assert options.cost_batching == CostBatching(oldest_pending_policy="include")
    assert captured["produce"]["device"] == ("cpu",)

    captured.clear()
    moss = (
        translations(
            root=tmp_path / "translation",
            staging_dir=tmp_path / "translation-staging",
            split="train[:2]",
            filter=None,
        )
        .direction(source=Lang.ZH, target=Lang.EN)
        .synthesize("moss", root=tmp_path / "speech")
    )
    moss.produce(
        device="cpu",
        max_new_samples=2,
        costs=(13, 21),
        max_batch_memory=800,
    )

    moss_options = captured["options"]
    assert isinstance(moss_options, ViewMaterializationOptions)
    assert moss_options.cost_batching == CostBatching()


def test_translation_speech_status_does_not_open_source(tmp_path, monkeypatch) -> None:
    def load_source(**_options: object) -> MapStyleABC:
        raise AssertionError("status must not open the WMT19 source")

    monkeypatch.setattr(translation_module.wmt19, "raw", load_source)
    speech = (
        translations(
            root=tmp_path / "translation",
            staging_dir=tmp_path / "translation-staging",
            split="train[:2]",
            filter=None,
        )
        .direction(source=Lang.ZH, target=Lang.EN)
        .synthesize("qwen", root=tmp_path / "speech")
    )

    status = speech.status()
    input_status = speech.production_input_status()

    assert status.expected_samples is None
    assert status.completed_samples == 0
    assert not status.sealed
    assert input_status.expected_samples is None
    assert input_status.completed_samples == 0
    assert not input_status.sealed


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
        provider="qwen",
        root=tmp_path / "speech",
        translation_root=tmp_path / "translation",
        directions=((Lang.EN, Lang.ZH), (Lang.ZH, Lang.EN)),
    )

    dataset = resource.load()
    assert isinstance(dataset, SampleIdentity)
    assert len(dataset) == 2
    assert dataset.sample_id(0) == "en-zh:row-0"
    assert dataset.sample_id(1) == "zh-en:row-0"
    assert dataset[-1] == dataset[1]

    _close(dataset)
    assert all(branch.closed for branch in opened)


def test_translation_speech_dataset_preserves_default_direction_order(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        WMT19TranslationSpeech,
        "load",
        lambda resource: _LoadedDirection(resource.source.branch_id),
    )
    resource = translation_speech_dataset(
        provider="qwen",
        root=tmp_path / "speech",
        translation_root=tmp_path / "translation",
    )

    dataset = resource.load()
    assert isinstance(dataset, SampleIdentity)
    assert dataset.sample_id(0) == "zh-en:row-0"
    assert dataset.sample_id(1) == "en-zh:row-0"
    _close(dataset)


def test_translation_speech_dataset_validates_complete_directions(tmp_path) -> None:
    with pytest.raises(ValueError, match="directions must be unique"):
        translation_speech_dataset(
            translation_root=tmp_path / "translation",
            directions=((Lang.ZH, Lang.EN), (Lang.ZH, Lang.EN)),
        )

    with pytest.raises(ValueError, match="must be zh->en or en->zh"):
        translation_speech_dataset(
            translation_root=tmp_path / "translation",
            directions=((Lang.DE, Lang.EN),),
        )

    with pytest.raises(ValueError, match="directions must contain .* pairs"):
        translation_speech_dataset(
            translation_root=tmp_path / "translation",
            directions=((Lang.ZH,),),  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("directions", [None, "zh-en", b"zh-en", {("zh", "en")}])
def test_translation_speech_dataset_rejects_invalid_directions_container(
    tmp_path,
    directions: object,
) -> None:
    with pytest.raises(TypeError, match="directions must be a sequence of pairs"):
        translation_speech_dataset(
            translation_root=tmp_path / "translation",
            directions=directions,  # type: ignore[arg-type]
        )


def test_translation_speech_dataset_propagates_explicit_qwen_lineage(
    tmp_path,
    monkeypatch,
) -> None:
    opened: list[WMT19TranslationSpeech] = []

    def load(resource: WMT19TranslationSpeech) -> MapStyleABC:
        opened.append(resource)
        return _LoadedDirection(resource.source.branch_id)

    monkeypatch.setattr(
        translation_speech_module,
        "datasets_home",
        lambda: tmp_path / "datasets",
    )
    resource = translation_speech_dataset(
        provider="qwen",
        translation_root=tmp_path / "translation",
        qwen_lineage="cycle_v1",
    )
    monkeypatch.setattr(WMT19TranslationSpeech, "load", load)

    dataset = resource.load()
    try:
        assert resource.qwen_lineage == "cycle_v1"
        assert [speech.qwen_lineage for speech in opened] == ["cycle_v1", "cycle_v1"]
        assert all(speech.resolved_qwen_lineage == "cycle_v1" for speech in opened)
        assert all(
            speech.output_dir
            == tmp_path
            / "datasets/wmt19/machine_translation/qwen3-0.6b/branches"
            / speech.source.branch_id
            / "text_to_speech/qwen/cycle-v1/waveform/train"
            for speech in opened
        )
        assert all(
            speech.dataset_id.startswith("wmt19-qwen-translation-speech-v1:") for speech in opened
        )
        assert all(speech.input_id.startswith("wmt19-translation-speech-v1:") for speech in opened)
    finally:
        _close(dataset)


def _assert_pair(sample: Sample, *, speaker: str) -> None:
    for role in (Role.SOURCE, Role.TARGET):
        text = sample[role, Modality.TEXT]
        audio = sample[role, Modality.AUDIO]
        assert isinstance(text, TextItem)
        assert isinstance(audio, AudioItem)
        assert TextView.SPEAKERS not in text.views
        assert AudioView.WAVEFORM in audio.views
        assert audio.meta[AudioMeta.SPEAKER_ID] == speaker


def _close(value: object) -> None:
    close = getattr(value, "close", None)
    assert callable(close)
    close()


def _text(value: str, language: Lang) -> TextItem:
    return TextItem(
        views={TextView.TEXT: value},
        meta={TextMeta.LANG: language},
    )


def _audio(marker: int) -> AudioItem:
    waveform = torch.full((1, 4), marker, dtype=torch.float32)
    return AudioItem(
        views={AudioView.WAVEFORM: (waveform, 4)},
        meta={AudioMeta.DURATION: 1.0},
    )


def _wav_file() -> FileBytes:
    stream = BytesIO()
    with wave.open(stream, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(24_000)
        writer.writeframes(b"\x00\x00")
    return FileBytes(stream.getvalue(), ".wav")
