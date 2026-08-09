from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import pytest
import torch
from anydataset.dataset import AnyDataset, MapStyleABC
from anydataset.dataset.universe import DatasetUniverse
from anydataset.dataset.view import DecisionSet, SelectionView
from anydataset.filter import DecisionStatus, FilterDecision, FilterRule
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Item,
    Lang,
    Modality,
    Reference,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextView,
)

from scripts.s2st import generation, models, producer
from scripts.s2st.generation import (
    FactoryStep,
    FakeTranslator,
    FakeTTS,
    GenerationConfig,
    GenerationController,
    StepAction,
    TranslatorBackend,
    TTSBackend,
    config_from_environment,
)
from zhuyin.datasets import s2st
from zhuyin.datasets._s2st import (
    Growth,
    LanguageSources,
    ReferenceAudio,
    S2STConfig,
    S2STDataset,
    S2STStage,
    SourceSlot,
    SpeakerList,
)
from zhuyin.datasets._s2st import catalog as s2st_catalog_module
from zhuyin.datasets._s2st import quality as s2st_quality
from zhuyin.datasets._s2st.catalog import (
    CatalogPublisher,
    FinalCatalog,
    FinalCatalogEntry,
    PairIndexRecord,
    read_pair_index,
)

_TRANSLATOR_PROFILE: Mapping[str, object] = {
    "name": "test-translator",
    "model": "test/translator",
    "revision": "translator-v1",
    "runtime": "qwen3-transformers",
    "language_names": {
        "zh": "Chinese",
        "en": "English",
        "fr": "French",
        "de": "German",
    },
}
_QWEN_TTS_PROFILE: Mapping[str, object] = {
    "name": "test-qwen-tts",
    "model": "test/qwen-tts",
    "revision": "qwen-tts-v1",
    "runtime": "qwen3-tts",
    "voice_mode": "speaker",
    "language_names": {
        "zh": "Chinese",
        "en": "English",
        "fr": "French",
        "de": "German",
    },
}
_MOSS_TTS_PROFILE: Mapping[str, object] = {
    "name": "test-moss-tts",
    "model": "test/moss-tts",
    "revision": "moss-tts-v1",
    "codec_model": "test/moss-codec",
    "codec_revision": "moss-codec-v1",
    "runtime": "moss-tts-transformers5",
    "voice_mode": "reference",
    "language_names": None,
}


@pytest.fixture(autouse=True)
def isolated_anydataset_home(
    clean_workspace_env: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del clean_workspace_env
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))


class _SourceRows(MapStyleABC):
    def __init__(self, language: Lang, count: int, *, audio: bool = False) -> None:
        self.language = language
        self.count = count
        self.audio = audio

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> Sample:
        if index < 0 or index >= self.count:
            raise IndexError(index)
        sample: dict[Reference, Item] = {
            (Role.DEFAULT, Modality.TEXT): TextItem(
                views={TextView.TEXT: f"{self.language.value}-{index}"},
                meta={TextMeta.LANG: self.language},
            )
        }
        if self.audio:
            waveform = torch.full((1, 8), float(index + 1))
            sample[(Role.DEFAULT, Modality.AUDIO)] = AudioItem(
                views={AudioView.WAVEFORM: (waveform, 16_000)},
                meta={AudioMeta.DURATION: waveform.shape[-1] / 16_000},
            )
        return sample


@dataclass(frozen=True)
class _SourceRowsFactory:
    language: Lang
    count: int
    audio: bool = False

    def __call__(self) -> MapStyleABC:
        return _SourceRows(self.language, self.count, audio=self.audio)


@dataclass(frozen=True)
class _DecisionStatus:
    expected_samples: int
    completed_samples: int

    @property
    def pending_samples(self) -> int:
        return self.expected_samples - self.completed_samples


class _DecisionSourceFactory:
    def __init__(self, language: Lang, count: int) -> None:
        self.language = language
        self.count = count
        self.completed = 0
        self.calls: list[dict[str, object]] = []

    def __call__(self) -> MapStyleABC:
        return _SourceRows(self.language, self.count)

    def decision_key(self) -> str:
        return "shared-decisions"

    def decision_status(self) -> _DecisionStatus:
        return _DecisionStatus(self.count, self.completed)

    def produce_decisions(self, **kwargs: object) -> _DecisionStatus:
        self.calls.append(dict(kwargs))
        self.completed = min(self.count, self.completed + 2)
        return self.decision_status()


class _GeneratedQualityDecisions:
    def __init__(self, count: int) -> None:
        self.count = count
        self.completed = 0
        self.calls: list[dict[str, object]] = []
        self.rule = FilterRule(
            "test_generated_quality",
            s2st_quality.TranslationQualityFactory(),
        )
        self.labels = ("accept",)
        self.metrics = True

    def status(self) -> DecisionStatus:
        return DecisionStatus(self.count, self.completed)

    def produce(self, **options: object) -> DecisionStatus:
        self.calls.append(dict(options))
        self.completed = self.count
        return self.status()


class _MutableSourceRows(_SourceRows):
    def __init__(self, language: Lang, count: int) -> None:
        super().__init__(language, count)
        self.reads = 0
        self.available = True

    def __getitem__(self, index: int) -> Sample:
        if not self.available:
            raise AssertionError("frozen source input must not be read again")
        self.reads += 1
        return super().__getitem__(index)


class _WMT19Rows(MapStyleABC):
    def __init__(self, count: int) -> None:
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> Sample:
        if index < 0 or index >= self.count:
            raise IndexError(index)
        return {
            (Role.SOURCE, Modality.TEXT): TextItem(
                views={TextView.TEXT: f"zh-{index}"},
                meta={TextMeta.LANG: Lang.ZH},
            ),
            (Role.TARGET, Modality.TEXT): TextItem(
                views={TextView.TEXT: f"en-{index}"},
                meta={TextMeta.LANG: Lang.EN},
            ),
        }


@dataclass(frozen=True)
class _PublishedDecisions:
    dataset: MapStyleABC

    def open(self) -> MapStyleABC:
        return self.dataset

    def status(self) -> _DecisionStatus:
        return _DecisionStatus(len(self.dataset), len(self.dataset))

    def produce(self, **_options: object) -> _DecisionStatus:
        return self.status()


@dataclass(frozen=True)
class _StaticQualityDecisions:
    root: Path
    lineage_id: str
    stage: S2STStage
    labels: tuple[str, ...]

    def open(self) -> SelectionView:
        dataset = S2STDataset(
            self.root,
            self.lineage_id,
            stage=self.stage,
        )
        universe = DatasetUniverse(dataset)
        selection = DecisionSet(universe, self.labels).select("accept")
        return SelectionView(universe, (selection,))


@dataclass(frozen=True)
class _TranslationCall:
    texts: tuple[str, ...]
    sources: tuple[str, ...]
    targets: tuple[str, ...]


class _RecordingTranslator:
    def __init__(self, *, fail_on_call: int | None = None) -> None:
        self.fail_on_call = fail_on_call
        self.calls: list[_TranslationCall] = []

    def config_hash(self) -> str:
        return "recording-translator-v1"

    def translate(
        self,
        texts: Sequence[str],
        source_languages: Sequence[str],
        target_languages: Sequence[str],
    ) -> list[str]:
        call = _TranslationCall(
            tuple(texts),
            tuple(source_languages),
            tuple(target_languages),
        )
        self.calls.append(call)
        if self.fail_on_call == len(self.calls):
            raise RuntimeError("interrupted translation")
        return [f"{target} translation of {text}" for text, target in zip(texts, target_languages)]


class _SourceVisibleTranslator(FakeTranslator):
    def __init__(self, root: Path, lineage_id: str) -> None:
        self.root = root
        self.lineage_id = lineage_id

    def translate(
        self,
        texts: Sequence[str],
        source_languages: Sequence[str],
        target_languages: Sequence[str],
    ) -> list[str]:
        with S2STDataset(
            self.root,
            self.lineage_id,
            stage=S2STStage.SOURCE,
        ) as source:
            assert len(source) == len(texts)
        with S2STDataset(
            self.root,
            self.lineage_id,
            stage=S2STStage.TRANSLATION,
        ) as translation:
            assert len(translation) == 0
        return super().translate(texts, source_languages, target_languages)


@dataclass(frozen=True)
class _TTSCall:
    text: str
    speaker: str | None
    language: str | None
    language_set: bool
    seed_set: bool
    max_new_tokens: int | None
    temperature: float | None
    reference: bool


@dataclass(frozen=True)
class _TTSOutput:
    waveform: torch.Tensor
    sample_rate: int
    duration: float


class _RecordingTTS:
    def __init__(self, *, fail_on_call: int | None = None) -> None:
        self.fail_on_call = fail_on_call
        self.calls: list[_TTSCall] = []

    def config_hash(self) -> str:
        return "recording-tts-v1"

    def synthesize(
        self,
        text: str,
        options: object | None = None,
        **kwargs: object,
    ) -> _TTSOutput:
        fields = cast(frozenset[str], getattr(options, "_set_fields", frozenset()))
        speaker = getattr(options, "speaker", None)
        language = getattr(options, "language", None)
        assert speaker is None or isinstance(speaker, str)
        assert language is None or isinstance(language, str)
        return self._record(
            text,
            speaker=speaker,
            language=language,
            language_set="language" in fields,
            seed_set="seed" in fields,
            max_new_tokens=getattr(options, "max_new_tokens", None),
            temperature=getattr(options, "temperature", None),
            reference=kwargs.get("reference_audio") is not None,
        )

    def _record(
        self,
        text: str,
        *,
        speaker: str | None,
        language: str | None,
        language_set: bool,
        seed_set: bool,
        max_new_tokens: int | None,
        temperature: float | None,
        reference: bool,
    ) -> _TTSOutput:
        call = _TTSCall(
            text=text,
            speaker=speaker,
            language=language,
            language_set=language_set,
            seed_set=seed_set,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            reference=reference,
        )
        self.calls.append(call)
        if self.fail_on_call == len(self.calls):
            raise RuntimeError("interrupted TTS")
        digest = hashlib.sha256(
            f"{text}|{call.speaker}|{call.language}|{call.reference}".encode()
        ).digest()
        waveform = torch.full((1, 8), digest[0] / 255)
        return _TTSOutput(
            waveform=waveform,
            sample_rate=16_000,
            duration=waveform.shape[-1] / 16_000,
        )


class _BatchRecordingTTS(_RecordingTTS):
    def __init__(self, *, oom_above: int | None = None) -> None:
        super().__init__()
        self.oom_above = oom_above
        self.batch_sizes: list[int] = []

    def synthesize_custom_voice(
        self,
        texts: Sequence[str],
        *,
        speakers: Sequence[str],
        languages: Sequence[str],
        options: object | None = None,
    ) -> list[_TTSOutput]:
        self.batch_sizes.append(len(texts))
        if self.oom_above is not None and len(texts) > self.oom_above:
            raise torch.OutOfMemoryError("CUDA out of memory")
        fields = cast(frozenset[str], getattr(options, "_set_fields", frozenset()))
        return [
            self._record(
                text,
                speaker=speaker,
                language=language,
                language_set=True,
                seed_set="seed" in fields,
                max_new_tokens=getattr(options, "max_new_tokens", None),
                temperature=getattr(options, "temperature", None),
                reference=False,
            )
            for text, speaker, language in zip(texts, speakers, languages, strict=True)
        ]


def _recording_backend_loader(
    factory: str,
    _config: GenerationConfig,
    devices: Sequence[str],
) -> tuple[_RecordingTranslator, ...] | tuple[_RecordingTTS, ...]:
    if len(devices) != 1:
        raise ValueError("test device workers require one device.")
    if factory == "translation":
        return (_RecordingTranslator(),)
    return (_RecordingTTS(),)


def _failed_backend_loader(
    _factory: str,
    _config: GenerationConfig,
    _devices: Sequence[str],
) -> tuple[_RecordingTranslator, ...]:
    raise RuntimeError("model load failed")


def test_fake_backends_publish_complete_source_translation_tts_catalog(
    tmp_path: Path,
) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=1),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=2,
    )
    controller = GenerationController(config)

    translation, tts = _publish_revision(controller, FakeTranslator(), FakeTTS())

    assert translation.manifest is not None
    assert tts.manifest is not None
    assert translation.manifest.stage is S2STStage.TRANSLATION
    assert tts.manifest.stage is S2STStage.TTS
    assert tts.manifest.upstream_snapshot_id == translation.manifest.snapshot_id
    catalog = controller.publisher.load()
    assert catalog.latest_snapshot_id == tts.manifest.snapshot_id
    assert catalog.sample_count == 2
    _records, samples = _entry(controller, 0)
    for sample in samples:
        assert (Role.SOURCE, Modality.TEXT) in sample
        assert (Role.TARGET, Modality.TEXT) in sample
        assert (Role.SOURCE, Modality.AUDIO) in sample
        assert (Role.TARGET, Modality.AUDIO) in sample


def test_translation_quality_uses_each_sample_language_pair() -> None:
    predicate = s2st_quality.TranslationQualityPredicate()
    samples = (
        {
            (Role.SOURCE, Modality.TEXT): TextItem(
                views={TextView.TEXT: "hello world"},
                meta={TextMeta.LANG: Lang.EN},
            ),
            (Role.TARGET, Modality.TEXT): TextItem(
                views={TextView.TEXT: "bonjour monde"},
                meta={TextMeta.LANG: Lang.FR},
            ),
        },
        {
            (Role.SOURCE, Modality.TEXT): TextItem(
                views={TextView.TEXT: "今天是星期一"},
                meta={TextMeta.LANG: Lang.ZH},
            ),
            (Role.TARGET, Modality.TEXT): TextItem(
                views={TextView.TEXT: "Today is Monday"},
                meta={TextMeta.LANG: Lang.EN},
            ),
        },
    )

    decisions = tuple(predicate(sample) for sample in samples)

    assert all(isinstance(decision, FilterDecision) for decision in decisions)
    assert set(predicate.predicates) == {
        (Lang.EN, Lang.FR),
        (Lang.ZH, Lang.EN),
    }
    assert decisions[0].metrics["source_lang"] == "en"
    assert decisions[0].metrics["target_lang"] == "fr"
    assert decisions[1].metrics["source_lang"] == "zh"
    assert decisions[1].metrics["target_lang"] == "en"


def test_translation_quality_publishes_bounded_decision_windows(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=2),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=3,
    )
    controller = GenerationController(config)
    _publish_source(controller)
    translated = controller.translation_once((FakeTranslator(),), batch_size=2)
    assert translated.action is StepAction.COMMITTED
    quality = s2st_quality.decisions(
        tmp_path,
        config.lineage_id,
        S2STStage.TRANSLATION,
        max_new_samples=2,
    )

    assert quality.status() == DecisionStatus(3, 0)
    assert quality.produce(device="cpu", batch_size=2) == DecisionStatus(3, 2)
    assert quality.produce(device="cpu", batch_size=2) == DecisionStatus(3, 3)
    selected = quality.open()
    try:
        assert len(selected) <= 3
    finally:
        selected.close()


def test_speech_selection_intersects_translation_and_speech_quality(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=2),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=3,
    )
    controller = GenerationController(config)
    _publish_revision(controller, FakeTranslator(), FakeTTS())
    labels = {
        S2STStage.TRANSLATION: ("accept", "reject", "accept"),
        S2STStage.TTS: ("accept", "accept", "reject"),
    }

    def decisions(
        root: Path,
        lineage_id: str,
        stage: S2STStage,
        **_options: object,
    ) -> _StaticQualityDecisions:
        return _StaticQualityDecisions(root, lineage_id, stage, labels[stage])

    monkeypatch.setattr(s2st_quality, "decisions", decisions)

    selected = s2st_quality.load_selected(
        tmp_path,
        config.lineage_id,
        S2STStage.TTS,
        s2st.S2STView(),
    )
    candidates = S2STDataset(tmp_path, config.lineage_id, stage=S2STStage.TTS)
    try:
        assert len(candidates) == 3
        assert len(selected) == 1
        assert selected.sample_id(0) == candidates.sample_id(0)
    finally:
        selected.close()
        candidates.close()


def test_source_catalog_is_visible_before_translation_finishes(
    tmp_path: Path,
) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=1),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=2,
    )
    controller = GenerationController(config)
    translator = _SourceVisibleTranslator(tmp_path, config.lineage_id)

    source_step = controller.source_once()

    assert source_step.action is StepAction.COMMITTED
    assert len(controller.publishers[S2STStage.SOURCE].load().entries) == 1
    step = controller.translation_once((translator,), batch_size=2)

    assert step.action is StepAction.COMMITTED
    assert len(controller.publishers[S2STStage.TRANSLATION].load().entries) == 1
    with S2STDataset(
        tmp_path,
        config.lineage_id,
        stage=S2STStage.SOURCE,
    ) as source:
        assert len(source) == 2
    with S2STDataset(
        tmp_path,
        config.lineage_id,
        stage=S2STStage.TRANSLATION,
    ) as translation:
        assert len(translation) == 2
    with S2STDataset(tmp_path, config.lineage_id, stage=S2STStage.TTS) as tts:
        assert len(tts) == 0


def test_translation_commit_samples_exposes_incremental_prefix(
    tmp_path: Path,
) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=3),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=3,
    )
    controller = GenerationController(config)

    source = controller.source_once(commit_samples=1)
    assert source.action is StepAction.COMMITTED
    first = controller.translation_once(
        (FakeTranslator(),),
        batch_size=2,
    )

    assert first.action is StepAction.COMMITTED
    assert controller.publishers[S2STStage.SOURCE].load().sample_count == 1
    assert controller.publishers[S2STStage.TRANSLATION].load().sample_count == 1
    with S2STDataset(
        tmp_path,
        config.lineage_id,
        stage=S2STStage.TRANSLATION,
    ) as translation:
        assert len(translation) == 1

    source = controller.source_once(commit_samples=1)
    assert source.action is StepAction.COMMITTED
    second = controller.translation_once(
        (FakeTranslator(),),
        batch_size=2,
    )

    assert second.action is StepAction.COMMITTED
    assert controller.publishers[S2STStage.SOURCE].load().sample_count == 2
    assert controller.publishers[S2STStage.TRANSLATION].load().sample_count == 2


def test_source_freeze_opens_each_slot_once_for_all_new_rows(
    tmp_path: Path,
) -> None:
    calls = {Lang.EN: 0, Lang.ZH: 0}

    def rows(language: Lang) -> MapStyleABC:
        calls[language] += 1
        return _SourceRows(language, 4)

    config = _config(
        tmp_path,
        (
            _language(Lang.EN, "en", lambda: rows(Lang.EN)),
            _language(Lang.ZH, "zh", lambda: rows(Lang.ZH)),
        ),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=4,
    )

    step = GenerationController(config).source_once(commit_samples=4)

    assert step.action is StepAction.COMMITTED
    assert calls == {Lang.EN: 2, Lang.ZH: 2}


def test_translation_resume_only_recomputes_incomplete_rows(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=2),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=3,
    )
    controller = GenerationController(config)
    translator = _RecordingTranslator(fail_on_call=2)
    _publish_source(controller)

    with pytest.raises(RuntimeError, match="interrupted translation"):
        controller.translation_once((translator,), batch_size=1)
    completed_text = translator.calls[0].texts[0]

    translator.fail_on_call = None
    step = controller.translation_once((translator,), batch_size=1)

    assert step.action is StepAction.COMMITTED
    translated_texts = [text for call in translator.calls for text in call.texts]
    assert translated_texts.count(completed_text) == 1
    assert len(translated_texts) == 4
    assert not (tmp_path / ".generation-staging/translation/00000000").exists()


def test_source_resume_reuses_one_frozen_family_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _MutableSourceRows(Lang.EN, 1)
    languages = (
        _language(Lang.EN, "en", lambda: rows),
        _language(Lang.ZH, "zh", lambda: _SourceRows(Lang.ZH, 1)),
        _language(Lang.FR, "fr", lambda: _SourceRows(Lang.FR, 1)),
    )
    config = _config(
        tmp_path,
        languages,
        voice=SpeakerList(("Vivian",), seed=3),
        initial=1,
    )
    controller = GenerationController(config)
    original_save = generation._StageWork.save
    source_saves = 0

    def interrupted_save(
        work: generation._StageWork,
        index: int,
        sample: Sample,
    ) -> None:
        nonlocal source_saves
        if work.identity["stage"] == S2STStage.SOURCE.value:
            source_saves += 1
            if source_saves == 2:
                raise RuntimeError("source row publication interrupted")
        original_save(work, index, sample)

    with monkeypatch.context() as context:
        context.setattr(generation._StageWork, "save", interrupted_save)
        with pytest.raises(RuntimeError, match="source row publication interrupted"):
            controller.source_once()

    assert rows.reads == 1
    rows.available = False

    step = controller.source_once()

    assert step.action is StepAction.COMMITTED
    assert rows.reads == 1
    snapshot = controller._snapshot(S2STStage.SOURCE, 0)
    texts: set[str] = set()
    for sample in snapshot.samples:
        item = sample[(Role.SOURCE, Modality.TEXT)]
        assert isinstance(item, TextItem)
        text = item.views[TextView.TEXT]
        assert isinstance(text, str)
        texts.add(text)
    assert texts == {"en-0"}


def test_source_resume_rejects_pre_freeze_stage_work_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _MutableSourceRows(Lang.EN, 1)
    languages = (
        _language(Lang.EN, "en", lambda: rows),
        _language(Lang.ZH, "zh", lambda: _SourceRows(Lang.ZH, 1)),
        _language(Lang.FR, "fr", lambda: _SourceRows(Lang.FR, 1)),
    )
    controller = GenerationController(
        _config(
            tmp_path,
            languages,
            voice=SpeakerList(("Vivian",), seed=3),
            initial=1,
        )
    )
    original_save = generation._StageWork.save
    source_saves = 0

    def interrupted_save(
        work: generation._StageWork,
        index: int,
        sample: Sample,
    ) -> None:
        nonlocal source_saves
        if work.identity["stage"] == S2STStage.SOURCE.value:
            source_saves += 1
            if source_saves == 2:
                raise RuntimeError("source row publication interrupted")
        original_save(work, index, sample)

    with monkeypatch.context() as context:
        context.setattr(generation._StageWork, "save", interrupted_save)
        with pytest.raises(RuntimeError, match="source row publication interrupted"):
            controller.source_once()

    identity_path = tmp_path / ".generation-staging/source/00000000/identity.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    assert identity["schema"] == "workspace-s2st-stage-work-v2"
    identity["schema"] = "workspace-s2st-stage-work-v1"
    identity_path.write_text(
        json.dumps(identity, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="staged work identity changed"):
        controller.source_once()


def test_language_backfill_resume_reuses_frozen_published_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial_languages = (
        _language(Lang.EN, "en", lambda: _SourceRows(Lang.EN, 1)),
        _language(Lang.ZH, "zh", lambda: _SourceRows(Lang.ZH, 1)),
    )
    initial = GenerationController(
        _config(
            tmp_path,
            initial_languages,
            voice=SpeakerList(("Vivian",), seed=3),
            initial=1,
        )
    )
    _publish_revision(initial, FakeTranslator(), FakeTTS())

    expanded_languages = (
        *initial_languages,
        _language(Lang.FR, "fr", lambda: _SourceRows(Lang.FR, 1)),
        _language(Lang.DE, "de", lambda: _SourceRows(Lang.DE, 1)),
    )
    controller = GenerationController(
        _config(
            tmp_path,
            expanded_languages,
            voice=SpeakerList(("Vivian",), seed=3),
            initial=1,
            interval=1,
        )
    )
    original_save = generation._StageWork.save
    source_saves = 0

    def interrupted_save(
        work: generation._StageWork,
        index: int,
        sample: Sample,
    ) -> None:
        nonlocal source_saves
        if work.identity["stage"] == S2STStage.SOURCE.value:
            source_saves += 1
            if source_saves == 2:
                raise RuntimeError("source backfill interrupted")
        original_save(work, index, sample)

    with monkeypatch.context() as context:
        context.setattr(generation._StageWork, "save", interrupted_save)
        with pytest.raises(RuntimeError, match="source backfill interrupted"):
            controller.source_once()

    def no_historical_read(
        _root: Path,
        _publisher: CatalogPublisher,
        source_keys: set[tuple[str, int]],
    ) -> dict[tuple[str, int], Sample]:
        assert source_keys == set()
        return {}

    monkeypatch.setattr(generation, "_historical_sources", no_historical_read)
    step = controller.source_once()

    assert step.action is StepAction.COMMITTED
    snapshot = controller._snapshot(S2STStage.SOURCE, 1)
    assert len(snapshot.samples) == 2
    assert all((Role.SOURCE, Modality.AUDIO) in sample for sample in snapshot.samples)


def test_tts_resume_reuses_source_waveform_after_target_failure(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=1),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=1,
    )
    controller = GenerationController(config)
    _publish_source(controller)
    translation = controller.translation_once((FakeTranslator(),))
    assert translation.action is StepAction.COMMITTED
    backend = _RecordingTTS(fail_on_call=2)

    with pytest.raises(RuntimeError, match="interrupted TTS"):
        controller.tts_once((backend,))

    backend.fail_on_call = None
    step = controller.tts_once((backend,))

    assert step.action is StepAction.COMMITTED
    source_text = "en-0"
    assert sum(call.text == source_text for call in backend.calls) == 1
    assert len(backend.calls) == 3
    assert not (tmp_path / ".generation-staging/tts/00000000").exists()


def test_one_family_uses_one_tts_replica_and_synthesizes_source_once(
    tmp_path: Path,
) -> None:
    languages = (
        _language(Lang.EN, "en", lambda: _SourceRows(Lang.EN, 1)),
        _language(Lang.ZH, "zh", lambda: _SourceRows(Lang.ZH, 1)),
        _language(Lang.FR, "fr", lambda: _SourceRows(Lang.FR, 1)),
    )
    config = _config(
        tmp_path,
        languages,
        voice=SpeakerList(("Vivian",), seed=3),
        initial=1,
    )
    controller = GenerationController(config)
    _publish_source(controller)
    translation = controller.translation_once((FakeTranslator(),))
    assert translation.action is StepAction.COMMITTED
    backends = (_RecordingTTS(), _RecordingTTS())

    step = controller.tts_once(backends)

    assert step.action is StepAction.COMMITTED
    active = [backend for backend in backends if backend.calls]
    assert len(active) == 1
    assert len(active[0].calls) == 3
    assert sum(call.text == "en-0" for call in active[0].calls) == 1


def test_tts_batches_source_and_target_synthesis(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=4),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=4,
    )
    controller = GenerationController(config)
    _publish_source(controller)
    translation = controller.translation_once((FakeTranslator(),))
    assert translation.action is StepAction.COMMITTED
    backend = _BatchRecordingTTS()

    step = controller.tts_once((backend,), batch_size=4)

    assert step.action is StepAction.COMMITTED
    assert backend.batch_sizes == [4, 4]
    assert len(backend.calls) == 8


def test_tts_batch_oom_recursively_splits_source_and_target(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=4),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=4,
    )
    controller = GenerationController(config)
    _publish_source(controller)
    translation = controller.translation_once((FakeTranslator(),))
    assert translation.action is StepAction.COMMITTED
    backend = _BatchRecordingTTS(oom_above=2)

    step = controller.tts_once((backend,), batch_size=4)

    assert step.action is StepAction.COMMITTED
    assert backend.batch_sizes == [4, 2, 2, 4, 2, 2]
    assert len(backend.calls) == 8


@pytest.mark.parametrize("voice_mode", ["speaker", "reference"])
def test_language_backfill_reuses_published_source_without_old_factory(
    tmp_path: Path,
    voice_mode: str,
) -> None:
    audio = voice_mode == "reference"
    voice = ReferenceAudio() if audio else SpeakerList(("Vivian",), seed=3)
    tts_profile = _MOSS_TTS_PROFILE if audio else _QWEN_TTS_PROFILE
    initial_languages = _two_languages(count=1, audio=audio)
    first = _config(
        tmp_path,
        initial_languages,
        voice=voice,
        initial=2,
        interval=8,
        tts_profile=tts_profile,
    )
    controller = GenerationController(first)
    translator = _RecordingTranslator()
    tts = _RecordingTTS()
    _publish_revision(controller, translator, tts)
    before = _source_waveforms(controller, 0)
    source_calls = {text: sum(call.text == text for call in tts.calls) for text in ("en-0", "zh-0")}

    def unavailable() -> MapStyleABC:
        raise AssertionError("published source factories must not be reopened")

    expanded_languages = (
        _language(Lang.EN, "en", unavailable, audio=audio),
        _language(Lang.ZH, "zh", unavailable, audio=audio),
        _language(
            Lang.FR,
            "fr",
            lambda: _SourceRows(Lang.FR, 1, audio=audio),
            audio=audio,
        ),
    )
    expanded = _config(
        tmp_path,
        expanded_languages,
        voice=voice,
        initial=2,
        interval=8,
        tts_profile=tts_profile,
    )
    resumed = GenerationController(expanded)

    _publish_revision(resumed, translator, tts)

    after = _source_waveforms(resumed, 1)
    assert set(after) == set(before)
    for key, waveform in after.items():
        assert torch.equal(waveform, before[key])
    assert {
        text: sum(call.text == text for call in tts.calls) for text in source_calls
    } == source_calls
    if audio:
        assert all(not call.language_set for call in tts.calls)


def test_historical_source_lookup_uses_catalog_locations_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=2),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=1,
        interval=1,
    )
    controller = GenerationController(config)
    _publish_revision(controller, FakeTranslator(), FakeTTS())
    _publish_revision(controller, FakeTranslator(), FakeTTS())
    catalog = controller.publisher.load()
    entry = catalog.entries[1]
    summary = next(
        summary for summary in entry.index_summary if summary.first_local_index is not None
    )
    key = (summary.source_slot, summary.source_row)
    validated: list[str] = []
    original_validate = generation.validate_catalog_entry

    def validate(root: Path, value: FinalCatalogEntry) -> None:
        validated.append(value.snapshot_id)
        original_validate(root, value)

    def unexpected(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("historical index or waveform payload was scanned")

    monkeypatch.setattr(generation, "validate_catalog_entry", validate)
    monkeypatch.setattr(generation, "store_digest", unexpected)
    monkeypatch.setattr(s2st_catalog_module, "read_pair_index", unexpected)

    samples = generation._historical_sources(
        controller.root,
        controller.publisher,
        {key, ("missing", 0)},
    )

    assert set(samples) == {key}
    assert validated == [entry.snapshot_id]
    assert isinstance(samples[key][(Role.SOURCE, Modality.AUDIO)], AudioItem)


def test_qwen_generation_uses_model_language_names_without_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        s2st.wmt19,
        "decisions",
        lambda **_kwargs: _PublishedDecisions(_WMT19Rows(1)),
    )
    resource = s2st.source(root=tmp_path, initial_sources=2, interval_sources=1)
    environment = resource.generate().factories["translation"].environment
    config = config_from_environment(environment)
    controller = GenerationController(config)
    translator = _RecordingTranslator()
    tts = _RecordingTTS()

    _publish_revision(controller, translator, tts)

    translated = {pair for call in translator.calls for pair in zip(call.sources, call.targets)}
    assert translated == {
        ("Chinese", "English"),
        ("English", "Chinese"),
    }
    assert {call.language for call in tts.calls} == {"Chinese", "English"}
    assert all(call.language_set for call in tts.calls)
    assert all(not call.seed_set for call in tts.calls)


def test_tts_factory_options_apply_to_source_and_target_synthesis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        s2st.wmt19,
        "decisions",
        lambda **_kwargs: _PublishedDecisions(_WMT19Rows(1)),
    )
    resource = s2st.source(root=tmp_path, initial_sources=1, interval_sources=1)
    environment = resource.generate(
        speech=s2st.FactorySpec(
            devices=("0",),
            options={"max_new_tokens": 96, "temperature": 0.7},
        )
    ).factories["speech"].environment
    config = config_from_environment(
        environment,
        tts_options=json.loads(environment["S2ST_FACTORY_OPTIONS_JSON"]),
    )
    controller = GenerationController(config)
    _publish_source(controller)
    translation = controller.translation_once((FakeTranslator(),))
    assert translation.action is StepAction.COMMITTED
    backend = _RecordingTTS()

    synthesized = controller.tts_once((backend,))

    assert synthesized.action is StepAction.COMMITTED
    assert len(backend.calls) == 2
    assert all(call.max_new_tokens == 96 for call in backend.calls)
    assert all(call.temperature == 0.7 for call in backend.calls)


@pytest.mark.parametrize(
    ("profile", "message"),
    [
        ("translator", "translator profile does not match"),
        ("tts", "TTS profile does not match"),
    ],
)
def test_generation_environment_rejects_tampered_model_profile(
    tmp_path: Path,
    profile: str,
    message: str,
) -> None:
    resource = s2st.source(root=tmp_path)
    environment = dict(resource.generate().factories["translation"].environment)
    payload = json.loads(environment["S2ST_CONFIG_JSON"])
    payload[profile]["revision"] = "tampered"
    environment["S2ST_CONFIG_JSON"] = json.dumps(payload)

    with pytest.raises(ValueError, match=message):
        config_from_environment(environment)


def test_full_moss_profile_controls_lineage_not_declared_language_subset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    languages = _covost_languages()
    resource = s2st.source(
        root=tmp_path / "first",
        tts="moss-tts-v1.5",
        languages=languages,
    )
    expanded = s2st.source(
        root=tmp_path / "expanded",
        tts="moss-tts-v1.5",
        languages={
            **languages,
            "fr": [
                {
                    "name": "fr",
                    "dataset": "covost2",
                    "options": {"source_lang": "fr", "target_lang": "en"},
                }
            ],
        },
    )

    assert expanded.lineage_id == resource.lineage_id

    environment = dict(resource.generate().factories["translation"].environment)
    payload = json.loads(environment["S2ST_CONFIG_JSON"])
    payload["tts"]["codec_revision"] = "tampered"
    environment["S2ST_CONFIG_JSON"] = json.dumps(payload)
    with pytest.raises(ValueError, match="TTS profile does not match"):
        config_from_environment(environment)

    profile = s2st._TTS["moss-tts-v1.5"]
    monkeypatch.setitem(profile, "codec_revision", "moss-codec-v2")
    changed = s2st.source(
        root=tmp_path / "changed",
        tts="moss-tts-v1.5",
        languages=languages,
    )
    assert changed.lineage_id != resource.lineage_id


def test_tts_recovery_cleans_stage_work_after_commit_before_catalog_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=1),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=1,
    )
    controller = GenerationController(config)
    _publish_source(controller)
    translation = controller.translation_once((FakeTranslator(),))
    assert translation.action is StepAction.COMMITTED

    def interrupted_publish(
        _publisher: CatalogPublisher,
        _manifest: object,
        _records: object,
    ) -> object:
        raise RuntimeError("catalog publication interrupted")

    with monkeypatch.context() as context:
        context.setattr(CatalogPublisher, "publish", interrupted_publish)
        with pytest.raises(RuntimeError, match="catalog publication interrupted"):
            controller.tts_once((FakeTTS(),))

    work = tmp_path / ".generation-staging/tts/00000000"
    assert work.exists()

    recovered = controller.tts_once((FakeTTS(),))

    assert recovered.action is StepAction.RECOVERED
    assert controller.publisher.load().sample_count == 1
    assert not work.exists()


def test_tts_stage_work_pins_current_catalog_snapshot(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=2),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=1,
        interval=1,
    )
    controller = GenerationController(config)
    _publish_revision(controller, FakeTranslator(), FakeTTS())
    previous = controller.publisher.load().latest_snapshot_id
    _publish_source(controller)
    translation = controller.translation_once((FakeTranslator(),))
    assert translation.action is StepAction.COMMITTED

    with pytest.raises(RuntimeError, match="interrupted TTS"):
        controller.tts_once((_RecordingTTS(fail_on_call=1),))

    identity = json.loads(
        (tmp_path / ".generation-staging/tts/00000001/identity.json").read_text(encoding="utf-8")
    )
    assert identity["previous_snapshot_id"] == previous


def test_tts_rejects_catalog_sealed_while_stage_is_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=2),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=1,
        interval=1,
    )
    controller = GenerationController(config)
    _publish_revision(controller, FakeTranslator(), FakeTTS())
    _publish_source(controller)
    translation = controller.translation_once((FakeTranslator(),))
    assert translation.action is StepAction.COMMITTED
    backend = _RecordingTTS()
    synthesize = backend.synthesize

    def seal_then_synthesize(
        text: str,
        options: object | None = None,
        **kwargs: object,
    ) -> _TTSOutput:
        if not backend.calls:
            controller.publisher.seal()
        return synthesize(text, options, **kwargs)

    monkeypatch.setattr(backend, "synthesize", seal_then_synthesize)

    with pytest.raises(RuntimeError, match="sealed while the TTS stage was running"):
        controller.tts_once((backend,))

    assert not (tmp_path / "snapshots/tts/00000001").exists()


def test_tts_rejects_catalog_changed_while_stage_is_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=2),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=1,
        interval=1,
    )
    controller = GenerationController(config)
    _publish_revision(controller, FakeTranslator(), FakeTTS())
    _publish_source(controller)
    translation = controller.translation_once((FakeTranslator(),))
    assert translation.action is StepAction.COMMITTED
    backend = _RecordingTTS()
    real_load = controller.publisher.load

    def changed_load() -> FinalCatalog:
        catalog = real_load()
        if not backend.calls:
            return catalog
        latest = replace(catalog.entries[-1], snapshot_id="concurrent-snapshot")
        return FinalCatalog(lineage_id=catalog.lineage_id, entries=(latest,))

    monkeypatch.setattr(controller.publisher, "load", changed_load)

    with pytest.raises(RuntimeError, match="catalog changed while the TTS stage"):
        controller.tts_once((backend,))

    assert not (tmp_path / "snapshots/tts/00000001").exists()


def test_sealed_producer_fails_before_loading_backends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=1),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=1,
    )
    controller = GenerationController(config)
    _publish_revision(controller, FakeTranslator(), FakeTTS())
    controller.publisher.seal()
    monkeypatch.setattr(producer, "config_from_environment", lambda _environment: config)

    def unexpected_load(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("sealed producers must not load model backends")

    monkeypatch.setattr(producer, "load_backends", unexpected_load)

    with pytest.raises(RuntimeError, match="sealed"):
        producer.run(
            "translation",
            environment={
                "S2ST_FACTORY": "translation",
                "CUDA_VISIBLE_DEVICES": "7",
            },
        )


def test_producer_uses_one_replica_per_visible_device_and_forwards_batch_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=3),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=5,
    )
    _publish_source(GenerationController(config))
    monkeypatch.setattr(producer, "config_from_environment", lambda _environment: config)

    result = producer.run(
        "translation",
        environment={
            "S2ST_FACTORY": "translation",
            "CUDA_VISIBLE_DEVICES": "7,3,9",
            "S2ST_FACTORY_OPTIONS_JSON": json.dumps({"batch_size": 2}),
            "S2ST_NUM_WORKERS": "1",
            "S2ST_PROFILE_PATH": str(tmp_path / "translation-profile.jsonl"),
        },
        backend_loader=_recording_backend_loader,
    )

    assert result == 0
    profile = json.loads((tmp_path / "translation-profile.jsonl").read_text())
    assert profile["status"] == "completed"
    assert profile["action"] == "committed"
    assert profile["devices"] == ["7", "3", "9"]
    assert profile["local_devices"] == ["cuda:0", "cuda:1", "cuda:2"]
    assert profile["options"] == {"batch_size": 2}
    assert profile["num_workers"] == 1
    assert profile["added_pairs"] == 5
    assert profile["pairs_per_second"] > 0
    assert [worker["sample_count"] for worker in profile["workers"]] == [2, 2, 1]
    assert [worker["local_device"] for worker in profile["workers"]] == [
        "cuda:0",
        "cuda:1",
        "cuda:2",
    ]


def test_source_producer_deduplicates_decision_inputs_and_profiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = _DecisionSourceFactory(Lang.ZH, 5)
    config = _config(
        tmp_path,
        (
            LanguageSources(
                Lang.ZH,
                (
                    SourceSlot("zh-a", "dataset-zh-a", factory),
                    SourceSlot("zh-b", "dataset-zh-b", factory),
                ),
            ),
            _language(Lang.EN, "en", _SourceRowsFactory(Lang.EN, 1)),
        ),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=1,
    )
    profile = tmp_path / "source-profile.jsonl"
    monkeypatch.setattr(producer, "config_from_environment", lambda _environment: config)

    result = producer.run(
        "source",
        environment={
            "S2ST_FACTORY": "source",
            "S2ST_FACTORY_OPTIONS_JSON": json.dumps(
                {"batch_size": 7, "device": "cpu"}
            ),
            "S2ST_NUM_WORKERS": "2",
            "S2ST_PROFILE_PATH": str(profile),
        },
    )

    assert result == 0
    assert factory.calls == [{"batch_size": 7, "device": "cpu", "num_workers": 2}]
    record = json.loads(profile.read_text())
    assert record["status"] == "completed"
    assert record["action"] == "committed"
    assert record["devices"] == []
    assert record["workers"] == []
    decisions = record["details"]["decisions"]
    assert decisions["added_samples"] == 2
    assert decisions["completed_samples"] == 2
    assert decisions["expected_samples"] == 5


def test_generated_quality_factory_runs_without_loading_generation_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=1),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=1,
    )
    decisions = _GeneratedQualityDecisions(3)
    monkeypatch.setattr(
        generation,
        "quality_decisions",
        lambda *_args, **_kwargs: decisions,
    )
    monkeypatch.setattr(producer, "config_from_environment", lambda _environment: config)

    result = producer.run(
        "translation_filter",
        environment={
            "S2ST_FACTORY": "translation_filter",
            "S2ST_FACTORY_OPTIONS_JSON": json.dumps(
                {"batch_size": 8, "device": "cpu"}
            ),
            "S2ST_NUM_WORKERS": "2",
            "S2ST_PROFILE_PATH": str(tmp_path / "quality-profile.jsonl"),
        },
    )

    assert result == 0
    assert decisions.calls == [{"batch_size": 8, "device": "cpu", "num_workers": 2}]
    profile = json.loads((tmp_path / "quality-profile.jsonl").read_text())
    assert profile["factory"] == "translation_filter"
    assert profile["action"] == "committed"
    assert profile["devices"] == []
    assert profile["workers"] == []
    assert profile["details"] == {
        "added_samples": 3,
        "completed_samples": 3,
        "expected_samples": 3,
        "labels": ["accept"],
        "metrics": True,
        "rule": "test_generated_quality",
    }


def test_tts_producer_processes_independent_physical_store_partitions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=3),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=5,
    )
    controller = GenerationController(config)
    _publish_source(controller)
    translation = controller.translation_once((FakeTranslator(),), batch_size=2)
    assert translation.action is StepAction.COMMITTED
    monkeypatch.setattr(
        producer,
        "config_from_environment",
        lambda _environment, **_kwargs: config,
    )

    result = producer.run(
        "speech",
        environment={
            "S2ST_FACTORY": "speech",
            "CUDA_VISIBLE_DEVICES": "7,3,9",
            "S2ST_FACTORY_OPTIONS_JSON": json.dumps({"max_new_tokens": 96}),
            "S2ST_NUM_WORKERS": "2",
            "S2ST_PROFILE_PATH": str(tmp_path / "tts-profile.jsonl"),
        },
        backend_loader=_recording_backend_loader,
    )

    assert result == 0
    profile = json.loads((tmp_path / "tts-profile.jsonl").read_text())
    assert profile["status"] == "completed"
    assert profile["action"] == "committed"
    assert profile["num_workers"] == 2
    assert profile["added_pairs"] == 5
    assert [worker["sample_count"] for worker in profile["workers"]] == [2, 2, 1]
    assert controller.publisher.load().sample_count == 5


def test_producer_profiles_backend_load_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=1),
        voice=SpeakerList(("Vivian",), seed=3),
        initial=1,
    )
    profile_path = tmp_path / "failed-profile.jsonl"
    monkeypatch.setattr(producer, "config_from_environment", lambda _environment: config)

    with pytest.raises(RuntimeError, match="model load failed"):
        producer.run(
            "translation",
            environment={
                "S2ST_FACTORY": "translation",
                "CUDA_VISIBLE_DEVICES": "4",
                "S2ST_PROFILE_PATH": str(profile_path),
            },
            backend_loader=_failed_backend_loader,
        )

    profile = json.loads(profile_path.read_text())
    assert profile["status"] == "failed"
    assert profile["devices"] == ["4"]
    assert profile["local_devices"] == ["cuda:0"]
    assert profile["load_elapsed_seconds"] >= 0
    assert profile["step_elapsed_seconds"] is None
    assert "S2ST device worker cuda:0 failed: RuntimeError: model load failed" in profile[
        "error"
    ]


def test_backend_pool_receives_close_message_after_worker_process_exits() -> None:
    class ExitedProcess:
        def is_alive(self) -> bool:
            return False

        def join(self, timeout: int) -> None:
            assert timeout == 30

        def terminate(self) -> None:
            raise AssertionError("completed worker must not be terminated")

    class ClosedConnection:
        def __init__(self) -> None:
            self.sent: list[object] = []
            self.closed = False

        def send(self, value: object) -> None:
            self.sent.append(value)

        def poll(self, timeout: float) -> bool:
            assert timeout == 0.1
            return True

        def recv(self) -> object:
            return producer._WorkerClosed(123)

        def close(self) -> None:
            self.closed = True

    connection = ClosedConnection()
    pool = producer._BackendPool.__new__(producer._BackendPool)
    pool.workers = [
        producer._Worker(
            physical_device="7",
            local_device="cuda:0",
            process=ExitedProcess(),
            connection=connection,
        )
    ]
    pool.closed = False

    pool.close()

    assert connection.sent == ["close"]
    assert connection.closed
    assert pool.workers[0].peak_memory_allocated_bytes == 123


def test_backend_pool_accepts_forced_exit_after_close_acknowledgement() -> None:
    class SlowExitProcess:
        def __init__(self) -> None:
            self.alive = True
            self.terminated = False
            self.joins: list[int] = []

        def is_alive(self) -> bool:
            return self.alive

        def join(self, timeout: int) -> None:
            self.joins.append(timeout)

        def terminate(self) -> None:
            self.terminated = True
            self.alive = False

    class ClosedConnection:
        def send(self, value: object) -> None:
            assert value == "close"

        def poll(self, timeout: float) -> bool:
            assert timeout == 0.1
            return True

        def recv(self) -> object:
            return producer._WorkerClosed(456)

        def close(self) -> None:
            return None

    process = SlowExitProcess()
    pool = producer._BackendPool.__new__(producer._BackendPool)
    pool.workers = [
        producer._Worker(
            physical_device="7",
            local_device="cuda:0",
            process=process,
            connection=ClosedConnection(),
        )
    ]
    pool.closed = False

    pool.close()

    assert process.joins == [30, 10]
    assert process.terminated
    assert pool.workers[0].peak_memory_allocated_bytes == 456


@pytest.mark.parametrize(
    ("voice", "expected_speakers"),
    [
        (SpeakerList(("Vivian", "Ryan"), seed=3), ("Vivian", "Ryan")),
        (ReferenceAudio(), None),
    ],
)
def test_tts_factory_preflights_every_replica_with_configured_voice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    voice: SpeakerList | ReferenceAudio,
    expected_speakers: tuple[str, ...] | None,
) -> None:
    config = _config(
        tmp_path,
        _two_languages(count=1, audio=isinstance(voice, ReferenceAudio)),
        voice=voice,
        initial=1,
        tts_profile=(_MOSS_TTS_PROFILE if isinstance(voice, ReferenceAudio) else _QWEN_TTS_PROFILE),
    )
    calls: list[tuple[str, tuple[str, ...] | None]] = []

    def load_tts(
        _profile: Mapping[str, object],
        device: str,
        *,
        speaker_ids: Sequence[str] | None,
    ) -> FakeTTS:
        calls.append((device, None if speaker_ids is None else tuple(speaker_ids)))
        return FakeTTS()

    monkeypatch.setattr(models, "load_tts", load_tts)

    backends = producer.load_backends(
        "speech",
        config,
        ("cuda:0", "cuda:1", "cuda:2"),
    )

    assert len(backends) == 3
    assert calls == [
        ("cuda:0", expected_speakers),
        ("cuda:1", expected_speakers),
        ("cuda:2", expected_speakers),
    ]


def test_producer_rejects_test_only_fake_backend_switch() -> None:
    with pytest.raises(ValueError, match="fake backends are test-only"):
        producer.run(
            "translation",
            environment={
                "S2ST_FACTORY": "translation",
                "S2ST_FAKE_BACKEND": "1",
                "CUDA_VISIBLE_DEVICES": "0",
            },
        )


@pytest.mark.parametrize("visible", (None, "", "   "))
def test_producer_requires_explicit_visible_devices(visible: str | None) -> None:
    environment = {} if visible is None else {"CUDA_VISIBLE_DEVICES": visible}
    with pytest.raises(RuntimeError, match="explicit non-empty CUDA_VISIBLE_DEVICES"):
        producer.replica_devices(environment)


def test_producer_rejects_factory_specific_unknown_options() -> None:
    with pytest.raises(ValueError, match="unsupported translation factory options"):
        producer._batch_size("translation", {"temperature": 0.7}, None)
    assert (
        producer._batch_size(
            "translation",
            {"batch_size": 2, "commit_samples": 1},
            None,
        )
        == 2
    )
    assert producer._batch_size("translation_filter", {}, None) == 1024
    assert producer._batch_size("speech_filter", {}, None) == 1
    assert producer._batch_size("speech", {}, None) == 128
    assert producer._batch_size("speech", {"batch_size": 192}, None) == 192
    assert producer._batch_size("speech", {"batch_size": 192}, 64) == 64
    with pytest.raises(ValueError, match="positive integer"):
        producer._batch_size("speech", {"batch_size": 0}, None)


def test_producer_selects_worker_device_before_resetting_peak_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: calls.append(f"set:{device}"))
    monkeypatch.setattr(
        torch.cuda,
        "reset_peak_memory_stats",
        lambda index: calls.append(f"reset:{index}"),
    )

    producer._reset_peak_memory("cuda:1")

    assert calls == ["set:cuda:1", "reset:cuda:1"]


def test_tts_factory_option_validation_is_explicit(tmp_path: Path) -> None:
    resource = s2st.source(root=tmp_path)
    environment = resource.generate().factories["translation"].environment

    with pytest.raises(ValueError, match="unsupported TTS factory options"):
        config_from_environment(environment, tts_options={"batch_size": 2})
    with pytest.raises(ValueError, match="temperature must be positive"):
        config_from_environment(environment, tts_options={"temperature": 0})


def _config(
    root: Path,
    languages: tuple[LanguageSources, ...],
    *,
    voice: SpeakerList | ReferenceAudio,
    initial: int,
    interval: int = 2,
    tts_profile: Mapping[str, object] = _QWEN_TTS_PROFILE,
) -> GenerationConfig:
    dataset = S2STConfig(
        name="test-s2st",
        languages=languages,
        translator_id="test-translator-v1",
        tts_id=("test-moss-tts-v1" if isinstance(voice, ReferenceAudio) else "test-qwen-tts-v1"),
        voice=voice,
        growth=Growth(initial, interval),
    )
    return GenerationConfig(
        root=root.resolve(),
        dataset=dataset,
        translator=dict(_TRANSLATOR_PROFILE),
        tts=dict(tts_profile),
    )


def _two_languages(
    *,
    count: int,
    audio: bool = False,
) -> tuple[LanguageSources, ...]:
    return (
        _language(
            Lang.EN,
            "en",
            _SourceRowsFactory(Lang.EN, count, audio=audio),
            audio=audio,
        ),
        _language(
            Lang.ZH,
            "zh",
            _SourceRowsFactory(Lang.ZH, count, audio=audio),
            audio=audio,
        ),
    )


def _covost_languages() -> dict[str, list[dict[str, object]]]:
    return {
        "zh": [
            {
                "name": "zh",
                "dataset": "covost2",
                "options": {"source_lang": "zh", "target_lang": "en"},
            }
        ],
        "en": [
            {
                "name": "en",
                "dataset": "covost2",
                "options": {"source_lang": "en", "target_lang": "zh"},
            }
        ],
    }


def _language(
    language: Lang,
    name: str,
    factory: Callable[[], MapStyleABC],
    *,
    audio: bool = False,
) -> LanguageSources:
    return LanguageSources(
        language=language,
        sources=(
            SourceSlot(
                name=name,
                dataset_id=f"dataset-{name}",
                dataset=factory,
                audio=(Role.DEFAULT, Modality.AUDIO) if audio else None,
            ),
        ),
    )


def _publish_revision(
    controller: GenerationController,
    translator: TranslatorBackend,
    tts: TTSBackend,
) -> tuple[FactoryStep, FactoryStep]:
    _publish_source(controller)
    translation = controller.translation_once((translator,), batch_size=2)
    assert translation.action is StepAction.COMMITTED
    synthesized = controller.tts_once((tts,))
    assert synthesized.action is StepAction.COMMITTED
    return translation, synthesized


def _publish_source(
    controller: GenerationController,
    *,
    commit_samples: int | None = None,
) -> FactoryStep:
    source = controller.source_once(commit_samples=commit_samples)
    assert source.action is StepAction.COMMITTED
    return source


def _entry(
    controller: GenerationController,
    index: int,
) -> tuple[tuple[PairIndexRecord, ...], tuple[Sample, ...]]:
    entry = controller.publisher.load().entries[index]
    records = read_pair_index(controller.root, entry)
    dataset = AnyDataset.from_store(controller.root / entry.store_path)
    try:
        samples = tuple(dataset[row] for row in range(len(dataset)))
    finally:
        prepared = dataset.dataset
        close = getattr(prepared, "close", None)
        if callable(close):
            close()
    return records, samples


def _source_waveforms(
    controller: GenerationController,
    index: int,
) -> dict[tuple[str, int], torch.Tensor]:
    records, samples = _entry(controller, index)
    result: dict[tuple[str, int], torch.Tensor] = {}
    for record, sample in zip(records, samples):
        item = sample[(Role.SOURCE, Modality.AUDIO)]
        assert isinstance(item, AudioItem)
        waveform, _sample_rate = item.views[AudioView.WAVEFORM]
        result[(record.source_slot, record.source_row)] = waveform.clone()
    return result
