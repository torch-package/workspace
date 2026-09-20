from __future__ import annotations

import importlib.util
from dataclasses import FrozenInstanceError, dataclass
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from anydataset import FilterRule
from anydataset.dataset import MapStyleABC
from anydataset.filter import DecisionSource
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Lang,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextView,
)

from zhuyin._audio_tokenizer_runtime import ArtifactAudioTokenizerFactory
from zhuyin.datasets.wmt19 import synthesis as synthesis_module
from zhuyin.datasets.wmt19 import wmt19 as wmt19_module
from zhuyin.datasets.wmt19._moss import token_schema


def test_legacy_wmt19_speech_modules_are_removed() -> None:
    import zhuyin.datasets.wmt19 as wmt19_package

    assert importlib.util.find_spec("zhuyin.datasets.wmt19.moss_tts") is None
    assert importlib.util.find_spec("zhuyin.datasets.wmt19._wmt19_tts_store") is None
    assert importlib.util.find_spec("zhuyin.datasets.wmt19.qwen_tts") is None
    assert importlib.util.find_spec("zhuyin.datasets.wmt19.streaming_s2st") is None
    assert importlib.util.find_spec("scripts.streaming_s2st") is None
    assert set(wmt19_package.__all__) == {
        "WMT19",
        "LoadedQwenSpeakerGrid",
        "QwenSpeakerGrid",
        "SpeakerGridTokenizer",
        "WMT19TranslationSpeech",
        "WMT19TranslationSpeechCollection",
        "WMT19TranslationDirection",
        "WMT19Translations",
        "translation_speech_dataset",
        "translations",
        "qwen_speaker_grid",
    }
    assert not hasattr(wmt19_package, "moss_tts")


class _TextDataset(MapStyleABC):
    def __init__(self, count: int) -> None:
        self.count = count
        self.spec = SimpleNamespace(id=f"wmt19-test-source:{count}")

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> Sample:
        return _text_pair(index)

    def sample_id(self, index: int) -> str:
        return f"wmt19-test-{index}"

    def universe_id(self) -> str:
        return f"wmt19-test-universe:{self.count}"


@dataclass(frozen=True)
class _RecordingFilterFactory:
    calls: list[int]
    lock: Lock
    accepted: frozenset[int]

    def __call__(self) -> _RecordingFilter:
        return _RecordingFilter(self.calls, self.lock, self.accepted)


@dataclass(frozen=True)
class _RecordingFilter:
    calls: list[int]
    lock: Lock
    accepted: frozenset[int]

    def __call__(self, sample: Sample) -> bool:
        value = _sample_value(sample)
        with self.lock:
            self.calls.append(value)
        return value in self.accepted


@dataclass
class _PairProvider:
    calls: list[int]

    output = AudioView.WAVEFORM

    def __call__(self, sample: Sample) -> Sample:
        value = _sample_value(sample)
        self.calls.append(value)
        return {
            (role, Modality.AUDIO): AudioItem(
                views={
                    AudioView.WAVEFORM: (
                        torch.full(
                            (1, 4),
                            value + (10 if role is Role.TARGET else 0),
                            dtype=torch.float32,
                        ),
                        4,
                    )
                },
                meta={AudioMeta.DURATION: 1.0},
            )
            for role in (Role.SOURCE, Role.TARGET)
        }


@dataclass
class _FailingPairProvider(_PairProvider):
    fail_on: int

    def __call__(self, sample: Sample) -> Sample:
        value = _sample_value(sample)
        if value == self.fail_on:
            self.calls.append(value)
            raise RuntimeError(f"synthesis failed for sample {value}")
        return super().__call__(sample)


@dataclass
class _TokenizerProvider:
    calls: list[int]

    output = AudioView.LONGCAT

    def __call__(self, views: dict[Any, Any]) -> dict[str, torch.Tensor]:
        waveform, _sample_rate = views[AudioView.WAVEFORM]
        codes = torch.as_tensor(waveform, dtype=torch.int64)
        self.calls.append(int(codes[0, 0].item()))
        semantic = codes.transpose(0, 1).contiguous()
        return {
            "semantic": semantic,
            "acoustic": semantic.repeat(1, 3),
        }


@dataclass(frozen=True)
class _RecordingTokenFilterFactory:
    calls: list[int]
    lock: Lock
    accepted: frozenset[int]

    def __call__(self) -> _RecordingTokenFilter:
        return _RecordingTokenFilter(self.calls, self.lock, self.accepted)


@dataclass(frozen=True)
class _RecordingTokenFilter:
    calls: list[int]
    lock: Lock
    accepted: frozenset[int]

    def __call__(self, sample: Sample) -> bool:
        item = cast(AudioItem, sample[Role.SOURCE, Modality.AUDIO])
        value = cast(dict[str, torch.Tensor], item.views[AudioView.LONGCAT])
        marker = int(value["semantic"][0, 0].item())
        with self.lock:
            self.calls.append(marker)
        return marker in self.accepted


def test_wmt19_filter_is_immutable_and_owned_by_the_resource() -> None:
    source_rule = _rule("source-quality")
    speech_rule = _rule("speech-quality")
    source = wmt19_module.WMT19()

    filtered = source.filter(source_rule, labels=True)
    synthesis = filtered.synthesize("moss")
    speech_filtered = synthesis.filter(speech_rule, labels=True)
    tokenized = speech_filtered.tokenize("longcat")
    token_filtered = tokenized.filter(_rule("token-quality"), labels=True)

    assert source.filters == ()
    assert len(filtered.filters) == 1
    assert filtered.filters[0].rule is source_rule
    assert filtered.filters[0].labels == ("accept",)
    assert synthesis.source is filtered
    assert synthesis.filters == ()
    assert speech_filtered.source is filtered
    assert len(speech_filtered.filters) == 1
    assert speech_filtered.filters[0].rule is speech_rule
    assert speech_filtered.filters[0].labels == ("accept",)
    assert tokenized.source is speech_filtered
    assert tokenized.tokenizer == "longcat"
    assert not tokenized.filters
    assert len(token_filtered.filters.stages) == 1
    with pytest.raises(FrozenInstanceError):
        filtered.split = "validation"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        speech_filtered.provider = "changed"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        token_filtered.tokenizer = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    "split",
    (
        ".",
        "..",
        "../train",
        "train/part",
        r"train\part",
        "/absolute/train",
    ),
)
def test_wmt19_dynamic_split_rejects_unsafe_store_leaves(split: str) -> None:
    with pytest.raises(ValueError, match="split"):
        wmt19_module.WMT19(split=split)


def test_wmt19_dynamic_split_keeps_hugging_face_slice_expression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))

    resource = wmt19_module.WMT19(split="train[:100]").synthesize("moss")

    assert resource._output_dir() == (
        tmp_path / "static/datasets/wmt19/moss_tts/waveform/train[:100]"
    )


def test_filters_do_not_change_synthesis_or_tokenization_physical_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    static_home = tmp_path / "static"
    dynamic_home = tmp_path / "dynamic"
    monkeypatch.setenv("STATIC_HOME", str(static_home))
    monkeypatch.setenv("DYNAMIC_HOME", str(dynamic_home))
    raw = wmt19_module.WMT19().synthesize("moss")
    source_filtered = (
        wmt19_module.WMT19().filter(_rule("source-path"), labels=True).synthesize("moss")
    )
    speech_filtered = source_filtered.filter(_rule("speech-path"), labels=True)

    resources = (raw, source_filtered, speech_filtered)
    assert {resource._output_dir() for resource in resources} == {
        static_home / "datasets/wmt19/moss_tts/waveform/train"
    }
    assert {resource._staging_dir() for resource in resources} == {
        dynamic_home / "anydataset/materialize/wmt19/moss_tts/waveform/train"
    }
    assert len({resource._provider_factory().provider_id for resource in resources}) == 1
    assert raw._complete_factory() == source_filtered._complete_factory()
    assert raw._complete_factory() == speech_filtered._complete_factory()
    assert raw._selection_factory() is None
    assert source_filtered._selection_factory() is not None
    assert speech_filtered._selection_factory() is not None

    raw_binding = raw._tokenization_binding("longcat")
    source_binding = source_filtered._tokenization_binding("longcat")
    speech_binding = speech_filtered._tokenization_binding("longcat")
    bindings = (raw_binding, source_binding, speech_binding)
    assert {Path(binding.output_dir) for binding in bindings} == {
        static_home / "datasets/wmt19/moss_tts/longcat/train"
    }
    assert {Path(cast(str | Path, binding.staging_dir)) for binding in bindings} == {
        dynamic_home / "anydataset/materialize/wmt19/moss_tts/longcat/train"
    }
    assert len({binding.provider_id for binding in bindings}) == 1
    assert {binding.dataset_id for binding in bindings} == {"train"}
    assert all(binding.input_id is not None for binding in bindings)
    assert all(binding.input_id_factory is None for binding in bindings)
    assert raw_binding.dataset_factory == source_binding.dataset_factory
    assert raw_binding.dataset_factory == speech_binding.dataset_factory
    assert raw_binding.selection_factory is None
    assert source_binding.selection_factory is not None
    assert speech_binding.selection_factory is not None
    assert all(binding.schema == token_schema(AudioView.LONGCAT) for binding in bindings)

    validation = wmt19_module.WMT19(split="validation").synthesize("moss")
    assert validation._output_dir() == (static_home / "datasets/wmt19/moss_tts/waveform/validation")
    assert validation._tokenization_binding("longcat").output_dir == (
        static_home / "datasets/wmt19/moss_tts/longcat/validation"
    )


def test_wmt19_dac_binding_uses_the_standard_sibling_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    static_home = tmp_path / "static"
    dynamic_home = tmp_path / "dynamic"
    monkeypatch.setenv("STATIC_HOME", str(static_home))
    monkeypatch.setenv("DYNAMIC_HOME", str(dynamic_home))

    binding = wmt19_module.WMT19().synthesize("moss")._tokenization_binding("dac")

    assert binding.output_dir == static_home / "datasets/wmt19/moss_tts/dac/train"
    assert binding.staging_dir == (dynamic_home / "anydataset/materialize/wmt19/moss_tts/dac/train")
    assert binding.output is AudioView.DAC
    assert binding.schema == token_schema(AudioView.DAC)


def test_wmt19_token_input_identity_is_static_and_execution_independent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    monkeypatch.setattr(
        wmt19_module._DatasetFactory,
        "__call__",
        lambda _self: pytest.fail("token binding identity must not load WMT19"),
    )
    rule = _rule("selection-only")
    first = (
        wmt19_module.WMT19()
        .filter(rule, labels=True)
        .synthesize("moss", root=tmp_path / "first")
        .filter(rule, labels=True)
        ._tokenization_binding("longcat", root=tmp_path / "tokens-first")
    )
    second = (
        wmt19_module.WMT19()
        .synthesize("moss", root=tmp_path / "second")
        ._tokenization_binding("longcat", root=tmp_path / "tokens-second")
    )

    assert first.input_id == second.input_id
    assert first.input_id is not None
    assert first.input_id.startswith("wmt19-moss-waveform-v1:")
    assert first.input_id_factory is None
    assert second.input_id_factory is None
    assert first.dataset_id == second.dataset_id == "train"
    assert (
        wmt19_module.WMT19(revision="another-revision")
        .synthesize("moss", root=tmp_path / "third")
        ._tokenization_binding("longcat")
        .input_id
        != first.input_id
    )
    assert (
        wmt19_module.WMT19()
        .synthesize("moss", root=tmp_path / "fourth", reference_seconds=3.0)
        ._tokenization_binding("longcat")
        .input_id
        != first.input_id
    )


def test_wmt19_decision_filter_scans_the_complete_native_universe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    monkeypatch.setattr(
        wmt19_module._DatasetFactory,
        "__call__",
        lambda _self: _TextDataset(4),
    )
    calls: list[int] = []
    rule = FilterRule(
        "wmt19-source-full-universe",
        _RecordingFilterFactory(calls, Lock(), frozenset({0, 2})),
        version="v1",
        content_id="wmt19-source-full-universe-v1",
    )

    source = wmt19_module.WMT19()
    status = rule.bind(
        dataset_factory=source.load,
        input_id=source.spec.id,
        source=DecisionSource.dataset(
            wmt19_module.WMT19Dataset,
            catalog_id=source.spec.id,
            spec=source.spec,
        ),
    ).produce(
        device="cpu",
        write_workers=0,
    )
    assert status.completed_samples == status.total_samples

    dataset = cast(Any, source.filter(rule, labels=True).load())
    try:
        assert [_sample_value(sample) for sample in dataset] == [0, 2]
    finally:
        dataset.close()

    assert sorted(calls) == [0, 1, 2, 3]


def test_source_and_post_synthesis_filters_each_scan_the_complete_universe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    monkeypatch.setattr(
        wmt19_module._DatasetFactory,
        "__call__",
        lambda _self: _TextDataset(4),
    )
    monkeypatch.setattr(wmt19_module, "WMT19Dataset", _TextDataset)
    provider_calls: list[int] = []
    monkeypatch.setattr(
        synthesis_module.MossProviderFactory,
        "__call__",
        lambda _self, _device: _PairProvider(provider_calls),
    )
    source_calls: list[int] = []
    speech_calls: list[int] = []
    source_rule = FilterRule(
        "wmt19-chain-source-full-universe",
        _RecordingFilterFactory(source_calls, Lock(), frozenset({0, 2})),
        version="v1",
        content_id="wmt19-chain-source-full-universe-v1",
    )
    speech_rule = FilterRule(
        "wmt19-chain-speech-full-universe",
        _RecordingFilterFactory(speech_calls, Lock(), frozenset({1, 2, 3})),
        version="v1",
        content_id="wmt19-chain-speech-full-universe-v1",
    )
    resource = (
        wmt19_module.WMT19()
        .filter(source_rule, labels=True)
        .synthesize("moss", root=tmp_path / "moss")
        .filter(speech_rule, labels=True)
    )

    raw_source = wmt19_module.WMT19()
    source_status = source_rule.bind(
        dataset_factory=raw_source.load,
        input_id=raw_source.spec.id,
    ).produce(device="cpu", write_workers=0)
    assert source_status.completed_samples == source_status.total_samples
    resource.produce(write_workers=0)
    speech_status = speech_rule.bind(
        dataset_factory=resource._complete_factory(),
    ).produce(device="cpu", num_workers=0, write_workers=0)
    assert speech_status.completed_samples == speech_status.total_samples
    dataset = cast(Any, resource.load())
    try:
        assert [_sample_value(sample) for sample in dataset] == [2]
    finally:
        dataset.close()

    assert sorted(source_calls) == [0, 1, 2, 3]
    assert sorted(speech_calls) == [0, 1, 2, 3]
    assert set(provider_calls) == {0, 1, 2, 3}


def test_tokenization_processes_both_waveforms_preserves_lineage_and_ready_is_lazy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    monkeypatch.setattr(
        wmt19_module._DatasetFactory,
        "__call__",
        lambda _self: _TextDataset(3),
    )
    synthesis_calls: list[int] = []
    token_calls: list[int] = []
    monkeypatch.setattr(
        synthesis_module.MossProviderFactory,
        "__call__",
        lambda _self, _device: _PairProvider(synthesis_calls),
    )
    monkeypatch.setattr(
        ArtifactAudioTokenizerFactory,
        "__call__",
        lambda _self, _device: _TokenizerProvider(token_calls),
    )
    speech = wmt19_module.WMT19().synthesize("moss", root=tmp_path / "moss")
    speech.produce(write_workers=0)
    view = speech.tokenize("longcat")
    status = view.produce(write_workers=0)
    assert status.sealed

    dataset = cast(Any, view.load())
    try:
        assert len(dataset) == 3
        assert [dataset.sample_id(index) for index in range(3)] == [
            "wmt19-test-0",
            "wmt19-test-1",
            "wmt19-test-2",
        ]
        for index in range(3):
            sample = dataset[index]
            source = cast(AudioItem, sample[Role.SOURCE, Modality.AUDIO])
            target = cast(AudioItem, sample[Role.TARGET, Modality.AUDIO])
            assert set(source.views) == {AudioView.LONGCAT}
            assert set(target.views) == {AudioView.LONGCAT}
            assert int(source.views[AudioView.LONGCAT]["semantic"][0, 0].item()) == index
            assert int(target.views[AudioView.LONGCAT]["semantic"][0, 0].item()) == index + 10
    finally:
        dataset.close()

    assert set(token_calls) == {0, 1, 2, 10, 11, 12}
    monkeypatch.setattr(
        synthesis_module.MossProviderFactory,
        "__call__",
        lambda _self, _device: pytest.fail("ready token store must not load MOSS"),
    )
    monkeypatch.setattr(
        ArtifactAudioTokenizerFactory,
        "__call__",
        lambda _self, _device: pytest.fail("ready token store must not load LongCat"),
    )
    ready = cast(Any, view.load())
    try:
        assert [ready.sample_id(index) for index in range(3)] == [
            "wmt19-test-0",
            "wmt19-test-1",
            "wmt19-test-2",
        ]
        assert (
            int(
                cast(AudioItem, ready[2][Role.TARGET, Modality.AUDIO])
                .views[AudioView.LONGCAT]["semantic"][0, 0]
                .item()
            )
            == 12
        )
    finally:
        ready.close()


def test_synthesis_failure_preserves_committed_prefix_and_resumes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    monkeypatch.setattr(
        wmt19_module._DatasetFactory,
        "__call__",
        lambda _self: _TextDataset(3),
    )
    failed_calls: list[int] = []
    monkeypatch.setattr(
        synthesis_module.MossProviderFactory,
        "__call__",
        lambda _self, _device: _FailingPairProvider(failed_calls, fail_on=1),
    )
    speech = wmt19_module.WMT19().synthesize("moss", root=tmp_path / "moss")

    with pytest.raises(RuntimeError, match="synthesis failed for sample 1"):
        speech.produce(
            max_new_samples=3,
            batch_size=1,
            commit_samples=1,
            write_workers=0,
        )

    failed = speech.status()
    assert failed.completed_samples == 1
    assert failed.expected_samples is None
    assert not failed.sealed
    assert failed_calls == [0, 1]
    partial = cast(Any, speech.load())
    try:
        assert len(partial) == 1
        assert partial.sample_id(0) == "wmt19-test-0"
        source_waveform, source_rate = _waveform(partial, 0, Role.SOURCE)
        target_waveform, target_rate = _waveform(partial, 0, Role.TARGET)
        assert source_rate == target_rate == 4
        torch.testing.assert_close(source_waveform, torch.zeros(1, 4))
        torch.testing.assert_close(target_waveform, torch.full((1, 4), 10.0))
    finally:
        partial.close()

    resumed_calls: list[int] = []
    monkeypatch.setattr(
        synthesis_module.MossProviderFactory,
        "__call__",
        lambda _self, _device: _PairProvider(resumed_calls),
    )
    resumed = speech.produce(
        max_new_samples=3,
        batch_size=1,
        commit_samples=1,
        write_workers=0,
    )

    assert resumed.completed_samples == resumed.expected_samples == 3
    assert resumed.sealed
    assert resumed_calls == [1, 2]
    dataset = cast(Any, speech.load())
    try:
        assert [dataset.sample_id(index) for index in range(len(dataset))] == [
            "wmt19-test-0",
            "wmt19-test-1",
            "wmt19-test-2",
        ]
        for index in range(3):
            source_waveform, source_rate = _waveform(dataset, index, Role.SOURCE)
            target_waveform, target_rate = _waveform(dataset, index, Role.TARGET)
            assert source_rate == target_rate == 4
            torch.testing.assert_close(
                source_waveform,
                torch.full((1, 4), float(index)),
            )
            torch.testing.assert_close(
                target_waveform,
                torch.full((1, 4), float(index + 10)),
            )
    finally:
        dataset.close()


def test_complete_filtered_chain_materializes_every_stage_before_returning_intersection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    monkeypatch.setattr(
        wmt19_module._DatasetFactory,
        "__call__",
        lambda _self: _TextDataset(4),
    )
    monkeypatch.setattr(wmt19_module, "WMT19Dataset", _TextDataset)
    synthesis_calls: list[int] = []
    token_calls: list[int] = []
    monkeypatch.setattr(
        synthesis_module.MossProviderFactory,
        "__call__",
        lambda _self, _device: _PairProvider(synthesis_calls),
    )
    monkeypatch.setattr(
        ArtifactAudioTokenizerFactory,
        "__call__",
        lambda _self, _device: _TokenizerProvider(token_calls),
    )
    source_calls: list[int] = []
    speech_calls: list[int] = []
    source_rule = FilterRule(
        "wmt19-token-chain-source",
        _RecordingFilterFactory(source_calls, Lock(), frozenset({0, 2})),
        version="v1",
        content_id="wmt19-token-chain-source-v1",
    )
    speech_rule = FilterRule(
        "wmt19-token-chain-speech",
        _RecordingFilterFactory(speech_calls, Lock(), frozenset({1, 2, 3})),
        version="v1",
        content_id="wmt19-token-chain-speech-v1",
    )
    view = (
        wmt19_module.WMT19()
        .filter(source_rule, labels=True)
        .synthesize("moss", root=tmp_path / "moss")
        .filter(speech_rule, labels=True)
        .tokenize("longcat")
    )

    raw_source = wmt19_module.WMT19()
    source_status = source_rule.bind(
        dataset_factory=raw_source.load,
        input_id=raw_source.spec.id,
    ).produce(device="cpu", write_workers=0)
    assert source_status.completed_samples == source_status.total_samples
    view.source.produce(write_workers=0)
    speech_status = speech_rule.bind(
        dataset_factory=view.source._complete_factory(),
    ).produce(device="cpu", num_workers=0, write_workers=0)
    assert speech_status.completed_samples == speech_status.total_samples
    view.produce(write_workers=0)
    dataset = cast(Any, view.load())
    try:
        assert len(dataset) == 1
        assert dataset.sample_id(0) == "wmt19-test-2"
        sample = dataset[0]
        source = cast(AudioItem, sample[Role.SOURCE, Modality.AUDIO])
        target = cast(AudioItem, sample[Role.TARGET, Modality.AUDIO])
        assert int(source.views[AudioView.LONGCAT]["semantic"][0, 0].item()) == 2
        assert int(target.views[AudioView.LONGCAT]["semantic"][0, 0].item()) == 12
    finally:
        dataset.close()

    assert sorted(source_calls) == [0, 1, 2, 3]
    assert sorted(speech_calls) == [0, 1, 2, 3]
    assert set(synthesis_calls) == {0, 1, 2, 3}
    assert sorted(token_calls) == [0, 1, 2, 3, 10, 11, 12, 13]


def test_token_filter_scans_complete_token_universe_and_only_changes_returned_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    monkeypatch.setattr(
        wmt19_module._DatasetFactory,
        "__call__",
        lambda _self: _TextDataset(4),
    )
    monkeypatch.setattr(wmt19_module, "WMT19Dataset", _TextDataset)
    synthesis_calls: list[int] = []
    token_calls: list[int] = []
    monkeypatch.setattr(
        synthesis_module.MossProviderFactory,
        "__call__",
        lambda _self, _device: _PairProvider(synthesis_calls),
    )
    monkeypatch.setattr(
        ArtifactAudioTokenizerFactory,
        "__call__",
        lambda _self, _device: _TokenizerProvider(token_calls),
    )
    source_calls: list[int] = []
    token_filter_calls: list[int] = []
    source_rule = FilterRule(
        "wmt19-token-post-filter-source",
        _RecordingFilterFactory(source_calls, Lock(), frozenset({0, 2})),
        version="v1",
        content_id="wmt19-token-post-filter-source-v1",
    )
    token_rule = FilterRule(
        "wmt19-token-post-filter",
        _RecordingTokenFilterFactory(
            token_filter_calls,
            Lock(),
            frozenset({1, 2, 3}),
        ),
        version="v1",
        content_id="wmt19-token-post-filter-v1",
    )
    unfiltered = (
        wmt19_module.WMT19()
        .filter(source_rule, labels=True)
        .synthesize("moss", root=tmp_path / "moss")
        .tokenize("longcat")
    )
    filtered = unfiltered.filter(token_rule, labels=True)

    assert filtered._binding() == unfiltered._binding()
    raw_source = wmt19_module.WMT19()
    source_status = source_rule.bind(
        dataset_factory=raw_source.load,
        input_id=raw_source.spec.id,
    ).produce(device="cpu", write_workers=0)
    assert source_status.completed_samples == source_status.total_samples
    unfiltered.source.produce(write_workers=0)
    unfiltered.produce(write_workers=0)
    token_status = token_rule.bind(
        dataset_factory=unfiltered.load,
        # The reader pins the tokenized binding's input identity, so the
        # decision catalog must be published under the same identity.
        input_id=unfiltered.input_id,
    ).produce(device="cpu", num_workers=0, write_workers=0)
    assert token_status.completed_samples == token_status.total_samples
    dataset = cast(Any, filtered.load())
    try:
        assert len(dataset) == 1
        assert dataset.sample_id(0) == "wmt19-test-2"
    finally:
        dataset.close()

    assert sorted(source_calls) == [0, 1, 2, 3]
    assert sorted(token_filter_calls) == [0, 1, 2, 3]
    assert set(synthesis_calls) == {0, 1, 2, 3}
    assert sorted(token_calls) == [0, 1, 2, 3, 10, 11, 12, 13]


def _rule(name: str) -> FilterRule:
    return FilterRule(
        name,
        lambda: lambda _sample: True,
        version="v1",
        content_id=f"{name}-v1",
    )


def _text_pair(value: int) -> Sample:
    return {
        (Role.SOURCE, Modality.TEXT): TextItem(
            views={TextView.TEXT: f"source-{value}"},
            meta={TextMeta.LANG: Lang.ZH},
        ),
        (Role.TARGET, Modality.TEXT): TextItem(
            views={TextView.TEXT: f"target-{value}"},
            meta={TextMeta.LANG: Lang.EN},
        ),
    }


def _sample_value(sample: Sample) -> int:
    item = cast(TextItem, sample[Role.SOURCE, Modality.TEXT])
    return int(cast(str, item.views[TextView.TEXT]).rsplit("-", 1)[-1])


def _waveform(
    dataset: Any,
    index: int,
    role: Role,
) -> tuple[torch.Tensor, int]:
    audio = cast(AudioItem, dataset[index][role, Modality.AUDIO])
    return cast(tuple[torch.Tensor, int], audio.views[AudioView.WAVEFORM])
