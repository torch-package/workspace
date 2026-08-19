from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, cast

import pytest
from anydataset import Lang
from anydataset.dataset import MapStyleABC
from anydataset.filter import FilterRule
from anydataset.store import MaterializationStatus, MaterializedViewAccess
from anydataset.types import AudioView, Role, Sample

from zhuyin.datasets.wmt19 import synthesis as synthesis_module
from zhuyin.datasets.wmt19 import translation_speech as translation_speech_module
from zhuyin.datasets.wmt19._qwen_translation_speech import QwenSpeechProviderFactory
from zhuyin.datasets.wmt19.synthesis import SpeechSynthesis
from zhuyin.datasets.wmt19.translation import translations
from zhuyin.datasets.wmt19.translation_speech import WMT19TranslationSpeech
from zhuyin.datasets.wmt19.wmt19 import WMT19

_TRANSLATION_PROVIDERS = ("qwen", "moss", "spark", "cosyvoice2", "cosyvoice3")
_SYNTHESIS_PROVIDERS = ("moss", "cosyvoice2", "cosyvoice3")


class _EmptyDataset(MapStyleABC):
    def __len__(self) -> int:
        return 0

    def __getitem__(self, index: int) -> Sample:
        raise IndexError(index)

    def sample_id(self, index: int) -> str:
        raise IndexError(index)


@dataclass
class _Binding:
    output_dir: Path
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]]

    def produce(self, *args: Any, **options: Any) -> MaterializationStatus:
        self.calls.append(("produce", args, options))
        return self._status()

    def open(self, *args: Any, **options: Any) -> MapStyleABC:
        self.calls.append(("open", args, options))
        return _EmptyDataset()

    def open_live(self, *args: Any, **options: Any) -> MapStyleABC:
        self.calls.append(("open_live", args, options))
        return _EmptyDataset()

    def status(self, *args: Any, **options: Any) -> MaterializationStatus:
        self.calls.append(("status", args, options))
        return self._status()

    def _status(self) -> MaterializationStatus:
        return MaterializationStatus(self.output_dir, 0, 0, True)


@dataclass(frozen=True)
class _StaticProvider:
    provider_id: str
    output: ClassVar[AudioView] = AudioView.WAVEFORM

    def __call__(self, _device: str) -> object:
        return object()


@pytest.mark.parametrize("provider", _TRANSLATION_PROVIDERS)
def test_translation_speech_produce_uses_pinned_provider_and_frozen_devices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
) -> None:
    speech = _translation_speech(tmp_path, provider)
    descriptor = speech._provider()
    bindings: list[tuple[object, object | None, _Binding]] = []
    device_calls: list[object] = []

    def resolve_devices(devices: object) -> tuple[str, ...]:
        device_calls.append(devices)
        return ("cuda:6", "cuda:7")

    def binding(
        resource: WMT19TranslationSpeech,
        access: MaterializedViewAccess,
        *,
        provider: object,
        provider_factory: object | None = None,
        selection: bool = False,
    ) -> _Binding:
        assert access is MaterializedViewAccess.WRITE
        assert not selection
        value = _Binding(resource.output_dir, [])
        bindings.append((provider, provider_factory, value))
        return value

    monkeypatch.setattr(translation_speech_module, "resolve_devices", resolve_devices)
    monkeypatch.setattr(WMT19TranslationSpeech, "_binding", binding)

    status = speech.produce(device="auto", max_new_samples=3)

    assert status.sealed
    assert device_calls == ["auto"]
    selected, provider_factory, binding_spy = bindings[0]
    assert translation_speech_module._provider_contract(
        cast(translation_speech_module.SpeechProviderFactory, selected)
    ) == translation_speech_module._provider_contract(descriptor)
    assert provider_factory is selected
    assert binding_spy.calls[0][2]["device"] == ("cuda:6", "cuda:7")


def test_translation_speech_bound_provider_is_used_directly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bound = QwenSpeechProviderFactory(
        ("vivian", "ryan"),
        cache_dir=tmp_path / "cache",
    )
    speech = _translation_speech(tmp_path, "qwen").bind(bound)
    selected: list[object] = []

    def binding(
        resource: WMT19TranslationSpeech,
        access: MaterializedViewAccess,
        *,
        provider: object,
        provider_factory: object | None = None,
        selection: bool = False,
    ) -> _Binding:
        assert access is MaterializedViewAccess.WRITE
        assert not selection
        assert provider_factory is provider
        selected.append(provider)
        return _Binding(resource.output_dir, [])

    monkeypatch.setattr(translation_speech_module, "resolve_devices", lambda _value: ("cpu",))
    monkeypatch.setattr(WMT19TranslationSpeech, "_binding", binding)

    speech.produce(device="auto", max_new_samples=1)

    assert selected == [bound]


@pytest.mark.parametrize(
    ("provider", "waveform_sample_rate"),
    [
        (provider, 24_000 if provider == "qwen" else None)
        for provider in _TRANSLATION_PROVIDERS
    ],
)
def test_translation_speech_read_paths_do_not_resolve_devices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    waveform_sample_rate: int | None,
) -> None:
    speech = _translation_speech(tmp_path, provider)
    speech.output_dir.mkdir(parents=True)
    catalog = speech.source.resource.output_dir / "sources.json"
    catalog.parent.mkdir(parents=True, exist_ok=True)
    catalog.write_text("{}", encoding="utf-8")
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
    sample_rates: list[int | None] = []

    def binding(
        resource: WMT19TranslationSpeech,
        access: MaterializedViewAccess,
        *,
        provider: object,
        provider_factory: object | None = None,
        selection: bool = False,
    ) -> _Binding:
        assert access is MaterializedViewAccess.READ
        assert provider is not None
        assert provider_factory is None
        assert selection is (len(calls) == 0)
        return _Binding(resource.output_dir, calls)

    monkeypatch.setattr(
        translation_speech_module,
        "resolve_devices",
        lambda _value: pytest.fail("read path resolved devices"),
    )
    monkeypatch.setattr(WMT19TranslationSpeech, "_binding", binding)

    def waveform_view(
        dataset: MapStyleABC,
        roles: object,
        *,
        sample_rate: int | None,
        trim_to_duration: bool,
    ) -> MapStyleABC:
        assert roles == (Role.SOURCE, Role.TARGET)
        assert trim_to_duration
        sample_rates.append(sample_rate)
        return dataset

    monkeypatch.setattr(translation_speech_module, "AudioWaveformView", waveform_view)
    monkeypatch.setattr(
        WMT19TranslationSpeech,
        "_roles",
        lambda _resource: (Role.SOURCE, Role.TARGET),
    )
    monkeypatch.setattr(
        WMT19TranslationSpeech,
        "_provider",
        lambda _resource, **_options: _StaticProvider(f"{provider}-read-v1"),
    )
    monkeypatch.setattr(WMT19TranslationSpeech, "_input_factory", lambda _resource: object())

    assert len(speech.load()) == 0
    assert len(speech.open_live(timeout=1.0, poll_interval=0.01)) == 0
    assert speech.status().completed_samples == 0
    assert [name for name, _args, _options in calls] == ["open", "open_live", "status"]
    assert sample_rates == [waveform_sample_rate, waveform_sample_rate]


@pytest.mark.parametrize("provider", _SYNTHESIS_PROVIDERS)
@pytest.mark.parametrize("shuffle", (False, True))
def test_synthesis_produce_uses_pinned_provider_and_frozen_devices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    shuffle: bool,
) -> None:
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    source_rule = FilterRule(
        "source-filter",
        lambda: lambda _sample: True,
        version="1",
        content_id="source-filter-v1",
    )
    speech_rule = FilterRule(
        "speech-filter",
        lambda: lambda _sample: True,
        version="1",
        content_id="speech-filter-v1",
    )
    synthesis = (
        WMT19(split="train[:1]")
        .filter(source_rule)
        .synthesize(provider, root=tmp_path / "speech")
        .filter(speech_rule)
    )
    descriptor = synthesis._provider_factory()
    bindings: list[object] = []
    produce_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    provider_calls = 0

    def provider_factory(
        _resource: SpeechSynthesis,
    ) -> synthesis_module.SpeechProviderFactory:
        nonlocal provider_calls
        provider_calls += 1
        return descriptor

    def produce(binding: object, *args: Any, **options: Any) -> MaterializationStatus:
        bindings.append(binding)
        produce_calls.append((args, options))
        output_dir = cast(Any, binding).output_dir
        return MaterializationStatus(output_dir, 0, 0, True)

    monkeypatch.setattr(synthesis_module, "resolve_devices", lambda _value: ("cuda:4",))
    monkeypatch.setattr(SpeechSynthesis, "_provider_factory", provider_factory)
    monkeypatch.setattr(synthesis_module.MaterializedSampleBinding, "produce", produce)

    assert synthesis.produce(device="auto", max_new_samples=2, shuffle=shuffle).sealed
    binding = cast(Any, bindings[0])
    assert binding.access is MaterializedViewAccess.WRITE
    assert binding.provider_factory is descriptor
    assert binding.selection_factory is None
    assert binding.provider_id == descriptor.provider_id
    assert binding.output is descriptor.output
    assert produce_calls[0][1]["device"] == ("cuda:4",)
    assert produce_calls[0][1]["max_new_samples"] == 2
    assert produce_calls[0][0][0].shuffle is shuffle
    assert provider_calls == 1


@pytest.mark.parametrize("provider", _SYNTHESIS_PROVIDERS)
def test_synthesis_read_paths_do_not_resolve_devices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
) -> None:
    synthesis = WMT19(split="train[:1]").synthesize(provider, root=tmp_path / "speech")
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def binding(
        resource: SpeechSynthesis,
        access: MaterializedViewAccess,
        *,
        provider_factory: object | None = None,
    ) -> _Binding:
        assert access is MaterializedViewAccess.READ
        assert provider_factory is None
        return _Binding(resource._output_dir(), calls)

    monkeypatch.setattr(
        synthesis_module,
        "resolve_devices",
        lambda _value: pytest.fail("read path resolved devices"),
    )
    monkeypatch.setattr(SpeechSynthesis, "_binding", binding)
    monkeypatch.setattr(SpeechSynthesis, "_selection_factory", lambda _resource: None)
    monkeypatch.setattr(SpeechSynthesis, "_complete_factory", lambda _resource: _EmptyDataset)

    assert len(synthesis.load()) == 0
    assert synthesis.status().sealed
    assert [name for name, _args, _options in calls] == ["status"]


def _translation_speech(tmp_path: Path, provider: str) -> WMT19TranslationSpeech:
    language = translations(
        root=tmp_path / "translation",
        staging_dir=tmp_path / "translation-staging",
        split="train[:1]",
        filter=None,
    ).direction(source=Lang.ZH, target=Lang.EN)
    if provider == "qwen":
        return language.synthesize(provider, root=tmp_path / "speech", qwen_lineage="cycle_v1")
    if provider == "spark":
        return language.synthesize(
            provider,
            root=tmp_path / "speech",
            reference_audio=tmp_path / "reference.wav",
            reference_text="reference transcript",
            reference_id="reference-v1",
        )
    return language.synthesize(provider, root=tmp_path / "speech")
