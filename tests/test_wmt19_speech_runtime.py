from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import pytest
from anydataset import Lang
from anydataset.dataset import MapStyleABC
from anydataset.store import MaterializationStatus
from anydataset.types import AudioView, Role, Sample

from zhuyin import _runtime, _runtime_bindings, env
from zhuyin.datasets.wmt19 import synthesis as synthesis_module
from zhuyin.datasets.wmt19 import translation_speech as translation_speech_module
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
class _Materializer:
    output_dir: Path
    calls: list[tuple[str, dict[str, Any]]]

    def produce(self, **options: Any) -> MaterializationStatus:
        self.calls.append(("produce", options))
        return self._status()

    def open(self, **options: Any) -> MapStyleABC:
        self.calls.append(("open", options))
        return _EmptyDataset()

    def open_live(self, **options: Any) -> MapStyleABC:
        self.calls.append(("open_live", options))
        return _EmptyDataset()

    def status(self, **options: Any) -> MaterializationStatus:
        self.calls.append(("status", options))
        return self._status()

    def _status(self) -> MaterializationStatus:
        return MaterializationStatus(
            output_dir=self.output_dir,
            expected_samples=0,
            completed_samples=0,
            sealed=True,
        )


@dataclass(frozen=True)
class _BoundQwenFactory:
    provider_id: str = "bound-qwen-speech-v1"
    output: ClassVar[AudioView] = AudioView.FILE

    def __call__(self, _device: str) -> object:
        return object()


@dataclass(frozen=True)
class _StaticProvider:
    provider_id: str
    output: ClassVar[AudioView] = AudioView.WAVEFORM

    def __call__(self, _device: str) -> object:
        return object()


@pytest.mark.parametrize("provider", _TRANSLATION_PROVIDERS)
def test_translation_speech_produce_resolves_shared_entry_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
) -> None:
    speech = _translation_speech(tmp_path, provider)
    descriptor = speech._provider()
    resolutions: list[tuple[_runtime.Entry[Any], object, object, object]] = []
    materializers: list[
        tuple[
            translation_speech_module.SpeechProviderFactory,
            dict[str, Any],
            _Materializer,
        ]
    ] = []

    def resolve(
        entry: _runtime.Entry[Any],
        devices: object,
        *,
        explicit: object = None,
        overrides: object = None,
    ) -> _runtime.Resolved[Any]:
        resolutions.append((entry, devices, explicit, overrides))
        return _runtime.Resolved(
            devices=("cuda:6", "cuda:7"),
            implementations=(entry.base, entry.base),
            location=env.Location.FUDAN,
        )

    def materializer(
        resource: WMT19TranslationSpeech,
        selected: translation_speech_module.SpeechProviderFactory,
        **options: Any,
    ) -> _Materializer:
        value = _Materializer(resource.output_dir, [])
        materializers.append((selected, options, value))
        return value

    monkeypatch.setattr(translation_speech_module._runtime, "resolve", resolve)
    monkeypatch.setattr(WMT19TranslationSpeech, "_materializer", materializer)

    status = speech.produce(device="auto", max_new_samples=3)

    assert status.sealed
    assert len(resolutions) == 1
    entry, devices, explicit, overrides = resolutions[0]
    assert entry.key == f"wmt19.translation_speech.{provider}"
    assert devices == "auto"
    assert explicit is None
    assert overrides is _runtime_bindings.SPEECH_OVERRIDES
    assert len(materializers) == 1
    selected, _options, materializer_spy = materializers[0]
    assert translation_speech_module._provider_contract(
        selected
    ) == translation_speech_module._provider_contract(descriptor)
    assert materializer_spy.calls[0][0] == "produce"
    assert materializer_spy.calls[0][1]["device"] == ("cuda:6", "cuda:7")


def test_translation_speech_bound_provider_is_explicit_runtime_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bound = _BoundQwenFactory()
    speech = _translation_speech(tmp_path, "qwen").bind(bound)
    resolutions: list[tuple[_runtime.Entry[Any], _runtime.Entry[Any] | None]] = []
    selected: list[object] = []

    def resolve(
        entry: _runtime.Entry[Any],
        _devices: object,
        *,
        explicit: _runtime.Entry[Any] | None = None,
        overrides: object = None,
    ) -> _runtime.Resolved[Any]:
        assert overrides is _runtime_bindings.SPEECH_OVERRIDES
        resolutions.append((entry, explicit))
        assert explicit is not None
        return _runtime.Resolved(
            devices=("cpu",),
            implementations=(explicit.base,),
            location=env.Location.FUDAN,
        )

    def materializer(
        resource: WMT19TranslationSpeech,
        provider: object,
        **_options: Any,
    ) -> _Materializer:
        selected.append(provider)
        return _Materializer(resource.output_dir, [])

    monkeypatch.setattr(translation_speech_module._runtime, "resolve", resolve)
    monkeypatch.setattr(WMT19TranslationSpeech, "_materializer", materializer)

    speech.produce(device="auto", max_new_samples=1)

    assert len(resolutions) == 1
    entry, explicit = resolutions[0]
    assert entry.key == "wmt19.translation_speech.qwen"
    assert explicit is not None
    assert explicit.key == entry.key
    assert explicit.capability == entry.capability
    assert explicit.base is bound
    assert selected == [bound]


@pytest.mark.parametrize("provider", _TRANSLATION_PROVIDERS)
def test_translation_speech_read_paths_do_not_resolve_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
) -> None:
    speech = _translation_speech(tmp_path, provider)
    speech.output_dir.mkdir(parents=True)
    assert speech.output_dir.exists()
    catalog = speech.source.resource.output_dir / "sources.json"
    catalog.parent.mkdir(parents=True, exist_ok=True)
    catalog.write_text("{}", encoding="utf-8")
    calls: list[tuple[str, dict[str, Any]]] = []

    def fail(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("read paths must not resolve a runtime implementation")

    def materializer(
        resource: WMT19TranslationSpeech,
        _provider: object,
        **_options: Any,
    ) -> _Materializer:
        return _Materializer(resource.output_dir, calls)

    monkeypatch.setattr(translation_speech_module._runtime, "resolve", fail)
    monkeypatch.setattr(WMT19TranslationSpeech, "_materializer", materializer)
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

    fixed = speech.load()
    live = speech.open_live(timeout=1.0, poll_interval=0.01)
    status = speech.status()

    assert len(fixed) == 0
    assert len(live) == 0
    assert status.completed_samples == 0
    assert [name for name, _options in calls] == ["open", "open_live", "status"]


@pytest.mark.parametrize("provider", _SYNTHESIS_PROVIDERS)
def test_synthesis_produce_resolves_shared_entry_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
) -> None:
    synthesis = WMT19(split="train[:1]").synthesize(provider, root=tmp_path / "speech")
    synthesis._output_dir().mkdir(parents=True)
    descriptor = synthesis._provider_factory()
    resolutions: list[tuple[_runtime.Entry[Any], object, object]] = []
    materializers: list[
        tuple[synthesis_module.SpeechProviderFactory, _Materializer]
    ] = []

    def resolve(
        entry: _runtime.Entry[Any],
        devices: object,
        *,
        overrides: object = None,
    ) -> _runtime.Resolved[Any]:
        resolutions.append((entry, devices, overrides))
        return _runtime.Resolved(
            devices=("cuda:4",),
            implementations=(entry.base,),
            location=env.Location.FUDAN,
        )

    def materializer(
        resource: SpeechSynthesis,
        selected: synthesis_module.SpeechProviderFactory,
        **_options: Any,
    ) -> _Materializer:
        value = _Materializer(resource._output_dir(), [])
        materializers.append((selected, value))
        return value

    monkeypatch.setattr(synthesis_module._runtime, "resolve", resolve)
    monkeypatch.setattr(SpeechSynthesis, "_materializer", materializer)

    status = synthesis.produce(device="auto", max_new_samples=2)

    assert status.sealed
    assert len(resolutions) == 1
    entry, devices, overrides = resolutions[0]
    assert entry.key == f"wmt19.translation_speech.{provider}"
    assert devices == "auto"
    assert overrides is _runtime_bindings.SPEECH_OVERRIDES
    assert len(materializers) == 1
    selected, materializer_spy = materializers[0]
    assert selected.provider_id == descriptor.provider_id
    assert selected.output is descriptor.output
    assert materializer_spy.calls[0][0] == "produce"
    assert materializer_spy.calls[0][1]["device"] == ("cuda:4",)


@pytest.mark.parametrize("provider", _SYNTHESIS_PROVIDERS)
def test_synthesis_read_paths_do_not_resolve_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
) -> None:
    synthesis = WMT19(split="train[:1]").synthesize(provider, root=tmp_path / "speech")
    calls: list[tuple[str, dict[str, Any]]] = []

    def fail(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("read paths must not resolve a runtime implementation")

    def materializer(
        resource: SpeechSynthesis,
        _provider: object,
        **_options: Any,
    ) -> _Materializer:
        return _Materializer(resource._output_dir(), calls)

    monkeypatch.setattr(synthesis_module._runtime, "resolve", fail)
    monkeypatch.setattr(SpeechSynthesis, "_materializer", materializer)
    monkeypatch.setattr(SpeechSynthesis, "_selection_factory", lambda _resource: None)
    monkeypatch.setattr(
        SpeechSynthesis,
        "_complete_factory",
        lambda _resource: lambda: _EmptyDataset(),
    )

    fixed = synthesis.load()
    status = synthesis.status()

    assert len(fixed) == 0
    assert status.sealed
    assert [name for name, _options in calls] == ["status"]


def _translation_speech(tmp_path: Path, provider: str) -> WMT19TranslationSpeech:
    language = translations(
        root=tmp_path / "translation",
        staging_dir=tmp_path / "translation-staging",
        split="train[:1]",
        filter=None,
    ).language(Lang.EN)
    if provider == "qwen":
        return language.synthesize(
            provider,
            root=tmp_path / "speech",
            qwen_lineage="cycle_v1",
        )
    if provider == "spark":
        return language.synthesize(
            provider,
            root=tmp_path / "speech",
            reference_audio=tmp_path / "reference.wav",
            reference_text="reference transcript",
            reference_id="reference-v1",
        )
    return language.synthesize(provider, root=tmp_path / "speech")
