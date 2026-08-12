from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, cast

import pytest
from anydataset import Lang
from anydataset.dataset import MapStyleABC
from anydataset.store import MaterializationStatus, MaterializedViewAccess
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
    bindings: list[
        tuple[
            translation_speech_module.SpeechProviderFactory,
            MaterializedViewAccess,
            object | None,
            _Binding,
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

    def binding(
        resource: WMT19TranslationSpeech,
        access: MaterializedViewAccess,
        *,
        provider: translation_speech_module.SpeechProviderFactory,
        provider_factory: object | None = None,
        selection: bool = False,
    ) -> _Binding:
        assert not selection
        value = _Binding(resource.output_dir, [])
        bindings.append((provider, access, provider_factory, value))
        return value

    monkeypatch.setattr(translation_speech_module._runtime, "resolve", resolve)
    monkeypatch.setattr(WMT19TranslationSpeech, "_binding", binding)

    status = speech.produce(device="auto", max_new_samples=3)

    assert status.sealed
    assert len(resolutions) == 1
    entry, devices, explicit, overrides = resolutions[0]
    assert entry.key == f"wmt19.translation_speech.{provider}"
    assert devices == "auto"
    assert explicit is None
    assert overrides is _runtime_bindings.SPEECH_OVERRIDES
    assert len(bindings) == 1
    selected, access, provider_factory, binding_spy = bindings[0]
    assert translation_speech_module._provider_contract(
        selected
    ) == translation_speech_module._provider_contract(descriptor)
    assert access is MaterializedViewAccess.WRITE
    assert provider_factory is selected
    assert binding_spy.calls[0][0] == "produce"
    assert binding_spy.calls[0][2]["device"] == ("cuda:6", "cuda:7")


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

    def binding(
        resource: WMT19TranslationSpeech,
        access: MaterializedViewAccess,
        *,
        provider: object,
        provider_factory: object | None = None,
        selection: bool = False,
    ) -> _Binding:
        assert not selection
        assert access is MaterializedViewAccess.WRITE
        assert provider_factory is provider
        selected.append(provider)
        return _Binding(resource.output_dir, [])

    monkeypatch.setattr(translation_speech_module._runtime, "resolve", resolve)
    monkeypatch.setattr(WMT19TranslationSpeech, "_binding", binding)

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
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def fail(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("read paths must not resolve a runtime implementation")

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

    monkeypatch.setattr(translation_speech_module._runtime, "resolve", fail)
    monkeypatch.setattr(WMT19TranslationSpeech, "_binding", binding)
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
    assert [name for name, _args, _options in calls] == ["open", "open_live", "status"]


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
    bindings: list[tuple[object | None, MaterializedViewAccess, _Binding]] = []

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

    def binding(
        resource: SpeechSynthesis,
        access: MaterializedViewAccess,
        *,
        provider_factory: object | None = None,
    ) -> _Binding:
        value = _Binding(resource._output_dir(), [])
        bindings.append((provider_factory, access, value))
        return value

    monkeypatch.setattr(synthesis_module._runtime, "resolve", resolve)
    monkeypatch.setattr(SpeechSynthesis, "_binding", binding)

    status = synthesis.produce(device="auto", max_new_samples=2)

    assert status.sealed
    assert len(resolutions) == 1
    entry, devices, overrides = resolutions[0]
    assert entry.key == f"wmt19.translation_speech.{provider}"
    assert devices == "auto"
    assert overrides is _runtime_bindings.SPEECH_OVERRIDES
    assert len(bindings) == 1
    selected, access, binding_spy = bindings[0]
    assert selected is not None
    selected = cast(synthesis_module.SpeechProviderFactory, selected)
    assert selected.provider_id == descriptor.provider_id
    assert selected.output is descriptor.output
    assert access is MaterializedViewAccess.WRITE
    assert binding_spy.calls[0][0] == "produce"
    assert binding_spy.calls[0][2]["device"] == ("cuda:4",)


@pytest.mark.parametrize("provider", _SYNTHESIS_PROVIDERS)
def test_synthesis_read_paths_do_not_resolve_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
) -> None:
    synthesis = WMT19(split="train[:1]").synthesize(provider, root=tmp_path / "speech")
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def fail(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("read paths must not resolve a runtime implementation")

    def binding(
        resource: SpeechSynthesis,
        access: MaterializedViewAccess,
        *,
        provider_factory: object | None = None,
    ) -> _Binding:
        assert access is MaterializedViewAccess.READ
        assert provider_factory is None
        return _Binding(resource._output_dir(), calls)

    monkeypatch.setattr(synthesis_module._runtime, "resolve", fail)
    monkeypatch.setattr(SpeechSynthesis, "_binding", binding)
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
    assert [name for name, _args, _options in calls] == ["status"]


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
