from __future__ import annotations

import builtins
import pickle
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest

from zhuyin.datasets.wmt19 import WMT19
from zhuyin.datasets.wmt19._cosyvoice import (
    DEFAULT_MODEL_V2,
    DEFAULT_MODEL_V3,
    DEFAULT_REVISION_V2,
    DEFAULT_REVISION_V3,
    CosyVoiceProviderFactory,
)
from zhuyin.datasets.wmt19.synthesis import SpeechSynthesis


def test_wmt19_default_synthesis_uses_cosyvoice3_resource_family(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    static_home = tmp_path / "static"
    dynamic_home = tmp_path / "dynamic"
    monkeypatch.setenv("STATIC_HOME", str(static_home))
    monkeypatch.setenv("DYNAMIC_HOME", str(dynamic_home))

    speech = WMT19()
    synthesis = speech.synthesize()
    tokenized = synthesis._tokenization_binding("longcat")

    assert isinstance(synthesis, SpeechSynthesis)
    assert synthesis.provider == "cosyvoice3"
    assert synthesis._output_dir() == (
        static_home / "datasets/wmt19/speech/cosyvoice3/waveform/train"
    )
    assert synthesis._staging_dir() == (
        dynamic_home
        / "anydataset/materialize/wmt19/speech/cosyvoice3/waveform/train"
    )
    assert tokenized.output_dir == (
        static_home / "datasets/wmt19/speech/cosyvoice3/longcat/train"
    )
    assert tokenized.staging_dir == (
        dynamic_home
        / "anydataset/materialize/wmt19/speech/cosyvoice3/longcat/train"
    )
    assert tokenized.input_id is not None
    assert tokenized.input_id.startswith("wmt19-cosyvoice3-waveform-v1:")


def test_cosyvoice_factory_identity_is_lazy_and_location_neutral(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = builtins.__import__

    def guarded_import(
        name: str,
        globals: dict[str, Any] | None = None,
        locals: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        if name == "anytrain" or name.startswith("anytrain."):
            pytest.fail("factory construction and provider_id must not import AnyTrain")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    first = CosyVoiceProviderFactory(
        provider="cosyvoice3",
        reference_seconds=8.0,
        model_path="/machine-a/models/cosyvoice",
        prompt_audio_path="/machine-a/prompts/voice.wav",
        cache_dir="/machine-a/cache",
        local_files_only=True,
    )
    second = CosyVoiceProviderFactory(
        provider="cosyvoice3",
        reference_seconds=8.0,
        model_path="/machine-b/models/cosyvoice",
        prompt_audio_path="/machine-b/prompts/voice.wav",
        cache_dir="/machine-b/cache",
        local_files_only=False,
    )

    assert first.provider_id == second.provider_id
    assert first.provider_id.startswith("paired-cosyvoice-tts-v1:")
    assert "machine-a" not in first.provider_id
    assert CosyVoiceProviderFactory(provider="cosyvoice2").provider_id != (
        CosyVoiceProviderFactory(provider="cosyvoice3").provider_id
    )
    assert CosyVoiceProviderFactory(prompt_id="another").provider_id != (
        CosyVoiceProviderFactory().provider_id
    )
    assert CosyVoiceProviderFactory(reference_seconds=4).provider_id != (
        CosyVoiceProviderFactory(reference_seconds=8).provider_id
    )
    assert CosyVoiceProviderFactory(load_vllm=True).provider_id == (
        CosyVoiceProviderFactory(load_vllm=True, max_concurrency=4).provider_id
    )
    assert first._model_id() == DEFAULT_MODEL_V3
    assert first._model_revision() == DEFAULT_REVISION_V3
    assert CosyVoiceProviderFactory(provider="cosyvoice2")._model_id() == DEFAULT_MODEL_V2
    assert (
        CosyVoiceProviderFactory(provider="cosyvoice2")._model_revision()
        == DEFAULT_REVISION_V2
    )
    with pytest.raises(ValueError, match="require a pinned revision"):
        CosyVoiceProviderFactory(model="custom/model")
    assert (
        CosyVoiceProviderFactory(
            model="custom/model",
            revision="custom-revision",
        )._model_revision()
        == "custom-revision"
    )
    with pytest.raises(FrozenInstanceError):
        first.reference_seconds = None  # type: ignore[misc]
    assert pickle.loads(pickle.dumps(first)) == first


def test_cosyvoice_factory_loads_anydataset_provider_only_when_called(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import anydataset.provider as provider_module

    prompt = tmp_path / "prompt.wav"
    prompt.write_bytes(b"wav")
    calls: dict[str, Any] = {}

    class FakeProvider:
        def __init__(self, model: str, **kwargs: Any) -> None:
            calls["provider"] = (model, kwargs)

    class FakePaired:
        def __init__(self, provider: Any, **kwargs: Any) -> None:
            calls["paired"] = (provider, kwargs)

    monkeypatch.setattr(provider_module, "CosyVoiceTTSProvider", FakeProvider)
    monkeypatch.setattr(provider_module, "PairedCosyVoiceTTSProvider", FakePaired)
    monkeypatch.setattr(
        CosyVoiceProviderFactory,
        "_model_source",
        lambda self: str(Path(self.model_path or tmp_path / "model")),
    )
    factory = CosyVoiceProviderFactory(
        provider="cosyvoice2",
        model_path=tmp_path / "model",
        prompt_audio_path=prompt,
        prompt_text="seed text",
        prompt_id="seed-v1",
        reference_seconds=3.0,
        load_vllm=True,
        max_concurrency=4,
        speed=1.1,
        text_frontend=False,
    )

    paired = factory("cuda:0")

    assert isinstance(paired, FakePaired)
    model, kwargs = calls["provider"]
    assert model == str(tmp_path / "model")
    assert kwargs["version"] == "v2"
    assert kwargs["device"] == "cuda:0"
    assert kwargs["load_vllm"] is True
    assert kwargs["max_concurrency"] == 4
    assert kwargs["runtime_kwargs"] == {"speed": 1.1, "text_frontend": False}
    _provider, paired_kwargs = calls["paired"]
    assert paired_kwargs == {
        "prompt_audio": str(prompt),
        "prompt_text": "seed text",
        "reference_seconds": 3.0,
        "source_role": factory.source_role,
        "target_role": factory.target_role,
    }


def test_cosyvoice_revision_override_selects_matching_artifact() -> None:
    revision = "1" * 40
    factory = CosyVoiceProviderFactory(
        provider="cosyvoice3",
        revision=revision,
    )

    artifact = factory._artifact()

    assert artifact.repo == DEFAULT_MODEL_V3
    assert artifact.revision == revision
    assert factory._model_revision() == artifact.revision


def test_cosyvoice_factory_requires_prompt_only_at_execution() -> None:
    factory = CosyVoiceProviderFactory()

    assert factory.provider_id
    with pytest.raises(RuntimeError, match="COSYVOICE_PROMPT_AUDIO"):
        factory("auto")


def test_cosyvoice_factory_requires_vllm_for_concurrent_batching() -> None:
    with pytest.raises(ValueError, match="requires load_vllm=True"):
        CosyVoiceProviderFactory(max_concurrency=2)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_cosyvoice_factory_rejects_non_finite_positive_floats(value: float) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        CosyVoiceProviderFactory(reference_seconds=value)
    with pytest.raises(ValueError, match="finite and positive"):
        CosyVoiceProviderFactory(speed=value)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_wmt19_synthesis_rejects_non_finite_reference_seconds(value: float) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        WMT19().synthesize("moss", reference_seconds=value)


def test_source_synthesis_defaults_batch_size_to_cosyvoice_concurrency() -> None:
    concurrent = WMT19().synthesize(
        "cosyvoice3",
        load_vllm=True,
        max_concurrency=4,
    )

    assert concurrent._batch_size(None) == 4
    assert concurrent._batch_size(2) == 2
    assert WMT19().synthesize("moss")._batch_size(None) == 1


def test_moss_rejects_cosyvoice_only_options() -> None:
    with pytest.raises(ValueError, match="CosyVoice options"):
        WMT19().synthesize("moss", prompt_audio="prompt.wav")
    with pytest.raises(ValueError, match="CosyVoice options"):
        WMT19().synthesize("moss", max_concurrency=2)
