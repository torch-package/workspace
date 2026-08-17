from __future__ import annotations

import pytest
import torch
from anydataset.dataset import AudioWaveformView, MapStyleABC
from anydataset.provider import WaveformToFileProvider
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    FileBytes,
    Modality,
    Role,
    Sample,
)

from zhuyin.datasets.wmt19 import _qwen_translation_speech as provider_module


class _SingleSample(MapStyleABC):
    def __init__(self, sample: Sample) -> None:
        self.sample = sample

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> Sample:
        if index not in {0, -1}:
            raise IndexError(index)
        return self.sample

    def sample_id(self, index: int) -> str:
        if index not in {0, -1}:
            raise IndexError(index)
        return "sample-0"


def test_qwen_translation_speech_encodes_real_opus() -> None:
    pytest.importorskip("av")
    duration = 0.25
    sample_rate = provider_module.DEFAULT_SAMPLE_RATE
    waveform = torch.zeros((1, round(duration * sample_rate)), dtype=torch.float32)
    item = AudioItem(
        views={AudioView.WAVEFORM: (waveform, sample_rate)},
        meta={AudioMeta.DURATION: duration},
    )

    encoded = WaveformToFileProvider(
        lambda _value: item,
        provider_module.DEFAULT_OPUS_ENCODER,
    )(None)

    payload = encoded.views[AudioView.FILE]
    assert isinstance(payload, FileBytes)
    assert payload.suffix == ".opus"
    assert payload.data.startswith(b"OggS")
    assert b"OpusHead" in payload.data[:128]
    assert b"fLaC" not in payload.data[:128]


def test_translation_speech_loader_returns_qwen_sample_rate() -> None:
    pytest.importorskip("av")
    pytest.importorskip("torchaudio")
    sample_rate = provider_module.DEFAULT_SAMPLE_RATE
    waveform = torch.zeros((1, sample_rate // 4), dtype=torch.float32)
    encoded = WaveformToFileProvider(
        lambda _value: AudioItem(
            views={AudioView.WAVEFORM: (waveform, sample_rate)},
            meta={AudioMeta.DURATION: 0.25},
        ),
        provider_module.DEFAULT_OPUS_ENCODER,
    )(None)
    source = _SingleSample({(Role.SOURCE, Modality.AUDIO): encoded})
    decoded = AudioWaveformView(
        source,
        (Role.SOURCE,),
        sample_rate=sample_rate,
        trim_to_duration=True,
    )[0]

    audio = decoded[Role.SOURCE, Modality.AUDIO]
    assert isinstance(audio, AudioItem)
    decoded_waveform, decoded_sample_rate = audio.views[AudioView.WAVEFORM]
    assert decoded_sample_rate == sample_rate
    assert decoded_waveform.shape[0] == 1
    assert decoded_waveform.shape[1] == pytest.approx(waveform.shape[1], abs=2)


def test_translation_speech_provider_identity_marks_opus_v2() -> None:
    assert provider_module.DEFAULT_PROVIDER_ID.startswith(
        "qwen-translation-speech-v2:"
    )
    assert provider_module.DEFAULT_OPUS_BIT_RATE == 64_000
    assert provider_module.DEFAULT_OPUS_ENCODER.sample_rate == 48_000
    assert provider_module.DEFAULT_OPUS_ENCODER.bit_rate == 64_000
    assert provider_module.DEFAULT_OPUS_ENCODER.vbr == "on"
    assert provider_module.OMNI_PROVIDER_ID.startswith(
        "qwen-translation-speech-v3:"
    )
    assert provider_module.OMNI_PROVIDER_ID != provider_module.DEFAULT_PROVIDER_ID


def test_qwen_factory_composes_shared_waveform_file_provider(monkeypatch) -> None:
    calls = []

    class FakeTTS:
        @staticmethod
        def supported_speakers() -> tuple[str, ...]:
            return ("vivian",)

    class FakeQwenProvider:
        def __init__(self, *args, **kwargs) -> None:
            calls.append((args, kwargs))
            self.tts = FakeTTS()

        def __call__(self, value):
            return value

    monkeypatch.setattr(
        type(provider_module.QWEN_TTS),
        "ensure",
        lambda _self, **_kwargs: "qwen",
    )
    monkeypatch.setattr(provider_module, "QwenTTSProvider", FakeQwenProvider)

    provider = provider_module.QwenSpeechProviderFactory(
        ("vivian",),
        local_files_only=False,
    )("cpu")

    assert isinstance(provider, WaveformToFileProvider)
    assert provider.encoder is provider_module.DEFAULT_OPUS_ENCODER
    assert calls[0][0] == ("qwen",)
    assert calls[0][1]["local_files_only"] is True


def test_qwen_omni_factory_uses_production_engine_defaults(monkeypatch) -> None:
    calls = []

    class FakeTTS:
        @staticmethod
        def supported_speakers() -> tuple[str, ...]:
            return ("vivian",)

    class FakeQwenProvider:
        def __init__(self, *args, **kwargs) -> None:
            calls.append((args, kwargs))
            self.tts = FakeTTS()

        def __call__(self, value):
            return value

    monkeypatch.setattr(
        type(provider_module.QWEN_TTS),
        "ensure",
        lambda _self, **_kwargs: "qwen",
    )
    monkeypatch.setattr(provider_module, "QwenTTSProvider", FakeQwenProvider)

    provider = provider_module.QwenOmniSpeechProviderFactory(("vivian",))("cuda:0")

    assert isinstance(provider, WaveformToFileProvider)
    assert provider.encoder is provider_module.DEFAULT_OPUS_ENCODER
    kwargs = calls[0][1]
    assert kwargs["inference"].transformer_engine.value == "vllm_omni"
    assert kwargs["inference"].max_concurrency == 4
    assert kwargs["omni_kwargs"] == {"gpu_memory_utilization": 0.45}
    assert kwargs["runtime_kwargs"] == {}
