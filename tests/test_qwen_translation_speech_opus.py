from __future__ import annotations

import pytest
import torch
from anydataset.provider import WaveformToFileProvider
from anydataset.types import AudioItem, AudioMeta, AudioView, FileBytes, Modality, Role

from zhuyin.datasets.wmt19 import _qwen_translation_speech as provider_module
from zhuyin.datasets.wmt19 import translation_speech as loader_module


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
    sample = {(Role.SOURCE, Modality.AUDIO): encoded}

    decoded = loader_module._decode_sample(sample, (Role.SOURCE,))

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


def test_qwen_factory_composes_shared_waveform_file_provider(monkeypatch) -> None:
    class FakeTTS:
        @staticmethod
        def supported_speakers() -> tuple[str, ...]:
            return ("vivian",)

    class FakeQwenProvider:
        def __init__(self, *args, **kwargs) -> None:
            self.tts = FakeTTS()

        def __call__(self, value):
            return value

    monkeypatch.setattr(
        provider_module,
        "_snapshot_source",
        lambda *args, **kwargs: "qwen",
    )
    monkeypatch.setattr(provider_module, "QwenTTSProvider", FakeQwenProvider)

    provider = provider_module.QwenSpeechProviderFactory(("vivian",))("cpu")

    assert isinstance(provider, WaveformToFileProvider)
    assert provider.encoder is provider_module.DEFAULT_OPUS_ENCODER
