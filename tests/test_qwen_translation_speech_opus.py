from __future__ import annotations

import pytest
import torch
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

    encoded = provider_module._encode_opus(item)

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
    encoded = provider_module._encode_opus(
        AudioItem(
            views={AudioView.WAVEFORM: (waveform, sample_rate)},
            meta={AudioMeta.DURATION: 0.25},
        )
    )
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
