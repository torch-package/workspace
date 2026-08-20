from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from anydataset.types import (
    AudioItem,
    AudioView,
    Lang,
    Modality,
    Role,
    TextItem,
    TextMeta,
    TextView,
)

from zhuyin.datasets.wmt19 import us_moss_tts as module
from zhuyin.env import Location


def test_us_moss_tts_uses_the_fixed_colddata_export(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_dataset(spec: Any, *, parse_fn: Any) -> object:
        captured["spec"] = spec
        captured["parse_fn"] = parse_fn
        return object()

    monkeypatch.setattr(module, "location", lambda: Location.US)
    monkeypatch.setattr(module, "AnyDataset", fake_dataset)

    result = module.us_moss_tts()

    assert result is not None
    assert captured["spec"].source == "sharded_csv"
    assert captured["spec"].path == str(module.colddata_root())
    assert captured["spec"].split == "train"
    assert captured["parse_fn"] is module._parse_row


def test_us_moss_tts_rejects_non_us_location(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "location", lambda: Location.FUDAN)

    with pytest.raises(RuntimeError, match="LOCATION=us"):
        module.us_moss_tts()


def test_us_moss_tts_normalizes_historical_audio_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "dynamic_home", lambda: Path("/share5_video/users/yin.zhu"))

    assert module._audio_path(
        "/share5_video/users/yin.zhu/train/text_to_speech/moss_tts_us_export/rank0/a.wav"
    ) == "/zoomai/colddata/video/yin.zhu/datasets/text_to_speech/moss_tts_us_export/train/shard0/a.wav"


def test_us_moss_tts_rejects_unknown_audio_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "dynamic_home", lambda: Path("/share5_video/users/yin.zhu"))

    with pytest.raises(ValueError, match="historical dynamic or colddata"):
        module._audio_path("/tmp/moss/a.wav")


def test_us_moss_tts_parses_paired_speech_row(monkeypatch: pytest.MonkeyPatch) -> None:
    audio_paths: list[str] = []

    def load(path: str) -> tuple[torch.Tensor, int]:
        audio_paths.append(path)
        return torch.zeros(1, 16), 16_000

    monkeypatch.setattr(module, "dynamic_home", lambda: Path("/share5_video/users/yin.zhu"))
    monkeypatch.setitem(sys.modules, "torchaudio", SimpleNamespace(load=load))

    sample = module._parse_row(
        {
            "source/audio": "/share5_video/users/yin.zhu/train/text_to_speech/moss_tts_us_export/rank0/source.wav",
            "source/text": "你好",
            "source/lang": "zh",
            "target/audio": "/zoomai/colddata/video/yin.zhu/datasets/text_to_speech/moss_tts_us_export/train/shard1/target.wav",
            "target/text": "hello",
            "target/lang": "en",
        }
    )

    assert audio_paths == [
        "/zoomai/colddata/video/yin.zhu/datasets/text_to_speech/moss_tts_us_export/train/shard0/source.wav",
        "/zoomai/colddata/video/yin.zhu/datasets/text_to_speech/moss_tts_us_export/train/shard1/target.wav",
    ]
    assert isinstance(sample[Role.SOURCE, Modality.AUDIO], AudioItem)
    assert sample[Role.SOURCE, Modality.AUDIO].views[AudioView.WAVEFORM][1] == 16_000
    assert sample[Role.TARGET, Modality.TEXT] == TextItem(
        views={TextView.TEXT: "hello"}, meta={TextMeta.LANG: Lang.EN}
    )
