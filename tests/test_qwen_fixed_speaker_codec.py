from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

import pytest
import torch
from anydataset.types import AudioItem, AudioView, Modality, Role, TextItem, TextView

from zhuyin.datasets.qwen_tts_speech import (
    QwenFixedSpeakerCodecSample,
    qwen_fixed_speaker_codec,
    qwen_fixed_speaker_codec_pairs,
    write_qwen_fixed_speaker_codec_store,
)

ANYTRAIN_SRC = Path(__file__).parents[2] / "third_party" / "anytrain" / "src"
sys.path.insert(0, str(ANYTRAIN_SRC))

SCRIPTS_DIR = Path(__file__).parents[1] / "scripts"
SCRIPT_PATH = SCRIPTS_DIR / "prepare_qwen_fixed_speaker_codec.py"
sys.path.insert(0, str(SCRIPTS_DIR))


class _PrepareScript(Protocol):
    def parse_args(self, argv: Sequence[str] | None = None): ...

    def configure_args(self, args) -> None: ...

    def prepare_fixed_speaker_codec(self, args) -> Path: ...


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("prepare_qwen_fixed_speaker_codec", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load script: {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_fixed_speaker_codec_store_round_trips(tmp_path: Path) -> None:
    sample = QwenFixedSpeakerCodecSample(
        utterance_id="utt-1",
        speaker_id="vivian",
        text="hello",
        sample_rate=16_000,
        codec="bicodec",
        semantic_units=torch.tensor([[1], [2]], dtype=torch.long),
        acoustic_units=torch.tensor([[3], [4], [5]], dtype=torch.long),
        duration=0.25,
        split="train",
    )

    output = write_qwen_fixed_speaker_codec_store(
        tmp_path,
        [sample],
        codec="bicodec",
        split="train",
        speaker_id="vivian",
    )
    dataset = qwen_fixed_speaker_codec(codec="bicodec", root=tmp_path, split="train")

    assert output == tmp_path / "bicodec" / "train"
    assert len(dataset) == 1
    assert dataset[0].utterance_id == "utt-1"
    assert torch.equal(dataset[0].codes.semantic, sample.semantic_units)
    assert torch.equal(dataset[0].codes.acoustic, sample.acoustic_units)


def test_fixed_speaker_codec_pairs_are_deterministic_and_cross_text(tmp_path: Path) -> None:
    samples = [
        _sample("utt-0", text="same text"),
        _sample("utt-1", text="same text"),
        _sample("utt-2", text="different text"),
    ]
    write_qwen_fixed_speaker_codec_store(
        tmp_path,
        samples,
        codec="bicodec",
        split="train",
        speaker_id="vivian",
    )

    dataset = qwen_fixed_speaker_codec_pairs(codec="bicodec", root=tmp_path)

    assert dataset.reference_indices == (2, 2, 0)
    assert dataset[0].target_index == 0
    assert dataset[0].reference_index == 2
    assert dataset[0].target.utterance_id == "utt-0"
    assert dataset[0].reference.utterance_id == "utt-2"
    assert dataset[0].target.speaker_id == dataset[0].reference.speaker_id == "vivian"
    assert dataset[0].target.text != dataset[0].reference.text
    assert dataset[-1].target.utterance_id == "utt-2"
    assert dataset[-1].reference.utterance_id == "utt-0"


def test_fixed_speaker_codec_pairs_require_distinct_text(tmp_path: Path) -> None:
    write_qwen_fixed_speaker_codec_store(
        tmp_path,
        [_sample("utt-0", text="same text"), _sample("utt-1", text="same text")],
        codec="bicodec",
        split="train",
        speaker_id="vivian",
    )

    with pytest.raises(ValueError, match="no same-speaker reference"):
        qwen_fixed_speaker_codec_pairs(codec="bicodec", root=tmp_path)


def test_prepare_script_filters_role_speaker_manifest_and_encodes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    script = cast(_PrepareScript, cast(object, _load_script()))
    input_root = tmp_path / "role_speaker"
    input_root.mkdir()
    (input_root / "role_speaker_manifest.json").write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "flat_index": 0,
                        "source_index": 10,
                        "role": "target",
                        "speaker_id": "vivian",
                    },
                    {
                        "flat_index": 1,
                        "source_index": 10,
                        "role": "source",
                        "speaker_id": "vivian",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    samples = [
        {
            (Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: "target text"}),
            (Role.DEFAULT, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: (torch.ones(1, 8), 16_000)}
            ),
        },
        {
            (Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: "source text"}),
            (Role.DEFAULT, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: (torch.ones(1, 4), 16_000)}
            ),
        },
    ]

    class FakeBackend:
        def tokenize(self, audio: torch.Tensor, sample_rate: int):
            from anytrain.codec import SemanticAcousticCodes

            assert sample_rate == 16_000
            assert audio.shape == (1, 1, 8)
            return SemanticAcousticCodes(
                semantic=torch.tensor([[[1], [2]]], dtype=torch.long),
                acoustic=torch.tensor([[[3], [4], [5]]], dtype=torch.long),
            )

    monkeypatch.setattr(script, "AnyDataset", lambda _spec: samples)
    monkeypatch.setattr(script, "load_semantic_acoustic", lambda *_args, **_kwargs: FakeBackend())

    args = script.parse_args(
        [
            "--input-root",
            str(input_root),
            "--output-root",
            str(tmp_path / "out"),
            "--codec",
            "bicodec",
            "--split",
            "train",
            "--speaker-id",
            "vivian",
            "--role",
            "target",
            "--limit",
            "1",
            "--device",
            "cpu",
        ]
    )
    script.configure_args(args)
    output = script.prepare_fixed_speaker_codec(args)

    dataset = qwen_fixed_speaker_codec(codec="bicodec", root=tmp_path / "out", split="train")
    assert output == tmp_path / "out" / "bicodec" / "train"
    assert len(dataset) == 1
    assert dataset[0].text == "target text"
    assert dataset[0].speaker_id == "vivian"
    assert dataset[0].semantic_units.tolist() == [[1], [2]]
    assert dataset[0].acoustic_units.tolist() == [[3], [4], [5]]


def _sample(utterance_id: str, *, text: str) -> QwenFixedSpeakerCodecSample:
    return QwenFixedSpeakerCodecSample(
        utterance_id=utterance_id,
        speaker_id="vivian",
        text=text,
        sample_rate=16_000,
        codec="bicodec",
        semantic_units=torch.tensor([[1], [2]], dtype=torch.long),
        acoustic_units=torch.tensor([[3], [4], [5]], dtype=torch.long),
        duration=0.25,
        split="train",
    )
