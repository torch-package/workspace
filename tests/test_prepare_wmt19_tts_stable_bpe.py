from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
import torch
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample, Source, Spec

from scripts import prepare_wmt19_tts_bpe as script


class FakeDataset:
    def __init__(self, samples: list[Sample]) -> None:
        self.samples = samples
        self.spec = Spec(source=Source.STORE, path="/data/wmt19/base", split="train")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Sample:
        return self.samples[index]


class FakeStableCodec:
    codebook_sizes = (46_656,)

    def __init__(self) -> None:
        self.calls: list[tuple[torch.Tensor, int]] = []

    def encode(self, audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
        self.calls.append((audio, sample_rate))
        marker = int(audio[0, 0, 0].item())
        values = (11, 12) if marker == 1 else (21, 22)
        return torch.tensor([[[values[0]], [values[1]]]], dtype=torch.long)


def test_stable_cli_alias_normalizes_to_codec_name() -> None:
    args = script.parse_args(["stable"])
    option_args = script.parse_args(["--codec-name", "stable"])

    assert args.codec_name == "stable_codec"
    assert option_args.codec_name == "stable_codec"


def test_encoded_corpus_uses_complete_stable_frames() -> None:
    codec = FakeStableCodec()
    dataset = FakeDataset(
        [
            sample(source_marker=1, target_marker=2),
        ]
    )

    corpus = list(script.encoded_corpus(dataset, codec=codec))

    assert corpus == [[[11], [12]], [[21], [22]]]
    assert [rate for _, rate in codec.calls] == [16_000, 16_000]
    assert [tuple(audio.shape) for audio, _ in codec.calls] == [(1, 1, 4), (1, 1, 4)]


def test_run_trains_stable_bpe_with_loaded_codebook_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = FakeDataset([sample(source_marker=1, target_marker=2)])
    codec = FakeStableCodec()
    loader_calls: list[dict[str, object]] = []
    dataset_calls: list[dict[str, object]] = []
    train_calls: list[dict[str, object]] = []

    def fake_load_codec(name: str, device: str | None = None) -> FakeStableCodec:
        loader_calls.append({"name": name, "device": device})
        return codec

    def fake_wmt19_tts(**kwargs: object) -> FakeDataset:
        dataset_calls.append(kwargs)
        return dataset

    class FakeBPE:
        vocab_size = 2

        @classmethod
        def train(cls, corpus, **kwargs: object) -> FakeBPE:
            train_calls.append(kwargs)
            assert list(corpus()) == [[[11], [12]], [[21], [22]]]
            return cls()

        @classmethod
        def from_pretrained(cls, _path: Path) -> FakeBPE:
            return cls()

        def save_pretrained(self, path: Path) -> None:
            path.mkdir(parents=True, exist_ok=True)
            (path / script.STATE_FILE).write_text("{}", encoding="utf-8")

        def evaluate(self, corpus) -> dict[str, int]:
            assert list(corpus) == [[[11], [12]], [[21], [22]]]
            return {"encoded_tokens": 2, "num_sequences": 2}

    monkeypatch.setattr(script, "load_codec", fake_load_codec)
    monkeypatch.setattr(script, "wmt19_tts", fake_wmt19_tts)
    monkeypatch.setattr("anytrain.tokenizer.CodecBPE", FakeBPE)

    summary = script.run(
        argparse.Namespace(
            root=tmp_path / "wmt19_tts",
            split="dev",
            bpe_root=tmp_path / "bpe",
            codec_name="stable_codec",
            device="cuda:0",
            vocab_size=100_000,
            min_frequency=0,
            max_token_length=None,
            codebook_sizes=None,
            sample_limit=None,
            overwrite=False,
            show_progress=False,
        )
    )

    artifact = (
        tmp_path
        / "bpe"
        / "stable_codec"
        / "vocab_100k_minfreq_0_maxlen_none_codes_46656"
    )
    meta = json.loads((artifact / script.META_FILE).read_text(encoding="utf-8"))

    assert loader_calls == [{"name": "stable_codec", "device": "cuda:0"}]
    assert dataset_calls == [{"root": tmp_path / "wmt19_tts", "split": "dev"}]
    assert train_calls == [
        {
            "codebook_sizes": (46_656,),
            "vocab_size": 100_000,
            "min_frequency": 0,
            "max_token_length": None,
            "show_progress": False,
        }
    ]
    assert meta["codec_name"] == "stable_codec"
    assert meta["codebook_sizes"] == [46_656]
    assert meta["datasets"] == [dataset.spec.to_dict()]
    assert summary == {
        "actual_vocab_size": 2,
        "artifact_dir": str(artifact),
        "eval": {"encoded_tokens": 2, "num_sequences": 2},
    }


def sample(*, source_marker: int, target_marker: int) -> Sample:
    return {
        (Role.SOURCE, Modality.AUDIO): AudioItem(
            views={AudioView.WAVEFORM: (torch.full((1, 4), source_marker), 16_000)}
        ),
        (Role.TARGET, Modality.AUDIO): AudioItem(
            views={AudioView.WAVEFORM: (torch.full((1, 4), target_marker), 16_000)}
        ),
    }
