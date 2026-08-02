from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import overload

import pytest
import torch
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample, Source, Spec

from scripts import prepare_wmt19_tts_bpe as script


class FakeDataset(Sequence[Sample]):
    def __init__(self, samples: list[Sample]) -> None:
        self.samples = samples
        self.spec = Spec(
            source=Source.STORE,
            path="/data/wmt19/stable-1x46656_400bps",
            split="train",
        )

    def __len__(self) -> int:
        return len(self.samples)

    @overload
    def __getitem__(self, index: int) -> Sample: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[Sample]: ...

    def __getitem__(self, index: int | slice) -> Sample | Sequence[Sample]:
        return self.samples[index]


class FakeView:
    def __init__(self, dataset: FakeDataset) -> None:
        self.dataset = dataset

    def load(self) -> FakeDataset:
        return self.dataset


def test_stable_cli_alias_normalizes_to_codec_name() -> None:
    args = script.parse_args(["stable"])
    canonical_args = script.parse_args(["stable_codec"])
    option_args = script.parse_args(["--codec-name", "stable"])
    config = script.config_from_args(args)

    assert args.codec_name == "stable_codec"
    assert canonical_args.codec == "stable_codec"
    assert canonical_args.codec_name == "stable_codec"
    assert option_args.codec_name == "stable_codec"
    assert config.codec_name == "stable_codec"


def test_stable_cli_help_shows_canonical_codec(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        script.parse_args(["--help"])

    help_text = capsys.readouterr().out

    assert "{longcat,stable_codec}" in help_text
    assert "--codec-name" not in help_text


def test_stable_corpus_uses_complete_stored_frames() -> None:
    dataset = FakeDataset(
        [
            sample(source=[[11], [12]], target=[[21], [22]]),
        ]
    )

    corpus = list(script.stable_corpus(dataset))

    assert corpus == [[[11], [12]], [[21], [22]]]


def test_run_trains_stable_bpe_from_materialized_view(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = FakeDataset([sample(source=[[11], [12]], target=[[21], [22]])])
    dataset_calls: list[dict[str, object]] = []
    train_calls: list[dict[str, object]] = []

    def fake_stable(**kwargs: object) -> FakeView:
        dataset_calls.append(kwargs)
        return FakeView(dataset)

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

    monkeypatch.setattr(script.moss_tts, "stable", fake_stable)
    monkeypatch.setattr("anytrain.tokenizer.CodecBPE", FakeBPE)

    summary = script.run(stable_config(tmp_path, root=tmp_path / "wmt19_tts", split="dev"))

    artifact = tmp_path / "bpe" / "stable_codec" / "vocab_100k_minfreq_0_maxlen_none_codes_46656"
    meta = json.loads((artifact / script.META_FILE).read_text(encoding="utf-8"))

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


def test_stable_codebook_override_must_match_store() -> None:
    config = stable_config(Path("/unused"), codebook_sizes=(15_625, 15_625))

    with pytest.raises(ValueError, match="fixed by the selected store"):
        script.training_input(config)


def stable_config(
    tmp_path: Path,
    *,
    root: Path | None = None,
    split: str = "train",
    codebook_sizes: tuple[int, ...] | None = None,
) -> script.BPEConfig:
    return script.BPEConfig(
        root=root,
        split=split,
        bpe_root=tmp_path / "bpe",
        codec_name="stable_codec",
        vocab_size=100_000,
        min_frequency=0,
        max_token_length=None,
        codebook_sizes=codebook_sizes,
        sample_limit=None,
        overwrite=False,
        show_progress=False,
    )


def sample(*, source: list[list[int]], target: list[list[int]]) -> Sample:
    return {
        (Role.SOURCE, Modality.AUDIO): AudioItem(views={AudioView.STABLE: torch.tensor(source)}),
        (Role.TARGET, Modality.AUDIO): AudioItem(views={AudioView.STABLE: torch.tensor(target)}),
    }
