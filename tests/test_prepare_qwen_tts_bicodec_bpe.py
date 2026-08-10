from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import overload

import pytest
import torch
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample, Source, Spec

from scripts.wmt19.qwen_tts import bpe as script


class FakeDataset(Sequence[Sample]):
    def __init__(self, samples: Sequence[Sample]) -> None:
        self.samples = list(samples)
        self.spec = Spec(
            source=Source.STORE,
            path="/data/qwen-grid-bicodec",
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
        self.grid = SimpleNamespace(cells=dataset)

    def load(self) -> SimpleNamespace:
        return self.grid


def test_corpus_reads_only_semantic_stream() -> None:
    dataset = FakeDataset(
        [
            sample(
                semantic=[1, 2, 1, 2],
                global_codes=[[50_000, 60_000], [70_000, 80_000]],
            )
        ]
    )

    assert list(script.corpus(dataset)) == [[[1], [2], [1], [2]]]


def test_corpus_rejects_legacy_acoustic_field() -> None:
    sample_value = sample(
        semantic=[1, 2],
        global_codes=[[3, 4]],
    )
    audio = sample_value[Role.DEFAULT, Modality.AUDIO]
    assert isinstance(audio, AudioItem)
    legacy = {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={
                AudioView.BICODEC: {
                    "semantic": audio.views[AudioView.BICODEC]["semantic"],
                    "acoustic": audio.views[AudioView.BICODEC]["global"],
                }
            }
        )
    }

    with pytest.raises(ValueError, match="bicodec_global"):
        script.semantic_frames_for(legacy)


def test_run_trains_semantic_bpe_under_nested_artifact_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = FakeDataset(
        [sample(semantic=[1, 2, 1, 2], global_codes=[[4095, 4095]])]
    )
    calls: list[dict[str, object]] = []
    train_calls: list[dict[str, object]] = []

    def fake_speaker_grid(**kwargs: object) -> FakeView:
        calls.append(kwargs)
        return FakeView(dataset)

    class FakeBPE:
        vocab_size = 3

        @classmethod
        def train(cls, corpus, **kwargs: object) -> FakeBPE:
            train_calls.append(kwargs)
            assert list(corpus()) == [[[1], [2], [1], [2]]]
            return cls()

        @classmethod
        def from_pretrained(cls, _path: Path) -> FakeBPE:
            return cls()

        def save_pretrained(self, path: Path) -> None:
            path.mkdir(parents=True, exist_ok=True)
            (path / script.STATE_FILE).write_text("{}", encoding="utf-8")

        def evaluate(self, corpus) -> dict[str, int]:
            assert list(corpus) == [[[1], [2], [1], [2]]]
            return {"encoded_tokens": 1, "num_sequences": 1}

    monkeypatch.setattr(script.qwen_tts, "speaker_grid", fake_speaker_grid)
    monkeypatch.setattr("anytrain.audio.bpe.CodecBPE", FakeBPE)
    root = tmp_path / "speaker-grid-bicodec"

    summary = script.run(config(tmp_path, root=root))

    artifact = (
        tmp_path
        / "bpe"
        / "bicodec"
        / "semantic"
        / "vocab_100k_minfreq_0_maxlen_none_codes_8192"
    )
    meta = json.loads((artifact / script.META_FILE).read_text(encoding="utf-8"))
    assert calls == [
        {
            "root": root,
            "tokenizer": script.qwen_tts.Tokenizer.BICODEC,
            "split": "train",
        }
    ]
    assert train_calls == [
        {
            "codebook_sizes": (8192,),
            "vocab_size": 100_000,
            "min_frequency": 0,
            "max_token_length": None,
            "show_progress": False,
        }
    ]
    assert meta["codec_name"] == "bicodec"
    assert meta["stream"] == "semantic"
    assert meta["codebook_sizes"] == [8192]
    assert meta["datasets"] == [dataset.spec.to_dict()]
    assert summary == {
        "actual_vocab_size": 3,
        "artifact_dir": str(artifact),
        "eval": {"encoded_tokens": 1, "num_sequences": 1},
    }


def config(tmp_path: Path, *, root: Path) -> script.BPEConfig:
    return script.BPEConfig(
        root=root,
        split="train",
        variant="train_0_10000",
        bpe_root=tmp_path / "bpe",
        vocab_size=100_000,
        min_frequency=0,
        max_token_length=None,
        sample_limit=None,
        overwrite=False,
        show_progress=False,
    )


def sample(
    *,
    semantic: Sequence[int],
    global_codes: Sequence[Sequence[int]],
) -> Sample:
    return {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={
                AudioView.BICODEC: {
                    "semantic": torch.tensor(semantic).unsqueeze(-1),
                    "global": torch.tensor(global_codes),
                }
            }
        )
    }
