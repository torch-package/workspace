from __future__ import annotations

import math
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Modality,
    Role,
    TextItem,
    TextView,
)

from scripts import _io
from scripts.emilia import pause_silence_analysis as analysis

SAMPLE_RATE = 16_000


def _tone(seconds: float, frequency: float) -> torch.Tensor:
    samples = torch.arange(int(seconds * SAMPLE_RATE), dtype=torch.float32)
    return torch.sin(2.0 * math.pi * frequency * samples / SAMPLE_RATE)


def _waveform() -> torch.Tensor:
    return torch.cat(
        [
            torch.zeros(int(0.1 * SAMPLE_RATE)),
            _tone(0.5, 220.0),
            torch.zeros(int(0.3 * SAMPLE_RATE)),
            _tone(0.5, 330.0),
            torch.zeros(int(0.4 * SAMPLE_RATE)),
        ]
    )


def _sample(text: str, waveform: torch.Tensor | None = None, speaker: str = "spk") -> dict:
    return {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={
                AudioView.WAVEFORM: (
                    waveform if waveform is not None else _waveform(),
                    SAMPLE_RATE,
                )
            },
            meta={AudioMeta.SPEAKER_ID: speaker},
        ),
        (Role.DEFAULT, Modality.TEXT): TextItem(
            views={TextView.TEXT: text},
            meta={},
        ),
    }


class _FakeAligner:
    device = "cpu"
    model_id = "fake-aligner"
    language_name = "English"

    def __init__(self, words: tuple[analysis.AlignedWord, ...]) -> None:
        self.words = words

    def align(self, waveform, sample_rate, text):  # noqa: ANN001, ANN201
        return self.words

    def align_batch(self, items):  # noqa: ANN001, ANN201
        return tuple(self.words for _ in items)


def test_analyze_sample_records_tail_and_pauses() -> None:
    aligner = _FakeAligner(
        (
            analysis.AlignedWord("Hello,", 0.09, 0.35),
            analysis.AlignedWord("world.", 0.89, 1.2),
        )
    )

    record, pauses = analysis.analyze_sample(
        "sample-1", _sample("Hello, world."), aligner, analysis.SilenceConfig()
    )

    assert record["sample_id"] == "sample-1"
    assert record["speaker_id"] == "spk"
    assert record["tail_silence_seconds"] == pytest.approx(0.4, abs=0.03)
    assert record["tail_aligner_seconds"] == pytest.approx(0.6)
    assert record["pause_count"] == 2
    assert record["unmatched_pause_count"] == 0
    assert record["nonpositive_pause_count"] == 0
    assert record["no_overlap_pause_count"] == 0
    assert record["no_speech"] is False
    assert record["group_seconds"] == pytest.approx({"comma|internal": 0.29, "period|final": 0.4})
    assert {pause["group"] for pause in pauses} == {"comma|internal", "period|final"}


def test_analyze_sample_records_alignment_error() -> None:
    class _BrokenAligner(_FakeAligner):
        def align(self, waveform, sample_rate, text):  # noqa: ANN001, ANN201
            raise RuntimeError("boom")

    record, pauses = analysis.analyze_sample(
        "sample-2", _sample("Hello."), _BrokenAligner(()), analysis.SilenceConfig()
    )

    assert record["alignment_error"] == "RuntimeError: boom"
    assert record["alignment_word_count"] == 0
    assert pauses == ()


def test_resummarize_recomputes_from_sidecars(tmp_path: Path) -> None:
    report_path = tmp_path / "report.json"
    _io.write_json(report_path, {"schema": "test", "coverage": {}, "summary": {}})
    _io.write_jsonl(
        tmp_path / "report.samples.jsonl",
        ({"tail_silence_seconds": 0.1, "group_seconds": {"period|final": 0.1}},),
    )
    _io.write_jsonl(
        tmp_path / "report.pauses.jsonl",
        (
            {
                "group": "period|final",
                "silence_seconds": 0.1,
                "nonpositive": False,
                "sample_id": "s1",
            },
            {
                "group": "period|final",
                "silence_seconds": None,
                "nonpositive": True,
                "sample_id": "s1",
            },
        ),
    )

    report = analysis.resummarize(report_path)

    assert report["resummarized_from"] == str(report_path)
    zero = _mapping(_mapping(report["summary"])["post_punctuation_zero_filled"])["period|final"]
    assert zero["count"] == 2
    assert zero["mean"] == pytest.approx(0.05)


def test_sample_indices_are_deterministic_and_unique() -> None:
    first = analysis._sample_indices(100, 10, 7)
    second = analysis._sample_indices(100, 10, 7)

    assert first == second
    assert len(set(first)) == 10
    assert first == tuple(sorted(first))
    assert analysis._sample_indices(3, 10, 0) == (0, 1, 2)


def test_parse_args_defaults() -> None:
    config = analysis.config_from_args(analysis.parse_args([]))

    assert config.language == "en"
    assert config.subset == "emilia"
    assert config.samples == 2_000
    assert config.seed == 0
    assert config.asr_agree is False
    assert config.align_batch_size == 8
    assert config.silence == analysis.SilenceConfig()


def _mapping(value: object) -> dict[str, Any]:
    return cast("dict[str, Any]", value)
