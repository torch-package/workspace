from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
import pytest

from zhuyin.analysis import pause as core

SAMPLE_RATE = 16_000


def _tone(seconds: float, frequency: float) -> np.ndarray:
    samples = np.arange(int(seconds * SAMPLE_RATE), dtype=np.float64)
    return np.sin(2.0 * math.pi * frequency * samples / SAMPLE_RATE)


def _waveform() -> np.ndarray:
    return np.concatenate(
        [
            np.zeros(int(0.1 * SAMPLE_RATE)),
            _tone(0.5, 220.0),
            np.zeros(int(0.3 * SAMPLE_RATE)),
            _tone(0.5, 330.0),
            np.zeros(int(0.4 * SAMPLE_RATE)),
        ]
    )


def test_detect_speech_spans_finds_two_voiced_regions() -> None:
    spans = core.detect_speech_spans(_waveform(), SAMPLE_RATE, core.SilenceConfig())

    assert len(spans) == 2
    assert spans[0] == pytest.approx((0.09, 0.6), abs=0.03)
    assert spans[1] == pytest.approx((0.89, 1.4), abs=0.03)


def test_tail_silence_and_gaps() -> None:
    speech = core.detect_speech_spans(_waveform(), SAMPLE_RATE, core.SilenceConfig())
    gaps = core.silence_spans(speech, 1.8)

    assert core.tail_silence_seconds(speech, 1.8) == pytest.approx(0.4, abs=0.03)
    assert len(gaps) == 3
    assert gaps[0][0] == 0.0
    assert gaps[-1][1] == pytest.approx(1.8)


def test_no_speech_returns_full_tail() -> None:
    silence = np.zeros(SAMPLE_RATE)
    assert core.detect_speech_spans(silence, SAMPLE_RATE, core.SilenceConfig()) == ()
    assert core.tail_silence_seconds((), 1.0) == 1.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello,", "comma"),
        ("world.", "period"),
        ("really?", "question"),
        ("Stop!", "exclamation"),
        ("Wait...", "ellipsis"),
        ('word",', "comma"),
        ("plain", None),
        ("", None),
    ],
)
def test_trailing_punctuation_kind(text: str, expected: str | None) -> None:
    assert core.trailing_punctuation_kind(text) == expected


def test_reference_tokens_split_and_classify() -> None:
    tokens = core.reference_tokens("Hello, world. Again")

    assert [token.core for token in tokens] == ["hello", "world", "again"]
    assert [token.punctuation for token in tokens] == ["comma", "period", None]


def test_attribute_post_punctuation_internal_and_final() -> None:
    tokens = core.reference_tokens("Hello, world.")
    words = (
        core.AlignedWord("Hello,", 0.1, 0.4),
        core.AlignedWord("world.", 0.7, 1.1),
    )
    silences = ((0.4, 0.7), (1.1, 1.5))

    records = core.attribute_post_punctuation(tokens, words, silences, 1.5)

    assert len(records) == 2
    assert records[0].group == "comma|internal"
    assert records[0].silence_seconds == pytest.approx(0.3)
    assert records[1].group == "period|final"
    assert records[1].silence_seconds == pytest.approx(0.4)


def test_attribute_post_punctuation_unmatched_when_no_silence() -> None:
    tokens = core.reference_tokens("Hello, there")
    words = (
        core.AlignedWord("Hello,", 0.0, 0.2),
        core.AlignedWord("there", 0.6, 0.9),
    )

    records = core.attribute_post_punctuation(tokens, words, (), 1.0)

    assert records[0].matched is False
    assert records[0].silence_seconds is None


def test_attribute_post_punctuation_skips_unaligned_tokens() -> None:
    tokens = core.reference_tokens("Hello, world.")
    words = (core.AlignedWord("world.", 0.5, 0.9),)

    records = core.attribute_post_punctuation(tokens, words, (), 1.0)

    assert [record.group for record in records] == ["period|final"]


class _FakeModel:
    def align(self, *, audio, text, language):  # noqa: ANN001, ANN201
        return [[{"text": value, "start_time": 0.0, "end_time": 1.0}] for value in text]


def test_qwen_align_batch_maps_each_result() -> None:
    aligner = core.QwenForcedAligner(model=_FakeModel(), device="cpu")

    results = aligner.align_batch(
        [
            (np.zeros(10, dtype=np.float32), SAMPLE_RATE, "first,"),
            (np.zeros(10, dtype=np.float32), SAMPLE_RATE, "second."),
        ]
    )

    assert len(results) == 2
    assert results[0][0] == core.AlignedWord("first,", 0.0, 1.0)
    assert results[1][0] == core.AlignedWord("second.", 0.0, 1.0)


def test_stats_population_variance() -> None:
    stats = core._stats([1.0, 2.0, 3.0])

    assert stats["count"] == 3
    assert stats["mean"] == pytest.approx(2.0)
    assert stats["variance"] == pytest.approx(2.0 / 3.0)
    assert _mapping(stats["percentiles"])["p50"] == pytest.approx(2.0)


def test_summarize_groups_and_unmatched() -> None:
    sample_records = [
        {
            "tail_silence_seconds": 0.4,
            "group_seconds": {"comma|internal": 0.2, "period|final": 0.4},
        },
        {
            "tail_silence_seconds": 0.6,
            "group_seconds": {"comma|internal": 0.4},
        },
    ]
    pause_records = [
        {"group": "comma|internal", "silence_seconds": 0.2, "nonpositive": False},
        {"group": "comma|internal", "silence_seconds": 0.4, "nonpositive": False},
        {"group": "comma|internal", "silence_seconds": None, "nonpositive": True},
        {"group": "comma|internal", "silence_seconds": None, "nonpositive": False},
        {"group": "period|final", "silence_seconds": 0.4, "nonpositive": False},
    ]

    summary = core.summarize(sample_records, pause_records)

    tail = _mapping(summary["tail_silence_seconds"])
    assert tail["count"] == 2
    assert tail["variance"] == pytest.approx(0.01)
    comma = _mapping(_mapping(summary["post_punctuation"])["comma|internal"])
    assert comma["count"] == 2
    assert comma["unmatched_count"] == 2
    assert comma["nonpositive_count"] == 1
    assert comma["no_overlap_count"] == 1
    assert comma["between_utterance_variance"] == pytest.approx(0.01)
    zero = _mapping(_mapping(summary["post_punctuation_zero_filled"])["comma|internal"])
    assert zero["count"] == 3
    assert zero["mean"] == pytest.approx(0.2)
    assert zero["variance"] == pytest.approx(0.026667, abs=1e-6)
    assert zero["nonpositive_count"] == 1
    all_zero = _mapping(summary["post_punctuation_all_zero_filled"])
    assert all_zero["count"] == 4


def test_detector_rejects_inverted_thresholds() -> None:
    with pytest.raises(ValueError, match="silence_db"):
        core.SilenceConfig(speech_db=-45.0, silence_db=-35.0)


def _mapping(value: object) -> dict[str, Any]:
    return cast("dict[str, Any]", value)
