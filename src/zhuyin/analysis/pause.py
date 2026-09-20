"""Measure tail and post-punctuation silence from speech plus its transcript.

The module is dataset-neutral. Callers supply a mono waveform, a sample rate,
and a punctuated transcript; it returns tail silence, per-punctuation pause
records, and aggregate variance/std/percentile summaries. Post-punctuation
silence is located by aligning the transcript to the audio with
``Qwen/Qwen3-ForcedAligner-0.6B`` and measuring the detector silence span that
overlaps the aligned gap after each punctuation-bearing token.

Two post-punctuation calibers are reported. ``post_punctuation`` keeps only
pauses with an overlapping energy/RMS silence span. ``post_punctuation_zero_filled``
additionally treats nonpositive aligner gaps as 0-second pauses. A positive
aligner gap with no overlapping detector silence stays unmatched in both.

This layer owns no loading, file layout, or scheduling; callers build the
waveform/transcript pair and publish the returned summary. The forced aligner
is loaded lazily so importing the module never requires torch or ``qwen_asr``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

Span = tuple[float, float]

DEFAULT_ALIGNER_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"
DEFAULT_LANGUAGE_NAMES = {
    "en": "English",
    "zh": "Chinese",
    "de": "German",
    "fr": "French",
    "ja": "Japanese",
    "ko": "Korean",
}

_PUNCTUATION_KINDS = {
    ".": "period",
    "。": "period",
    ",": "comma",
    "，": "comma",
    "、": "comma",
    "?": "question",
    "？": "question",
    "!": "exclamation",
    "！": "exclamation",
    ";": "semicolon",
    "；": "semicolon",
    ":": "colon",
    "：": "colon",
}
_ELLIPSIS_MARKS = ("...", "…", "⋯")
_IGNORED_EDGE_CHARACTERS = frozenset("\"'“”‘’()[]{}<>«»")
_PERCENTILES = (5.0, 25.0, 50.0, 75.0, 90.0, 95.0, 99.0)


@dataclass(frozen=True)
class SilenceConfig:
    """Deterministic energy/RMS detector contract."""

    frame_ms: float = 20.0
    hop_ms: float = 10.0
    speech_db: float = -35.0
    silence_db: float = -45.0
    min_speech_ms: float = 50.0
    min_silence_ms: float = 100.0

    def __post_init__(self) -> None:
        for name in ("frame_ms", "hop_ms", "min_silence_ms"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        for name in ("speech_db", "silence_db", "min_speech_ms"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if self.min_speech_ms < 0:
            raise ValueError("min_speech_ms must not be negative.")
        if self.silence_db > self.speech_db:
            raise ValueError("silence_db must not exceed speech_db.")

    def payload(self) -> dict[str, float]:
        """Return the fixed detector parameters recorded in every report."""

        return {
            "frame_ms": self.frame_ms,
            "hop_ms": self.hop_ms,
            "speech_db": self.speech_db,
            "silence_db": self.silence_db,
            "min_speech_ms": self.min_speech_ms,
            "min_silence_ms": self.min_silence_ms,
        }


@dataclass(frozen=True)
class AlignedWord:
    """One word-level forced-alignment item in seconds."""

    text: str
    start: float
    end: float


@dataclass(frozen=True)
class ReferenceToken:
    """One whitespace token of the reference transcript with its punctuation."""

    text: str
    core: str
    punctuation: str | None


@dataclass(frozen=True)
class PauseRecord:
    """One silence that follows a punctuation-bearing reference token."""

    punctuation: str
    position: str
    aligner_gap_seconds: float
    silence_seconds: float | None
    matched: bool
    nonpositive: bool

    @property
    def group(self) -> str:
        return f"{self.punctuation}|{self.position}"

    def payload(self) -> dict[str, object]:
        return {
            "punctuation": self.punctuation,
            "position": self.position,
            "group": self.group,
            "aligner_gap_seconds": _round(self.aligner_gap_seconds),
            "silence_seconds": _round(self.silence_seconds),
            "matched": self.matched,
            "nonpositive": self.nonpositive,
        }


class Aligner(Protocol):
    """Minimal forced-alignment seam so callers and tests need no GPU model."""

    device: str
    model_id: str
    language_name: str

    def align(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        text: str,
    ) -> tuple[AlignedWord, ...]: ...

    def align_batch(
        self,
        items: Sequence[tuple[np.ndarray, int, str]],
    ) -> tuple[tuple[AlignedWord, ...], ...]: ...


class AlignmentModel(Protocol):
    """Keyword contract of the upstream ``Qwen3ForcedAligner`` instance."""

    def align(
        self,
        *,
        audio: object,
        text: object,
        language: object,
    ) -> Sequence[Sequence[object]]: ...


@dataclass
class QwenForcedAligner:
    """Thin adapter over ``qwen_asr.Qwen3ForcedAligner``."""

    model: AlignmentModel
    device: str
    model_id: str = DEFAULT_ALIGNER_MODEL
    language_name: str = "English"

    def align(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        text: str,
    ) -> tuple[AlignedWord, ...]:
        results = self.model.align(
            audio=(waveform, sample_rate),
            text=text,
            language=self.language_name,
        )
        if len(results) != 1:
            raise RuntimeError(f"Forced aligner returned {len(results)} results for one audio.")
        return _words_from_result(results[0])

    def align_batch(
        self,
        items: Sequence[tuple[np.ndarray, int, str]],
    ) -> tuple[tuple[AlignedWord, ...], ...]:
        if not items:
            return ()
        results = self.model.align(
            audio=[(waveform, sample_rate) for waveform, sample_rate, _ in items],
            text=[text for _, _, text in items],
            language=[self.language_name] * len(items),
        )
        if len(results) != len(items):
            raise RuntimeError(
                f"Forced aligner returned {len(results)} results for {len(items)} audios."
            )
        return tuple(_words_from_result(result) for result in results)


def load_aligner(
    model_id: str = DEFAULT_ALIGNER_MODEL,
    *,
    device: str = "cuda:0",
    language: str = "en",
) -> QwenForcedAligner:
    """Load the pinned forced aligner, downloading it on first online use."""

    import torch
    from qwen_asr import Qwen3ForcedAligner  # type: ignore[import-not-found]

    resolved = _resolve_device(device)
    dtype = torch.bfloat16 if resolved.startswith("cuda") else torch.float32
    model = Qwen3ForcedAligner.from_pretrained(
        model_id,
        dtype=dtype,
        device_map=resolved,
    )
    return QwenForcedAligner(
        model=model,
        device=resolved,
        model_id=model_id,
        language_name=DEFAULT_LANGUAGE_NAMES[language],
    )


def detect_speech_spans(
    waveform: np.ndarray,
    sample_rate: int,
    config: SilenceConfig,
) -> tuple[Span, ...]:
    """Return voiced spans using a dual-threshold hysteresis over frame energy."""

    db = _frame_db(waveform, sample_rate, config)
    hop_seconds = config.hop_ms / 1000.0
    count = int(db.shape[0])
    min_silence_frames = max(1, math.ceil(config.min_silence_ms / config.hop_ms))
    spans: list[Span] = []
    active = False
    start = 0
    index = 0
    while index < count:
        if not active:
            if db[index] >= config.speech_db:
                active = True
                start = index
            index += 1
            continue
        if db[index] >= config.silence_db:
            index += 1
            continue
        end = index
        probe = index
        while probe < count and db[probe] < config.silence_db:
            probe += 1
        if probe == count or (probe - index) >= min_silence_frames:
            spans.append((start * hop_seconds, end * hop_seconds))
            active = False
            index = probe
        else:
            index = probe
    if active:
        spans.append((start * hop_seconds, count * hop_seconds))
    min_speech_seconds = config.min_speech_ms / 1000.0
    return tuple(span for span in spans if span[1] - span[0] >= min_speech_seconds)


def silence_spans(speech_spans: Sequence[Span], duration: float) -> tuple[Span, ...]:
    """Return leading, internal, and trailing gaps around the voiced spans."""

    gaps: list[Span] = []
    cursor = 0.0
    for start, end in speech_spans:
        if start > cursor:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if duration > cursor:
        gaps.append((cursor, duration))
    return tuple(gaps)


def tail_silence_seconds(speech_spans: Sequence[Span], duration: float) -> float:
    """Return the trailing silence after the last voiced span."""

    if not speech_spans:
        return duration
    return max(0.0, duration - speech_spans[-1][1])


def reference_tokens(text: str) -> tuple[ReferenceToken, ...]:
    """Split a transcript into whitespace tokens with their punctuation kind."""

    return tuple(
        ReferenceToken(
            text=raw,
            core=_core(raw),
            punctuation=trailing_punctuation_kind(raw),
        )
        for raw in text.split()
    )


def trailing_punctuation_kind(text: str) -> str | None:
    """Return the kind of the rightmost recognized punctuation mark, if any."""

    value = text.rstrip()
    while value and value[-1] in _IGNORED_EDGE_CHARACTERS:
        value = value[:-1].rstrip()
    if not value:
        return None
    for mark in _ELLIPSIS_MARKS:
        if value.endswith(mark):
            return "ellipsis"
    return _PUNCTUATION_KINDS.get(value[-1])


def attribute_post_punctuation(
    tokens: Sequence[ReferenceToken],
    words: Sequence[AlignedWord],
    silences: Sequence[Span],
    utterance_end: float,
) -> tuple[PauseRecord, ...]:
    """Attribute each punctuation-bearing token to the pause that follows it."""

    mapping = _map_tokens_to_words(tokens, words)
    records: list[PauseRecord] = []
    for index, token in enumerate(tokens):
        if token.punctuation is None:
            continue
        word_index = mapping[index]
        if word_index is None:
            continue
        word = words[word_index]
        if word_index + 1 < len(words):
            gap_start, gap_end = word.end, words[word_index + 1].start
            position = "internal"
        else:
            gap_start, gap_end = word.end, utterance_end
            position = "final"
        gap = gap_end - gap_start
        nonpositive = gap <= 0.0
        span = None if nonpositive else _best_overlap(gap_start, gap_end, silences)
        records.append(
            PauseRecord(
                punctuation=token.punctuation,
                position=position,
                aligner_gap_seconds=gap,
                silence_seconds=None if span is None else span[1] - span[0],
                matched=span is not None,
                nonpositive=nonpositive,
            )
        )
    return tuple(records)


def summarize(
    sample_records: Sequence[Mapping[str, object]],
    pause_records: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Aggregate tail silence and both post-punctuation pause calibers."""

    tail_values = [
        _as_float(record["tail_silence_seconds"])
        for record in sample_records
        if record.get("tail_silence_seconds") is not None
    ]
    grouped: dict[str, list[float]] = {}
    grouped_zero: dict[str, list[float]] = {}
    nonpositive: dict[str, int] = {}
    no_overlap: dict[str, int] = {}
    utterance_accum: dict[tuple[str, str], list[float]] = {}
    for pause in pause_records:
        group = str(pause["group"])
        value = pause.get("silence_seconds")
        if value is not None:
            measured = _as_float(value)
            _extend(grouped, group, measured)
            _extend(grouped_zero, group, measured)
            _accumulate_utterance(utterance_accum, pause, group, measured)
        elif pause.get("nonpositive"):
            nonpositive[group] = nonpositive.get(group, 0) + 1
            _extend(grouped_zero, group, 0.0)
            _accumulate_utterance(utterance_accum, pause, group, 0.0)
        else:
            no_overlap[group] = no_overlap.get(group, 0) + 1

    per_utterance: dict[str, list[float]] = {}
    for record in sample_records:
        utterance = record.get("group_seconds")
        if not isinstance(utterance, Mapping):
            continue
        for group, value in utterance.items():
            _extend(per_utterance, str(group), _as_float(value))

    per_utterance_zero: dict[str, list[float]] = {}
    for (_, group), values in utterance_accum.items():
        _extend(per_utterance_zero, group, sum(values) / len(values))

    tail = _stats(tail_values)
    tail["between_utterance_variance"] = _variance_of_means(tail_values)
    return {
        "tail_silence_seconds": tail,
        "post_punctuation": _group_stats(grouped, nonpositive, no_overlap, per_utterance),
        "post_punctuation_all": _stats(_flatten(grouped)),
        "post_punctuation_zero_filled": _group_stats(
            grouped_zero, nonpositive, no_overlap, per_utterance_zero
        ),
        "post_punctuation_all_zero_filled": _stats(_flatten(grouped_zero)),
        "calibers": {
            "post_punctuation": (
                "overlapping detector silence only; nonpositive aligner gaps excluded"
            ),
            "post_punctuation_zero_filled": (
                "overlapping detector silence plus nonpositive aligner gaps counted "
                "as 0 seconds; positive gaps without detector overlap stay unmatched"
            ),
        },
    }


def _words_from_result(result: Sequence[object]) -> tuple[AlignedWord, ...]:
    return tuple(
        AlignedWord(
            text=str(_aligned_field(item, "text")),
            start=float(_aligned_field(item, "start_time")),
            end=float(_aligned_field(item, "end_time")),
        )
        for item in result
    )


def _aligned_field(item: object, name: str) -> Any:
    if isinstance(item, Mapping):
        return item[name]
    return getattr(item, name)


def _extend(groups: dict[str, list[float]], group: str, value: float) -> None:
    groups.setdefault(group, []).append(value)


def _flatten(groups: Mapping[str, Sequence[float]]) -> list[float]:
    return [value for values in groups.values() for value in values]


def _accumulate_utterance(
    accum: dict[tuple[str, str], list[float]],
    pause: Mapping[str, object],
    group: str,
    value: float,
) -> None:
    sample_id = pause.get("sample_id")
    if sample_id is None:
        return
    accum.setdefault((str(sample_id), group), []).append(value)


def _group_stats(
    grouped: Mapping[str, Sequence[float]],
    nonpositive: Mapping[str, int],
    no_overlap: Mapping[str, int],
    per_utterance: Mapping[str, Sequence[float]],
) -> dict[str, object]:
    groups = set(grouped) | set(nonpositive) | set(no_overlap)
    stats_by_group: dict[str, object] = {}
    for group in sorted(groups):
        stats = _stats(grouped.get(group, ()))
        stats["nonpositive_count"] = nonpositive.get(group, 0)
        stats["no_overlap_count"] = no_overlap.get(group, 0)
        stats["unmatched_count"] = nonpositive.get(group, 0) + no_overlap.get(group, 0)
        stats["between_utterance_variance"] = _variance_of_means(per_utterance.get(group, ()))
        stats_by_group[group] = stats
    return stats_by_group


def _map_tokens_to_words(
    tokens: Sequence[ReferenceToken],
    words: Sequence[AlignedWord],
) -> tuple[int | None, ...]:
    mapping: list[int | None] = [None] * len(tokens)
    probe = 0
    for index, token in enumerate(tokens):
        if not token.core:
            continue
        cursor = probe
        while cursor < len(words) and _core(words[cursor].text) != token.core:
            cursor += 1
        if cursor < len(words):
            mapping[index] = cursor
            probe = cursor + 1
    return tuple(mapping)


def _best_overlap(
    gap_start: float,
    gap_end: float,
    silences: Sequence[Span],
) -> Span | None:
    best: Span | None = None
    best_overlap = 0.0
    for span in silences:
        overlap = min(gap_end, span[1]) - max(gap_start, span[0])
        if overlap > best_overlap:
            best = span
            best_overlap = overlap
    return best


def _core(text: str) -> str:
    value = text
    for mark in _PUNCTUATION_KINDS:
        value = value.replace(mark, " ")
    for mark in _ELLIPSIS_MARKS:
        value = value.replace(mark, " ")
    value = "".join(char for char in value if char not in _IGNORED_EDGE_CHARACTERS)
    return value.strip().lower()


def _frame_db(
    waveform: np.ndarray,
    sample_rate: int,
    config: SilenceConfig,
) -> np.ndarray:
    frame = max(1, int(round(config.frame_ms * sample_rate / 1000.0)))
    hop = max(1, int(round(config.hop_ms * sample_rate / 1000.0)))
    samples = np.asarray(waveform, dtype=np.float64)
    if samples.size == 0:
        return np.empty(0, dtype=np.float64)
    if samples.size < frame:
        samples = np.pad(samples, (0, frame - samples.size))
    windows = np.lib.stride_tricks.sliding_window_view(samples, frame)[::hop]
    rms = np.sqrt(np.mean(np.square(windows), axis=1))
    return 20.0 * np.log10(np.maximum(rms, 1e-10))


def _stats(values: Sequence[float]) -> dict[str, object]:
    data = [float(value) for value in values]
    if not data:
        return {
            "count": 0,
            "mean": None,
            "variance": None,
            "std": None,
            "min": None,
            "max": None,
            "percentiles": {},
        }
    array = np.asarray(data, dtype=np.float64)
    variance = float(array.var())
    return {
        "count": len(data),
        "mean": _round(float(array.mean())),
        "variance": _round(variance),
        "std": _round(math.sqrt(variance)),
        "min": _round(float(array.min())),
        "max": _round(float(array.max())),
        "percentiles": {
            f"p{int(quantile)}": _round(float(np.percentile(array, quantile)))
            for quantile in _PERCENTILES
        },
    }


def _variance_of_means(values: Sequence[float]) -> float | None:
    data = [float(value) for value in values]
    if len(data) < 2:
        return None
    return _round(float(np.var(np.asarray(data, dtype=np.float64))))


def _round(value: float | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return round(number, 6)


def _as_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("expected a numeric value")
    return float(value)


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


__all__ = [
    "DEFAULT_ALIGNER_MODEL",
    "DEFAULT_LANGUAGE_NAMES",
    "AlignedWord",
    "Aligner",
    "PauseRecord",
    "QwenForcedAligner",
    "ReferenceToken",
    "SilenceConfig",
    "Span",
    "attribute_post_punctuation",
    "detect_speech_spans",
    "load_aligner",
    "reference_tokens",
    "silence_spans",
    "summarize",
    "tail_silence_seconds",
    "trailing_punctuation_kind",
]
