"""Diagnose tail and post-punctuation silence-length spread on Emilia.

Emilia rows expose only waveform, text, duration, and speaker. The dataset-neutral
measurement core lives in :mod:`zhuyin.analysis.pause`; this adapter samples an
Emilia view, reads waveform/text pairs through the workspace entrance, and
publishes one aggregate JSON report plus instance-level JSONL sidecars.

It is a diagnostic, not a materialized store. ``--resummarize`` recomputes the
summary and both pause calibers from existing sidecars without loading a model.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from anydataset import Lang
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Modality,
    Role,
    Sample,
    TextItem,
)

from scripts._argparse import non_negative_float, non_negative_int, positive_float, positive_int
from scripts._io import write_json, write_jsonl
from zhuyin.analysis.pause import (
    DEFAULT_ALIGNER_MODEL,
    DEFAULT_LANGUAGE_NAMES,
    AlignedWord,
    Aligner,
    QwenForcedAligner,
    ReferenceToken,
    SilenceConfig,
    Span,
    attribute_post_punctuation,
    detect_speech_spans,
    load_aligner,
    reference_tokens,
    silence_spans,
    summarize,
    tail_silence_seconds,
)
from zhuyin.datasets.emilia import Emilia


@dataclass(frozen=True)
class AnalysisConfig:
    """One executable diagnostic run."""

    language: str
    subset: str
    split: str
    revision: str | None
    asr_agree: bool
    samples: int
    seed: int
    device: str
    aligner_model: str
    align_batch_size: int
    report: Path | None
    log_every: int
    silence: SilenceConfig = field(default_factory=SilenceConfig)


@dataclass(frozen=True)
class _PreparedSample:
    sample_id: str
    speaker_id: str | None
    waveform: np.ndarray
    sample_rate: int
    text: str
    duration: float
    speech: tuple[Span, ...]
    silences: tuple[Span, ...]
    tail: float
    tokens: tuple[ReferenceToken, ...]


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.resummarize is not None:
        report = resummarize(args.resummarize)
        output = args.report or args.resummarize.with_name(
            f"{args.resummarize.stem}.resummarized.json"
        )
        write_json(output, report)
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    config = config_from_args(args)
    report = run(config)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", default="en", choices=tuple(DEFAULT_LANGUAGE_NAMES))
    parser.add_argument("--subset", default="emilia")
    parser.add_argument("--split", default="train")
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--asr-agree",
        action="store_true",
        help="Restrict the source to the Qwen3-ASR accept set.",
    )
    parser.add_argument("--samples", type=positive_int, default=2_000)
    parser.add_argument("--seed", type=non_negative_int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--aligner-model", default=DEFAULT_ALIGNER_MODEL)
    parser.add_argument(
        "--align-batch-size",
        type=positive_int,
        default=8,
        help="Samples per forced-aligner call.",
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--resummarize",
        type=Path,
        help="Recompute summary and both pause calibers from an existing report's sidecars.",
    )
    parser.add_argument("--log-every", type=positive_int, default=100)
    parser.add_argument("--frame-ms", type=positive_float, default=20.0)
    parser.add_argument("--hop-ms", type=positive_float, default=10.0)
    parser.add_argument("--speech-db", type=float, default=-35.0)
    parser.add_argument("--silence-db", type=float, default=-45.0)
    parser.add_argument("--min-speech-ms", type=non_negative_float, default=50.0)
    parser.add_argument("--min-silence-ms", type=positive_float, default=100.0)
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> AnalysisConfig:
    return AnalysisConfig(
        language=args.language,
        subset=args.subset,
        split=args.split,
        revision=args.revision,
        asr_agree=args.asr_agree,
        samples=args.samples,
        seed=args.seed,
        device=args.device,
        aligner_model=args.aligner_model,
        align_batch_size=args.align_batch_size,
        report=args.report,
        log_every=args.log_every,
        silence=SilenceConfig(
            frame_ms=args.frame_ms,
            hop_ms=args.hop_ms,
            speech_db=args.speech_db,
            silence_db=args.silence_db,
            min_speech_ms=args.min_speech_ms,
            min_silence_ms=args.min_silence_ms,
        ),
    )


def run(config: AnalysisConfig) -> dict[str, object]:
    """Sample one Emilia view, align it, and publish the aggregate report."""

    started = time.monotonic()
    resource = Emilia(
        split=config.split,
        language=Lang(config.language),
        subset=config.subset,
        revision=config.revision,
    )
    if config.asr_agree:
        resource = resource.asr_agree()
    aligner = _load_aligner(config)
    dataset = resource.load()
    try:
        total = len(dataset)
        indices = _sample_indices(total, config.samples, config.seed)
        sample_records: list[dict[str, object]] = []
        pause_records: list[dict[str, object]] = []
        batch = max(1, config.align_batch_size)
        analyzed = 0
        logged = 0
        for start in range(0, len(indices), batch):
            chunk = indices[start : start + batch]
            _analyze_chunk(dataset, chunk, aligner, config, sample_records, pause_records)
            analyzed += len(chunk)
            if config.log_every and analyzed - logged >= config.log_every:
                logged = analyzed
                print(f"analyzed {analyzed}/{len(indices)}", file=sys.stderr)
        if config.log_every and analyzed != logged:
            print(f"analyzed {analyzed}/{len(indices)}", file=sys.stderr)
    finally:
        close = getattr(dataset, "close", None)
        if callable(close):
            close()

    summary = summarize(sample_records, pause_records)
    report: dict[str, object] = {
        "schema": "emilia-pause-silence-analysis-v1",
        "dataset": {
            "name": "emilia",
            "language": config.language,
            "subset": config.subset,
            "split": config.split,
            "revision": config.revision,
            "asr_agree": config.asr_agree,
        },
        "detector": config.silence.payload(),
        "aligner": {
            "model": aligner.model_id,
            "language_name": aligner.language_name,
            "device": aligner.device,
        },
        "sampling": {
            "universe_samples": total,
            "requested_samples": config.samples,
            "analyzed_samples": len(sample_records),
            "seed": config.seed,
        },
        "coverage": _coverage(sample_records),
        "definitions": _definitions(),
        "summary": summary,
        "elapsed_seconds": _round(time.monotonic() - started),
    }
    if config.report is not None:
        write_json(config.report, report)
        write_jsonl(_sidecar(config.report, "samples"), sample_records)
        write_jsonl(_sidecar(config.report, "pauses"), pause_records)
    return report


def analyze_sample(
    sample_id: str,
    sample: Sample,
    aligner: Aligner,
    silence: SilenceConfig,
) -> tuple[dict[str, object], tuple[dict[str, object], ...]]:
    """Measure the tail silence and attribute every post-punctuation pause."""

    prepared = _prepare_sample(sample_id, sample, silence)
    words: tuple[AlignedWord, ...] = ()
    alignment_error: str | None = None
    if prepared.speech and prepared.tokens:
        try:
            words = aligner.align(prepared.waveform, prepared.sample_rate, prepared.text)
        except Exception as error:  # noqa: BLE001 - recorded, not swallowed
            alignment_error = f"{type(error).__name__}: {error}"
    return _finalize_sample(prepared, words, alignment_error)


def _analyze_chunk(
    dataset: Any,
    indices: Sequence[int],
    aligner: Aligner,
    config: AnalysisConfig,
    sample_records: list[dict[str, object]],
    pause_records: list[dict[str, object]],
) -> None:
    prepared = [
        _prepare_sample(dataset.sample_id(index), dataset[index], config.silence)
        for index in indices
    ]
    alignable = [index for index, item in enumerate(prepared) if item.speech and item.tokens]
    words: list[tuple[AlignedWord, ...]] = [() for _ in prepared]
    errors: list[str | None] = [None for _ in prepared]
    if alignable:
        items = [
            (prepared[index].waveform, prepared[index].sample_rate, prepared[index].text)
            for index in alignable
        ]
        try:
            results = aligner.align_batch(items)
            if len(results) != len(items):
                raise RuntimeError(
                    f"Forced aligner batch returned {len(results)} results for {len(items)}."
                )
        except Exception as error:  # noqa: BLE001 - recorded, not swallowed
            message = f"{type(error).__name__}: {error}"
            for index in alignable:
                errors[index] = message
        else:
            for index, result in zip(alignable, results, strict=True):
                words[index] = result
    for index, item in enumerate(prepared):
        record, pauses = _finalize_sample(item, words[index], errors[index])
        sample_records.append(record)
        pause_records.extend(pauses)


def _prepare_sample(
    sample_id: str,
    sample: Sample,
    silence: SilenceConfig,
) -> _PreparedSample:
    waveform, sample_rate, text, speaker_id = _audio_and_text(sample)
    duration = waveform.shape[0] / float(sample_rate)
    speech = detect_speech_spans(waveform, sample_rate, silence)
    return _PreparedSample(
        sample_id=sample_id,
        speaker_id=speaker_id,
        waveform=waveform,
        sample_rate=sample_rate,
        text=text,
        duration=duration,
        speech=speech,
        silences=silence_spans(speech, duration),
        tail=tail_silence_seconds(speech, duration),
        tokens=reference_tokens(text),
    )


def _finalize_sample(
    prepared: _PreparedSample,
    words: Sequence[AlignedWord],
    alignment_error: str | None,
) -> tuple[dict[str, object], tuple[dict[str, object], ...]]:
    pauses = (
        attribute_post_punctuation(prepared.tokens, words, prepared.silences, prepared.duration)
        if words
        else ()
    )
    tail_aligner = None if not words else max(0.0, prepared.duration - words[-1].end)
    grouped: dict[str, list[float]] = {}
    for pause in pauses:
        if pause.silence_seconds is not None:
            grouped.setdefault(pause.group, []).append(pause.silence_seconds)
    group_seconds = {group: _round(sum(values) / len(values)) for group, values in grouped.items()}
    nonpositive = sum(1 for pause in pauses if pause.nonpositive)
    no_overlap = sum(1 for pause in pauses if not pause.matched and not pause.nonpositive)
    record: dict[str, object] = {
        "sample_id": prepared.sample_id,
        "speaker_id": prepared.speaker_id,
        "duration_seconds": _round(prepared.duration),
        "text": prepared.text,
        "tail_silence_seconds": _round(prepared.tail),
        "tail_aligner_seconds": _round(tail_aligner),
        "voiced_span_count": len(prepared.speech),
        "no_speech": not prepared.speech,
        "empty_text": not prepared.tokens,
        "alignment_word_count": len(words),
        "alignment_error": alignment_error,
        "pause_count": len(pauses),
        "unmatched_pause_count": nonpositive + no_overlap,
        "nonpositive_pause_count": nonpositive,
        "no_overlap_pause_count": no_overlap,
        "group_seconds": group_seconds,
    }
    pause_payloads = tuple(
        {
            **pause.payload(),
            "sample_id": prepared.sample_id,
            "speaker_id": prepared.speaker_id,
        }
        for pause in pauses
    )
    return record, pause_payloads


def _audio_and_text(sample: Sample) -> tuple[np.ndarray, int, str, str | None]:
    audio = sample.get((Role.DEFAULT, Modality.AUDIO))
    text = sample.get((Role.DEFAULT, Modality.TEXT))
    if not isinstance(audio, AudioItem):
        raise TypeError("Emilia pause analysis requires a default AudioItem.")
    if not isinstance(text, TextItem):
        raise TypeError("Emilia pause analysis requires a default TextItem.")
    waveform, sample_rate = audio.views[AudioView.WAVEFORM]
    array = np.asarray(waveform, dtype=np.float32)
    if array.ndim == 2:
        array = array.mean(axis=0)
    if array.ndim != 1:
        raise ValueError("Emilia pause analysis waveform must be mono or channel-first.")
    value = text.text()
    if not isinstance(value, str):
        raise TypeError("Emilia pause analysis text must be a string.")
    speaker = audio.meta.get(AudioMeta.SPEAKER_ID)
    return array, int(sample_rate), value, (None if speaker is None else str(speaker))


def resummarize(report_path: str | Path) -> dict[str, object]:
    """Recompute coverage and both pause calibers from existing sidecars."""

    path = Path(report_path)
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise TypeError("report must be a JSON object.")
    samples = _read_jsonl(_sidecar(path, "samples"))
    pauses = _read_jsonl(_sidecar(path, "pauses"))
    report["coverage"] = _coverage(samples)
    report["summary"] = summarize(samples, pauses)
    report["resummarized_from"] = str(path)
    return report


def _read_jsonl(path: Path) -> tuple[dict[str, object], ...]:
    records: list[dict[str, object]] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            if not isinstance(value, dict):
                raise TypeError(f"{path} contains a non-object JSONL record.")
            records.append(value)
    return tuple(records)


def _coverage(sample_records: Sequence[Mapping[str, object]]) -> dict[str, int]:
    return {
        "no_speech_samples": sum(1 for record in sample_records if record.get("no_speech")),
        "empty_text_samples": sum(1 for record in sample_records if record.get("empty_text")),
        "alignment_error_samples": sum(
            1 for record in sample_records if record.get("alignment_error") is not None
        ),
        "aligned_samples": sum(
            1 for record in sample_records if _as_int(record.get("alignment_word_count", 0)) > 0
        ),
        "samples_with_pauses": sum(
            1 for record in sample_records if _as_int(record.get("pause_count", 0)) > 0
        ),
    }


def _definitions() -> dict[str, str]:
    return {
        "tail_silence_seconds": (
            "duration minus the last voiced frame end from the energy/RMS detector"
        ),
        "post_punctuation_silence_seconds": (
            "length of the detector silence span overlapping the aligned gap after "
            "a punctuation-bearing token; unmatched marks are counted, not dropped"
        ),
        "aligner_gap_seconds": (
            "next aligned word start (or utterance end) minus the punctuation word's aligned end"
        ),
        "group_key": "punctuation|<internal|final>",
        "calibers": (
            "post_punctuation = detector silence only; post_punctuation_zero_filled "
            "also counts nonpositive aligner gaps as 0-second pauses"
        ),
        "unmatched_count": (
            "nonpositive_count (aligner gap <= 0) plus no_overlap_count (positive gap "
            "with no overlapping detector silence); neither is dropped"
        ),
        "variance": (
            "population variance over pause instances; between_utterance_variance is "
            "the population variance of per-utterance means"
        ),
    }


def _load_aligner(config: AnalysisConfig) -> QwenForcedAligner:
    return load_aligner(
        config.aligner_model,
        device=config.device,
        language=config.language,
    )


def _sample_indices(total: int, samples: int, seed: int) -> tuple[int, ...]:
    if samples >= total:
        return tuple(range(total))
    rng = np.random.default_rng(seed)
    return tuple(sorted(int(index) for index in rng.choice(total, size=samples, replace=False)))


def _as_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("expected an integer value")
    return int(value)


def _round(value: float | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return round(number, 6)


def _sidecar(report: Path, name: str) -> Path:
    return report.with_name(f"{report.stem}.{name}.jsonl")


if __name__ == "__main__":
    raise SystemExit(main())
