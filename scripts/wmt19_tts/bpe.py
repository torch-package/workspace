"""Train a codec BPE tokenizer from prepared WMT19 TTS codec views.

LongCat and Stable Codec both read their materialized code views, then train
`anytrain.tokenizer.CodecBPE` and save the artifact under the static workspace
BPE cache.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from anydataset.dataset import MapStyleABC
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample

from zhuyin.datasets.wmt19 import _wmt19_tts_store as moss_tts
from zhuyin.env import context
from zhuyin.tokenizers._codec_bpe_artifact import (
    DEFAULT_CODEBOOK_SIZES,
    DEFAULT_CODEC_NAME,
    DEFAULT_MAX_TOKEN_LENGTH,
    DEFAULT_MIN_FREQUENCY,
    DEFAULT_VOCAB_SIZE,
    artifact_path,
)
from zhuyin.tokenizers.codec_bpe import codec_bpe_path

if TYPE_CHECKING:
    from anytrain.tokenizer import CodecBPE

STATE_FILE = "codec_bpe.json"
META_FILE = "meta.json"
EVAL_FILE = "eval.json"
Codec = moss_tts.Codec
DEFAULT_STABLE_QUANTIZER = moss_tts.DEFAULT_STABLE_QUANTIZER
CANONICAL_CODEC_NAMES = ("longcat", "stable_codec")
LEGACY_CODEC_ALIASES = {"stable": "stable_codec"}


@dataclass(frozen=True)
class BPEConfig:
    root: Path | None
    split: str
    bpe_root: Path | None
    codec_name: str
    vocab_size: int
    min_frequency: int
    max_token_length: int | None
    codebook_sizes: tuple[int, ...] | None
    sample_limit: int | None
    overwrite: bool
    show_progress: bool


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command line tokenizer preparation entry."""

    args = parse_args(argv)
    config = config_from_args(args)
    with context():
        summary = run(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def run(config: BPEConfig) -> dict[str, object]:
    """Train or reuse the configured WMT19 TTS codec BPE artifact."""

    raw_dataset, dataset, codebook_sizes, make_corpus = training_input(config)
    artifact = artifact_path(
        codec_name=config.codec_name,
        vocab_size=config.vocab_size,
        min_frequency=config.min_frequency,
        max_token_length=config.max_token_length,
        codebook_sizes=codebook_sizes,
        sample_limit=config.sample_limit,
    )
    artifact_dir = codec_bpe_path(root=config.bpe_root, artifact=artifact)
    if artifact_dir.exists() and not config.overwrite and not (artifact_dir / STATE_FILE).exists():
        raise FileExistsError(f"BPE artifact directory exists without {STATE_FILE}: {artifact_dir}")
    if artifact_dir.exists() and config.overwrite:
        shutil.rmtree(artifact_dir)

    from anytrain.tokenizer import CodecBPE

    if (artifact_dir / STATE_FILE).exists():
        bpe = CodecBPE.from_pretrained(artifact_dir)
    else:
        bpe = CodecBPE.train(
            make_corpus,
            codebook_sizes=codebook_sizes,
            vocab_size=config.vocab_size,
            min_frequency=config.min_frequency,
            max_token_length=config.max_token_length,
            show_progress=config.show_progress,
        )
        artifact_dir.mkdir(parents=True, exist_ok=False)
        bpe.save_pretrained(artifact_dir)
        write_meta(artifact_dir, config, cast(Any, raw_dataset).spec.to_dict(), codebook_sizes)
    return summarize(artifact_dir, bpe, make_corpus)


def training_input(
    config: BPEConfig,
) -> tuple[
    MapStyleABC,
    Sequence[Sample],
    tuple[int, ...],
    Callable[[], Iterable[list[list[int]]]],
]:
    """Resolve the dataset, codebook contract, and replayable BPE corpus."""

    if config.codec_name == "longcat":
        raw_dataset = moss_tts.codec(
            Codec.LONGCAT,
            root=config.root,
            split=config.split,
        ).load()
        dataset = cast(Sequence[Sample], raw_dataset)
        codebook_sizes = tuple(config.codebook_sizes or DEFAULT_CODEBOOK_SIZES)
        return (
            raw_dataset,
            dataset,
            codebook_sizes,
            corpus_factory(dataset, sample_limit=config.sample_limit),
        )

    if config.codec_name == "stable_codec":
        actual_sizes = DEFAULT_STABLE_QUANTIZER.codebook_sizes
        requested_sizes = config.codebook_sizes
        if requested_sizes is not None and requested_sizes != actual_sizes:
            raise ValueError(
                "Stable Codec codebook sizes are fixed by the selected store: "
                f"requested {requested_sizes}, expected {actual_sizes}."
            )
        raw_dataset = moss_tts.stable(root=config.root, split=config.split).load()
        dataset = cast(Sequence[Sample], raw_dataset)
        return (
            raw_dataset,
            dataset,
            actual_sizes,
            stable_corpus_factory(
                dataset,
                sample_limit=config.sample_limit,
            ),
        )

    raise ValueError(
        f"Unsupported BPE codec {config.codec_name!r}; expected 'longcat' or 'stable_codec'."
    )


def canonical_codec_name(codec_name: str) -> str:
    """Normalize a legacy codec alias to the canonical BPE codec name."""

    if codec_name in CANONICAL_CODEC_NAMES:
        return codec_name
    alias = LEGACY_CODEC_ALIASES.get(codec_name)
    if alias is not None:
        return alias
    raise ValueError(
        f"Unsupported BPE codec {codec_name!r}; "
        "expected 'longcat' or 'stable_codec'."
    )


def _codec_arg(value: str) -> str:
    try:
        return canonical_codec_name(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def corpus_factory(
    dataset: Sequence[Sample],
    *,
    sample_limit: int | None = None,
) -> Callable[[], Iterable[list[list[int]]]]:
    """Return a replayable corpus factory for multi-pass BPE training."""

    return partial(corpus, dataset, sample_limit=sample_limit)


def stable_corpus_factory(
    dataset: Sequence[Sample],
    *,
    sample_limit: int | None = None,
) -> Callable[[], Iterable[list[list[int]]]]:
    """Return a replayable corpus over stored Stable Codec frames."""

    return partial(stable_corpus, dataset, sample_limit=sample_limit)


def corpus(
    dataset: Sequence[Sample],
    *,
    sample_limit: int | None = None,
) -> Iterable[list[list[int]]]:
    """Yield source and target semantic ids as single-codebook BPE frames."""

    for sample in islice((dataset[index] for index in range(len(dataset))), sample_limit):
        for role in (Role.SOURCE, Role.TARGET):
            frames = frames_for(sample, role)
            if frames:
                yield frames


def stable_corpus(
    dataset: Sequence[Sample],
    *,
    sample_limit: int | None = None,
) -> Iterable[list[list[int]]]:
    """Yield source and target frames from a materialized Stable Codec view."""

    for sample in islice((dataset[index] for index in range(len(dataset))), sample_limit):
        for role in (Role.SOURCE, Role.TARGET):
            frames = stable_frames_for(sample, role)
            if frames:
                yield frames


def frames_for(sample: Sample, role: Role) -> list[list[int]]:
    """Return LongCat semantic ids for one role as BPE frames."""

    audio = cast(AudioItem, sample[role, Modality.AUDIO])
    view = audio.views[AudioView.LONGCAT]
    values = view[:, 0].reshape(-1).detach().cpu().tolist()
    return [[int(value)] for value in values]


def stable_frames_for(sample: Sample, role: Role) -> list[list[int]]:
    """Return complete frames from one stored Stable Codec item."""

    audio = cast(AudioItem, sample[role, Modality.AUDIO])
    codes = audio.views.get(AudioView.STABLE)
    if not isinstance(codes, torch.Tensor):
        raise TypeError("AudioView.STABLE must be a Tensor.")
    if codes.ndim != 2:
        raise ValueError("AudioView.STABLE must have shape [frame, codebook].")
    if codes.shape[-1] != len(DEFAULT_STABLE_QUANTIZER.codebook_sizes):
        raise ValueError("AudioView.STABLE has an unexpected number of codebooks.")
    if codes.dtype == torch.bool or codes.is_floating_point() or codes.is_complex():
        raise TypeError("AudioView.STABLE must contain integer ids.")
    return [[int(value) for value in frame] for frame in codes.detach().cpu().tolist()]


def write_meta(
    artifact_dir: Path,
    config: BPEConfig,
    dataset_meta: dict[str, object],
    codebook_sizes: tuple[int, ...],
) -> None:
    """Write the tokenizer artifact metadata."""

    meta: dict[str, object] = {
        "codec_name": config.codec_name,
        "vocab_size": config.vocab_size,
        "min_frequency": config.min_frequency,
        "max_token_length": config.max_token_length,
        "codebook_sizes": list(codebook_sizes),
        "datasets": [dataset_meta],
    }
    if config.sample_limit is not None:
        meta["sample_limit"] = config.sample_limit
    (artifact_dir / META_FILE).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def config_from_args(args: argparse.Namespace) -> BPEConfig:
    """Build the stable runtime configuration from parsed CLI options."""

    return BPEConfig(
        root=args.root,
        split=args.split,
        bpe_root=args.bpe_root,
        codec_name=canonical_codec_name(args.codec_name),
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        max_token_length=args.max_token_length,
        codebook_sizes=None if args.codebook_sizes is None else tuple(args.codebook_sizes),
        sample_limit=args.sample_limit,
        overwrite=args.overwrite,
        show_progress=args.show_progress,
    )


def summarize(
    artifact_dir: Path,
    bpe: CodecBPE,
    make_corpus: Callable[[], Iterable[list[list[int]]]],
) -> dict[str, object]:
    """Evaluate a BPE artifact and return the command output payload."""

    payload = _json_payload(
        {
            "actual_vocab_size": bpe.vocab_size,
            "artifact_dir": str(artifact_dir),
            "eval": bpe.evaluate(make_corpus()),
        }
    )
    (artifact_dir / EVAL_FILE).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


def _json_payload(payload: dict[str, object]) -> dict[str, object]:
    return cast(
        dict[str, object],
        json.loads(json.dumps(payload, ensure_ascii=False, sort_keys=True)),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""

    parser = argparse.ArgumentParser(description="Train codec BPE for WMT19 TTS.")
    parser.add_argument(
        "codec",
        nargs="?",
        type=_codec_arg,
        metavar="{longcat,stable_codec}",
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--bpe-root", type=Path)
    parser.add_argument(
        "--codec-name",
        type=_codec_arg,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--min-frequency", type=int, default=DEFAULT_MIN_FREQUENCY)
    parser.add_argument("--max-token-length", type=int, default=DEFAULT_MAX_TOKEN_LENGTH)
    parser.add_argument(
        "--codebook-sizes",
        type=int,
        nargs="+",
        default=None,
    )
    parser.add_argument("--sample-limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--show-progress", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    positional = args.codec
    option = args.codec_name
    if positional is not None and option is not None and positional != option:
        parser.error(
            "codec and --codec-name must select the same canonical codec "
            "(longcat or stable_codec)"
        )
    args.codec_name = option or positional or DEFAULT_CODEC_NAME
    args.codec = args.codec_name
    return args


if __name__ == "__main__":
    main()
