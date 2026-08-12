"""Train and validate BiCodec semantic BPE over a Qwen speaker-grid prefix."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal, Protocol

from anydataset.store.reader import read_store_manifest
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample

from zhuyin import _runtime
from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin._runtime_bindings import AUDIO_BPE_OVERRIDES, audio_bpe_entry
from zhuyin.datasets.wmt19 import SpeakerGridTokenizer, qwen_speaker_grid
from zhuyin.datasets.wmt19._qwen_tts_resource import (
    SPEAKER_GRID_DEFAULT_VARIANT,
    load_speaker_grid_manifest,
    speaker_grid_manifest_path,
    speaker_grid_root,
)
from zhuyin.env import context
from zhuyin.tokenizers import _audio_bpe
from zhuyin.tokenizers.audio_bpe import Artifact

if TYPE_CHECKING:
    from anytrain.audio.bpe import CodecBPE, CodecBPETrainerSpec


Command = Literal["status", "train", "evaluate"]
EVAL_FILE = "eval.json"
SOURCE_VERSION = "qwen-speaker-grid-bpe-source-v1"
DEFAULT_MAX_FRAMES = 1_000_000_000


class SampleRows(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> Sample: ...


@dataclass(frozen=True)
class BPEConfig:
    """Source, artifact, and execution contract for one BPE operation."""

    command: Command
    root: Path | None
    split: str
    variant: str
    bpe_root: Path | None
    vocab_size: int
    min_frequency: int
    max_token_length: int | None
    cell_limit: int | None
    max_frames: int | None
    show_progress: bool
    devices: str | tuple[str, ...] | None = None
    report: Path | None = None

    def artifact(self) -> Artifact:
        return Artifact(
            tokenizer="bicodec",
            stream="semantic",
            requested_vocab_size=self.vocab_size,
            min_frequency=self.min_frequency,
            max_token_length=self.max_token_length,
            sample_limit=self.cell_limit,
        )

    def trainer(self) -> CodecBPETrainerSpec:
        from anytrain.audio.bpe import CodecBPETrainerSpec

        return CodecBPETrainerSpec(
            vocab_size=self.vocab_size,
            min_frequency=self.min_frequency,
            max_token_length=self.max_token_length,
            max_frames=self.max_frames,
        )


def main(argv: Sequence[str] | None = None) -> None:
    config = config_from_args(parse_args(argv))
    with context():
        summary = run(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def run(config: BPEConfig) -> dict[str, object]:
    """Run one strict status, train, or evaluate operation."""

    store_root = speaker_grid_root(
        config.root,
        tokenizer=SpeakerGridTokenizer.BICODEC.value,
        variant=config.variant,
    )
    artifact = config.artifact()
    trainer = config.trainer()
    source = source_contract(
        store_root,
        split=config.split,
        cell_limit=config.cell_limit,
    )
    artifact_dir = artifact.path(root=config.bpe_root)
    if config.command == "status":
        return _status(artifact, artifact_dir, source=source, trainer=trainer)

    if config.devices is None:
        raise ValueError(f"{config.command} requires a device selection.")
    runtime = _runtime.resolve(
        audio_bpe_entry(),
        config.devices,
        overrides=AUDIO_BPE_OVERRIDES,
    )
    codec_bpe = runtime.implementations[0]()

    with qwen_speaker_grid(
        root=store_root,
        tokenizer=SpeakerGridTokenizer.BICODEC,
        split=config.split,
    ).load() as grid:
        if not grid.sealed:
            raise ValueError("BiCodec speaker grid must be sealed before BPE training.")
        dataset = grid.cells
        make_corpus = corpus_factory(dataset, cell_limit=config.cell_limit)
        if config.command == "train":
            return _train(
                artifact,
                artifact_dir,
                artifact_root=config.bpe_root,
                make_corpus=make_corpus,
                source=source,
                trainer=trainer,
                show_progress=config.show_progress,
                codec_bpe=codec_bpe,
            )
        if config.command == "evaluate":
            if config.report is None:
                raise ValueError("evaluate requires a report path.")
            bpe = _audio_bpe.load(
                artifact,
                codec_bpe=codec_bpe,
                root=config.bpe_root,
                source=source,
                trainer=trainer,
            )
            evaluation = _evaluation(
                artifact_dir,
                bpe,
                make_corpus,
                show_progress=config.show_progress,
            )
            _write_json(config.report, evaluation)
            return {**evaluation, "report": str(config.report)}
    raise ValueError(f"unsupported BPE command: {config.command!r}.")


def source_contract(
    store_root: Path,
    *,
    split: str,
    cell_limit: int | None,
) -> dict[str, object]:
    """Build the path-independent grid lineage used by the BPE manifest."""

    manifest = read_store_manifest(store_root)
    provenance = manifest.provenance
    missing = [name for name in ("input_id", "provider_id", "output_id") if not provenance.get(name)]
    if missing:
        raise ValueError(
            "BiCodec speaker grid requires complete provenance; missing "
            f"{', '.join(missing)}."
        )
    provider_id = audio_tokenizer_binding("bicodec").provider_id
    if provenance["provider_id"] != provider_id:
        raise ValueError("BiCodec speaker-grid provider identity does not match the pinned binding.")
    if manifest.split != split:
        raise ValueError("BiCodec speaker-grid split does not match the BPE source.")

    speaker_ids, rows = load_speaker_grid_manifest(store_root)
    if any(row.sample_id is None for row in rows):
        raise ValueError(
            "BiCodec BPE requires the speaker-grid manifest with explicit sample_id values."
        )
    expected_cells = len(speaker_ids) * len(rows)
    if manifest.sample_count != expected_cells:
        raise ValueError("speaker-grid manifest cell count does not match the store.")
    selected_cells = expected_cells if cell_limit is None else cell_limit
    if selected_cells < 1 or selected_cells > expected_cells:
        raise ValueError(
            f"cell_limit must be within [1, {expected_cells}], got {selected_cells}."
        )

    path = speaker_grid_manifest_path(store_root)
    payload = path.read_bytes()
    prefix = b"".join(payload.splitlines(keepends=True)[:selected_cells])
    return {
        "version": SOURCE_VERSION,
        "kind": "wmt19-qwen-speaker-grid",
        "split": split,
        "input_id": provenance["input_id"],
        "provider_id": provider_id,
        "output_id": provenance["output_id"],
        "manifest_digest": f"sha256:{hashlib.sha256(payload).hexdigest()}",
        "cell_prefix_digest": f"sha256:{hashlib.sha256(prefix).hexdigest()}",
        "cell_count": expected_cells,
        "selected_cell_count": selected_cells,
    }


def corpus_factory(
    dataset: SampleRows,
    *,
    cell_limit: int | None = None,
) -> Callable[[], Iterable[list[list[int]]]]:
    """Return a replayable semantic-only corpus factory."""

    return partial(corpus, dataset, cell_limit=cell_limit)


def corpus(
    dataset: SampleRows,
    *,
    cell_limit: int | None = None,
) -> Iterable[list[list[int]]]:
    """Yield every selected cell's non-empty BiCodec semantic sequence."""

    indexes = range(len(dataset))
    for index in islice(indexes, cell_limit):
        frames = semantic_frames_for(dataset[index])
        if not frames:
            raise ValueError(f"BiCodec speaker-grid cell {index} has no semantic frames.")
        yield frames


def semantic_frames_for(sample: Sample) -> list[list[int]]:
    """Return one cell's validated semantic frames without global codes."""

    audio = sample.get((Role.DEFAULT, Modality.AUDIO))
    if not isinstance(audio, AudioItem):
        raise TypeError("BiCodec speaker-grid cell must contain default-role audio.")
    try:
        semantic = audio.semantic_global()["semantic"]
    except ValueError as exc:
        view = audio.views.get(AudioView.BICODEC)
        if isinstance(view, Mapping) and "acoustic" in view:
            raise ValueError(
                "AudioView.BICODEC uses the legacy 'acoustic' field; run "
                "python -m scripts.anydataset_store.bicodec_global first."
            ) from exc
        raise
    if semantic.shape[-1] != 1:
        raise ValueError("BiCodec semantic stream must have one codebook.")
    vocab_size = _semantic_vocab_size()
    if bool((semantic >= vocab_size).any()):
        raise ValueError(
            f"BiCodec semantic ids must be smaller than {vocab_size}."
        )
    return [[int(value)] for value in semantic[:, 0].detach().cpu().tolist()]


def _train(
    artifact: Artifact,
    artifact_dir: Path,
    *,
    artifact_root: Path | None,
    make_corpus: Callable[[], Iterable[list[list[int]]]],
    source: Mapping[str, object],
    trainer: CodecBPETrainerSpec,
    show_progress: bool,
    codec_bpe: type[CodecBPE],
) -> dict[str, object]:
    if artifact_dir.exists():
        bpe = _audio_bpe.load(
            artifact,
            codec_bpe=codec_bpe,
            root=artifact_root,
            source=source,
            trainer=trainer,
        )
        evaluation = _read_json(artifact_dir / EVAL_FILE)
        return {
            "artifact_dir": str(artifact_dir),
            "actual_vocab_size": bpe.vocab_size,
            "created": False,
            "eval": evaluation,
        }

    bpe = codec_bpe.train_from_spec(
        make_corpus,
        codebook_sizes=artifact.codebook_sizes,
        trainer=trainer,
        show_progress=show_progress,
    )
    artifact_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=f".{artifact_dir.name}.",
        dir=artifact_dir.parent,
    ) as temporary:
        staged = Path(temporary) / artifact_dir.name
        bpe.save_pretrained(staged)
        artifact.write_manifest(
            staged,
            actual_vocab_size=bpe.vocab_size,
            source=source,
            trainer=trainer,
        )
        evaluation = _evaluation(
            artifact_dir,
            bpe,
            make_corpus,
            show_progress=show_progress,
        )
        _write_json(staged / EVAL_FILE, evaluation["eval"])
        artifact.validate_manifest(staged, source=source, trainer=trainer)
        restored = codec_bpe.from_pretrained(staged)
        if restored.codebook_sizes != artifact.codebook_sizes:
            raise ValueError("staged audio BPE codebook sizes do not match.")
        if restored.vocab_size != bpe.vocab_size:
            raise ValueError("staged audio BPE vocabulary does not match.")
        staged.rename(artifact_dir)
    return {**evaluation, "created": True}


def _status(
    artifact: Artifact,
    artifact_dir: Path,
    *,
    source: Mapping[str, object],
    trainer: CodecBPETrainerSpec,
) -> dict[str, object]:
    if not artifact_dir.exists():
        return {"artifact_dir": str(artifact_dir), "exists": False}
    manifest = artifact.validate_manifest(
        artifact_dir,
        source=source,
        trainer=trainer,
    )
    return {
        "artifact_dir": str(artifact_dir),
        "exists": True,
        "actual_vocab_size": manifest["artifact"]["actual_vocab_size"],
        "source_id": manifest["source"]["identity"],
        "trainer_id": manifest["trainer"]["identity"],
    }


def _evaluation(
    artifact_dir: Path,
    bpe: CodecBPE,
    make_corpus: Callable[[], Iterable[list[list[int]]]],
    *,
    show_progress: bool,
) -> dict[str, object]:
    value = bpe.evaluate(make_corpus(), show_progress=show_progress)
    evaluation = _json_value(value)
    return {
        "actual_vocab_size": bpe.vocab_size,
        "artifact_dir": str(artifact_dir),
        "eval": evaluation,
    }


def _semantic_vocab_size() -> int:
    binding = audio_tokenizer_binding("bicodec")
    for stream in binding.spec.streams:
        if stream.name == "semantic":
            return stream.vocab_size
    raise RuntimeError("pinned BiCodec binding has no semantic stream.")


def _json_value(value: object) -> object:
    return json.loads(json.dumps(value, allow_nan=False, ensure_ascii=True, sort_keys=True))


def _read_json(path: Path) -> object:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"
    with TemporaryDirectory(prefix=f".{path.name}.", dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        staged.write_text(payload, encoding="utf-8")
        os.replace(staged, path)


def config_from_args(args: argparse.Namespace) -> BPEConfig:
    return BPEConfig(
        command=args.command,
        root=args.root,
        split=args.split,
        variant=args.variant,
        bpe_root=args.bpe_root,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        max_token_length=args.max_token_length,
        cell_limit=args.cell_limit,
        max_frames=args.max_frames,
        show_progress=args.show_progress,
        devices=getattr(args, "devices", None),
        report=getattr(args, "report", None),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("status", "train", "evaluate"):
        subparser = subparsers.add_parser(command)
        _common_arguments(subparser)
        if command != "status":
            subparser.add_argument("--devices", default="auto")
        if command == "evaluate":
            subparser.add_argument("--report", type=Path, required=True)
    return parser.parse_args(argv)


def _common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--variant", default=SPEAKER_GRID_DEFAULT_VARIANT)
    parser.add_argument("--bpe-root", type=Path)
    parser.add_argument("--vocab-size", type=_positive_int, default=100_000)
    parser.add_argument("--min-frequency", type=_non_negative_int, default=0)
    parser.add_argument("--max-token-length", type=_positive_int)
    parser.add_argument("--cell-limit", type=_positive_int)
    parser.add_argument("--max-frames", type=_positive_int, default=DEFAULT_MAX_FRAMES)
    parser.add_argument(
        "--show-progress",
        action=argparse.BooleanOptionalAction,
        default=True,
    )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive.")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative.")
    return parsed


if __name__ == "__main__":
    main()
