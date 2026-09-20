"""Train Emilia LongCat 16k semantic BPE fracs and report convergence.

``--corpus-dir`` must point at a directory produced by the caller:
``manifest.json`` plus one ``frac_NN.json`` per nested frac, and optionally
``tests.json`` / ``heldout.json`` for the convergence report. Trains one
``CodecBPE`` per frac under ``$STATIC_HOME/bpe/longcat/vocab_16k_..._samples_<frac>``.
The corpus source is Emilia LongCat semantic frames only; there is no MOSS mix.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal, Protocol

from scripts._argparse import positive_int
from scripts._io import write_json
from zhuyin.env import context
from zhuyin.tokenizers.audio_bpe import Artifact

if TYPE_CHECKING:
    from anydataset.types import Sample
    from anytrain.audio.bpe import CodecBPE, CodecBPETrainerSpec

Command = Literal["train", "report", "status"]
DEFAULT_VOCAB_SIZE = 16_000
DEFAULT_MIN_FREQUENCY = 0
EVAL_FILE = "eval.json"
SOURCE_VERSION = "emilia-longcat-bpe-train-v1"


@dataclass(frozen=True)
class TrainConfig:
    command: Command
    corpus_dir: Path
    frac: int | None
    bpe_root: Path | None
    longcat_root: Path | None
    vocab_size: int
    min_frequency: int
    max_token_length: int | None
    max_frames: int | None
    show_progress: bool
    report: Path | None
    heldout_eval_limit: int


def main(argv: Sequence[str] | None = None) -> int:
    config = config_from_args(parse_args(argv))
    started = time.monotonic()
    with context():
        if config.command == "train":
            if config.frac is None:
                raise ValueError("train requires --frac.")
            summary = train_frac(config, frac=config.frac)
        elif config.command == "report":
            summary = report_convergence(config)
        else:
            summary = status_artifacts(config)
    summary["elapsed_s"] = round(time.monotonic() - started, 3)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    if config.report is not None and config.command == "report":
        write_json(config.report, summary)
    return 0


def train_frac(config: TrainConfig, *, frac: int) -> dict[str, Any]:
    from scripts._audio_tokenizers import audio_bpe

    corpus = _load_frac(config.corpus_dir, frac)
    manifest = _load_json(config.corpus_dir / "manifest.json")
    artifact = _artifact(config, frac=frac)
    artifact_dir = _artifact_dir(artifact, bpe_root=config.bpe_root, frac=frac)
    trainer = _trainer(config)
    source = _source_contract(manifest, corpus, frac=frac)
    codec = audio_bpe()

    if artifact_dir.exists():
        bpe = _load_trained(artifact, artifact_dir, config.bpe_root, source, trainer, codec)
        evaluation = _read_json(artifact_dir / EVAL_FILE)
        return {
            "artifact_dir": str(artifact_dir),
            "frac": frac,
            "created": False,
            "actual_vocab_size": bpe.vocab_size,
            "eval": evaluation,
        }

    make_corpus = _corpus_factory(
        corpus,
        split=str(manifest["split"]),
        longcat_root=config.longcat_root,
        show_progress=config.show_progress,
    )
    bpe = codec.train_from_spec(
        make_corpus,
        codebook_sizes=artifact.codebook_sizes,
        trainer=trainer,
        show_progress=config.show_progress,
    )
    artifact_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{artifact_dir.name}.", dir=artifact_dir.parent) as tmp:
        staged = Path(tmp) / artifact_dir.name
        bpe.save_pretrained(staged)
        artifact.write_manifest(
            staged,
            actual_vocab_size=bpe.vocab_size,
            source=source,
            trainer=trainer,
        )
        evaluation = _json_value(bpe.evaluate(make_corpus(), show_progress=config.show_progress))
        write_json(staged / EVAL_FILE, evaluation)
        artifact.validate_manifest(staged, source=source, trainer=trainer)
        restored = codec.from_pretrained(staged)
        if restored.vocab_size != bpe.vocab_size:
            raise ValueError("staged BPE vocab_size mismatch.")
        staged.rename(artifact_dir)
    return {
        "artifact_dir": str(artifact_dir),
        "frac": frac,
        "created": True,
        "actual_vocab_size": bpe.vocab_size,
        "eval": evaluation,
        "source_identity": source["identity"],
    }


def report_convergence(config: TrainConfig) -> dict[str, Any]:
    from scripts._audio_tokenizers import audio_bpe

    manifest = _load_json(config.corpus_dir / "manifest.json")
    fracs = [int(value) for value in manifest["fracs"]]
    codec = audio_bpe()
    loaded: dict[int, tuple[Path, CodecBPE]] = {}
    for frac in fracs:
        artifact = _artifact(config, frac=frac)
        artifact_dir = _artifact_dir(artifact, bpe_root=config.bpe_root, frac=frac)
        if not artifact_dir.is_dir():
            raise FileNotFoundError(artifact_dir)
        corpus = _load_frac(config.corpus_dir, frac)
        source = _source_contract(manifest, corpus, frac=frac)
        trainer = _trainer(config)
        bpe = _load_trained(artifact, artifact_dir, config.bpe_root, source, trainer, codec)
        loaded[frac] = (artifact_dir, bpe)

    overlaps: dict[str, dict[str, Any]] = {}
    for left, right in zip(fracs, fracs[1:], strict=False):
        key = f"{left:02d}_vs_{right:02d}"
        overlaps[key] = _merge_overlap(loaded[left][1], loaded[right][1])

    heldout = _load_json(config.corpus_dir / "heldout.json")
    tests_path = config.corpus_dir / "tests.json"
    if tests_path.is_file():
        tests = _load_json(tests_path)
        heldout_eval = _evaluate_frozen_tests(
            config,
            loaded={frac: bpe for frac, (_, bpe) in loaded.items()},
            tests=tests,
            split=str(manifest["split"]),
        )
    else:
        heldout_eval = _evaluate_heldout_legacy(
            config,
            loaded={frac: bpe for frac, (_, bpe) in loaded.items()},
            heldout=heldout,
            split=str(manifest["split"]),
            seed=int(manifest["seed"]),
        )
    recommendation = _recommend_frac(overlaps, fracs)
    return {
        "corpus_dir": str(config.corpus_dir),
        "fracs": fracs,
        "artifacts": {str(frac): str(path) for frac, (path, _) in loaded.items()},
        "merge_overlap": overlaps,
        "heldout_eval": heldout_eval,
        "recommendation": recommendation,
        "gate": {
            "overlap_threshold": 0.99,
            "converged_pairs": [
                key for key, payload in overlaps.items() if float(payload["overlap"]) >= 0.99
            ],
        },
        "report": None if config.report is None else str(config.report),
    }


def status_artifacts(config: TrainConfig) -> dict[str, Any]:
    manifest = _load_json(config.corpus_dir / "manifest.json")
    fracs = [int(value) for value in manifest["fracs"]]
    rows = []
    for frac in fracs:
        artifact = _artifact(config, frac=frac)
        artifact_dir = _artifact_dir(artifact, bpe_root=config.bpe_root, frac=frac)
        rows.append(
            {
                "frac": frac,
                "artifact_dir": str(artifact_dir),
                "exists": artifact_dir.is_dir(),
                "has_state": (artifact_dir / "codec_bpe.json").is_file(),
            }
        )
    return {"corpus_dir": str(config.corpus_dir), "artifacts": rows}


def _corpus_factory(
    corpus: Mapping[str, Any],
    *,
    split: str,
    longcat_root: Path | None,
    show_progress: bool,
) -> Callable[[], Iterable[list[list[int]]]]:
    def factory() -> Iterable[list[list[int]]]:
        yield from _iter_corpus(
            corpus,
            split=split,
            longcat_root=longcat_root,
            show_progress=show_progress,
        )

    return factory


def _iter_corpus(
    corpus: Mapping[str, Any],
    *,
    split: str,
    longcat_root: Path | None,
    show_progress: bool,
) -> Iterable[list[list[int]]]:
    from anydataset import Lang

    from zhuyin.datasets.emilia import Emilia

    # The sealed MOSS LongCat source is retired; refuse a corpus that still asks
    # for it instead of silently training on Emilia only.
    moss_budget = int(corpus.get("moss_frames_per_language_target") or 0)
    if moss_budget > 0:
        raise RuntimeError(
            "corpus manifests with a MOSS LongCat budget are no longer supported; "
            "produce an Emilia-only corpus (emilia_mix=1.0) before training."
        )
    semantic_vocab = _semantic_vocab_size()
    emilia_indexes = corpus["emilia_indexes"]
    for language in ("en", "zh"):
        entries = emilia_indexes[language]
        view = Emilia(split=split, language=Lang(language), subset="emilia").tokenize(
            "longcat",
            root=longcat_root,
        )
        dataset = view.load()
        try:
            for offset, entry in enumerate(entries):
                index = int(entry["index"])
                frames = _semantic_frames_for(dataset[index], semantic_vocab=semantic_vocab)
                if not frames:
                    raise ValueError(f"empty Emilia LongCat semantic frames at {language}:{index}.")
                if show_progress and offset % 2000 == 0:
                    print(
                        f"emilia corpus {language}: {offset}/{len(entries)}",
                        flush=True,
                    )
                yield frames
        finally:
            close = getattr(dataset, "close", None)
            if callable(close):
                close()


def _semantic_frames_for(sample: Sample, *, semantic_vocab: int) -> list[list[int]]:
    """Return one Emilia LongCat sample's semantic-only frame sequence.

    Inlined from the retired probe workflow so training stands alone; acoustic
    RVQ streams are ignored.
    """

    from anydataset.types import AudioItem, AudioView, Modality, Role

    audio = sample.get((Role.DEFAULT, Modality.AUDIO))
    if not isinstance(audio, AudioItem):
        raise TypeError("Emilia LongCat sample must contain default-role audio.")
    codes = audio.tokenizer_codes(AudioView.LONGCAT, frame_aligned=True)
    if isinstance(codes, Mapping):
        semantic = codes["semantic"]
    else:
        if codes.ndim != 2 or codes.size(1) < 1:
            raise ValueError("LongCat codes must have shape [frame, codebook>=1].")
        semantic = codes[:, :1]
    if semantic.ndim != 2 or semantic.size(1) != 1:
        raise ValueError("LongCat semantic stream must have one codebook.")
    if bool((semantic < 0).any()) or bool((semantic >= semantic_vocab).any()):
        raise ValueError(f"LongCat semantic ids must lie in [0, {semantic_vocab}).")
    return [[int(value)] for value in semantic[:, 0].detach().cpu().tolist()]


class _HasCoreMerges(Protocol):
    _core: Any


def _merge_pairs(bpe: _HasCoreMerges) -> list[tuple[int, int]]:
    core = getattr(bpe, "_core", None)
    raw = getattr(core, "merges", None)
    if raw is None:
        raise TypeError("CodecBPE is missing core merges.")
    return [(int(left), int(right)) for left, right, _token in raw]


def _merge_overlap(left: _HasCoreMerges, right: _HasCoreMerges) -> dict[str, Any]:
    """Overlap of merge pairs over the shared merge prefix length.

    Inlined from the retired ``_longcat_bpe_math`` helper so this entry point
    stands alone.
    """

    left_merges = _merge_pairs(left)
    right_merges = _merge_pairs(right)
    n = min(len(left_merges), len(right_merges))
    if n < 1:
        return {"overlap": 0.0, "compared_merges": 0, "shared": 0}
    left_set = set(left_merges[:n])
    right_set = set(right_merges[:n])
    shared = len(left_set & right_set)
    return {
        "compared_merges": n,
        "shared": shared,
        "overlap": shared / n,
        "left_merges": len(left_merges),
        "right_merges": len(right_merges),
    }


def _recommend_frac(
    overlaps: Mapping[str, Mapping[str, Any]],
    fracs: Sequence[int],
    *,
    threshold: float = 0.99,
) -> dict[str, Any]:
    """Prefer the smaller frac once an adjacent overlap clears ``threshold``."""

    chosen = fracs[-1]
    reason = "default_to_largest_frac"
    for left, right in zip(fracs, fracs[1:], strict=False):
        key = f"{left:02d}_vs_{right:02d}"
        payload = overlaps.get(key)
        if payload is None:
            continue
        if float(payload["overlap"]) >= threshold:
            chosen = left
            reason = f"overlap>={threshold} on {key}"
            break
    return {"frac": chosen, "reason": reason}


def _evaluate_frozen_tests(
    config: TrainConfig,
    *,
    loaded: Mapping[int, CodecBPE],
    tests: Mapping[str, Any],
    split: str,
) -> dict[str, Any]:
    """Evaluate each BPE frac on pinned compress/task sets (no resampling)."""

    from anydataset import Lang

    from zhuyin.datasets.emilia import Emilia

    semantic_vocab = _semantic_vocab_size()
    test_defs = tests.get("tests") or {}
    out: dict[str, Any] = {
        "version": tests.get("version"),
        "seed": tests.get("seed"),
        "sets": {},
    }
    for set_name in ("compress", "task"):
        payload = test_defs.get(set_name)
        if not isinstance(payload, Mapping):
            continue
        emilia_indexes = payload.get("emilia_indexes") or {}
        per_frac: dict[str, Any] = {}
        for frac, bpe in loaded.items():
            language_reports: dict[str, Any] = {}
            for language in ("en", "zh"):
                entries = list(emilia_indexes.get(language) or [])
                if config.heldout_eval_limit > 0:
                    entries = entries[: config.heldout_eval_limit]
                if not entries:
                    language_reports[language] = {"selected": 0, "eval": None}
                    continue
                indexes = [int(entry["index"]) for entry in entries]
                view = Emilia(split=split, language=Lang(language), subset="emilia").tokenize(
                    "longcat",
                    root=config.longcat_root,
                )
                dataset = view.load()
                try:
                    frames_list = [
                        _semantic_frames_for(dataset[index], semantic_vocab=semantic_vocab)
                        for index in indexes
                    ]
                finally:
                    close = getattr(dataset, "close", None)
                    if callable(close):
                        close()
                language_reports[language] = {
                    "selected": len(indexes),
                    "digest": payload.get("digest"),
                    "eval": _json_value(
                        bpe.evaluate(frames_list, show_progress=config.show_progress)
                    ),
                }
            per_frac[str(frac)] = language_reports
        out["sets"][set_name] = {
            "emilia_frames": payload.get("emilia_frames"),
            "heldout_emilia_share": payload.get("heldout_emilia_share"),
            "by_frac": per_frac,
        }
    return out


def _evaluate_heldout_legacy(
    config: TrainConfig,
    *,
    loaded: Mapping[int, CodecBPE],
    heldout: Mapping[str, Any],
    split: str,
    seed: int,
) -> dict[str, Any]:
    from anydataset import Lang

    from zhuyin.datasets.emilia import Emilia

    semantic_vocab = _semantic_vocab_size()
    pool = heldout.get("eval_pool_indexes") or {}
    per_frac: dict[str, Any] = {}
    for frac, bpe in loaded.items():
        language_reports: dict[str, Any] = {}
        for language in ("en", "zh"):
            indexes = list(pool.get(language) or [])
            if not indexes:
                language_reports[language] = {"selected": 0, "eval": None}
                continue
            rng = random.Random(seed + frac + (0 if language == "en" else 1))
            take = min(config.heldout_eval_limit, len(indexes))
            chosen = sorted(rng.sample(indexes, take))
            view = Emilia(split=split, language=Lang(language), subset="emilia").tokenize(
                "longcat",
                root=config.longcat_root,
            )
            dataset = view.load()
            try:
                frames_list = [
                    _semantic_frames_for(dataset[index], semantic_vocab=semantic_vocab)
                    for index in chosen
                ]
            finally:
                close = getattr(dataset, "close", None)
                if callable(close):
                    close()
            evaluation = _json_value(bpe.evaluate(frames_list, show_progress=config.show_progress))
            language_reports[language] = {
                "selected": take,
                "eval": evaluation,
            }
        per_frac[str(frac)] = language_reports
    return {"legacy_random_pool": per_frac}


def _semantic_vocab_size() -> int:
    from scripts._audio_tokenizers import audio_tokenizer_binding

    binding = audio_tokenizer_binding("longcat")
    for stream in binding.spec.streams:
        if stream.name == "semantic":
            return stream.vocab_size
    raise RuntimeError("pinned LongCat binding has no semantic stream.")


def _artifact(config: TrainConfig, *, frac: int) -> Artifact:
    return Artifact(
        tokenizer="longcat",
        stream="semantic",
        requested_vocab_size=config.vocab_size,
        min_frequency=config.min_frequency,
        max_token_length=config.max_token_length,
        sample_limit=frac,
    )


def _artifact_dir(artifact: Artifact, *, bpe_root: Path | None, frac: int) -> Path:
    # Artifact.name includes sample_limit=frac as ``_samples_<frac>``.
    del frac  # path identity comes from Artifact.sample_limit
    return artifact.path(root=bpe_root)


def _trainer(config: TrainConfig) -> CodecBPETrainerSpec:
    from anytrain.audio.bpe import CodecBPETrainerSpec

    return CodecBPETrainerSpec(
        vocab_size=config.vocab_size,
        min_frequency=config.min_frequency,
        max_token_length=config.max_token_length,
        max_frames=config.max_frames,
    )


def _source_contract(
    manifest: Mapping[str, Any],
    corpus: Mapping[str, Any],
    *,
    frac: int,
) -> dict[str, object]:
    """Describe one training source from the manifest the producer wrote.

    The asset kind is read from that manifest, so one entrance can serve a whole
    asset family instead of hardcoding the variant it was written for.
    """

    return {
        "version": SOURCE_VERSION,
        "kind": corpus.get("kind", manifest.get("kind")),
        "corpus_version": manifest.get("version"),
        "seed": manifest.get("seed"),
        "frac": frac,
        "emilia_mix": corpus.get("emilia_mix"),
        "emilia_digest": corpus.get("digest"),
        "heldout_tars": manifest.get("heldout_tars"),
        "eligible": manifest.get("eligible"),
    }


def _load_trained(
    artifact: Artifact,
    artifact_dir: Path,
    bpe_root: Path | None,
    source: Mapping[str, object],
    trainer: CodecBPETrainerSpec,
    codec: type[CodecBPE],
) -> CodecBPE:
    return artifact.load(
        codec_bpe=codec,
        root=bpe_root,
        source=source,
        trainer=trainer,
    )


def _load_frac(corpus_dir: Path, frac: int) -> dict[str, Any]:
    path = corpus_dir / f"frac_{frac:02d}.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return _load_json(path)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object.")
    return value


def _read_json(path: Path) -> object:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _json_value(value: object) -> object:
    return json.loads(json.dumps(value, allow_nan=False, ensure_ascii=True, sort_keys=True))


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(
        command=args.command,
        corpus_dir=Path(args.corpus_dir).expanduser(),
        frac=getattr(args, "frac", None),
        bpe_root=None if args.bpe_root is None else Path(args.bpe_root),
        longcat_root=None if args.longcat_root is None else Path(args.longcat_root),
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        max_token_length=args.max_token_length,
        max_frames=args.max_frames,
        show_progress=args.show_progress,
        report=None if getattr(args, "report", None) is None else Path(args.report),
        heldout_eval_limit=args.heldout_eval_limit,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_shared(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--corpus-dir",
            type=Path,
            required=True,
            help="Directory holding the caller-produced manifest.json and frac_NN.json.",
        )
        p.add_argument("--bpe-root", type=Path, default=None)
        p.add_argument("--longcat-root", type=Path, default=None)
        p.add_argument("--vocab-size", type=positive_int, default=DEFAULT_VOCAB_SIZE)
        p.add_argument("--min-frequency", type=int, default=DEFAULT_MIN_FREQUENCY)
        p.add_argument("--max-token-length", type=int, default=None)
        p.add_argument("--max-frames", type=int, default=None)
        p.add_argument("--show-progress", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--heldout-eval-limit", type=positive_int, default=4096)

    train = sub.add_parser("train")
    add_shared(train)
    train.add_argument("--frac", type=positive_int, default=None)

    report = sub.add_parser("report")
    add_shared(report)
    report.add_argument("--report", type=Path, default=None)

    status = sub.add_parser("status")
    add_shared(status)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
