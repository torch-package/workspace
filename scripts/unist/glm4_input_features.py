"""Produce, inspect, and follow UniST reconstructed GLM input_features."""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from anydataset.types import Role

from scripts._argparse import positive_float, positive_int
from scripts._glm_features import (
    close,
    dataset_sample_id,
    materializer_identity,
    report_progress,
    unist_semantic_length,
    unist_waveform_batch,
    validate_prefix,
    validate_production,
)
from zhuyin.datasets.unist import DEFAULT_DATASET_REVISION, UniST
from zhuyin.datasets.unist_glm4_fe import UniSTGLM4InputFeatures
from zhuyin.models import BICODEC, GLM4_VOICE_TOKENIZER
from zhuyin.tokenizers.glm4_fe_store import (
    ARTIFACT_SCHEMA,
    INDEX_NAME,
    MANIFEST_NAME,
    STORAGE_FORMAT,
    GLM4InputFeatures,
    GLM4InputFeaturesAppendRecord,
    GLM4InputFeaturesMaterializationStatus,
    GLM4InputFeaturesWriter,
)
from zhuyin.tokenizers.glm4_pre_vq import GLM4PreVQTokenizer, glm4_pre_vq_tokenizer

_SAMPLE_RATE = 16_000

_DECODER_REVISION = "unist-bicodec-detokenizer-v1"

_SOURCE_DATASET = "cmots/UniST"

_TARGET_DEFINITION = "reconstructed"

_IMPLEMENTATION_ID = "glm4-whisper-feature-extractor-v1"


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = _parse_args(argv)
    role = Role.SOURCE if args.role == "source" else Role.TARGET
    waveform = UniST(split=args.split, revision=args.revision).decode_bicodec(
        root=args.waveform_root
    )
    resource = waveform.glm4_input_features(
        role=role,
        root=args.root,
        feature_dtype=args.feature_dtype,
    )
    if args.command == "status":
        result = resource.status().to_dict()
    elif args.command == "produce":
        if args.follow:
            result = _produce_follow(resource, args)
        else:
            result = produce(
                resource,
                max_new_samples=args.max_new_samples,
                batch_size=args.batch_size,
                shard_samples=args.shard_samples,
            ).to_dict()
    elif args.command == "verify-read":
        store = resource.open()
        limit = args.limit if args.limit is not None else 8
        records = store.records()[:limit]
        verified = []
        for record in records:
            sample = store.get(record.sample_id)
            verified.append(
                {
                    "sample_id": record.sample_id,
                    "source_index": record.source_index,
                    "feature_length": sample.feature_length,
                    "mel_bins": sample.input_features.shape[0],
                }
            )
        result = {
            "store_samples": len(store),
            "verified_samples": len(verified),
            "records": verified,
        }
    else:
        raise RuntimeError(f"unsupported command {args.command!r}.")
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "produce", "verify-read"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--revision", default=DEFAULT_DATASET_REVISION)
    parser.add_argument("--role", choices=("source", "target"), default="source")
    parser.add_argument("--waveform-root", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument(
        "--feature-dtype",
        choices=("float32", "float16", "bfloat16"),
        default="float32",
    )
    parser.add_argument("--max-new-samples", type=positive_int)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--poll-interval", type=positive_float, default=30.0)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--shard-samples", type=positive_int, default=256)
    parser.add_argument("--limit", type=positive_int)
    args = parser.parse_args(argv)
    if args.follow and args.command != "produce":
        parser.error("--follow is only valid for produce")
    if args.limit is not None and args.command != "verify-read":
        parser.error("--limit is only valid for verify-read")
    return args


def _produce_follow(
    resource: UniSTGLM4InputFeatures, args: argparse.Namespace
) -> dict[str, object]:
    started = time.monotonic()
    produced = 0
    last: dict[str, object] | None = None
    while True:
        waveform = resource.waveform  # type: ignore[attr-defined]
        upstream = waveform.status()
        derived = resource.status()  # type: ignore[attr-defined]
        available = upstream.completed_samples - derived.completed_samples
        if available < 0:
            raise RuntimeError("input-features coverage exceeds decoded-waveform coverage.")
        if args.max_new_samples is not None:
            available = min(available, max(args.max_new_samples - produced, 0))
        if available > 0:
            before = derived.completed_samples
            last = produce(
                resource,  # type: ignore[attr-defined]
                max_new_samples=available,
                batch_size=args.batch_size,
                shard_samples=args.shard_samples,
            ).to_dict()
            derived = resource.status()  # type: ignore[attr-defined]
            produced += derived.completed_samples - before
        if upstream.sealed and derived.completed_samples >= upstream.completed_samples:
            break
        if args.max_new_samples is not None and produced >= args.max_new_samples:
            break
        time.sleep(args.poll_interval)
    return {
        "stage": "glm4_input_features",
        "produced_samples": produced,
        "elapsed_seconds": time.monotonic() - started,
        "status": last,
    }


def produce(
    resource: UniSTGLM4InputFeatures,
    *,
    max_new_samples: int | None = None,
    batch_size: int = 8,
    shard_samples: int = 256,
    tokenizer_factory: Callable[..., GLM4PreVQTokenizer] = glm4_pre_vq_tokenizer,
) -> GLM4InputFeaturesMaterializationStatus:
    """Extend one resumable contiguous prefix from committed waveforms."""

    validate_production(batch_size, shard_samples, max_new_samples)

    tokenizer = tokenizer_factory("cpu", verify_forward_tokens=False)
    manifest = _manifest(resource, tokenizer)
    mel_bins = int(manifest["feature"]["mel_bins"])  # type: ignore[index]
    waveform_dataset = resource.waveform.load()
    source_dataset = resource.waveform.source.load()
    try:
        available = len(waveform_dataset)
        if available > len(source_dataset):
            raise RuntimeError("decoded-waveform prefix exceeds the UniST source.")
        with GLM4InputFeaturesWriter(resource.output_dir, manifest) as writer:
            validate_prefix(writer.completed_samples, resource.open().records(), waveform_dataset)
            start = writer.completed_samples
            stop = available
            if max_new_samples is not None:
                stop = min(stop, start + max_new_samples)
            buffered: list[GLM4InputFeaturesAppendRecord] = []
            for offset in range(start, stop, batch_size):
                indexes = tuple(range(offset, min(offset + batch_size, stop)))
                samples = tuple(waveform_dataset[index] for index in indexes)
                source_samples = tuple(source_dataset[index] for index in indexes)
                sample_ids = tuple(dataset_sample_id(waveform_dataset, index) for index in indexes)
                source_ids = tuple(dataset_sample_id(source_dataset, index) for index in indexes)
                if sample_ids != source_ids:
                    raise RuntimeError(
                        "decoded waveform and UniST source sample IDs differ at "
                        f"source indexes {indexes[0]}..{indexes[-1]}."
                    )
                audio, lengths = unist_waveform_batch(samples, resource.role)
                mapping = tokenizer.extract_feature_mapping(audio, _SAMPLE_RATE, lengths)
                input_features = mapping["input_features"]
                attention_mask = mapping["attention_mask"]
                if input_features.ndim != 3 or attention_mask.ndim != 2:
                    raise RuntimeError("GLM feature extractor returned invalid tensors.")
                if input_features.shape[0] != len(indexes):
                    raise RuntimeError("GLM feature extractor batch size mismatch.")
                for batch_index, (source_index, sample_id, source_sample) in enumerate(
                    zip(indexes, sample_ids, source_samples, strict=True)
                ):
                    valid_length = int(attention_mask[batch_index].sum().item())
                    if valid_length <= 0:
                        raise RuntimeError(
                            f"GLM feature extractor returned empty features for {sample_id!r}."
                        )
                    trimmed = (
                        input_features[batch_index, :mel_bins, :valid_length]
                        .detach()
                        .cpu()
                        .contiguous()
                    )
                    if trimmed.shape[0] != mel_bins:
                        raise RuntimeError("GLM feature extractor mel dimension mismatch.")
                    buffered.append(
                        GLM4InputFeaturesAppendRecord(
                            features=GLM4InputFeatures(
                                sample_id=sample_id,
                                input_features=trimmed,
                                feature_length=valid_length,
                            ),
                            source_index=source_index,
                            semantic_length=unist_semantic_length(source_sample, resource.role),
                        )
                    )
                    if len(buffered) == shard_samples:
                        writer.append(buffered)
                        report_progress(writer.completed_samples, stop)
                        buffered = []
            if buffered:
                writer.append(buffered)
                report_progress(writer.completed_samples, stop)
    finally:
        close(waveform_dataset)
        close(source_dataset)
    return resource.status()


def _manifest(
    resource: UniSTGLM4InputFeatures, tokenizer: GLM4PreVQTokenizer
) -> Mapping[str, object]:
    backend = tokenizer.backend
    sample_rate = int(getattr(backend, "sample_rate", _SAMPLE_RATE))
    feature_extractor = getattr(backend, "feature_extractor", None)
    if feature_extractor is None:
        raise TypeError("GLM backend must expose feature_extractor.")
    mel_bins = getattr(feature_extractor, "n_mels", None)
    if not isinstance(mel_bins, int) or mel_bins <= 0:
        mel_bins = getattr(feature_extractor, "feature_size", None)
    if not isinstance(mel_bins, int) or mel_bins <= 0:
        raise RuntimeError("GLM feature extractor must expose positive n_mels or feature_size.")
    code_revision, code_digest = materializer_identity(__file__)
    role = str(getattr(resource.role, "value", resource.role))
    return {
        "schema": ARTIFACT_SCHEMA,
        "source": {
            "dataset": _SOURCE_DATASET,
            "split": resource.waveform.source.split,
            "role": role,
            "revision": resource.waveform.source.revision,
            "sample_identity_scheme": "AnyDataset inherited sample_id",
            "identity": resource.waveform.input_id,
        },
        "bicodec": {
            "repo": BICODEC.repo,
            "revision": BICODEC.revision,
            "decoder_revision": _DECODER_REVISION,
        },
        "glm": {
            "repo": GLM4_VOICE_TOKENIZER.repo,
            "revision": GLM4_VOICE_TOKENIZER.revision,
        },
        "extraction": {
            "implementation_id": _IMPLEMENTATION_ID,
            "sample_rate": sample_rate,
        },
        "target_definition": _TARGET_DEFINITION,
        "feature": {
            "dtype": resource.feature_dtype,
            "mel_bins": mel_bins,
        },
        "materializer": {
            "code_revision": code_revision,
            "code_sha256": code_digest,
            "created_at": datetime.now(UTC).isoformat(),
        },
        "storage": {
            "format": STORAGE_FORMAT,
            "append_only": True,
            "manifest": MANIFEST_NAME,
            "index": INDEX_NAME,
        },
    }


if __name__ == "__main__":
    raise SystemExit(main())
