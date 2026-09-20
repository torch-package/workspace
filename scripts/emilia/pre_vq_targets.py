"""Produce, verify, audit, and follow Emilia original-waveform GLM pre-VQ targets."""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import torch
from anydataset import Lang
from anydataset.filter import FilterPipeline

from scripts._argparse import non_negative_float, positive_float, positive_int
from scripts._glm_features import (
    close,
    dataset_sample_id,
    emilia_semantic_length,
    emilia_source_id,
    emilia_waveform_batch,
    glm_source_revision,
    materializer_identity,
    report_progress,
    validate_prefix,
    validate_production,
)
from scripts._io import write_json
from zhuyin.datasets.emilia import Emilia
from zhuyin.datasets.emilia_pre_vq import EmiliaPreVQTargets
from zhuyin.models import BICODEC, GLM4_VOICE_TOKENIZER
from zhuyin.tokenizers.glm4_pre_vq import (
    PRE_VQ_EXTRACTION_POINT,
    PRE_VQ_IMPLEMENTATION_ID,
    GLM4PreVQTokenizer,
    codebook_sha256,
    glm4_pre_vq_tokenizer,
)
from zhuyin.tokenizers.pre_vq_pair import PreVQPairWriter
from zhuyin.tokenizers.pre_vq_store import (
    ARTIFACT_SCHEMA,
    INDEX_NAME,
    MANIFEST_NAME,
    STORAGE_FORMAT,
    PreVQAppendRecord,
    PreVQMaterializationStatus,
    PreVQTarget,
)
from zhuyin.tokenizers.teacher_layer_store import (
    ARTIFACT_SCHEMA as LAYER_ARTIFACT_SCHEMA,
)
from zhuyin.tokenizers.teacher_layer_store import (
    TeacherLayerAppendRecord,
    TeacherLayerTarget,
)

_FEATURE_DIMENSION = 1_280

_SAMPLE_RATE = 16_000

_SOURCE_DATASET = "amphion/Emilia-Dataset"

_TARGET_DEFINITION = "original"

_DEFAULT_LAYER_IDS = (8, 16)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = _parse_args(argv)
    resource = Emilia(
        split=args.split,
        language=Lang(args.language),
        subset="emilia",
        revision=args.revision,
    ).pre_vq(
        root=args.root,
        bicodec_root=args.bicodec_root,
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
                device=args.device,
                max_new_samples=args.max_new_samples,
                batch_size=args.batch_size,
                shard_samples=args.shard_samples,
                verify_forward_tokens=not args.skip_forward_token_check,
                verify_determinism=not args.skip_determinism_check,
                determinism_tolerance=args.determinism_tolerance,
            ).to_dict()
    elif args.command == "audit-lengths":
        result = resource.audit_lengths()
        if args.output is not None:
            write_json(args.output, result)
    elif args.command == "verify":
        from zhuyin.tokenizers.glm4_pre_vq import glm4_pre_vq_tokenizer

        tokenizer = glm4_pre_vq_tokenizer(
            args.device,
            verify_forward_tokens=False,
        )
        result = resource.open().verify(
            tokenizer.codebook,
            model=tokenizer.backend.model,
        )
    else:
        raise RuntimeError(f"unsupported command {args.command!r}.")
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("status", "produce", "audit-lengths", "verify"),
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--language", default="en")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--bicodec-root", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument(
        "--feature-dtype",
        choices=("float32", "float16", "bfloat16"),
        default="float32",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-samples", type=positive_int)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--poll-interval", type=positive_float, default=30.0)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--shard-samples", type=positive_int, default=256)
    parser.add_argument("--determinism-tolerance", type=non_negative_float, default=0.0)
    parser.add_argument("--skip-forward-token-check", action="store_true")
    parser.add_argument("--skip-determinism-check", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output is not None and args.command != "audit-lengths":
        parser.error("--output is only valid for audit-lengths")
    if args.follow and args.command != "produce":
        parser.error("--follow is only valid for produce")
    return args


def _produce_follow(resource: EmiliaPreVQTargets, args: argparse.Namespace) -> dict[str, object]:
    started = time.monotonic()
    produced = 0
    last: dict[str, object] | None = None
    while True:
        upstream = resource.upstream_status()  # type: ignore[attr-defined]
        derived = resource.status()  # type: ignore[attr-defined]
        available = upstream.completed_samples - derived.completed_samples
        if available < 0:
            raise RuntimeError("pre-VQ coverage exceeds committed BiCodec coverage.")
        if args.max_new_samples is not None:
            available = min(available, max(args.max_new_samples - produced, 0))
        if available > 0:
            before = derived.completed_samples
            last = produce(
                resource,  # type: ignore[attr-defined]
                device=args.device,
                max_new_samples=available,
                batch_size=args.batch_size,
                shard_samples=args.shard_samples,
                verify_forward_tokens=not args.skip_forward_token_check,
                verify_determinism=not args.skip_determinism_check,
                determinism_tolerance=args.determinism_tolerance,
            ).to_dict()
            derived = resource.status()  # type: ignore[attr-defined]
            produced += derived.completed_samples - before
        if upstream.sealed and derived.completed_samples >= upstream.completed_samples:
            break
        if args.max_new_samples is not None and produced >= args.max_new_samples:
            break
        time.sleep(args.poll_interval)
    return {
        "stage": "emilia_pre_vq",
        "produced_samples": produced,
        "elapsed_seconds": time.monotonic() - started,
        "status": last,
    }


def produce(
    resource: EmiliaPreVQTargets,
    *,
    device: str = "auto",
    max_new_samples: int | None = None,
    batch_size: int = 8,
    shard_samples: int = 256,
    verify_forward_tokens: bool = True,
    verify_determinism: bool = True,
    determinism_tolerance: float = 0.0,
    tokenizer_factory: Callable[..., GLM4PreVQTokenizer] = glm4_pre_vq_tokenizer,
) -> PreVQMaterializationStatus:
    validate_production(batch_size, shard_samples, max_new_samples)
    if not isinstance(verify_forward_tokens, bool):
        raise TypeError("verify_forward_tokens must be a bool.")
    if not isinstance(verify_determinism, bool):
        raise TypeError("verify_determinism must be a bool.")
    if (
        isinstance(determinism_tolerance, bool)
        or not isinstance(determinism_tolerance, int | float)
        or determinism_tolerance < 0
    ):
        raise ValueError("determinism_tolerance must be a non-negative number.")

    tokenizer = tokenizer_factory(
        device,
        verify_forward_tokens=verify_forward_tokens,
    )
    if tokenizer.feature_dim != _FEATURE_DIMENSION:
        raise RuntimeError(
            f"GLM pre-VQ dimension must be {_FEATURE_DIMENSION}, observed {tokenizer.feature_dim}."
        )
    manifest = _manifest(resource, tokenizer, float(determinism_tolerance))
    layer_manifest = _layer_manifest(resource, tokenizer)
    model = getattr(tokenizer.backend, "model", None)
    if not isinstance(model, torch.nn.Module):
        raise TypeError("GLM pre-VQ tokenizer backend must expose an nn.Module model.")

    waveform_dataset = replace(resource.source, filters=FilterPipeline()).load()
    # BiCodec EN train may still be appending; follow the committed prefix
    # instead of opening a fixed snapshot that rebuilds the full catalog.
    bicodec_dataset = resource.source.tokenize("bicodec", root=resource.bicodec_root).open_live(
        timeout=None,
        poll_interval=1.0,
    )
    try:
        available = min(len(waveform_dataset), len(bicodec_dataset))
        with PreVQPairWriter(
            resource.output_dir, manifest, layer_manifest, tokenizer.codebook, model=model
        ) as writer:
            validate_prefix(
                writer.completed_samples,
                resource.open().records(),
                waveform_dataset,
            )
            start = writer.completed_samples
            stop = available
            if max_new_samples is not None:
                stop = min(stop, start + max_new_samples)
            buffered: list[PreVQAppendRecord] = []
            layer_buffered: list[TeacherLayerAppendRecord] = []
            determinism_checked = not verify_determinism
            for offset in range(start, stop, batch_size):
                indexes = tuple(range(offset, min(offset + batch_size, stop)))
                waveform_samples = tuple(waveform_dataset[index] for index in indexes)
                bicodec_samples = tuple(bicodec_dataset[index] for index in indexes)
                sample_ids = tuple(dataset_sample_id(waveform_dataset, index) for index in indexes)
                bicodec_ids = tuple(dataset_sample_id(bicodec_dataset, index) for index in indexes)
                if sample_ids != bicodec_ids:
                    raise RuntimeError(
                        "Emilia waveform and BiCodec sample IDs differ at "
                        f"indexes {indexes[0]}..{indexes[-1]}."
                    )
                audio, lengths = emilia_waveform_batch(waveform_samples)
                if not determinism_checked:
                    report = tokenizer.verify_determinism(
                        audio,
                        _SAMPLE_RATE,
                        lengths,
                        tolerance=float(determinism_tolerance),
                    )
                    if not report.passed:
                        raise RuntimeError(
                            "GLM pre-VQ extraction is not deterministic within the "
                            f"declared tolerance: {report}."
                        )
                    determinism_checked = True
                prefix = tokenizer.extract_prefix(
                    audio,
                    _SAMPLE_RATE,
                    lengths,
                    layer_ids=resource.layer_ids,
                )
                for batch_index, (source_index, sample_id, bicodec_sample) in enumerate(
                    zip(indexes, sample_ids, bicodec_samples, strict=True)
                ):
                    features, ids = prefix.targets.row(batch_index)
                    semantic_length = emilia_semantic_length(bicodec_sample)
                    buffered.append(
                        PreVQAppendRecord(
                            target=PreVQTarget(
                                sample_id=sample_id,
                                target_features=features,
                                target_ids=ids,
                                target_length=features.shape[0],
                            ),
                            source_index=source_index,
                            semantic_length=semantic_length,
                            token_length=ids.shape[0],
                        )
                    )
                    layer_rows = {
                        layer_id: prefix.layer_row(batch_index, layer_index)
                        for layer_index, layer_id in enumerate(prefix.layer_ids)
                    }
                    layer_buffered.append(
                        TeacherLayerAppendRecord(
                            target=TeacherLayerTarget(
                                sample_id=sample_id,
                                layers=layer_rows,
                                layer_length=int(prefix.layer_lengths[batch_index].item()),
                            ),
                            source_index=source_index,
                            semantic_length=semantic_length,
                        )
                    )
                    if len(buffered) == shard_samples:
                        writer.append(buffered, layer_buffered)
                        report_progress(writer.completed_samples, stop)
                        buffered = []
                        layer_buffered = []
            if buffered:
                writer.append(buffered, layer_buffered)
                report_progress(writer.completed_samples, stop)
    finally:
        close(waveform_dataset)
        close(bicodec_dataset)
    return resource.status()


def _manifest(
    resource: EmiliaPreVQTargets,
    tokenizer: GLM4PreVQTokenizer,
    determinism_tolerance: float,
) -> Mapping[str, object]:
    model = tokenizer.backend.model
    config = model.config
    codebook = tokenizer.codebook
    code_revision, code_digest = materializer_identity(__file__)
    source_id = emilia_source_id(resource.source)
    return {
        "schema": ARTIFACT_SCHEMA,
        "source": {
            "dataset": _SOURCE_DATASET,
            "split": resource.source.split,
            "role": "default",
            "language": resource.source.language_name,
            "subset": resource.source.subset,
            "revision": resource.source.revision or "hub-default",
            "sample_identity_scheme": "AnyDataset inherited sample_id",
            "identity": source_id,
        },
        "bicodec": {
            "repo": BICODEC.repo,
            "revision": BICODEC.revision,
            "decoder_revision": "none-original-waveform",
        },
        "glm": {
            "repo": GLM4_VOICE_TOKENIZER.repo,
            "revision": GLM4_VOICE_TOKENIZER.revision,
            "source_revision": glm_source_revision(model),
            "codebook_sha256": codebook_sha256(codebook),
            "codebook_dtype": str(codebook.dtype).removeprefix("torch."),
        },
        "extraction": {
            "point": PRE_VQ_EXTRACTION_POINT,
            "implementation_id": PRE_VQ_IMPLEMENTATION_ID,
            "quantize_position": int(config.quantize_position),
            "pooling_position": int(config.pooling_position),
            "pooling_kernel_size": int(config.pooling_kernel_size),
            "forward_token_parity_required": tokenizer.verify_forward_tokens,
            "teacher_layer_ids": list(resource.layer_ids),
            "teacher_layer_root": "layers",
        },
        "target_definition": _TARGET_DEFINITION,
        "feature": {
            "dtype": resource.feature_dtype,
            "dimension": tokenizer.feature_dim,
        },
        "determinism": {
            "repeat_tolerance_max_abs": determinism_tolerance,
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


def _layer_manifest(
    resource: EmiliaPreVQTargets, tokenizer: GLM4PreVQTokenizer
) -> Mapping[str, object]:
    code_revision, code_digest = materializer_identity(__file__)
    source_id = emilia_source_id(resource.source)
    return {
        "schema": LAYER_ARTIFACT_SCHEMA,
        "source": {
            "dataset": _SOURCE_DATASET,
            "split": resource.source.split,
            "language": resource.source.language_name,
            "subset": resource.source.subset,
            "revision": resource.source.revision or "hub-default",
            "identity": source_id,
        },
        "layers": {"ids": list(resource.layer_ids)},
        "feature": {
            "dtype": resource.feature_dtype,
            "dimension": tokenizer.feature_dim,
        },
        "materializer": {
            "code_revision": code_revision,
            "code_sha256": code_digest,
            "created_at": datetime.now(UTC).isoformat(),
        },
        "storage": {
            "format": STORAGE_FORMAT,
            "append_only": True,
        },
    }


if __name__ == "__main__":
    raise SystemExit(main())
