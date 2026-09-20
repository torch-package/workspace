"""Produce, verify, audit, and export UniST reconstructed GLM pre-VQ targets."""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import torch
from anydataset.types import (
    Role,
)

from scripts._argparse import non_negative_float, positive_float, positive_int
from scripts._glm_features import (
    close,
    dataset_sample_id,
    glm_source_revision,
    materializer_identity,
    report_progress,
    unist_semantic_length,
    unist_waveform_batch,
    validate_prefix,
    validate_production,
)
from scripts._io import write_json, write_jsonl
from zhuyin.datasets.unist import DEFAULT_DATASET_REVISION, UniST
from zhuyin.datasets.unist_pre_vq import UniSTPreVQTargets
from zhuyin.models import BICODEC, GLM4_VOICE_TOKENIZER
from zhuyin.tokenizers.glm4_pre_vq import (
    PRE_VQ_EXTRACTION_POINT,
    PRE_VQ_IMPLEMENTATION_ID,
    GLM4PreVQTokenizer,
    codebook_sha256,
    glm4_pre_vq_tokenizer,
)
from zhuyin.tokenizers.pre_vq_store import (
    ARTIFACT_SCHEMA,
    INDEX_NAME,
    MANIFEST_NAME,
    STORAGE_FORMAT,
    PreVQAppendRecord,
    PreVQMaterializationStatus,
    PreVQTarget,
    PreVQTargetWriter,
    audit_length_contract,
)

_FEATURE_DIMENSION = 1_280

_SAMPLE_RATE = 16_000

_DECODER_REVISION = "unist-bicodec-detokenizer-v1"

_SOURCE_DATASET = "cmots/UniST"

_TARGET_DEFINITION = "reconstructed"


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = _parse_args(argv)
    role = Role.SOURCE if args.role == "source" else Role.TARGET
    waveform = UniST(split=args.split, revision=args.revision).decode_bicodec(
        root=args.waveform_root
    )
    resource = waveform.pre_vq(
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
                device=args.device,
                max_new_samples=args.max_new_samples,
                batch_size=args.batch_size,
                shard_samples=args.shard_samples,
                verify_forward_tokens=not args.skip_forward_token_check,
                verify_determinism=not args.skip_determinism_check,
                determinism_tolerance=args.determinism_tolerance,
            ).to_dict()
    elif args.command == "audit-lengths":
        result = audit_length_contract(resource.open().records())
        if args.output is not None:
            write_json(args.output, result)
    elif args.command == "verify":
        tokenizer = glm4_pre_vq_tokenizer(
            args.device,
            verify_forward_tokens=False,
        )
        result = resource.open().verify(
            tokenizer.codebook,
            model=tokenizer.backend.model,
        )
    else:
        records = resource.oracle_inputs(limit=args.limit)
        if args.output is None:
            raise RuntimeError("oracle-inputs requires --output.")
        write_jsonl(
            args.output,
            (
                {
                    "sample_id": record.sample_id,
                    "reconstructed_ids": record.reconstructed_ids.tolist(),
                    "original_ids": record.original_ids.tolist(),
                    "global_ids": record.global_ids.tolist(),
                    "reference_text": record.reference_text,
                    "role": args.role,
                }
                for record in records
            ),
        )
        result = {
            "output": str(args.output),
            "records": sum(1 for _ in args.output.open(encoding="utf-8")),
            "oracle_executed": False,
        }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("status", "produce", "audit-lengths", "verify", "oracle-inputs"),
    )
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
    parser.add_argument("--limit", type=positive_int)
    args = parser.parse_args(argv)
    if args.output is not None and args.command not in {"audit-lengths", "oracle-inputs"}:
        parser.error("--output is only valid for audit-lengths or oracle-inputs")
    if args.limit is not None and args.command != "oracle-inputs":
        parser.error("--limit is only valid for oracle-inputs")
    if args.follow and args.command != "produce":
        parser.error("--follow is only valid for produce")
    if args.command == "oracle-inputs" and args.output is None:
        parser.error("oracle-inputs requires --output")
    return args


def _produce_follow(resource: UniSTPreVQTargets, args: argparse.Namespace) -> dict[str, object]:
    """Follow committed waveform coverage and append pre-VQ rows incrementally."""

    started = time.monotonic()
    produced = 0
    last: dict[str, object] | None = None
    while True:
        waveform = resource.waveform  # type: ignore[attr-defined]
        upstream = waveform.status()
        derived = resource.status()  # type: ignore[attr-defined]
        available = upstream.completed_samples - derived.completed_samples
        if available < 0:
            raise RuntimeError("pre-VQ coverage exceeds decoded-waveform coverage.")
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
        "stage": "pre_vq",
        "produced_samples": produced,
        "elapsed_seconds": time.monotonic() - started,
        "status": last,
    }


def produce(
    resource: UniSTPreVQTargets,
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
    """Extend one resumable contiguous prefix from committed waveforms."""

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
    model = getattr(tokenizer.backend, "model", None)
    if not isinstance(model, torch.nn.Module):
        raise TypeError("GLM pre-VQ tokenizer backend must expose an nn.Module model.")
    waveform_dataset = resource.waveform.load()
    source_dataset = resource.waveform.source.load()
    try:
        available = len(waveform_dataset)
        if available > len(source_dataset):
            raise RuntimeError("decoded-waveform prefix exceeds the UniST source.")
        with PreVQTargetWriter(
            resource.output_dir,
            manifest,
            tokenizer.codebook,
            model=model,
        ) as writer:
            validate_prefix(writer.completed_samples, resource.open().records(), waveform_dataset)
            start = writer.completed_samples
            stop = available
            if max_new_samples is not None:
                stop = min(stop, start + max_new_samples)
            buffered: list[PreVQAppendRecord] = []
            determinism_checked = not verify_determinism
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
                targets = tokenizer.extract_padded(audio, _SAMPLE_RATE, lengths)
                for batch_index, (source_index, sample_id, source_sample) in enumerate(
                    zip(indexes, sample_ids, source_samples, strict=True)
                ):
                    features, ids = targets.row(batch_index)
                    semantic_length = unist_semantic_length(source_sample, resource.role)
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
    resource: UniSTPreVQTargets,
    tokenizer: GLM4PreVQTokenizer,
    determinism_tolerance: float,
) -> Mapping[str, object]:
    model = tokenizer.backend.model
    config = model.config
    codebook = tokenizer.codebook
    role = str(getattr(resource.role, "value", resource.role))
    code_revision, code_digest = materializer_identity(__file__)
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


if __name__ == "__main__":
    raise SystemExit(main())
