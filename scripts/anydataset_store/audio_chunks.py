"""Plan bounded canonical audio selections and produce one leased ring chunk.

Planning reads only the requested source metadata range. Production normalizes
waveforms using AnyDataset morphology, preserves source IDs, measures durations
and publishes a receipt last. The caller (VirtualDisk) owns staging/leases/quota.
No corpus-wide scan, directory discovery or trainer dependency is introduced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
from anydataset import AnyDataset
from anydataset.dataset import OrderedIndexView
from anydataset.dataset.morphology import audio_collate
from anydataset.store import DatasetWriter
from anydataset.types import AudioItem, AudioMeta, AudioView, Modality, Role, Sample

from zhuyin.datasets.audio_chunks import Selection

LOG = logging.getLogger(__name__)
AUDIO = (Role.DEFAULT, Modality.AUDIO)


def plan(
    source: Path, output: Path, *, start: int, rows: int, sample_rate: int = 16000
) -> Selection:
    """Publish one immutable selection, reading bounded duration metadata only."""
    if start < 0 or rows <= 0:
        raise ValueError("start must be nonnegative and rows positive")
    dataset = AnyDataset.from_store(source, views=())
    try:
        # A view projection has its own universe identity. Bind the complete
        # source while using the metadata-only projection for duration reads.
        with AnyDataset.from_store(source) as identity_reader:
            identity = identity_reader.universe_id()
        if identity is None:
            raise ValueError("source store requires a complete logical universe identity")
        if start + rows > len(dataset):
            raise ValueError("selection extends beyond source store")
        indices = tuple(range(start, start + rows))
        durations: list[float] = []
        for index in indices:
            item = dataset[index][AUDIO]
            if not isinstance(item, AudioItem):
                raise TypeError("source requires default audio")
            duration = item.duration()
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("source duration must be finite and positive")
            durations.append(math.ceil(duration * sample_rate - 1e-8) / sample_rate)
        selection = Selection(
            str(source.expanduser().resolve()),
            identity,
            indices,
            dataset.sample_ids(indices),
            tuple(durations),
            sample_rate,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        encoded = (json.dumps({"version": 1, **asdict(selection)}, sort_keys=True) + "\n").encode()
        # Selections are immutable; a retry may only publish identical bytes.
        if output.exists():
            if output.read_bytes() != encoded:
                raise FileExistsError(f"selection already exists with different content: {output}")
        else:
            _publish(output, encoded)
        LOG.info(
            "selection ready: rows=%s hours=%.6f path=%s", rows, selection.unique_hours, output
        )
        return selection
    finally:
        dataset.close()


class _Waveforms:
    """Workflow-specific audio transform; index projection remains upstream."""

    def __init__(self, source: OrderedIndexView, selection: Selection) -> None:
        self.source, self.selection = source, selection
        self.durations: list[float] = []
        self.digest = hashlib.sha256()

    def sample_id(self, index: int) -> str:
        return self.source.sample_id(index)

    def __iter__(self) -> Iterator[Sample]:
        for index in range(len(self.source)):
            batch = audio_collate(
                [self.source[index]], sample_rate=self.selection.sample_rate, channels=1
            )
            waveform = batch.waveform[0].contiguous()
            duration = waveform.shape[-1] / self.selection.sample_rate
            if not math.isclose(
                duration, self.selection.durations[index], rel_tol=1e-9, abs_tol=1e-12
            ):
                raise ValueError(f"source duration mismatch for {self.sample_id(index)}")
            self.durations.append(duration)
            self.digest.update(
                json.dumps(
                    [self.sample_id(index), list(waveform.shape), self.selection.sample_rate]
                ).encode()
            )
            self.digest.update(waveform.numpy().tobytes())
            yield {
                AUDIO: AudioItem(
                    views={AudioView.WAVEFORM: (waveform, self.selection.sample_rate)},
                    meta={AudioMeta.DURATION: duration},
                )
            }
            if (index + 1) % 100 == 0:
                LOG.info("normalized %s/%s rows", index + 1, len(self.source))


def produce(selection_path: Path, output: Path) -> dict[str, object]:
    """Write a fresh staging directory. Failure never publishes a receipt."""
    started = time.perf_counter()
    encoded = selection_path.read_bytes()
    selection = Selection.load(selection_path)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"producer requires an empty staging directory: {output}")
    source = AnyDataset.from_store(selection.source)
    try:
        if source.universe_id() != selection.source_identity:
            raise ValueError("source store identity differs from selection")
        selected = OrderedIndexView(source, selection.indices)
        if selected.sample_ids(range(len(selected))) != selection.sample_ids:
            raise ValueError("source sample IDs differ from selection")
        waveforms = _Waveforms(selected, selection)
        selection_hash = hashlib.sha256(encoded).hexdigest()
        # The store lineage binds the selection; receipt additionally binds the
        # measured content digest, duration file and resulting store identity.
        DatasetWriter(
            output / "store",
            dataset_id="audio-chunk",
            provenance={
                "input_id": selection_hash,
                "provider_id": "workspace-audio-chunks-v1",
                "output_id": f"waveform:{selection.sample_rate}:mono",
            },
        ).write(waveforms)
        np.save(
            output / "durations.npy",
            np.asarray(waveforms.durations, dtype=np.float64),
            allow_pickle=False,
        )
        prepared = AnyDataset.from_store(output / "store")
        try:
            if prepared.sample_ids(range(len(prepared))) != selection.sample_ids:
                raise ValueError("canonical writer did not preserve selected sample IDs")
            store_identity = prepared.universe_id()
        finally:
            prepared.close()
        receipt: dict[str, object] = {
            "version": 1,
            "selection_sha256": selection_hash,
            "artifact_sha256": waveforms.digest.hexdigest(),
            "store_identity": store_identity,
            "durations_sha256": hashlib.sha256((output / "durations.npy").read_bytes()).hexdigest(),
            "unique_hours": float(np.sum(waveforms.durations)) / 3600,
            "rows": len(waveforms.durations),
        }
        _publish(output / "selection.json", encoded)
        _publish(output / "receipt.json", (json.dumps(receipt, sort_keys=True) + "\n").encode())
        LOG.info(
            "chunk ready: rows=%s hours=%.6f seconds=%.3f",
            receipt["rows"],
            receipt["unique_hours"],
            time.perf_counter() - started,
        )
        return receipt
    finally:
        source.close()


def _publish(path: Path, encoded: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("xb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    planner = sub.add_parser("plan")
    planner.add_argument("--source", type=Path, required=True)
    planner.add_argument("--selection", type=Path, required=True)
    planner.add_argument("--start", type=int, required=True)
    planner.add_argument("--rows", type=int, required=True)
    planner.add_argument("--sample-rate", type=int, default=16000)
    producer = sub.add_parser("produce")
    producer.add_argument("--selections", type=Path, required=True)
    producer.add_argument("--chunk-id", required=True)
    producer.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    if args.action == "plan":
        plan(
            args.source,
            args.selection,
            start=args.start,
            rows=args.rows,
            sample_rate=args.sample_rate,
        )
    else:
        if Path(args.chunk_id).name != args.chunk_id or args.chunk_id in {".", ".."}:
            raise ValueError("chunk ID must be a single path component")
        produce(args.selections / f"{args.chunk_id}.json", args.output_dir)


if __name__ == "__main__":
    main()
