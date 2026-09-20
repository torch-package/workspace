"""Plan bounded canonical audio selections and produce one leased ring chunk.

Planning reads only the requested source metadata range. Production normalizes
waveforms using AnyDataset morphology, preserves source IDs, measures durations
and publishes a receipt last. The caller (VirtualDisk) owns staging/leases/quota.
No corpus-wide scan, directory discovery or trainer dependency is introduced.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import math
import os
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
from anydataset import AnyDataset
from anydataset.dataset import OrderedIndexView
from anydataset.dataset.morphology import audio_collate
from anydataset.store import DatasetWriter
from anydataset.types import AudioItem, AudioMeta, AudioView, Modality, Role, Sample

from zhuyin.datasets.audio_chunks import AudioChunks, ExcludedRow, Selection, TrainingSelection

LOG = logging.getLogger(__name__)
AUDIO = (Role.DEFAULT, Modality.AUDIO)


class ProductionTiming:
    """Opt-in workflow wall spans; never persisted into artifact identities.

    Spans may nest, so inclusive seconds must not be summed. Residuals include
    Python orchestration, instrumentation and unobserved work, not just I/O.
    A row span must finish before yielding control to DatasetWriter.
    """

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self.seconds: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self.first_seconds: dict[str, float] = {}
        self.max_seconds: dict[str, float] = {}

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - started
            self.seconds[name] = self.seconds.get(name, 0.0) + elapsed
            self.calls[name] = self.calls.get(name, 0) + 1
            self.first_seconds.setdefault(name, elapsed)
            self.max_seconds[name] = max(self.max_seconds.get(name, 0.0), elapsed)

    def log(self, workflow: str, **residuals: tuple[str, ...]) -> None:
        if self.enabled:
            remainder = {
                name: self.seconds[parent] - sum(self.seconds.get(child, 0.0) for child in children)
                for name, (parent, *children) in residuals.items()
            }
            LOG.info(
                "production timing: %s",
                json.dumps(
                    {
                        "workflow": workflow,
                        "seconds": self.seconds,
                        "calls": self.calls,
                        "first_seconds": self.first_seconds,
                        "max_seconds": self.max_seconds,
                        "residual_seconds": remainder,
                    },
                    sort_keys=True,
                ),
            )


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

    def __init__(
        self,
        source: OrderedIndexView,
        sample_rate: int,
        expected_durations: Sequence[float] | None = None,
        timing: ProductionTiming | None = None,
    ) -> None:
        self.source, self.sample_rate = source, sample_rate
        self.expected_durations = expected_durations
        self.durations: list[float] = []
        self.digest = hashlib.sha256()
        self.timing = timing if timing is not None else ProductionTiming()

    def sample_id(self, index: int) -> str:
        return self.source.sample_id(index)

    def __iter__(self) -> Iterator[Sample]:
        for index in range(len(self.source)):
            with self.timing.measure("row"):
                with self.timing.measure("lookup"):
                    sample = self.source[index]
                with self.timing.measure("payload_normalize"):
                    batch = audio_collate([sample], sample_rate=self.sample_rate, channels=1)
                    waveform = batch.waveform[0].contiguous()
                duration = waveform.shape[-1] / self.sample_rate
                if duration <= 0:
                    raise ValueError(f"empty source waveform: {self.sample_id(index)}")
                if self.expected_durations is not None and not math.isclose(
                    duration, self.expected_durations[index], rel_tol=1e-9, abs_tol=1e-12
                ):
                    raise ValueError(f"source duration mismatch for {self.sample_id(index)}")
                self.durations.append(duration)
                with self.timing.measure("digest"):
                    self.digest.update(
                        json.dumps(
                            [self.sample_id(index), list(waveform.shape), self.sample_rate]
                        ).encode()
                    )
                    self.digest.update(waveform.numpy().tobytes())
                result: Sample = {
                    AUDIO: AudioItem(
                        views={AudioView.WAVEFORM: (waveform, self.sample_rate)},
                        meta={AudioMeta.DURATION: duration},
                    )
                }
            yield result
            if (index + 1) % 100 == 0:
                LOG.info("normalized %s/%s rows", index + 1, len(self.source))


def produce(
    selection_path: Path,
    output: Path,
    *,
    source_root: Path | None = None,
    audit_path: Path | None = None,
    minimum_samples: int | None = None,
    profile: bool = False,
) -> dict[str, object]:
    """Write staging; the caller publishes the slot only after full success."""
    started = time.perf_counter()
    timing = ProductionTiming(profile)
    encoded = selection_path.read_bytes()
    selection = Selection.load(selection_path)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"producer requires an empty staging directory: {output}")
    source = AnyDataset.from_store(selection.source if source_root is None else source_root)
    try:
        if source.universe_id() != selection.source_identity:
            raise ValueError("source store identity differs from selection")
        selected = OrderedIndexView(source, selection.indices)
        if selected.sample_ids(range(len(selected))) != selection.sample_ids:
            raise ValueError("source sample IDs differ from selection")
        waveforms = _Waveforms(selected, selection.sample_rate, selection.durations, timing)
        selection_hash = hashlib.sha256(encoded).hexdigest()
        # The store lineage binds the selection; receipt additionally binds the
        # measured content digest, duration file and resulting store identity.
        writing = time.perf_counter()
        with timing.measure("store"):
            DatasetWriter(
                output / "store",
                dataset_id="audio-chunk",
                provenance={
                    "input_id": selection_hash,
                    "provider_id": "workspace-audio-chunks-v1",
                    "output_id": f"waveform:{selection.sample_rate}:mono",
                },
            ).write(waveforms, profile=profile)
        written = time.perf_counter()
        receipt = seal(
            selection_path,
            output,
            durations=waveforms.durations,
            artifact_sha256=waveforms.digest.hexdigest(),
            audit_path=audit_path,
            minimum_samples=minimum_samples,
        )
        LOG.info(
            "chunk ready: rows=%s hours=%.6f seconds=%.3f pid=%s",
            receipt["rows"],
            receipt["unique_hours"],
            time.perf_counter() - started,
            os.getpid(),
        )
    finally:
        closing = time.perf_counter()
        source.close()
    closed = time.perf_counter()
    if profile:
        timing.seconds.update(
            total=closed - started,
            source_setup=writing - started,
            finalize=closing - written,
            source_close=closed - closing,
        )
        timing.log(
            "audio-chunk",
            store_other=("store", "row"),
            row_other=("row", "lookup", "payload_normalize", "digest"),
            total_other=("total", "source_setup", "store", "finalize", "source_close"),
        )
    return receipt


def seal(
    selection_path: Path,
    output: Path,
    *,
    durations: Sequence[float],
    artifact_sha256: str,
    audit_path: Path | None = None,
    minimum_samples: int | None = None,
) -> dict[str, object]:
    """Finalize an already-written canonical chunk inside caller-owned staging.

    The writer's content digest and measured durations bind the receipt. The
    enclosing stage remains responsible for readiness after all checks succeed.
    """
    encoded = selection_path.read_bytes()
    selection = Selection.load(selection_path)
    selection_hash = hashlib.sha256(encoded).hexdigest()
    np.save(
        output / "durations.npy",
        np.asarray(durations, dtype=np.float64),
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
        "artifact_sha256": artifact_sha256,
        "store_identity": store_identity,
        "durations_sha256": hashlib.sha256((output / "durations.npy").read_bytes()).hexdigest(),
        "unique_hours": float(np.sum(durations)) / 3600,
        "rows": len(durations),
    }
    if audit_path is not None:
        audit_bytes = audit_path.read_bytes()
        _publish(output / "audit.json", audit_bytes)
        receipt["audit_sha256"] = hashlib.sha256(audit_bytes).hexdigest()
    _publish(output / "selection.json", encoded)
    _publish(output / "receipt.json", (json.dumps(receipt, sort_keys=True) + "\n").encode())
    if minimum_samples is not None:
        select_training(output, minimum_samples=minimum_samples)
    return receipt


def select_training(root: Path, *, minimum_samples: int = 400) -> TrainingSelection:
    """Publish an immutable metadata-only training view of one complete chunk.

    Run in producer staging, or with consumers/rotation stopped under existing
    protection. Never modify source files; no source waveform is accessed.
    """
    started = time.perf_counter()
    source = AudioChunks(root).load()
    try:
        base = Selection.load(root / "selection.json")
        values = np.load(source.durations, allow_pickle=False)
        samples = tuple(round(float(d) * source.sample_rate) for d in values)
        if any(n <= 0 or n / source.sample_rate != d for n, d in zip(samples, values, strict=True)):
            raise ValueError("training selection requires exact measured sample-clock durations")
        indices = tuple(i for i, n in enumerate(samples) if n >= minimum_samples)
        if not indices:
            raise ValueError(
                "no samples meet training minimum; no training selection can be published"
            )
        excluded: tuple[ExcludedRow, ...] = tuple(
            {
                "index": i,
                "sample_id": base.sample_ids[i],
                "samples": n,
                "reason": "below_minimum_samples",
            }
            for i, n in enumerate(samples)
            if n < minimum_samples
        )
        durations = io.BytesIO()
        np.save(durations, values[list(indices)], allow_pickle=False)
        cost_bytes = durations.getvalue()
        selection = TrainingSelection(
            source.identity,
            source.selection_sha256,
            base.source_identity,
            source.sample_rate,
            minimum_samples,
            indices,
            tuple(base.sample_ids[i] for i in indices),
            tuple(samples[i] for i in indices),
            excluded,
            len(samples),
            sum(samples),
            hashlib.sha256(cost_bytes).hexdigest(),
        )
        encoded = (
            json.dumps(
                {"version": 1, "kind": "audio-minimum-samples", **asdict(selection)}, sort_keys=True
            )
            + "\n"
        ).encode()
        files = ((root / "training-durations.npy", cost_bytes), (root / "training.json", encoded))
        # Check both before publishing either: retries may only reproduce bytes.
        for path, content in files:
            if path.exists() and path.read_bytes() != content:
                raise FileExistsError(f"training selection already differs: {path}")
        for path, content in files:
            if not path.exists():
                _publish(path, content)
        LOG.info(
            "training selection ready: source_rows=%s rows=%s excluded=%s hours=%.9f "
            "excluded_samples=%s seconds=%.3f",
            selection.source_rows,
            len(indices),
            len(excluded),
            selection.unique_hours,
            sum(row["samples"] for row in excluded),
            time.perf_counter() - started,
        )
        return selection
    finally:
        source.dataset.close()


def serve(selections: Path, connection: Connection, *, minimum_samples: int | None = None) -> None:
    """Reuse imports/process, but close all source/output handles per request."""
    try:
        while True:
            try:
                request = json.loads(connection.recv_bytes(65536))
            except EOFError:
                return
            chunk_id, output = request["chunk_id"], request["output_dir"]
            response = {"chunk_id": chunk_id, "output_dir": output}
            try:
                if not chunk_id or Path(chunk_id).name != chunk_id or chunk_id in {".", ".."}:
                    raise ValueError("chunk ID must be a single path component")
                path = selections / f"{chunk_id}.json"
                produce(path, Path(output), minimum_samples=minimum_samples)
            except Exception as error:
                LOG.exception("audio chunk production failed: %s", chunk_id)
                connection.send_bytes(
                    json.dumps({**response, "error": f"{type(error).__name__}: {error}"}).encode()
                )
                return
            connection.send_bytes(json.dumps({**response, "ready": True}).encode())
    finally:
        connection.close()


def _parent_lifetime() -> None:
    # The parent exclusively holds stdin's write end. EOF also detects SIGKILL
    # during production; exiting leaves partial staging to VirtualDisk, never
    # publishing it or running a second cleanup/lease policy here.
    sys.stdin.buffer.read(1)
    os._exit(1)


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


def import_common_voice(
    output: Path,
    *,
    root: Path | None = None,
    language: str = "en",
    split: str = "train",
    start: int,
    rows: int,
    sample_rate: int = 16000,
) -> Path:
    """Bootstrap a bounded natural-audio source store, not a whole-corpus import.

    TSV index preparation is source-owned and may scan metadata once; log that
    latency separately. Only the explicit selected rows cross the audio boundary.
    """
    from zhuyin.datasets.common_voice import CommonVoice

    if start < 0 or rows <= 0 or sample_rate <= 0:
        raise ValueError("start must be nonnegative; rows and sample_rate positive")
    if output.exists():
        raise FileExistsError(f"source output already exists: {output}")
    started = time.perf_counter()
    resource = CommonVoice(root=root, language=language, split=split).freeze()
    source = resource.load()
    if not isinstance(source, AnyDataset):
        raise TypeError("unfiltered Common Voice must expose its physical Spec")
    try:
        LOG.info("preparing Common Voice metadata index for bounded import")
        if start + rows > len(source):
            raise ValueError("selection extends beyond Common Voice split")
        selected = OrderedIndexView(source, tuple(range(start, start + rows)))
        LOG.info("source metadata ready: seconds=%.3f", time.perf_counter() - started)
        waveforms = _Waveforms(selected, sample_rate)
        identity = hashlib.sha256(
            json.dumps(
                {
                    "spec": source.spec.id,
                    "start": start,
                    "rows": rows,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        DatasetWriter(
            output,
            dataset_id="common-voice-audio-selection",
            split=split,
            provenance={
                "input_id": identity,
                "provider_id": "workspace-audio-chunks-v1",
                "output_id": f"waveform:{sample_rate}:mono",
            },
        ).write(waveforms)
        LOG.info(
            "source ready: rows=%s hours=%.6f max_seconds=%.3f total_seconds=%.3f",
            rows,
            math.fsum(waveforms.durations) / 3600,
            max(waveforms.durations),
            time.perf_counter() - started,
        )
        return output
    finally:
        source.close()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    cpu = argparse.ArgumentParser(add_help=False)
    cpu.add_argument("--torch-threads", type=int, default=1)
    importer = sub.add_parser("import-common-voice", parents=[cpu])
    importer.add_argument("--root", type=Path)
    importer.add_argument("--language", default="en")
    importer.add_argument("--split", default="train")
    importer.add_argument("--start", type=int, required=True)
    importer.add_argument("--rows", type=int, required=True)
    importer.add_argument("--sample-rate", type=int, default=16000)
    importer.add_argument("--output-dir", type=Path, required=True)
    planner = sub.add_parser("plan")
    planner.add_argument("--source", type=Path, required=True)
    planner.add_argument("--selection", type=Path, required=True)
    planner.add_argument("--start", type=int, required=True)
    planner.add_argument("--rows", type=int, required=True)
    planner.add_argument("--sample-rate", type=int, default=16000)
    selector = sub.add_parser("select")
    selector.add_argument("--chunk", type=Path, required=True)
    selector.add_argument("--minimum-samples", type=int, required=True)
    selector.add_argument(
        "--manifest", type=Path, help="immutable feed copy outside rotating slots"
    )
    producer = sub.add_parser("produce", parents=[cpu])
    producer.add_argument("--selections", type=Path, required=True)
    producer.add_argument("--chunk-id", required=True)
    producer.add_argument("--output-dir", type=Path, required=True)
    producer.add_argument("--minimum-samples", type=int)
    server = sub.add_parser("serve", parents=[cpu])
    server.add_argument("--selections", type=Path, required=True)
    server.add_argument("--connection-fd", type=int, required=True)
    server.add_argument("--minimum-samples", type=int)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    if args.action not in {"plan", "select"}:
        import torch

        if args.torch_threads <= 0:
            parser.error("--torch-threads must be positive")
        # This serial CPU workflow owns its process. Never alter the caller's
        # runtime from produce(), a resource loader, or a generic collate.
        torch.set_num_threads(args.torch_threads)
        LOG.info("audio preparation runtime: torch_threads=%s", torch.get_num_threads())
    if args.action == "plan":
        plan(
            args.source,
            args.selection,
            start=args.start,
            rows=args.rows,
            sample_rate=args.sample_rate,
        )
    elif args.action == "select":
        select_training(args.chunk, minimum_samples=args.minimum_samples)
        if args.manifest is not None:
            encoded = (args.chunk / "training.json").read_bytes()
            if args.manifest.exists():
                if args.manifest.read_bytes() != encoded:
                    raise FileExistsError("immutable training manifest copy differs")
            else:
                args.manifest.parent.mkdir(parents=True, exist_ok=True)
                _publish(args.manifest, encoded)
    elif args.action == "import-common-voice":
        import_common_voice(
            args.output_dir,
            root=args.root,
            language=args.language,
            split=args.split,
            start=args.start,
            rows=args.rows,
            sample_rate=args.sample_rate,
        )
    elif args.action == "serve":
        threading.Thread(target=_parent_lifetime, daemon=True).start()
        serve(args.selections, Connection(args.connection_fd), minimum_samples=args.minimum_samples)
    else:
        if Path(args.chunk_id).name != args.chunk_id or args.chunk_id in {".", ".."}:
            raise ValueError("chunk ID must be a single path component")
        produce(
            args.selections / f"{args.chunk_id}.json",
            args.output_dir,
            minimum_samples=args.minimum_samples,
        )


if __name__ == "__main__":
    main()
