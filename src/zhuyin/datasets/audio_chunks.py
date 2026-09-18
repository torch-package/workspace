"""Open prepared waveform chunks and optionally manage their producer process.

The workspace workflow publishes selection.json, a canonical store, durations.npy
and finally receipt.json. A VirtualDisk lease protects this directory; this loader
does not own rotation, start producers or infer chunk order. Only chunk metadata
is inspected at open time. Payload integrity is checked by the producer, not by
decoding the complete chunk again in the training process.

An explicitly requested minimum-length training view is published separately
as training.json and training-durations.npy beside the raw store. Opening it
verifies source/policy/coverage and projects indices; it never filters or writes.
"""

from __future__ import annotations

import hashlib
import json
import math
import socket
import subprocess
import threading
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from anydataset import AnyDataset
from anydataset.dataset import OrderedIndexView

from zhuyin.env import datasets_home


class Producer:
    """Lazy, single-request client for the audio-chunk workflow's ``serve`` action.

    The command includes the workflow and selections path; this client adds a
    private inherited descriptor, not a network endpoint. No preparation runs
    in the caller. Implements the anytrain managed-service lifecycle structurally
    without importing a trainer. POSIX only; failure closes permanently, no retry.
    """

    def __init__(self, command: Sequence[str], *, timeout_seconds: float = 3600) -> None:
        if (
            isinstance(command, (str, bytes))
            or not command
            or any(not isinstance(arg, str) or not arg for arg in command)
        ):
            raise ValueError("producer command must contain nonempty strings")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("producer timeout must be finite and positive")
        self.command = tuple(command)
        self.timeout_seconds = timeout_seconds
        self._process: subprocess.Popen[bytes] | None = None
        self._channel: Connection | None = None
        self._state = threading.Lock()
        self._request = threading.Lock()
        self._closed = False

    @property
    def pid(self) -> int | None:
        return None if self._process is None else self._process.pid

    def start(self, *, owner: bool = True) -> None:
        # First demand starts the child: a terminal resume must not prepare data.
        if owner and self._closed:
            raise RuntimeError("audio producer is closed")

    def check(self, *, owner: bool = True) -> None:
        if owner and not self._closed and self._process is not None:
            code = self._process.poll()
            if code is not None:
                raise RuntimeError(f"audio producer exited with status {code}")

    def __call__(self, chunk_id: str, output_dir: Path) -> None:
        if not chunk_id or Path(chunk_id).name != chunk_id or chunk_id in {".", ".."}:
            raise ValueError("chunk ID must be a single path component")
        if not self._request.acquire(blocking=False):
            raise RuntimeError("audio producer permits only one in-flight request")
        expired = threading.Event()

        def expire() -> None:
            expired.set()
            self.close()

        deadline = threading.Timer(self.timeout_seconds, expire)
        deadline.daemon = True
        deadline.start()
        try:
            with self._state:
                self.start()
                if self._process is None:
                    local, child = socket.socketpair()
                    try:
                        self._process = subprocess.Popen(
                            (*self.command, "--connection-fd", str(child.fileno())),
                            pass_fds=(child.fileno(),),
                            stdin=subprocess.PIPE,
                        )
                        self._channel = Connection(local.detach())
                    finally:
                        local.close()
                        child.close()
                channel = self._channel
            assert channel is not None
            request = {"chunk_id": chunk_id, "output_dir": str(output_dir.resolve())}
            encoded = json.dumps(request).encode()
            if len(encoded) > 65536:
                raise ValueError("audio producer request exceeds 64 KiB")
            channel.send_bytes(encoded)
            if not channel.poll(self.timeout_seconds):
                raise TimeoutError(f"audio producer timed out for {chunk_id}")
            result = json.loads(channel.recv_bytes(65536))
            if (
                result.get("chunk_id") != chunk_id
                or result.get("output_dir") != request["output_dir"]
            ):
                raise RuntimeError("audio producer response does not match request")
            if result.get("error") is not None:
                raise RuntimeError(f"audio producer failed for {chunk_id}: {result['error']}")
            if result.get("ready") is not True:
                raise RuntimeError("audio producer did not acknowledge a completed chunk")
        except BaseException as error:
            self.close()
            if expired.is_set():
                raise TimeoutError(f"audio producer timed out for {chunk_id}") from error
            raise
        finally:
            deadline.cancel()
            deadline.join()
            self._request.release()

    def close(self, *, owner: bool = True) -> None:
        if not owner:
            return
        with self._state:
            if self._closed:
                return
            self._closed = True
            process, channel = self._process, self._channel
            if process is not None:
                # Close must interrupt an active NAS write, not wait on the request
                # mutex or the potentially hour-long production deadline.
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                finally:
                    if process.stdin is not None:
                        process.stdin.close()
            if channel is not None:
                channel.close()

    def __enter__(self) -> Producer:
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()


@dataclass(frozen=True)
class Selection:
    """Immutable canonical-store selection, distinct from the produced artifact.

    ``source`` is normally a store path. A producer may use a logical canonical
    resource reference with an explicit runtime source_root, provided the same
    source_identity and sample IDs are verified. It is never a raw-archive store.
    """

    source: str
    source_identity: str
    indices: tuple[int, ...]
    sample_ids: tuple[str, ...]
    durations: tuple[float, ...]
    sample_rate: int = 16000
    channels: int = 1

    def __post_init__(self) -> None:
        if (
            not isinstance(self.source, str)
            or not isinstance(self.source_identity, str)
            or not self.source
            or not self.source_identity
        ):
            raise ValueError("source and source_identity must be explicit")
        count = len(self.indices)
        if not count or len(self.sample_ids) != count or len(self.durations) != count:
            raise ValueError("selection indices, IDs and durations must align and be nonempty")
        if any(type(i) is not int or i < 0 for i in self.indices):
            raise ValueError("selection indices must be nonnegative integers")
        if len(set(self.indices)) != count or len(set(self.sample_ids)) != count:
            raise ValueError("selection indices and sample IDs must be unique")
        if any(
            not isinstance(s, str) or not s or s.startswith(("pos:", "index:"))
            for s in self.sample_ids
        ):
            raise ValueError("selection requires stable sample IDs")
        if any(
            isinstance(d, bool) or not isinstance(d, (float, int)) or not math.isfinite(d) or d <= 0
            for d in self.durations
        ):
            raise ValueError("selection durations must be finite and positive")
        if type(self.sample_rate) is not int or self.sample_rate <= 0 or self.channels != 1:
            raise ValueError("waveform chunks require a positive sample rate and mono audio")

    @classmethod
    def load(cls, path: str | Path) -> Selection:
        payload = json.loads(Path(path).read_bytes())
        if not isinstance(payload, dict) or payload.get("version") != 1:
            raise ValueError("unsupported audio chunk selection version")
        return cls(
            source=payload["source"],
            source_identity=payload["source_identity"],
            indices=tuple(payload["indices"]),
            sample_ids=tuple(payload["sample_ids"]),
            durations=tuple(payload["durations"]),
            sample_rate=payload["sample_rate"],
            channels=payload["channels"],
        )

    @property
    def unique_hours(self) -> float:
        return math.fsum(self.durations) / 3600


@dataclass(frozen=True)
class TrainingSelection:
    """Immutable minimum-length view of a complete prepared chunk.

    Indices are local to the prepared store, not the original source selection.
    The original source universe is retained for cross-chunk ID deduplication.
    Every omitted row is accounted; unknown errors are never exclusion reasons.
    """

    source_receipt_sha256: str
    source_selection_sha256: str
    source_identity: str
    sample_rate: int
    minimum_samples: int
    indices: tuple[int, ...]
    sample_ids: tuple[str, ...]
    samples: tuple[int, ...]
    excluded: tuple[ExcludedRow, ...]
    source_rows: int
    source_samples: int
    durations_sha256: str

    def __post_init__(self) -> None:
        for value in (
            self.source_receipt_sha256,
            self.source_selection_sha256,
            self.durations_sha256,
        ):
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(c not in "0123456789abcdef" for c in value)
            ):
                raise ValueError("training selection requires lowercase SHA256 identities")
        if type(self.sample_rate) is not int or self.sample_rate <= 0:
            raise ValueError("training sample_rate must be positive")
        if type(self.minimum_samples) is not int or self.minimum_samples <= 0:
            raise ValueError("training minimum_samples must be positive")
        if any(type(n) is not int or n < self.minimum_samples for n in self.samples):
            raise ValueError("selected samples must meet the explicit minimum")
        # Reuse the existing bounded index/ID/clock contract, not a new dataset wrapper.
        Selection(
            f"prepared:{self.source_receipt_sha256}",
            self.source_identity,
            self.indices,
            self.sample_ids,
            self.durations,
            self.sample_rate,
        )
        if tuple(sorted(self.indices)) != self.indices:
            raise ValueError("training selection must preserve source order")
        for row in self.excluded:
            if (
                set(row) != {"index", "sample_id", "samples", "reason"}
                or type(row["index"]) is not int
                or row["index"] < 0
                or not isinstance(row["sample_id"], str)
                or not row["sample_id"]
                or type(row["samples"]) is not int
                or not 0 < row["samples"] < self.minimum_samples
                or row["reason"] != "below_minimum_samples"
            ):
                raise ValueError("invalid short-row exclusion evidence")
        excluded_indices = tuple(row["index"] for row in self.excluded)
        if tuple(sorted(excluded_indices)) != excluded_indices:
            raise ValueError("exclusion evidence must preserve source order")
        indices = self.indices + excluded_indices
        ids = self.sample_ids + tuple(row["sample_id"] for row in self.excluded)
        if (
            type(self.source_rows) is not int
            or self.source_rows != len(indices)
            or sorted(indices) != list(range(self.source_rows))
            or len(set(ids)) != self.source_rows
            or type(self.source_samples) is not int
            or self.source_samples
            != sum(self.samples) + sum(row["samples"] for row in self.excluded)
        ):
            raise ValueError("training selection must completely partition source rows/samples")

    @property
    def durations(self) -> tuple[float, ...]:
        return tuple(n / self.sample_rate for n in self.samples)

    @property
    def unique_hours(self) -> float:
        return sum(self.samples) / self.sample_rate / 3600

    @classmethod
    def load(cls, path: str | Path) -> TrainingSelection:
        payload = json.loads(Path(path).read_bytes())
        if (
            not isinstance(payload, dict)
            or payload.pop("version", None) != 1
            or (payload.pop("kind", None) != "audio-minimum-samples")
        ):
            raise ValueError("unsupported training selection format")
        for name in ("indices", "sample_ids", "samples", "excluded"):
            payload[name] = tuple(payload[name])
        return cls(**payload)


class ExcludedRow(TypedDict):
    index: int
    sample_id: str
    samples: int
    reason: str


@dataclass(frozen=True)
class PreparedAudio:
    dataset: AnyDataset | OrderedIndexView
    durations: Path
    identity: str
    selection_sha256: str
    sample_rate: int
    unique_hours: float


@dataclass(frozen=True)
class AudioChunks:
    root: str | Path | None = None

    def load(self, *, minimum_samples: int | None = None) -> PreparedAudio:
        """Open a completed chunk, optionally requiring its exact training policy.

        None opens all raw rows; an integer requires an already-published view.
        This loader never creates a selection or discovers a corpus directory.
        """
        root = (
            datasets_home() / "audio_chunks" / "current" if self.root is None else Path(self.root)
        )
        root = root.expanduser().resolve()
        selection_bytes = (root / "selection.json").read_bytes()
        selection_hash = hashlib.sha256(selection_bytes).hexdigest()
        selection = Selection.load(root / "selection.json")
        receipt: dict[str, Any] = json.loads((root / "receipt.json").read_bytes())
        if receipt.get("version") != 1 or receipt.get("selection_sha256") != selection_hash:
            raise ValueError("audio chunk receipt does not match selection")
        if "audit_sha256" in receipt and (
            hashlib.sha256((root / "audit.json").read_bytes()).hexdigest()
            != receipt["audit_sha256"]
        ):
            raise ValueError("audio chunk audit hash differs")
        if selection.source.startswith("yodas-canonical:") and (
            selection.source != f"yodas-canonical:{receipt.get('audit_sha256')}"
        ):
            raise ValueError("YODAS canonical selection requires its bound audit")
        durations = root / "durations.npy"
        if hashlib.sha256(durations.read_bytes()).hexdigest() != receipt["durations_sha256"]:
            raise ValueError("audio chunk duration sidecar hash differs")
        # Chunk-local metadata is already hashed above; do not retain an mmap
        # across errors or ring lease release.
        values = np.load(durations, allow_pickle=False)
        if (
            values.shape != (len(selection.indices),)
            or not np.isfinite(values).all()
            or (values <= 0).any()
        ):
            raise ValueError("audio chunk duration sidecar is invalid")
        if not np.allclose(values, selection.durations, rtol=1e-9, atol=1e-12):
            raise ValueError("measured durations differ from selection")
        hours = float(values.sum()) / 3600
        if not math.isclose(hours, receipt["unique_hours"], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("audio chunk measured hours differ from receipt")
        dataset = AnyDataset.from_store(root / "store")
        try:
            if (
                receipt.get("rows") != len(selection.indices)
                or len(dataset) != len(selection.indices)
                or dataset.sample_ids(range(len(dataset))) != selection.sample_ids
            ):
                raise ValueError("audio chunk store sample IDs differ from selection")
            if dataset.universe_id() != receipt["store_identity"]:
                raise ValueError("audio chunk canonical store identity differs")
            artifact = receipt["artifact_sha256"]
            if (
                not isinstance(artifact, str)
                or len(artifact) != 64
                or any(c not in "0123456789abcdef" for c in artifact)
            ):
                raise ValueError("audio chunk artifact hash is invalid")
            identity = hashlib.sha256((root / "receipt.json").read_bytes()).hexdigest()
            if minimum_samples is not None:
                manifest = root / "training.json"
                training = TrainingSelection.load(manifest)
                if (
                    type(minimum_samples) is not int
                    or minimum_samples != training.minimum_samples
                    or training.sample_rate != selection.sample_rate
                    or training.source_identity != selection.source_identity
                    or training.source_receipt_sha256 != identity
                    or training.source_selection_sha256 != selection_hash
                    or training.source_rows != len(dataset)
                ):
                    raise ValueError("training selection source identity or policy differs")
                for index, sid, samples in zip(
                    training.indices, training.sample_ids, training.samples, strict=True
                ):
                    if (
                        selection.sample_ids[index] != sid
                        or values[index] != samples / selection.sample_rate
                    ):
                        raise ValueError("training selection IDs or measured costs differ")
                for row in training.excluded:
                    if selection.sample_ids[row["index"]] != row["sample_id"] or (
                        values[row["index"]] != row["samples"] / selection.sample_rate
                    ):
                        raise ValueError("training exclusion evidence differs from source")
                durations = root / "training-durations.npy"
                if hashlib.sha256(durations.read_bytes()).hexdigest() != training.durations_sha256:
                    raise ValueError("training duration sidecar hash differs")
                selected_values = np.load(durations, allow_pickle=False)
                if not np.array_equal(selected_values, training.durations):
                    raise ValueError("training duration sidecar order or values differ")
                training_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
                return PreparedAudio(
                    OrderedIndexView(dataset, training.indices),
                    durations,
                    training_hash,
                    training_hash,
                    training.sample_rate,
                    training.unique_hours,
                )
            return PreparedAudio(
                dataset, durations, identity, selection_hash, selection.sample_rate, hours
            )
        except BaseException:
            dataset.close()
            raise
