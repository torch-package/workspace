"""Open prepared, bounded waveform chunks without preparing their source.

The workspace workflow publishes selection.json, a canonical store, durations.npy
and finally receipt.json. A VirtualDisk lease protects this directory; this loader
does not own rotation, start producers or infer chunk order. Only chunk metadata
is inspected at open time. Payload integrity is checked by the producer, not by
decoding the complete chunk again in the training process.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from anydataset import AnyDataset

from zhuyin.env import datasets_home


@dataclass(frozen=True)
class Selection:
    """Immutable bounded source selection, distinct from the produced artifact."""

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
class PreparedAudio:
    dataset: AnyDataset
    durations: Path
    identity: str
    selection_sha256: str
    sample_rate: int
    unique_hours: float


@dataclass(frozen=True)
class AudioChunks:
    root: str | Path | None = None

    def load(self) -> PreparedAudio:
        """Open one explicitly named completed chunk, never a corpus directory."""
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
        durations = root / "durations.npy"
        if hashlib.sha256(durations.read_bytes()).hexdigest() != receipt["durations_sha256"]:
            raise ValueError("audio chunk duration sidecar hash differs")
        values = np.load(durations, mmap_mode="r", allow_pickle=False)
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
            return PreparedAudio(
                dataset, durations, identity, selection_hash, selection.sample_rate, hours
            )
        except BaseException:
            dataset.close()
            raise
