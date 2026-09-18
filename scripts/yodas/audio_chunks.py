"""Import one frozen YODAS archive with audited empty-PCM exclusion.

The existing VirtualDisk owns all source/output lifetimes. Fixed-slot metadata
retains the deterministic audit; AudioChunks holds a hash-bound copy. This first
bridge deliberately writes an intermediate normalized store plus a final chunk.
No corpus discovery, training, quality filtering or implicit retry occurs here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Iterator
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from typing import Any

import torch
from anydataset import AnyDataset
from anydataset.dataset.morphology import audio_collate
from anydataset.presets import YODAS
from anydataset.presets.yodas import EmptyAudio
from anydataset.store import DatasetWriter
from anydataset.types import AudioItem, AudioMeta, AudioView, Modality, Role, Sample
from anydataset.virtual_disk import VirtualDisk

from scripts.anydataset_store.audio_chunks import produce
from zhuyin.datasets.audio_chunks import AudioChunks, Selection

LOG = logging.getLogger(__name__)
AUDIO = (Role.DEFAULT, Modality.AUDIO)
POLICY = "yodas-empty-pcm-v1"


def encoded(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode()


def digest(value: Any) -> str:
    return hashlib.sha256(encoded(value)).hexdigest()


def write_json(path: Path, value: Any) -> None:
    # Each destination is fresh under the caller's lease. A crash leaves no
    # receipt; fixed-slot audit publication uses VirtualDisk's atomic writer.
    with path.open("xb") as stream:
        stream.write(encoded(value))
        stream.flush()
        os.fsync(stream.fileno())


def read_selection(
    inventory: Path,
    inventory_sha256: str,
    archive: str,
    sidecar: Path,
) -> tuple[dict[str, Any], dict[str, str]]:
    payload = inventory.read_bytes()
    if hashlib.sha256(payload).hexdigest() != inventory_sha256:
        raise ValueError("inventory checksum differs")
    document = json.loads(payload)
    if document.get("schema_version") != 2 or document.get("dataset") != "YODAS":
        raise ValueError("requires a frozen schema-v2 YODAS inventory")
    matches = [row for row in document["archives"] if row["archive_id"] == archive]
    if len(matches) != 1:
        raise ValueError("selected archive must occur exactly once in inventory")
    row = matches[0]
    source = document["source"]
    # Upstream validates repository, immutable revision and exact archive syntax.
    YODAS(archive=archive, revision=source["resolved_revision"], repository=source["repository"])
    subset, name = archive.split("/")
    if (
        row["audio_path"] != f"data/{subset}/audio/{name}.tar.gz"
        or row["duration_path"] != f"data/{subset}/duration/{name}.txt"
    ):
        raise ValueError("inventory paths do not match selected archive")
    raw = sidecar.read_bytes()
    if (
        len(raw) != row["duration_bytes"]
        or hashlib.sha256(raw).hexdigest() != row["duration_sha256"]
    ):
        raise ValueError("duration sidecar checksum or length differs")
    durations: dict[str, str] = {}
    for line in raw.decode("utf-8").splitlines():
        fields = line.rsplit(maxsplit=1)
        if len(fields) != 2:
            raise ValueError("malformed duration row")
        key, value = fields
        if not key or "/" in key or key in durations or not Decimal(value).is_finite():
            raise ValueError("invalid or duplicate duration key/value")
        durations[key] = str(Decimal(value))
    if not durations or len(durations) != row["sidecar_rows"]:
        raise ValueError("duration row coverage differs from inventory")
    return {
        "repository": source["repository"],
        "revision": source["resolved_revision"],
        "archive": archive,
        "audio_path": row["audio_path"],
        "duration_sha256": row["duration_sha256"],
        "policy": POLICY,
    }, durations


class Normalized:
    """Single-pass canonical writer input with source-key IDs and complete audit."""

    def __init__(
        self,
        dataset: AnyDataset,
        identity: dict[str, Any],
        estimates: dict[str, str],
        sample_rate: int,
    ) -> None:
        self.dataset, self.identity, self.estimates = dataset, identity, estimates
        self.sample_rate = sample_rate
        self.ids: list[str] = []
        self.durations: list[float] = []
        self.records: list[dict[str, Any]] = []
        self.seen: set[str] = set()

    def sample_id(self, index: int) -> str:
        return self.ids[index]

    def member(self, archive: str, native: str, sha256: str) -> dict[str, Any]:
        if archive != self.identity["audio_path"]:
            raise ValueError(
                f"native archive differs from frozen selection: actual={archive!r} "
                f"expected={self.identity['audio_path']!r} native={native!r}"
            )
        # Native directory numbers need not match the outer archive number.
        # The frozen archive and complete sidecar join bind IDs;
        # preserve the raw native path in the audit and stable-ID digest.
        match = re.fullmatch(r"\./[0-9]{8}/([^/\\]+)", native)
        if match is None or match[1] in {".", ".."}:
            raise ValueError(
                f"unsupported native member path: archive={archive!r} native={native!r}"
            )
        key = match[1]
        if key not in self.estimates or key in self.seen:
            raise ValueError(
                f"missing, extra or duplicate native member key: archive={archive!r} "
                f"native={native!r} sidecar_key={key!r}"
            )
        if len(sha256) != 64 or any(char not in "0123456789abcdef" for char in sha256):
            raise ValueError("member requires a content SHA-256")
        self.seen.add(key)
        stable_id = "yodas:" + digest(
            [
                self.identity["repository"],
                self.identity["revision"],
                archive,
                native,
            ]
        )
        return {
            "sample_id": stable_id,
            "native_key": native,
            "sidecar_key": key,
            "sha256": sha256,
            "estimated_seconds": self.estimates[key],
        }

    def __iter__(self) -> Iterator[Sample]:
        for index in range(len(self.dataset)):
            try:
                sample = self.dataset[index]
            except EmptyAudio as error:
                record = self.member(error.archive, error.key, error.sha256)
                self.records.append(
                    {
                        **record,
                        "status": "rejected",
                        "reason": error.reason,
                        "evidence": error.evidence,
                    }
                )
                continue
            item = sample[AUDIO]
            if not isinstance(item, AudioItem):
                raise TypeError("YODAS requires canonical default audio")
            labels = item.meta[AudioMeta.LABELS]
            record = self.member(
                labels["yodas_archive"], labels["yodas_key"], labels["yodas_sha256"]
            )
            batch = audio_collate([sample], sample_rate=self.sample_rate, channels=1)
            waveform = batch.waveform[0].contiguous()
            frames = waveform.shape[-1]
            if frames <= 0:
                raise ValueError("normalization produced empty audio")
            duration = frames / self.sample_rate
            self.ids.append(record["sample_id"])
            self.durations.append(duration)
            self.records.append(
                {**record, "status": "retained", "frames": frames, "sample_rate": self.sample_rate}
            )
            yield {
                AUDIO: AudioItem(
                    views={AudioView.WAVEFORM: (waveform, self.sample_rate)},
                    meta={AudioMeta.DURATION: duration},
                )
            }
            if (index + 1) % 100 == 0:
                LOG.info("archive rows examined=%s retained=%s", index + 1, len(self.ids))
        if self.seen != set(self.estimates):
            raise ValueError("native members do not cover the duration sidecar")
        if not self.ids:
            raise ValueError("no nonempty audio remains; no training chunk can be published")


def stage_archive(
    disk: VirtualDisk,
    *,
    inventory: Path,
    inventory_sha256: str,
    archive: str,
    sidecar: Path,
    sample_rate: int = 16000,
    minimum_samples: int | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    identity, estimates = read_selection(inventory, inventory_sha256, archive, sidecar)
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    identity = {**identity, "sample_rate": sample_rate, "channels": 1}
    input_id = digest(identity)
    with disk.staging(input_id) as stage:
        source = stage.prepare(
            YODAS(archive=archive, repository=identity["repository"], revision=identity["revision"])
        )
        prepared = time.perf_counter()
        waveforms = Normalized(source, identity, estimates, sample_rate)
        canonical = stage.path / "canonical"
        DatasetWriter(
            canonical,
            dataset_id="yodas-normalized",
            provenance={
                "input_id": input_id,
                "provider_id": POLICY,
                "output_id": f"waveform:{sample_rate}:mono",
            },
        ).write(waveforms)
        normalized = time.perf_counter()
        stage.check_capacity()
        with AnyDataset.from_store(canonical) as stored:
            universe = stored.universe_id()
            if not isinstance(universe, str) or stored.sample_ids(range(len(stored))) != tuple(
                waveforms.ids
            ):
                raise ValueError("canonical store identity or stable IDs differ")
        audit = {
            "version": 1,
            "identity": identity,
            "canonical_identity": universe,
            "examined": len(waveforms.records),
            "retained": len(waveforms.ids),
            "rejected": len(waveforms.records) - len(waveforms.ids),
            "records": waveforms.records,
            "estimated_seconds": str(sum((Decimal(x) for x in estimates.values()), Decimal(0))),
            "measured_frames": sum(
                row["frames"] for row in waveforms.records if row["status"] == "retained"
            ),
            "hours_semantics": "sample-summed, not content-deduplicated",
        }
        audit["measured_seconds"] = audit["measured_frames"] / sample_rate
        audit["duration_delta_seconds"] = str(
            Decimal(audit["measured_frames"]) / Decimal(sample_rate)
            - Decimal(audit["estimated_seconds"])
        )
        audit_sha = digest(audit)
        audit_key = f"yodas-audit-{audit_sha}"
        existing = disk.get_metadata(audit_key)
        if existing is None:
            disk.put_metadata(audit_key, audit)
        elif existing != audit:
            raise ValueError("immutable audit differs")
        audit_path = stage.path / "audit.json"
        write_json(audit_path, audit)
        selection = Selection(
            f"yodas-canonical:{audit_sha}",
            universe,
            tuple(range(len(waveforms.ids))),
            tuple(waveforms.ids),
            tuple(waveforms.durations),
            sample_rate,
        )
        selection_path = stage.path / "selection.json"
        write_json(selection_path, {"version": 1, **asdict(selection)})
        receipt = produce(
            selection_path,
            stage.path / "chunk",
            source_root=canonical,
            audit_path=audit_path,
            minimum_samples=minimum_samples,
        )
        with_source = AudioChunks(stage.path / "chunk").load(minimum_samples=minimum_samples)
        with_source.dataset.close()
        produced = time.perf_counter()
    return {
        "audit_key": audit_key,
        "audit_sha256": audit_sha,
        "examined": audit["examined"],
        "retained": audit["retained"],
        "rejected": audit["rejected"],
        "measured_seconds": audit["measured_seconds"],
        "estimated_seconds": audit["estimated_seconds"],
        "receipt": receipt,
        "prepare_seconds": prepared - started,
        "normalize_store_seconds": normalized - prepared,
        "chunk_copy_audit_seconds": produced - normalized,
        "cleanup_seconds": time.perf_counter() - produced,
        "peak_observed_bytes": stage.peak_observed_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--minimum-samples", type=int)
    parser.add_argument("--slot-bytes", type=int, default=64 * 1024**2)
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    if args.rounds <= 0:
        parser.error("rounds must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    with VirtualDisk(args.root, slot_bytes=args.slot_bytes) as disk:
        expected = None
        for _ in range(args.rounds):
            result = stage_archive(
                disk,
                inventory=args.inventory,
                inventory_sha256=args.inventory_sha256,
                archive=args.archive,
                sidecar=args.sidecar,
                sample_rate=args.sample_rate,
                minimum_samples=args.minimum_samples,
            )
            if expected is not None and expected != result["audit_sha256"]:
                raise ValueError("repeated archive changed audit identity")
            expected = result["audit_sha256"]
            status = disk.rotate()
            print(
                json.dumps(
                    {**result, "active_chunk": str(status.active_path / "chunk")}, sort_keys=True
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
