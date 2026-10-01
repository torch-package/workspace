"""Import one frozen YODAS archive with explicit, identity-bound exclusions.

The existing VirtualDisk owns all source/output lifetimes. Fixed-slot metadata
retains the deterministic audit; AudioChunks holds a hash-bound copy. This first
bridge can write a final store directly or retain the two-store comparison path.
No corpus discovery, training, quality filtering or implicit retry occurs here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import torch
from anydataset import AnyDataset
from anydataset.dataset.morphology import audio_collate
from anydataset.presets import YODAS
from anydataset.presets.yodas import EmptyAudio
from anydataset.store import DatasetWriter
from anydataset.types import AudioItem, AudioMeta, AudioView, Modality, Role, Sample
from anydataset.virtual_disk import VirtualDisk

from scripts.anydataset_store.audio_chunks import ProductionTiming, produce, seal
from zhuyin.datasets.audio_chunks import AudioChunks, Selection

LOG = logging.getLogger(__name__)
AUDIO = (Role.DEFAULT, Modality.AUDIO)
POLICY = "yodas-empty-pcm-v1"
MISSING_POLICY = "yodas-missing-source-member-v1"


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
        timing: ProductionTiming | None = None,
        *,
        content_digest: bool = False,
        missing_members: Sequence[str] = (),
    ) -> None:
        self.dataset, self.identity, self.estimates = dataset, identity, estimates
        self.sample_rate = sample_rate
        self.missing_members = tuple(missing_members)
        self.ids: list[str] = []
        self.durations: list[float] = []
        self.records: list[dict[str, Any]] = []
        self.digest = hashlib.sha256() if content_digest else None
        self.seen: set[str] = set()
        self.timing = timing if timing is not None else ProductionTiming()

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

    def read(self, index: int) -> Sample | None:
        try:
            with self.timing.measure("source_read"):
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
            return None
        item = sample[AUDIO]
        if not isinstance(item, AudioItem):
            raise TypeError("YODAS requires canonical default audio")
        labels = item.meta[AudioMeta.LABELS]
        record = self.member(labels["yodas_archive"], labels["yodas_key"], labels["yodas_sha256"])
        with self.timing.measure("normalize"):
            batch = audio_collate([sample], sample_rate=self.sample_rate, channels=1)
            waveform = batch.waveform[0].contiguous()
        if self.digest is not None:
            with self.timing.measure("digest"):
                self.digest.update(
                    json.dumps(
                        [record["sample_id"], list(waveform.shape), self.sample_rate]
                    ).encode()
                )
                self.digest.update(waveform.numpy().tobytes())
        frames = waveform.shape[-1]
        if frames <= 0:
            raise ValueError("normalization produced empty audio")
        duration = frames / self.sample_rate
        self.ids.append(record["sample_id"])
        self.durations.append(duration)
        self.records.append(
            {**record, "status": "retained", "frames": frames, "sample_rate": self.sample_rate}
        )
        return {
            AUDIO: AudioItem(
                views={AudioView.WAVEFORM: (waveform, self.sample_rate)},
                meta={AudioMeta.DURATION: duration},
            )
        }

    def __iter__(self) -> Iterator[Sample]:
        for index in range(len(self.dataset)):
            with self.timing.measure("row"):
                sample = self.read(index)
            if sample is None:
                continue
            yield sample
            if (index + 1) % 100 == 0:
                LOG.info("archive rows examined=%s retained=%s", index + 1, len(self.ids))
        missing = set(self.estimates) - self.seen
        if missing != set(self.missing_members):
            raise ValueError(
                "native members do not cover the duration sidecar: "
                f"unexpected_missing={sorted(missing - set(self.missing_members))!r} "
                f"declared_but_present={sorted(set(self.missing_members) - missing)!r}"
            )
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
    manifests: Path | None = None,
    profile: bool = False,
    single_store: bool = False,
    missing_members: Sequence[str] = (),
) -> dict[str, Any]:
    started = time.perf_counter()
    timing = ProductionTiming(profile)
    identity, estimates = read_selection(inventory, inventory_sha256, archive, sidecar)
    if isinstance(missing_members, (str, bytes)) or any(
        not isinstance(key, str) or key not in estimates for key in missing_members
    ):
        raise ValueError("missing members must be a sequence of duration sidecar keys")
    if len(set(missing_members)) != len(missing_members):
        raise ValueError("missing members must be unique")
    missing_members = tuple(sorted(missing_members))
    if missing_members:
        identity = {
            **identity,
            "policy": MISSING_POLICY,
            "missing_members": list(missing_members),
        }
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if manifests is not None and minimum_samples is None:
        raise ValueError("durable training manifests require an explicit minimum_samples")
    if manifests is not None and manifests.resolve().is_relative_to(disk.root):
        raise ValueError("durable manifests must be outside the rotating ring")
    identity = {**identity, "sample_rate": sample_rate, "channels": 1}
    if single_store:
        identity["production"] = "single-store-v1"
    input_id = digest(identity)
    with disk.staging(input_id) as stage:
        LOG.info("staging archive=%s chunk=%s pid=%s", archive, input_id, os.getpid())
        source = stage.prepare(
            YODAS(archive=archive, repository=identity["repository"], revision=identity["revision"])
        )
        prepared = time.perf_counter()
        waveforms = Normalized(
            source,
            identity,
            estimates,
            sample_rate,
            timing,
            content_digest=single_store,
            missing_members=missing_members,
        )
        canonical = stage.path / "chunk/store" if single_store else stage.path / "canonical"
        with timing.measure("store"):
            DatasetWriter(
                canonical,
                dataset_id="yodas-single-store" if single_store else "yodas-normalized",
                provenance={
                    "input_id": input_id,
                    "provider_id": (
                        f"{identity['policy']}:single-store-v1"
                        if single_store
                        else identity["policy"]
                    ),
                    "output_id": f"waveform:{sample_rate}:mono",
                },
            ).write(waveforms, profile=profile)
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
        if missing_members:
            audit["sidecar_rows"] = len(estimates)
            audit["missing_members"] = [
                {
                    "sidecar_key": key,
                    "reason": "missing_source_member_v1",
                    "estimated_seconds": estimates[key],
                }
                for key in missing_members
            ]
            audit["missing_estimated_seconds"] = str(
                sum((Decimal(estimates[key]) for key in missing_members), Decimal(0))
            )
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
        audited = time.perf_counter()
        if single_store:
            assert waveforms.digest is not None
            receipt = seal(
                selection_path,
                stage.path / "chunk",
                durations=waveforms.durations,
                artifact_sha256=waveforms.digest.hexdigest(),
                audit_path=audit_path,
                minimum_samples=minimum_samples,
            )
        else:
            receipt = produce(
                selection_path,
                stage.path / "chunk",
                source_root=canonical,
                audit_path=audit_path,
                minimum_samples=minimum_samples,
                profile=profile,
            )
        copied = time.perf_counter()
        with_source = AudioChunks(stage.path / "chunk").load(minimum_samples=minimum_samples)
        with_source.dataset.close()
        if manifests is not None:
            # The copy alone does not certify readiness: scoped close/quota checks
            # still run on exit. Consumers must observe the matching ready slot.
            manifests.mkdir(parents=True, exist_ok=True)
            target = manifests / f"{input_id}.json"
            content = (stage.path / "chunk/training.json").read_bytes()
            if target.exists():
                if target.read_bytes() != content:
                    raise ValueError("durable training manifest differs")
            else:
                with target.open("xb") as stream:
                    stream.write(content)
                    stream.flush()
                    os.fsync(stream.fileno())
                directory = os.open(manifests, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
        produced = time.perf_counter()
    finished = time.perf_counter()
    if profile:
        timing.seconds.update(
            stage=finished - started,
            prepare=prepared - started,
            normalize_store=normalized - prepared,
            audit_selection=audited - normalized,
            chunk=copied - audited,
            verify_manifest=produced - copied,
            cleanup=finished - produced,
        )
        timing.log(
            "yodas",
            store_other=("store", "row"),
            row_other=("row", "source_read", "normalize", "digest"),
            normalize_store_other=("normalize_store", "store"),
        )
    return {
        "chunk_id": input_id,
        "archive": archive,
        "pid": os.getpid(),
        "stage_seconds": finished - started,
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
        "cleanup_seconds": finished - produced,
        "peak_observed_bytes": stage.peak_observed_bytes,
    }


def stage_archives(
    disk: VirtualDisk,
    *,
    inventory: Path,
    inventory_sha256: str,
    archives: Sequence[str],
    sidecars: Sequence[Path],
    manifests: Path,
    minimum_samples: int,
    wait_timeout_seconds: float,
    sample_rate: int = 16000,
    poll_seconds: float = 1,
    profile: bool = False,
    single_store: bool = False,
) -> Iterator[dict[str, Any]]:
    """Finite external-consumer gate: reuse this process, never rotate a slot.

    Exactly one producer and one consumer must own a fresh ring. External job
    supervision bounds production/cancellation; this iterator only bounds the
    wait for consumer rotation. A failed stage never yields a success record.
    """
    if not archives or len(archives) != len(sidecars) or len(set(archives)) != len(archives):
        raise ValueError("archives must be nonempty, unique and paired with sidecars")
    if any(not math.isfinite(x) or x <= 0 for x in (wait_timeout_seconds, poll_seconds)):
        raise ValueError("consumer wait and poll bounds must be positive and finite")
    state = disk.status()
    if state.generation != 0 or state.active_chunk is not None or state.prefetch_chunk is not None:
        raise ValueError("external-consumer production requires a fresh empty ring")
    previous: str | None = None
    for index, (archive, sidecar) in enumerate(zip(archives, sidecars, strict=True)):
        waiting = time.perf_counter()
        if previous is not None:
            LOG.info("waiting for consumer rotation: chunk=%s", previous)
            while True:
                state = disk.status()
                if state.active_chunk == previous and state.generation == index:
                    if state.prefetch_ready:
                        raise ValueError("unexpected second producer in external-consumer ring")
                    break
                if state.generation != index - 1 or (
                    state.prefetch_ready and state.prefetch_chunk != previous
                ):
                    raise ValueError("external-consumer ring changed outside the declared sequence")
                remaining = wait_timeout_seconds - (time.perf_counter() - waiting)
                if remaining <= 0:
                    raise TimeoutError(f"consumer did not rotate chunk {previous}")
                time.sleep(min(poll_seconds, remaining))
        wait_seconds = time.perf_counter() - waiting
        result = stage_archive(
            disk,
            inventory=inventory,
            inventory_sha256=inventory_sha256,
            archive=archive,
            sidecar=sidecar,
            sample_rate=sample_rate,
            minimum_samples=minimum_samples,
            manifests=manifests,
            profile=profile,
            single_store=single_store,
        )
        previous = result["chunk_id"]
        yield {**result, "index": index, "consumer_wait_seconds": wait_seconds}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--archive", action="append", required=True)
    parser.add_argument("--sidecar", type=Path, action="append", required=True)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--minimum-samples", type=int)
    parser.add_argument("--slot-bytes", type=int, default=64 * 1024**2)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument(
        "--missing-member",
        action="append",
        default=[],
        help="Explicit sidecar key proven absent from this archive; repeat per key. Single archive only.",
    )
    parser.add_argument(
        "--profile", action="store_true", help="log inclusive production wall spans"
    )
    parser.add_argument(
        "--single-store",
        action="store_true",
        help="write one final store with distinct production identity",
    )
    parser.add_argument("--external-consumer", action="store_true")
    parser.add_argument("--manifests", type=Path)
    parser.add_argument("--consumer-timeout-seconds", type=float, default=1800)
    args = parser.parse_args()
    if args.rounds <= 0:
        parser.error("rounds must be positive")
    if args.external_consumer and args.missing_member:
        parser.error("missing-member requires standalone single-archive mode")
    if args.external_consumer:
        if args.rounds != 1 or args.manifests is None or args.minimum_samples is None:
            parser.error("external-consumer requires rounds1, manifests and minimum-samples")
    elif len(args.archive) != 1 or len(args.sidecar) != 1 or args.manifests is not None:
        parser.error("multiple archives/durable manifests require external-consumer mode")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    LOG.info(
        "producer runtime ready: pid=%s torch_threads=%s", os.getpid(), torch.get_num_threads()
    )
    with VirtualDisk(args.root, slot_bytes=args.slot_bytes, lock_wait_timeout=30) as disk:
        if args.external_consumer:
            for result in stage_archives(
                disk,
                inventory=args.inventory,
                inventory_sha256=args.inventory_sha256,
                archives=args.archive,
                sidecars=args.sidecar,
                manifests=cast(Path, args.manifests),
                sample_rate=args.sample_rate,
                minimum_samples=args.minimum_samples,
                wait_timeout_seconds=args.consumer_timeout_seconds,
                profile=args.profile,
                single_store=args.single_store,
            ):
                print(json.dumps(result, sort_keys=True), flush=True)
            return
        expected = None
        for _ in range(args.rounds):
            result = stage_archive(
                disk,
                inventory=args.inventory,
                inventory_sha256=args.inventory_sha256,
                archive=args.archive[0],
                sidecar=args.sidecar[0],
                sample_rate=args.sample_rate,
                minimum_samples=args.minimum_samples,
                profile=args.profile,
                single_store=args.single_store,
                missing_members=args.missing_member,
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
