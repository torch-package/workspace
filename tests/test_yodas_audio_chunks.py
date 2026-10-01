from __future__ import annotations

import hashlib
import io
import json
import logging
import tarfile
import wave
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from anydataset.types import AudioItem
from anydataset.virtual_disk import VirtualDisk

from scripts.anydataset_store.audio_chunks import ProductionTiming
from scripts.yodas.audio_chunks import (
    Normalized,
    digest,
    read_selection,
    stage_archive,
    stage_archives,
)
from zhuyin.datasets.audio_chunks import AudioChunks, TrainingSelection


def wav(frames: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(((np.arange(frames) * 7919 % 65536) - 32768).astype("<i2").tobytes())
    return buffer.getvalue()


@pytest.fixture
def selected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def build(members=None, estimates=None, directory="00000000", native_paths=None):
        members = (
            members
            if members is not None
            else {"a": wav(1000), "empty": wav(0), "b": wav(860), "duplicate": wav(860)}
        )
        if estimates is None:
            estimates = {name: 2 for name in members}
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            for name, payload in members.items():
                native = (native_paths or {}).get(name, f"./{directory}/{name}.wav")
                info = tarfile.TarInfo(native)
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
        payload = buffer.getvalue()

        class Files:
            def __init__(self, **kwargs):
                pass

            def info(self, path):
                return {
                    "size": len(payload),
                    "lfs": {"sha256": hashlib.sha256(payload).hexdigest()},
                }

            def open(self, *args, **kwargs):
                return io.BytesIO(payload)

        monkeypatch.setattr("huggingface_hub.HfFileSystem", Files)
        sidecar = tmp_path / "duration.txt"
        sidecar.write_text("".join(f"{key} {value}\n" for key, value in estimates.items()))
        body = sidecar.read_bytes()
        inventory = tmp_path / "inventory.json"
        inventory.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "dataset": "YODAS",
                    "selection_complete": False,
                    "source": {"repository": "espnet/yodas", "resolved_revision": "a" * 40},
                    "archives": [
                        {
                            "archive_id": "aa000/00000000",
                            "audio_path": "data/aa000/audio/00000000.tar.gz",
                            "duration_path": "data/aa000/duration/00000000.txt",
                            "duration_bytes": len(body),
                            "duration_sha256": hashlib.sha256(body).hexdigest(),
                            "sidecar_rows": len(estimates),
                        }
                    ],
                }
            )
        )
        return {
            "inventory": inventory,
            "inventory_sha256": hashlib.sha256(inventory.read_bytes()).hexdigest(),
            "archive": "aa000/00000000",
            "sidecar": sidecar,
        }

    return build


@pytest.mark.parametrize("single_store", [False, True])
def test_training_view_keeps_native_source_and_audit_across_regeneration(
    tmp_path, selected, single_store
):
    args = selected(
        members={"short": wav(399), "boundary": wav(400), "empty": wav(0), "long": wav(800)}
    )
    with VirtualDisk(tmp_path / "ring", slot_bytes=16 * 1024**2) as disk:
        first = stage_archive(disk, **args, single_store=single_store)
        status = disk.rotate()
        raw = AudioChunks(status.active_path / "chunk").load()
        raw_ids = raw.dataset.sample_ids(range(3))
        raw.dataset.close()
        audit = disk.get_metadata(first["audit_key"])
        second = stage_archive(disk, **args, single_store=single_store, minimum_samples=400)
        assert second["audit_sha256"] == first["audit_sha256"]
        assert second["receipt"] == first["receipt"]
        assert disk.get_metadata(first["audit_key"]) == audit
        status = disk.rotate()
        chunk = status.active_path / "chunk"
        manifest = (chunk / "training.json").read_bytes()
        training = TrainingSelection.load(chunk / "training.json")
        assert training.samples == (400, 800)
        assert training.excluded[0]["samples"] == 399
        view = AudioChunks(chunk).load(minimum_samples=400)
        assert view.dataset.sample_ids(range(2)) == raw_ids[1:]
        view.dataset.close()
        third = stage_archive(disk, **args, single_store=single_store, minimum_samples=400)
        assert third["receipt"] == first["receipt"]
        status = disk.rotate()
        assert (status.active_path / "chunk/training.json").read_bytes() == manifest


@pytest.mark.parametrize("single_store", [False, True])
def test_all_short_training_archive_fails_without_ready_slot(tmp_path, selected, single_store):
    args = selected(members={"short": wav(160), "still_short": wav(399)})
    with VirtualDisk(tmp_path / "ring", slot_bytes=16 * 1024**2) as disk:
        with pytest.raises(ValueError, match="no samples meet training minimum"):
            stage_archive(disk, **args, single_store=single_store, minimum_samples=400)
        assert not disk.status().prefetch_ready


@pytest.mark.parametrize("single_store", [False, True])
def test_external_manifest_is_exact_and_failed_copy_never_ready(tmp_path, selected, single_store):
    args = selected()
    manifests = tmp_path / "manifests"
    with VirtualDisk(tmp_path / "ring", slot_bytes=16 * 1024**2) as disk:
        result = stage_archive(
            disk, **args, single_store=single_store, minimum_samples=400, manifests=manifests
        )
        status = disk.status()
        assert status.active_chunk is None and status.prefetch_ready
        target = manifests / f"{result['chunk_id']}.json"
        content = target.read_bytes()
        assert content == (status.prefetch_path / "chunk/training.json").read_bytes()
        disk.rotate()
        stage_archive(
            disk, **args, single_store=single_store, minimum_samples=400, manifests=manifests
        )
        assert target.read_bytes() == content
        disk.rotate()
        target.write_text("{}")
        with pytest.raises(ValueError, match="durable training manifest differs"):
            stage_archive(
                disk, **args, single_store=single_store, minimum_samples=400, manifests=manifests
            )
        assert not disk.status().prefetch_ready


def test_external_manifest_cannot_live_in_ring(tmp_path, selected):
    with VirtualDisk(tmp_path / "ring", slot_bytes=16 * 1024**2) as disk:
        with pytest.raises(ValueError, match="outside"):
            stage_archive(disk, **selected(), minimum_samples=400, manifests=disk.root / "copies")
        assert not disk.status().prefetch_ready


def test_external_sequence_wait_releases_locks_and_preserves_order(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    calls = []
    waiting = Event()
    with VirtualDisk(tmp_path / "ring", slot_bytes=1024**2) as disk:
        status = disk.status

        def observed():
            current = status()
            if current.prefetch_ready:
                waiting.set()
            return current

        monkeypatch.setattr(disk, "status", observed)

        def produce(disk, *, archive, **kwargs):
            calls.append(archive)
            with disk.staging(archive) as stage:
                (stage.path / "payload").write_text(archive)
            return {"chunk_id": archive}

        monkeypatch.setattr("scripts.yodas.audio_chunks.stage_archive", produce)
        stream = stage_archives(
            disk,
            inventory=tmp_path / "unused",
            inventory_sha256="a" * 64,
            archives=["first", "second", "third"],
            sidecars=[tmp_path] * 3,
            manifests=tmp_path / "manifests",
            minimum_samples=400,
            wait_timeout_seconds=2,
            poll_seconds=0.01,
        )
        assert next(stream)["chunk_id"] == "first"
        assert status().active_chunk is None
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(next, stream)
            assert waiting.wait(1) and not pending.done()
            disk.rotate()
            # Producer can stage next while the consumer holds an active lease.
            with disk.acquire_active():
                assert pending.result(timeout=2)["chunk_id"] == "second"
            disk.rotate()
            assert next(stream)["chunk_id"] == "third"
        assert calls == ["first", "second", "third"]
        with pytest.raises(StopIteration):
            next(stream)


def test_external_sequence_duplicate_nonempty_and_timeout_fail_closed(tmp_path, monkeypatch):
    with VirtualDisk(tmp_path / "ring", slot_bytes=1024**2) as disk:
        kwargs: dict[str, Any] = dict(
            inventory=tmp_path / "unused",
            inventory_sha256="a" * 64,
            sidecars=[tmp_path] * 2,
            manifests=tmp_path / "manifests",
            minimum_samples=400,
            wait_timeout_seconds=0.02,
            poll_seconds=0.01,
        )
        with pytest.raises(ValueError, match="unique"):
            next(stage_archives(disk, archives=["same", "same"], **kwargs))

        def produce(disk, *, archive, **kwargs):
            with disk.staging(archive) as stage:
                (stage.path / "payload").write_text(archive)
            return {"chunk_id": archive}

        monkeypatch.setattr("scripts.yodas.audio_chunks.stage_archive", produce)
        stream = stage_archives(disk, archives=["first", "second"], **kwargs)
        next(stream)
        with pytest.raises(TimeoutError, match="consumer did not rotate"):
            next(stream)
        assert disk.status().prefetch_chunk == "first"
        with pytest.raises(ValueError, match="fresh empty ring"):
            next(stage_archives(disk, archives=["first", "second"], **kwargs))


@pytest.mark.parametrize("directory", ["00000000", "00000003"])
@pytest.mark.parametrize("single_store", [False, True])
def test_real_tar_audited_roundtrip_repeat_identity_and_metadata_only_load(
    tmp_path, selected, monkeypatch, directory, single_store
):
    args = selected(directory=directory)
    disk = VirtualDisk(tmp_path / "ring", slot_bytes=16 * 1024**2)
    first = stage_archive(disk, **args, single_store=single_store)
    assert (first["examined"], first["retained"], first["rejected"]) == (4, 3, 1)
    assert first["measured_seconds"] == (1000 + 860 + 860) / 16000
    audit = disk.get_metadata(first["audit_key"])
    assert audit["records"][1]["reason"] == "empty_pcm_v1"
    assert audit["records"][2]["sha256"] == audit["records"][3]["sha256"]
    assert audit["records"][2]["sample_id"] != audit["records"][3]["sample_id"]
    assert all(row["native_key"].startswith(f"./{directory}/") for row in audit["records"])
    status = disk.rotate()
    initial = AudioChunks(status.active_path / "chunk").load()
    ids = initial.dataset.sample_ids(range(3))
    np.testing.assert_array_equal(np.load(initial.durations), np.array([1000, 860, 860]) / 16000)
    initial.dataset.close()
    second = stage_archive(disk, **args, single_store=single_store)
    assert second["audit_sha256"] == first["audit_sha256"]
    assert second["receipt"] == first["receipt"]
    status = disk.rotate()
    assert not (status.active_path / ".sources").exists()
    assert disk.get_metadata(first["audit_key"]) == audit

    def forbidden(*args, **kwargs):
        raise AssertionError("ready open decoded audio")

    monkeypatch.setattr(AudioItem, "waveform", forbidden)
    prepared = AudioChunks(status.active_path / "chunk").load()
    assert prepared.dataset.sample_ids(range(3)) == ids
    prepared.dataset.close()
    (status.active_path / "chunk" / "audit.json").write_text("{}")
    with pytest.raises(ValueError, match="audit"):
        AudioChunks(status.active_path / "chunk").load()


@pytest.mark.parametrize(
    "damage", ["inventory", "sidecar", "missing", "extra", "unknown", "audit-write"]
)
@pytest.mark.parametrize("profile", [False, True])
@pytest.mark.parametrize("single_store", [False, True])
def test_failure_never_publishes_chunk(
    tmp_path, selected, monkeypatch, damage, profile, caplog, single_store
):
    args = selected(
        members={"a": b"not audio"} if damage == "unknown" else None,
        estimates={"a": 2}
        if damage == "missing"
        else ({"a": 2, "absent": 2} if damage == "extra" else None),
    )
    disk = VirtualDisk(tmp_path / "ring", slot_bytes=16 * 1024**2)
    if damage in {"inventory", "sidecar"}:
        args[damage].write_bytes(args[damage].read_bytes() + b" ")
    if damage == "audit-write":

        def fail(*args, **kwargs):
            raise OSError("audit write failed")

        monkeypatch.setattr(disk, "put_metadata", fail)
    with caplog.at_level(logging.INFO), pytest.raises((ValueError, RuntimeError, OSError)):
        stage_archive(disk, **args, single_store=single_store, profile=profile)
    assert not disk.status().prefetch_ready
    assert disk.status().active_chunk is None
    assert "production timing:" not in caplog.text


def test_profile_preserves_artifact_bytes_and_accounts_for_rows(tmp_path, selected, caplog):
    args = selected()
    names = (
        "selection.json",
        "audit.json",
        "receipt.json",
        "durations.npy",
        "training.json",
        "training-durations.npy",
    )
    with (
        caplog.at_level(logging.INFO),
        VirtualDisk(tmp_path / "ring", slot_bytes=16 * 1024**2) as disk,
    ):
        baseline = stage_archive(disk, **args, minimum_samples=400)
        status = disk.rotate()
        artifacts = {name: (status.active_path / "chunk" / name).read_bytes() for name in names}
        assert "production timing:" not in caplog.text
        assert "writer timing:" not in caplog.text
        profiled = stage_archive(disk, **args, minimum_samples=400, profile=True)
        status = disk.rotate()
        assert artifacts == {
            name: (status.active_path / "chunk" / name).read_bytes() for name in names
        }
        for key in ("receipt", "audit_sha256", "examined", "retained", "rejected"):
            assert baseline[key] == profiled[key]
    profiles = {
        value["workflow"]: value
        for record in caplog.records
        if record.getMessage().startswith("production timing: ")
        for value in [json.loads(record.getMessage().removeprefix("production timing: "))]
    }
    assert set(profiles) == {"yodas", "audio-chunk"}
    writers = [
        json.loads(record.getMessage().removeprefix("writer timing: "))
        for record in caplog.records
        if record.getMessage().startswith("writer timing: ")
    ]
    assert [value["dataset_id"] for value in writers] == ["yodas-normalized", "audio-chunk"]
    for value in writers:
        assert value["status"] == "ok" and value["complete"]
        assert value["spans"]["write/records/serialize"]["calls"] == 3
        assert value["spans"]["write/records/tar_append"]["calls"] == 3
    assert profiles["yodas"]["calls"] == {
        "store": 1,
        "row": 4,
        "source_read": 4,
        "normalize": 3,
    }
    assert profiles["audio-chunk"]["calls"] == {
        "store": 1,
        "row": 3,
        "lookup": 3,
        "payload_normalize": 3,
        "digest": 3,
    }
    for profile in profiles.values():
        assert min(profile["residual_seconds"].values()) >= -1e-8
        for name in profile["calls"]:
            assert 0 <= profile["first_seconds"][name] <= profile["max_seconds"][name]
            assert profile["max_seconds"][name] <= profile["seconds"][name]
    seconds = profiles["yodas"]["seconds"]
    assert seconds["stage"] == pytest.approx(
        sum(
            seconds[name]
            for name in (
                "prepare",
                "normalize_store",
                "audit_selection",
                "chunk",
                "verify_manifest",
                "cleanup",
            )
        )
    )


@pytest.mark.parametrize("early_close", [False, True])
def test_normalized_row_timing_excludes_writer_and_generator_close(monkeypatch, early_close):
    clock = [0.0]
    monkeypatch.setattr("scripts.anydataset_store.audio_chunks.time.perf_counter", lambda: clock[0])
    source = MagicMock()
    source.__len__.return_value = 2
    timing = ProductionTiming(True)
    rows = Normalized(source, {}, {"a": "1", "b": "1"}, 16000, timing)
    rows.ids = ["a", "b"]
    rows.seen = {"a", "b"}

    def read(index):
        clock[0] += 2.0
        return {}

    monkeypatch.setattr(rows, "read", read)
    iterator = iter(rows)
    assert isinstance(iterator, Generator)
    with timing.measure("store"):
        next(iterator)
        clock[0] += 100
        if early_close:
            iterator.close()
        else:
            next(iterator)
            clock[0] += 100
            with pytest.raises(StopIteration):
                next(iterator)
    assert timing.seconds == {"row": 2 if early_close else 4, "store": 102 if early_close else 204}
    assert timing.first_seconds["row"] == timing.max_seconds["row"] == 2


def test_source_based_ids_do_not_depend_on_exclusion_position(tmp_path, selected):
    args = selected()
    disk = VirtualDisk(tmp_path / "ring", slot_bytes=16 * 1024**2)
    first = stage_archive(disk, **args)
    ids = {
        r["native_key"]: r["sample_id"] for r in disk.get_metadata(first["audit_key"])["records"]
    }
    disk.rotate()
    args = selected(
        members={"empty": wav(160), "duplicate": wav(860), "a": wav(1000), "b": wav(860)}
    )
    second = stage_archive(disk, **args)
    other = {
        r["native_key"]: r["sample_id"] for r in disk.get_metadata(second["audit_key"])["records"]
    }
    assert other == ids
    assert second["audit_sha256"] != first["audit_sha256"]


def test_duplicate_duration_keys_fail_before_source_prepare(tmp_path, selected):
    args = selected()
    document = json.loads(args["inventory"].read_bytes())
    body = b"a 2\na 2\n"
    args["sidecar"].write_bytes(body)
    document["archives"][0].update(
        duration_bytes=len(body), duration_sha256=hashlib.sha256(body).hexdigest(), sidecar_rows=2
    )
    args["inventory"].write_text(json.dumps(document))
    args["inventory_sha256"] = hashlib.sha256(args["inventory"].read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="duplicate"):
        read_selection(**args)


def test_member_joins_sidecar_without_rewriting_native_identity():
    identity = {
        "repository": "espnet/yodas",
        "revision": "a" * 40,
        "archive": "ar000/00000015",
        "audio_path": "data/ar000/audio/00000015.tar.gz",
    }
    normalized = Normalized(Mock(), identity, {"a": "1"}, 16000)
    native = "./00000003/a"
    record = normalized.member(identity["audio_path"], native, "b" * 64)
    assert record["native_key"] == native
    assert record["sidecar_key"] == "a"
    assert record["sample_id"] == "yodas:" + digest(
        [identity["repository"], identity["revision"], identity["audio_path"], native]
    )
    with pytest.raises(ValueError, match="duplicate"):
        normalized.member(identity["audio_path"], "./00000004/a", "b" * 64)


@pytest.mark.parametrize(
    "native",
    [
        "a",
        "00000003/a",
        "./3/a",
        "/00000003/a",
        "./00000003/",
        "./00000003/../a",
        "./00000003/nested/a",
        "./00000003/..",
        "./00000003/a\\b",
        "./abcdefgh/a",
    ],
)
def test_member_rejects_unsupported_native_paths(native):
    identity = {"archive": "ar000/00000015", "audio_path": "data/ar000/audio/00000015.tar.gz"}
    normalized = Normalized(Mock(), identity, {"a": "1"}, 16000)
    with pytest.raises(ValueError, match="unsupported native member path"):
        normalized.member(identity["audio_path"], native, "b" * 64)
    assert not normalized.seen


def test_member_rejects_wrong_outer_archive_with_diagnostic_context():
    identity = {"archive": "ar000/00000015", "audio_path": "data/ar000/audio/00000015.tar.gz"}
    normalized = Normalized(Mock(), identity, {"a": "1"}, 16000)
    with pytest.raises(ValueError, match="actual=.*00000003.*expected=.*00000015"):
        normalized.member("data/ar000/audio/00000003.tar.gz", "./00000003/a", "b" * 64)
    assert not normalized.seen


@pytest.mark.parametrize("damage", ["missing", "extra", "duplicate", "nested"])
def test_repacked_archive_still_requires_complete_unique_sidecar_join(tmp_path, selected, damage):
    members = {"a": wav(160), "b": wav(160)}
    estimates = {"a": 1, "b": 1}
    native_paths = None
    if damage == "missing":
        del members["b"]
    elif damage == "extra":
        members["c"] = wav(160)
    elif damage == "duplicate":
        native_paths = {"b": "./00000004/a.wav"}
    else:
        members["nested/c"] = wav(160)
    args = selected(
        members=members, estimates=estimates, directory="00000003", native_paths=native_paths
    )
    disk = VirtualDisk(tmp_path / "ring", slot_bytes=16 * 1024**2)
    with pytest.raises(ValueError):
        stage_archive(disk, **args)
    assert not disk.status().prefetch_ready
    assert disk.status().active_chunk is None


def test_single_store_matches_waveforms_and_costs_with_distinct_lineage(
    tmp_path, selected, monkeypatch
):
    from anydataset.store import DatasetWriter

    from scripts.yodas.audio_chunks import AUDIO

    args = selected(
        members={"short": wav(399), "boundary": wav(400), "empty": wav(0), "long": wav(800)}
    )
    writes = []
    original = DatasetWriter.write

    def observed(self, *args, **kwargs):
        writes.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DatasetWriter, "write", observed)
    artifacts = []
    for single in (False, True):
        before = len(writes)
        with VirtualDisk(tmp_path / str(single), slot_bytes=16 * 1024**2) as disk:
            result = stage_archive(disk, **args, minimum_samples=400, single_store=single)
            status = disk.rotate()
            assert (status.active_path / "canonical").exists() != single
            assert len(writes) - before == (1 if single else 2)
            chunk = status.active_path / "chunk"
            raw = AudioChunks(chunk).load()
            try:
                payloads = []
                for i in range(len(raw.dataset)):
                    item = raw.dataset[i][AUDIO]
                    assert isinstance(item, AudioItem)
                    payloads.append(item.waveform()[0].numpy().tobytes())
                ids = raw.dataset.sample_ids(range(len(raw.dataset)))
                costs = raw.durations.read_bytes()
            finally:
                raw.dataset.close()
            artifacts.append(
                (
                    result,
                    payloads,
                    ids,
                    costs,
                    TrainingSelection.load(chunk / "training.json"),
                    json.loads((chunk / "audit.json").read_text()),
                )
            )
    dual, single = artifacts
    assert dual[1:4] == single[1:4]
    assert any(dual[1][0])  # Non-silent PCM fixture exercises payload parity.
    assert dual[0]["receipt"]["artifact_sha256"] == single[0]["receipt"]["artifact_sha256"]
    assert dual[5]["records"] == single[5]["records"]
    assert dual[4].sample_ids == single[4].sample_ids
    assert dual[4].samples == single[4].samples == (400, 800)
    assert dual[4].excluded == single[4].excluded
    for key in ("chunk_id", "audit_sha256", "receipt"):
        assert dual[0][key] != single[0][key]
    assert dual[4] != single[4]


@pytest.mark.parametrize("single_store", [False, True])
def test_declared_missing_members_audit_and_repeat(tmp_path, selected, single_store):
    args = selected(
        members={"a": wav(800), "short": wav(399), "empty": wav(0)},
        estimates={"a": 1, "short": 1, "empty": 1, "gone-z": 0.08, "gone-a": 0.07},
    )
    sidecar = args["sidecar"].read_bytes()
    with VirtualDisk(tmp_path / "ring", slot_bytes=16 * 1024**2) as disk:
        with pytest.raises(ValueError, match="native members do not cover"):
            stage_archive(disk, **args, single_store=single_store)
        assert not disk.status().prefetch_ready
        first = stage_archive(
            disk,
            **args,
            single_store=single_store,
            minimum_samples=400,
            missing_members=["gone-z", "gone-a"],
        )
        audit = disk.get_metadata(first["audit_key"])
        assert (audit["examined"], audit["retained"], audit["rejected"]) == (3, 2, 1)
        assert audit["sidecar_rows"] == 5
        assert audit["missing_members"] == [
            {"sidecar_key": key, "reason": "missing_source_member_v1", "estimated_seconds": seconds}
            for key, seconds in (("gone-a", "0.07"), ("gone-z", "0.08"))
        ]
        assert audit["missing_estimated_seconds"] == "0.15"
        assert audit["measured_frames"] == 1199
        assert audit["measured_seconds"] == 1199 / 16000
        assert audit["identity"]["policy"] == "yodas-missing-source-member-v1"
        assert audit["identity"]["missing_members"] == ["gone-a", "gone-z"]
        status = disk.rotate()
        training = TrainingSelection.load(status.active_path / "chunk/training.json")
        assert training.samples == (800,)
        assert len(training.excluded) == 1 and training.excluded[0]["samples"] == 399
        loaded = AudioChunks(status.active_path / "chunk").load(minimum_samples=400)
        assert len(loaded.dataset) == 1
        loaded.dataset.close()
        second = stage_archive(
            disk,
            **args,
            single_store=single_store,
            minimum_samples=400,
            missing_members=["gone-a", "gone-z"],
        )
        assert first["audit_sha256"] == second["audit_sha256"]
        assert first["receipt"] == second["receipt"]
        assert args["sidecar"].read_bytes() == sidecar


@pytest.mark.parametrize(
    "case", ["undeclared", "present", "unknown", "duplicate", "extra", "decode"]
)
def test_missing_policy_preserves_strict_checks(tmp_path, selected, case):
    members = {"a": wav(800)}
    estimates = {"a": 1, "absent": 1}
    declared = ["absent"]
    if case == "undeclared":
        estimates["another"] = 1
    elif case == "present":
        members["absent"] = wav(800)
    elif case == "unknown":
        declared = ["not-in-sidecar"]
    elif case == "duplicate":
        declared *= 2
    elif case == "extra":
        members["outside"] = wav(800)
    else:
        members["a"] = b"not audio"
    args = selected(members=members, estimates=estimates)
    with VirtualDisk(tmp_path / "ring", slot_bytes=16 * 1024**2) as disk:
        with pytest.raises((ValueError, RuntimeError)):
            stage_archive(disk, **args, missing_members=declared, single_store=True)
        assert not disk.status().prefetch_ready
        assert disk.status().active_chunk is None


def test_missing_policy_changes_lineage_not_sample_ids(tmp_path, selected):
    identities = []
    for missing in (False, True):
        estimates = {"a": 1, **({"absent": 0.1} if missing else {})}
        args = selected(members={"a": wav(800)}, estimates=estimates)
        with VirtualDisk(tmp_path / str(missing), slot_bytes=16 * 1024**2) as disk:
            result = stage_archive(disk, **args, missing_members=["absent"] if missing else [])
            identities.append((result, disk.get_metadata(result["audit_key"])))
    strict, declared = identities
    assert strict[1]["records"] == declared[1]["records"]
    assert strict[1]["identity"]["policy"] == "yodas-empty-pcm-v1"
    assert "missing_members" not in strict[1]
    for key in ("chunk_id", "audit_sha256", "receipt"):
        assert strict[0][key] != declared[0][key]


def test_cli_forwards_missing_members(tmp_path, monkeypatch, selected):
    import sys

    from scripts.yodas.audio_chunks import main

    args = selected(members={"a": wav(800)}, estimates={"a": 1, "absent": 0.08})
    root = tmp_path / "ring"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audio_chunks",
            "--root",
            str(root),
            "--inventory",
            str(args["inventory"]),
            "--inventory-sha256",
            args["inventory_sha256"],
            "--archive",
            args["archive"],
            "--sidecar",
            str(args["sidecar"]),
            "--slot-bytes",
            str(16 * 1024**2),
            "--missing-member",
            "absent",
            "--single-store",
        ],
    )
    main()
    with VirtualDisk(root, slot_bytes=16 * 1024**2) as disk, disk.acquire_active() as lease:
        audit = json.loads((lease.path / "chunk/audit.json").read_text())
        assert audit["missing_members"][0]["sidecar_key"] == "absent"
