from __future__ import annotations

import hashlib
import io
import json
import tarfile
import wave
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from anydataset.types import AudioItem
from anydataset.virtual_disk import VirtualDisk

from scripts.yodas.audio_chunks import Normalized, digest, read_selection, stage_archive
from zhuyin.datasets.audio_chunks import AudioChunks, TrainingSelection


def wav(frames: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\0\0" * frames)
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


def test_training_view_keeps_native_source_and_audit_across_regeneration(tmp_path, selected):
    args = selected(
        members={"short": wav(399), "boundary": wav(400), "empty": wav(0), "long": wav(800)}
    )
    with VirtualDisk(tmp_path / "ring", slot_bytes=16 * 1024**2) as disk:
        first = stage_archive(disk, **args)
        status = disk.rotate()
        raw = AudioChunks(status.active_path / "chunk").load()
        raw_ids = raw.dataset.sample_ids(range(3))
        raw.dataset.close()
        audit = disk.get_metadata(first["audit_key"])
        second = stage_archive(disk, **args, minimum_samples=400)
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
        third = stage_archive(disk, **args, minimum_samples=400)
        assert third["receipt"] == first["receipt"]
        status = disk.rotate()
        assert (status.active_path / "chunk/training.json").read_bytes() == manifest


def test_all_short_training_archive_fails_without_ready_slot(tmp_path, selected):
    args = selected(members={"short": wav(160), "still_short": wav(399)})
    with VirtualDisk(tmp_path / "ring", slot_bytes=16 * 1024**2) as disk:
        with pytest.raises(ValueError, match="no samples meet training minimum"):
            stage_archive(disk, **args, minimum_samples=400)
        assert not disk.status().prefetch_ready


@pytest.mark.parametrize("directory", ["00000000", "00000003"])
def test_real_tar_audited_roundtrip_repeat_identity_and_metadata_only_load(
    tmp_path, selected, monkeypatch, directory
):
    args = selected(directory=directory)
    disk = VirtualDisk(tmp_path / "ring", slot_bytes=16 * 1024**2)
    first = stage_archive(disk, **args)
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
    second = stage_archive(disk, **args)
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
def test_failure_never_publishes_chunk(tmp_path, selected, monkeypatch, damage):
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
    with pytest.raises((ValueError, RuntimeError, OSError)):
        stage_archive(disk, **args)
    assert not disk.status().prefetch_ready
    assert disk.status().active_chunk is None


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
