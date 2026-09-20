"""Maintenance respects immutable shards and existing lock owners."""

from __future__ import annotations

import stat

import pytest
import torch
from anytrain.audio.codec.shards import ShardWriter, atomic_json, read_index

from scripts.anydataset_store.maintenance import recover_pair, repair_permissions


def _store(root, count):
    with ShardWriter(root) as writer:
        for index in range(count):
            shard, digest = writer.write_shard({"value": torch.tensor([index])})
            writer.commit(
                [
                    {
                        "source_index": index,
                        "sample_id": f"s{index}",
                        "semantic_length": 1,
                        "shard": shard,
                        "sha256": digest,
                    }
                ]
            )


def test_pair_recovery_preserves_payloads_and_uses_committed_prefix(tmp_path):
    root = tmp_path / "pair"
    _store(root, 3)
    _store(root / "layers", 2)
    atomic_json(
        root / "paired-prefix.json", {"schema": "zhuyin-pre-vq-pair-v1", "completed_samples": 1}
    )
    files = {p: p.read_bytes() for p in root.rglob("*.pt")}
    result = recover_pair(root)
    assert result["before"] == (3, 2)
    assert result["completed_samples"] == 1
    assert len(read_index(root / "index.jsonl")) == 1
    assert len(read_index(root / "layers/index.jsonl")) == 1
    assert {p: p.read_bytes() for p in root.rglob("*.pt")} == files
    assert recover_pair(root)["completed_samples"] == 1


def test_pair_recovery_fails_fast_with_active_writer(tmp_path):
    _store(tmp_path, 1)
    _store(tmp_path / "layers", 1)
    with ShardWriter(tmp_path), pytest.raises(RuntimeError, match="active writer"):
        recover_pair(tmp_path)
    assert len(read_index(tmp_path / "index.jsonl")) == 1
    assert recover_pair(tmp_path)["completed_samples"] == 1


def test_pair_recovery_rejects_invalid_watermark_before_mutation(tmp_path):
    _store(tmp_path, 1)
    _store(tmp_path / "layers", 1)
    atomic_json(
        tmp_path / "paired-prefix.json", {"schema": "zhuyin-pre-vq-pair-v1", "completed_samples": 2}
    )
    before = (tmp_path / "index.jsonl").read_bytes()
    with pytest.raises(ValueError, match="watermark exceeds"):
        recover_pair(tmp_path)
    assert (tmp_path / "index.jsonl").read_bytes() == before


def test_permission_repair_preserves_lock_inode_and_skips_symlinks(tmp_path):
    root = tmp_path / "store"
    root.mkdir()
    lock = root / ".producer.lock"
    lock.write_text("lock owner")
    lock.chmod(0o600)
    inode = lock.stat().st_ino
    outside = tmp_path / "outside"
    outside.write_text("outside")
    outside.chmod(0o600)
    (root / "link").symlink_to(outside)
    repair_permissions(root)
    assert lock.stat().st_ino == inode
    assert lock.read_text() == "lock owner"
    assert stat.S_IMODE(lock.stat().st_mode) == 0o664
    assert stat.S_IMODE(outside.stat().st_mode) == 0o600


def test_resume_repair_is_lock_aware_and_preserves_other_fields(tmp_path):
    import json

    from scripts.anydataset_store.maintenance import quiescent, repair_resume

    output, staging = tmp_path / "out", tmp_path / "stage"
    output.mkdir()
    staging.mkdir()
    resume = staging / "resume.json"
    resume.write_text(json.dumps({"materializer": {"permissions": {"file": 384}}, "cursor": 17}))
    with quiescent(output, staging), pytest.raises(RuntimeError, match="active writer"):
        repair_resume(output, staging)
    repair_resume(output, staging)
    assert json.loads(resume.read_text()) == {
        "materializer": {"permissions": {"file": 0o664, "directory": 0o775}},
        "cursor": 17,
    }


def test_staging_quarantine_requires_sealed_catalog_and_retains_data(tmp_path):
    import json

    from scripts.anydataset_store.maintenance import quarantine_staging

    output, staging = tmp_path / "out", tmp_path / "stage"
    output.mkdir()
    staging.mkdir()
    payload = staging / "batch"
    payload.write_text("retained")
    catalog = output / "catalog.json"
    catalog.write_text(json.dumps({"sealed": False}))
    with pytest.raises(ValueError, match="sealed canonical"):
        quarantine_staging(output, staging)
    assert payload.read_text() == "retained"
    catalog.write_text(json.dumps({"sealed": True}))
    destination = quarantine_staging(output, staging)
    assert not staging.exists()
    assert (destination / "batch").read_text() == "retained"
