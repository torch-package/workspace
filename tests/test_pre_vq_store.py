from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
import torch
from torch import nn

from zhuyin.tokenizers.glm4_pre_vq import codebook_sha256
from zhuyin.tokenizers.pre_vq_store import (
    ARTIFACT_SCHEMA,
    STORAGE_FORMAT,
    PreVQAppendRecord,
    PreVQIndexRecord,
    PreVQTarget,
    PreVQTargetStore,
    PreVQTargetWriter,
    audit_length_contract,
)


def vector_quantize(
    inputs: torch.Tensor,
    codebook: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flattened = inputs.reshape(-1, codebook.shape[1])
    distances = torch.addmm(
        (codebook**2).sum(dim=1) + (flattened**2).sum(dim=1, keepdim=True),
        flattened,
        codebook.t(),
        alpha=-2.0,
        beta=1.0,
    )
    ids = distances.argmin(dim=1)
    return codebook[ids].view_as(inputs), ids, distances


class _GateModel(nn.Module):
    pass


def _model() -> nn.Module:
    return _GateModel()


def _manifest(codebook: torch.Tensor, *, dtype: str = "float32") -> dict[str, object]:
    return {
        "schema": ARTIFACT_SCHEMA,
        "source": {
            "dataset": "cmots/UniST",
            "split": "train",
            "role": "source",
            "revision": "a" * 40,
            "sample_identity_scheme": "AnyDataset inherited sample_id",
            "identity": "unist:test",
        },
        "bicodec": {
            "repo": "SparkAudio/Spark-TTS-0.5B",
            "revision": "b" * 40,
            "decoder_revision": "detokenizer-v1",
        },
        "glm": {
            "repo": "zai-org/glm-4-voice-tokenizer",
            "revision": "c" * 40,
            "source_revision": "d" * 40,
            "codebook_sha256": codebook_sha256(codebook),
            "codebook_dtype": "float32",
        },
        "extraction": {
            "point": "before vector_quantize(hidden_states, codebook.weight)",
            "implementation_id": "test-v1",
        },
        "target_definition": "reconstructed",
        "feature": {"dtype": dtype, "dimension": 2},
        "determinism": {"repeat_tolerance_max_abs": 0.0},
        "materializer": {
            "code_revision": "e" * 40,
            "code_sha256": "f" * 64,
            "created_at": datetime.now(UTC).isoformat(),
        },
        "storage": {"format": STORAGE_FORMAT, "append_only": True},
    }


def _record(
    sample_id: str,
    source_index: int,
    ids: list[int],
    codebook: torch.Tensor,
    *,
    semantic_length: int,
) -> PreVQAppendRecord:
    target_ids = torch.tensor(ids, dtype=torch.long)
    features = codebook[target_ids].clone()
    return PreVQAppendRecord(
        target=PreVQTarget(sample_id, features, target_ids, len(ids)),
        source_index=source_index,
        semantic_length=semantic_length,
        token_length=len(ids),
    )


def test_pre_vq_store_appends_multi_sample_shards_and_resolves_by_id(
    tmp_path: Path,
) -> None:
    codebook = torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    records = (
        _record("sample-a", 0, [0, 1], codebook, semantic_length=5),
        _record("sample-b", 1, [2], codebook, semantic_length=4),
    )
    with PreVQTargetWriter(tmp_path, _manifest(codebook), codebook, model=_model()) as writer:
        writer.append(records)
        assert writer.completed_samples == 2

    assert len(tuple((tmp_path / "shards").glob("*.pt"))) == 1
    store = PreVQTargetStore(tmp_path)
    assert len(store) == 2
    assert "sample-a" in store
    target = store.get("sample-a")
    assert target.target_length == 2
    assert torch.equal(target.target_ids, torch.tensor([0, 1]))
    assert store.verify(codebook, model=_model()) == {
        "samples": 2,
        "frames": 3,
        "codebook_sha256": codebook_sha256(codebook),
        "finite": True,
        "ids_exact": True,
    }


def test_pre_vq_store_keeps_multiple_shards_in_lru_cache(tmp_path: Path) -> None:
    codebook = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    with PreVQTargetWriter(tmp_path, _manifest(codebook), codebook, model=_model()) as writer:
        writer.append((_record("a", 0, [0], codebook, semantic_length=4),))
        writer.append((_record("b", 1, [1], codebook, semantic_length=5),))
        writer.append((_record("c", 2, [2], codebook, semantic_length=6),))

    assert len(tuple((tmp_path / "shards").glob("*.pt"))) == 3
    store = PreVQTargetStore(tmp_path)
    assert torch.equal(store.get("a").target_ids, torch.tensor([0]))
    assert torch.equal(store.get("c").target_ids, torch.tensor([2]))
    # Switching back must hit the LRU, not require a single-slot reload.
    assert torch.equal(store.get("a").target_ids, torch.tensor([0]))
    assert torch.equal(store.get("b").target_ids, torch.tensor([1]))
    assert len(store._shard_cache._entries) == 3


def test_pre_vq_store_resume_is_contiguous_and_manifest_is_immutable(
    tmp_path: Path,
) -> None:
    codebook = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    manifest = _manifest(codebook)
    with PreVQTargetWriter(tmp_path, manifest, codebook, model=_model()) as writer:
        writer.append((_record("a", 0, [0], codebook, semantic_length=4),))

    with PreVQTargetWriter(tmp_path, manifest, codebook, model=_model()) as writer:
        with pytest.raises(ValueError, match="contiguous source prefix"):
            writer.append((_record("c", 2, [1], codebook, semantic_length=8),))
        writer.append((_record("b", 1, [1], codebook, semantic_length=8),))

    changed = _manifest(codebook)
    changed["target_definition"] = "original"
    with pytest.raises(ValueError, match="manifest identity differs"):
        PreVQTargetWriter(tmp_path, changed, codebook, model=_model())

    tooling_only = _manifest(codebook)
    tooling_only["materializer"] = {
        "code_revision": "0" * 40,
        "code_sha256": "1" * 64,
        "created_at": "2099-01-01T00:00:00+00:00",
    }
    with PreVQTargetWriter(tmp_path, tooling_only, codebook, model=_model()) as writer:
        writer.append((_record("c", 2, [0], codebook, semantic_length=4),))


def test_pre_vq_store_rejects_non_finite_and_storage_quantization_drift(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="NaN or infinity"):
        PreVQTarget(
            "bad",
            torch.tensor([[float("inf"), 0.0]]),
            torch.tensor([0]),
            1,
        )

    codebook = torch.tensor([[0.0, 0.0], [0.1, 0.0]])
    target = PreVQTarget(
        "rounding-drift",
        torch.tensor([[0.05000001, 0.0]]),
        torch.tensor([1]),
        1,
    )
    record = PreVQAppendRecord(target, 0, semantic_length=4, token_length=1)
    with (
        PreVQTargetWriter(
            tmp_path, _manifest(codebook, dtype="float16"), codebook, model=_model()
        ) as writer,
        pytest.raises(ValueError, match="storage dtype changes"),
    ):
        writer.append((record,))


def test_length_audit_covers_all_residues_without_assuming_ceil() -> None:
    records = tuple(
        PreVQIndexRecord(
            sample_id=f"sample-{semantic}",
            source_index=index,
            semantic_length=semantic,
            pre_vq_length=(semantic + 3) // 4,
            token_length=(semantic + 3) // 4,
        )
        for index, semantic in enumerate((4, 5, 6, 7))
    )

    report = audit_length_contract(records)

    assert report["all_residues_covered"] is True
    assert report["inferred_rule"] == "ceil(T/4)"
    assert report["matching_candidate_rules"] == ["ceil(T/4)"]


def test_length_audit_stays_unresolved_without_all_residues() -> None:
    report = audit_length_contract((PreVQIndexRecord("sample", 0, 5, 1, 1),))

    assert report["all_residues_covered"] is False
    assert report["inferred_rule"] is None
