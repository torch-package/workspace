"""Round-trip tests for GLM-4 input_features append-only storage."""

from __future__ import annotations

from pathlib import Path

import torch

from zhuyin.tokenizers.glm4_fe_store import (
    ARTIFACT_SCHEMA,
    GLM4InputFeatures,
    GLM4InputFeaturesAppendRecord,
    GLM4InputFeaturesStore,
    GLM4InputFeaturesWriter,
)


def test_glm4_input_features_store_roundtrip(tmp_path: Path) -> None:
    manifest = {
        "schema": ARTIFACT_SCHEMA,
        "feature": {"dtype": "float32", "mel_bins": 4},
    }
    root = tmp_path / "fe"
    with GLM4InputFeaturesWriter(root, manifest) as writer:
        writer.append(
            [
                GLM4InputFeaturesAppendRecord(
                    features=GLM4InputFeatures(
                        "a",
                        torch.arange(12, dtype=torch.float32).reshape(4, 3),
                        3,
                    ),
                    source_index=0,
                    semantic_length=8,
                ),
                GLM4InputFeaturesAppendRecord(
                    features=GLM4InputFeatures(
                        "b",
                        torch.ones(4, 2),
                        2,
                    ),
                    source_index=1,
                    semantic_length=12,
                ),
            ]
        )

    store = GLM4InputFeaturesStore(root)
    first = store.get("a")
    second = store.get("b")
    assert first.feature_length == 3
    assert second.feature_length == 2
    assert torch.equal(first.input_features, torch.arange(12, dtype=torch.float32).reshape(4, 3))
    assert torch.equal(second.input_features, torch.ones(4, 2))


def test_glm4_input_features_store_keeps_multiple_shards_in_lru_cache(
    tmp_path: Path,
) -> None:
    manifest = {
        "schema": ARTIFACT_SCHEMA,
        "feature": {"dtype": "float32", "mel_bins": 2},
    }
    root = tmp_path / "fe"
    with GLM4InputFeaturesWriter(root, manifest) as writer:
        writer.append(
            [
                GLM4InputFeaturesAppendRecord(
                    features=GLM4InputFeatures("a", torch.ones(2, 1), 1),
                    source_index=0,
                    semantic_length=4,
                )
            ]
        )
        writer.append(
            [
                GLM4InputFeaturesAppendRecord(
                    features=GLM4InputFeatures("b", torch.full((2, 2), 2.0), 2),
                    source_index=1,
                    semantic_length=5,
                )
            ]
        )

    assert len(tuple((root / "shards").glob("*.pt"))) == 2
    store = GLM4InputFeaturesStore(root)
    assert torch.equal(store.get("a").input_features, torch.ones(2, 1))
    assert torch.equal(store.get("b").input_features, torch.full((2, 2), 2.0))
    assert torch.equal(store.get("a").input_features, torch.ones(2, 1))
    assert len(store._shard_cache._entries) == 2


def test_feature_store_resumes_across_materializer_provenance_changes(tmp_path: Path) -> None:
    import pytest

    manifest = {
        "schema": ARTIFACT_SCHEMA,
        "feature": {"dtype": "float32", "mel_bins": 2},
        "materializer": {"code_revision": "old", "created_at": "yesterday"},
    }
    with GLM4InputFeaturesWriter(tmp_path, manifest) as writer:
        writer.append(
            [GLM4InputFeaturesAppendRecord(GLM4InputFeatures("a", torch.ones(2, 3), 3), 0, 8)]
        )
    updated = {**manifest, "materializer": {"code_revision": "new", "created_at": "today"}}
    with GLM4InputFeaturesWriter(tmp_path, updated) as writer:
        writer.append(
            [GLM4InputFeaturesAppendRecord(GLM4InputFeatures("b", torch.ones(2, 4), 4), 1, 12)]
        )
    assert len(GLM4InputFeaturesStore(tmp_path)) == 2
    with pytest.raises(ValueError, match="manifest differs"):
        GLM4InputFeaturesWriter(
            tmp_path, {**updated, "feature": {"dtype": "float32", "mel_bins": 3}}
        )
