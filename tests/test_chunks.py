from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.anydataset_store.publish_chunks import Shard, group_shards
from zhuyin.chunks import (
    CATALOG_SCHEMA,
    CHUNK_CATALOG,
    catalog_path,
    chunks_for,
    load_chunk_catalog,
    publish_chunk_catalog,
)

_DIGEST = "0123456789abcdef" * 4


def _entry(revision: str, rows: int, first_index: int, *, digest: str = _DIGEST) -> dict[str, Any]:
    return {
        "revision": revision,
        "rows": rows,
        "digest": digest,
        "first_index": first_index,
        "last_index": first_index + rows - 1,
    }


def _catalog(**overrides: Any) -> dict[str, Any]:
    """Return a valid three-chunk catalog covering 0..9, with overrides applied."""

    document: dict[str, Any] = {
        "schema": CATALOG_SCHEMA,
        "family": "emilia",
        "order": "sample_id",
        "total_rows": 10,
        "chunks": [_entry("shard-000", 3, 0), _entry("shard-001", 2, 3), _entry("shard-002", 5, 5)],
    }
    document.update(overrides)
    return document


def _write(root: Path, document: object) -> Path:
    path = root / CHUNK_CATALOG
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_catalog_path_is_the_document_beside_the_full_store(tmp_path: Path) -> None:
    assert catalog_path(tmp_path) == tmp_path / CHUNK_CATALOG
    assert catalog_path("~/full") == Path.home() / "full" / CHUNK_CATALOG


def test_valid_catalog_round_trips_and_selects_overlapping_chunks(tmp_path: Path) -> None:
    _write(tmp_path, _catalog())

    catalog = load_chunk_catalog(tmp_path)

    assert catalog["schema"] == CATALOG_SCHEMA
    assert catalog["family"] == "emilia"
    assert catalog["order"] == "sample_id"
    assert catalog["total_rows"] == 10
    assert [chunk["revision"] for chunk in catalog["chunks"]] == [
        "shard-000",
        "shard-001",
        "shard-002",
    ]
    assert catalog["chunks"][0] == {
        "revision": "shard-000",
        "rows": 3,
        "digest": _DIGEST,
        "first_index": 0,
        "last_index": 2,
    }

    # A range inside one chunk selects only that chunk.
    assert [chunk["revision"] for chunk in chunks_for(catalog, 1, 2)] == ["shard-000"]
    # A range spanning chunks keeps catalog order.
    assert [chunk["revision"] for chunk in chunks_for(catalog, 2, 4)] == [
        "shard-000",
        "shard-001",
    ]
    # A single-index lookup is a valid closed range.
    assert [chunk["revision"] for chunk in chunks_for(catalog, 5, 5)] == ["shard-002"]
    # The full range selects every chunk.
    assert len(chunks_for(catalog, 0, 9)) == 3


def test_missing_catalog_names_the_expected_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError) as error:
        load_chunk_catalog(tmp_path)

    message = str(error.value)
    assert str(tmp_path / CHUNK_CATALOG) in message
    assert "no published chunk catalog" in message


def test_wrong_schema_is_rejected(tmp_path: Path) -> None:
    _write(tmp_path, _catalog(schema=CATALOG_SCHEMA + 1))

    with pytest.raises(ValueError, match="schema must be 1"):
        load_chunk_catalog(tmp_path)


def test_gap_in_chunk_coverage_is_rejected(tmp_path: Path) -> None:
    _write(
        tmp_path,
        _catalog(total_rows=11, chunks=[_entry("shard-000", 3, 0), _entry("shard-001", 7, 4)]),
    )

    with pytest.raises(ValueError, match="gap before chunk 'shard-001'"):
        load_chunk_catalog(tmp_path)


def test_overlapping_chunk_coverage_is_rejected(tmp_path: Path) -> None:
    _write(tmp_path, _catalog(chunks=[_entry("shard-000", 5, 0), _entry("shard-001", 5, 4)]))

    with pytest.raises(ValueError, match="overlaps the previous chunk"):
        load_chunk_catalog(tmp_path)


def test_duplicate_chunk_revision_is_rejected(tmp_path: Path) -> None:
    _write(tmp_path, _catalog(chunks=[_entry("shard-000", 3, 0), _entry("shard-000", 7, 3)]))

    with pytest.raises(ValueError, match="duplicate chunk revision 'shard-000'"):
        load_chunk_catalog(tmp_path)


def test_rows_must_match_the_covered_span(tmp_path: Path) -> None:
    entry = _entry("shard-000", 3, 0)
    entry["rows"] = 4
    _write(tmp_path, _catalog(chunks=[entry]))

    with pytest.raises(ValueError, match="rows 4 does not cover the span 0..2"):
        load_chunk_catalog(tmp_path)


def test_total_rows_must_match_the_sum_of_rows(tmp_path: Path) -> None:
    _write(tmp_path, _catalog(total_rows=12))

    with pytest.raises(ValueError, match="total_rows 12 does not match the 10 rows"):
        load_chunk_catalog(tmp_path)


def test_digest_must_be_64_lowercase_hex_characters(tmp_path: Path) -> None:
    _write(tmp_path, _catalog(chunks=[_entry("shard-000", 10, 0, digest="A" * 64)]))

    with pytest.raises(ValueError, match="shard-000': digest must be 64 lowercase hex"):
        load_chunk_catalog(tmp_path)


def test_unknown_catalog_field_is_rejected(tmp_path: Path) -> None:
    _write(tmp_path, _catalog(extra=1))

    with pytest.raises(ValueError, match="unknown fields: extra"):
        load_chunk_catalog(tmp_path)


def test_unknown_chunk_field_is_rejected(tmp_path: Path) -> None:
    entry = _entry("shard-000", 10, 0)
    entry["extra"] = 1
    _write(tmp_path, _catalog(chunks=[entry]))

    with pytest.raises(ValueError, match=r"chunks\[0\] has unknown fields: extra"):
        load_chunk_catalog(tmp_path)


def test_empty_or_wrongly_typed_fields_are_rejected(tmp_path: Path) -> None:
    _write(tmp_path, _catalog(chunks=[]))
    with pytest.raises(ValueError, match="chunks must not be empty"):
        load_chunk_catalog(tmp_path)

    _write(tmp_path, _catalog(family=7))
    with pytest.raises(TypeError, match="family must be a non-empty string"):
        load_chunk_catalog(tmp_path)

    _write(tmp_path, _catalog(chunks={}))
    with pytest.raises(TypeError, match="chunks must be a list"):
        load_chunk_catalog(tmp_path)


def test_chunks_for_rejects_inverted_and_out_of_range_spans(tmp_path: Path) -> None:
    _write(tmp_path, _catalog())
    catalog = load_chunk_catalog(tmp_path)

    with pytest.raises(ValueError, match="is empty"):
        chunks_for(catalog, 4, 3)
    with pytest.raises(ValueError, match=r"falls outside 0\.\.9"):
        chunks_for(catalog, -1, 2)
    with pytest.raises(ValueError, match=r"falls outside 0\.\.9"):
        chunks_for(catalog, 5, 10)


def test_publish_round_trips_through_the_reader(tmp_path: Path) -> None:
    path = publish_chunk_catalog(
        tmp_path,
        family="emilia",
        order="sample_id",
        chunks=[_entry("shard-000", 3, 0), _entry("shard-001", 7, 3)],
        total_rows=10,
    )

    assert path == catalog_path(tmp_path)
    catalog = load_chunk_catalog(tmp_path)
    assert catalog["total_rows"] == 10
    assert [chunk["revision"] for chunk in catalog["chunks"]] == ["shard-000", "shard-001"]
    assert catalog["chunks"][1]["last_index"] == 9


def test_publish_derives_total_rows_from_contiguous_coverage(tmp_path: Path) -> None:
    publish_chunk_catalog(
        tmp_path,
        family="emilia",
        order="sample_id",
        chunks=[_entry("shard-000", 4, 0), _entry("shard-001", 6, 4)],
    )

    assert load_chunk_catalog(tmp_path)["total_rows"] == 10


def test_publish_rejects_invalid_chunks_without_writing(tmp_path: Path) -> None:
    path = catalog_path(tmp_path)

    with pytest.raises(ValueError, match="gap before chunk 'shard-001'"):
        publish_chunk_catalog(
            tmp_path,
            family="emilia",
            order="sample_id",
            chunks=[_entry("shard-000", 3, 0), _entry("shard-001", 7, 4)],
            total_rows=11,
        )
    assert not path.exists()

    with pytest.raises(ValueError, match="digest must be 64 lowercase hex"):
        publish_chunk_catalog(
            tmp_path,
            family="emilia",
            order="sample_id",
            chunks=[_entry("shard-000", 10, 0, digest="A" * 64)],
        )
    assert not path.exists()

    with pytest.raises(ValueError, match="duplicate chunk revision 'shard-000'"):
        publish_chunk_catalog(
            tmp_path,
            family="emilia",
            order="sample_id",
            chunks=[_entry("shard-000", 3, 0), _entry("shard-000", 7, 3)],
        )
    assert not path.exists()

    with pytest.raises(TypeError, match="family must be a non-empty string"):
        publish_chunk_catalog(
            tmp_path,
            family=7,  # type: ignore[arg-type]
            order="sample_id",
            chunks=[_entry("shard-000", 10, 0)],
        )
    assert not path.exists()


def test_publish_rejects_empty_and_unknown_field_chunks(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="chunks must not be empty"):
        publish_chunk_catalog(tmp_path, family="emilia", order="sample_id", chunks=[])
    assert not catalog_path(tmp_path).exists()

    entry = _entry("shard-000", 10, 0)
    entry["extra"] = 1
    with pytest.raises(ValueError, match=r"chunks\[0\] has unknown fields: extra"):
        publish_chunk_catalog(
            tmp_path,
            family="emilia",
            order="sample_id",
            chunks=[entry],
        )
    assert not catalog_path(tmp_path).exists()


def test_publish_failure_keeps_the_existing_catalog(tmp_path: Path) -> None:
    publish_chunk_catalog(
        tmp_path,
        family="emilia",
        order="sample_id",
        chunks=[_entry("shard-000", 10, 0)],
    )
    path = catalog_path(tmp_path)
    original = path.read_bytes()

    with pytest.raises(ValueError, match="total_rows 3 does not match the 10 rows"):
        publish_chunk_catalog(
            tmp_path,
            family="emilia",
            order="sample_id",
            chunks=[_entry("shard-000", 10, 0)],
            total_rows=3,
        )

    assert path.read_bytes() == original
    assert load_chunk_catalog(tmp_path)["total_rows"] == 10


def _shard(first_index: int, rows: int, size: int) -> Shard:
    return Shard(first_index=first_index, last_index=first_index + rows - 1, bytes=size)


def test_group_shards_keeps_consecutive_slots_under_the_budget() -> None:
    shards = [_shard(0, 10, 60), _shard(10, 10, 30), _shard(20, 10, 40), _shard(30, 10, 40)]

    groups = group_shards(shards, chunk_bytes=100)

    assert [[shard.first_index for shard in group] for group in groups] == [[0, 10], [20, 30]]
    assert [sum(shard.rows for shard in group) for group in groups] == [20, 20]
    assert [sum(shard.bytes for shard in group) for group in groups] == [90, 80]


def test_group_shards_gives_an_oversized_shard_its_own_chunk() -> None:
    shards = [_shard(0, 10, 250), _shard(10, 10, 10)]

    groups = group_shards(shards, chunk_bytes=100)

    assert len(groups) == 2
    assert groups[0] == (shards[0],)
    assert groups[1] == (shards[1],)


def test_group_shards_rejects_empty_input_and_bad_budget() -> None:
    with pytest.raises(ValueError, match="shards must not be empty"):
        group_shards([], chunk_bytes=100)
    with pytest.raises(ValueError, match="chunk_bytes must be a positive integer"):
        group_shards([_shard(0, 10, 10)], chunk_bytes=0)


def test_group_shards_rejects_non_consecutive_shards() -> None:
    with pytest.raises(ValueError, match="consecutive and increasing"):
        group_shards([_shard(0, 10, 10), _shard(15, 10, 10)], chunk_bytes=100)
