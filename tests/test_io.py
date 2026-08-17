from __future__ import annotations

import json
from pathlib import Path

import pytest
from anydataset.store import MaterializationStatus

from scripts import _io


def test_write_json_is_canonical_strict_and_utf8(tmp_path: Path) -> None:
    output = tmp_path / "reports" / "summary.json"

    _io.write_json(output, {"z": "cat", "a": 2})

    assert output.read_text(encoding="utf-8") == (
        '{\n  "a": 2,\n  "z": "cat"\n}\n'
    )
    assert json.loads(output.read_text(encoding="utf-8")) == {"a": 2, "z": "cat"}


def test_write_json_rejects_non_finite_values_before_replacing_output(
    tmp_path: Path,
) -> None:
    output = tmp_path / "summary.json"
    output.write_text('{"state": "ready"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="JSON compliant"):
        _io.write_json(output, {"loss": float("nan")})

    assert output.read_text(encoding="utf-8") == '{"state": "ready"}\n'
    assert tuple(tmp_path.iterdir()) == (output,)


def test_write_json_cleans_sibling_temporary_file_when_replace_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "summary.json"
    output.write_text('{"state": "old"}\n', encoding="utf-8")
    replacements: list[tuple[Path, Path]] = []

    def fail_replace(source: Path, target: Path) -> None:
        replacements.append((Path(source), Path(target)))
        raise OSError("replace failed")

    monkeypatch.setattr(_io.os, "replace", fail_replace)

    with pytest.raises(OSError, match="replace failed"):
        _io.write_json(output, {"state": "new"})

    assert len(replacements) == 1
    temporary, target = replacements[0]
    assert temporary.parent == output.parent
    assert target == output
    assert output.read_text(encoding="utf-8") == '{"state": "old"}\n'
    assert tuple(tmp_path.iterdir()) == (output,)


def test_write_jsonl_is_canonical_strict_and_atomic(tmp_path: Path) -> None:
    output = tmp_path / "reports" / "rows.jsonl"

    _io.write_jsonl(output, ({"z": "cat", "a": 2}, {"value": "\u8bed\u97f3"}))

    assert output.read_text(encoding="utf-8") == (
        '{"a":2,"z":"cat"}\n{"value":"\u8bed\u97f3"}\n'
    )

    with pytest.raises(ValueError, match="JSON compliant"):
        _io.write_jsonl(output, ({"loss": float("inf")},))

    assert output.read_text(encoding="utf-8") == (
        '{"a":2,"z":"cat"}\n{"value":"\u8bed\u97f3"}\n'
    )


def test_write_bytes_is_atomic_and_strict(tmp_path: Path) -> None:
    output = tmp_path / "sidecars" / "manifest.jsonl"

    _io.write_bytes(output, b'{"sample_id":"a"}\n')

    assert output.read_bytes() == b'{"sample_id":"a"}\n'
    with pytest.raises(TypeError, match="must be bytes"):
        _io.write_bytes(output, bytearray(b"changed"))  # type: ignore[arg-type]
    assert output.read_bytes() == b'{"sample_id":"a"}\n'


def test_materialization_status_owns_its_stable_report_contract(
    tmp_path: Path,
) -> None:
    status = MaterializationStatus(
        output_dir=tmp_path / "store",
        expected_samples=10,
        completed_samples=4,
        sealed=False,
    )

    assert status.to_dict() == {
        "output_dir": str(tmp_path / "store"),
        "expected_samples": 10,
        "completed_samples": 4,
        "pending_samples": 6,
        "sealed": False,
    }
