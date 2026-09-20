from __future__ import annotations

from pathlib import Path

import pytest

from scripts.emilia import download_forced_aligner as download


def test_ensure_reports_weight_payload(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")

    payload = download.ensure(
        "Qwen/Qwen3-ForcedAligner-0.6B",
        local_files_only=False,
        downloader=lambda **_: str(tmp_path),
    )

    assert payload["model"] == "Qwen/Qwen3-ForcedAligner-0.6B"
    assert payload["snapshot"] == str(tmp_path)
    assert payload["local_files_only"] is False
    assert payload["weight_files"] == ["model.safetensors"]


def test_ensure_rejects_snapshot_without_weights(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")

    with pytest.raises(RuntimeError, match="no weight payload"):
        download.ensure(
            "Qwen/Qwen3-ForcedAligner-0.6B",
            local_files_only=True,
            downloader=lambda **_: str(tmp_path),
        )


def test_parse_args_defaults() -> None:
    args = download.parse_args([])

    assert args.model == download.DEFAULT_ALIGNER_MODEL
    assert args.local_files_only is False
    assert args.report is None
