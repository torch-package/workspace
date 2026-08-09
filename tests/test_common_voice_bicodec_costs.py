from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.common_voice.bicodec_costs import (
    _semantic_length,
    build_costs,
    write_costs,
)


class _Dataset:
    def __init__(self, rows: list[dict[str, str]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def cost_row(self, index: int) -> dict[str, str]:
        return self.rows[index]


def test_semantic_length_matches_unpadded_wav2vec2_convolutions() -> None:
    assert _semantic_length(16_000) == 49
    assert _semantic_length(81_408) == 254


def test_build_costs_reads_headers_and_resamples_lengths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "common-voice"
    rows = [
        {"__anydataset_root__": str(root), "path": "a.wav"},
        {"__anydataset_root__": str(root), "path": "b.wav"},
    ]
    calls: list[str] = []

    def info(path: str) -> SimpleNamespace:
        calls.append(path)
        if path.endswith("a.wav"):
            return SimpleNamespace(sample_rate=8_000, num_frames=8_000)
        return SimpleNamespace(sample_rate=16_000, num_frames=32_000)

    monkeypatch.setitem(sys.modules, "torchaudio", SimpleNamespace(info=info))

    assert build_costs(_Dataset(rows), progress_every=10_000) == (49, 99)
    assert calls == [str(root / "clips" / "a.wav"), str(root / "clips" / "b.wav")]


def test_build_costs_rejects_short_audio(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setitem(
        sys.modules,
        "torchaudio",
        SimpleNamespace(info=lambda _path: SimpleNamespace(sample_rate=16_000, num_frames=10)),
    )

    with pytest.raises(ValueError, match="shorter than the BiCodec receptive field"):
        build_costs(
            _Dataset([{"__anydataset_root__": str(tmp_path), "path": "short.wav"}]),
            progress_every=10_000,
        )


def test_write_costs_validates_and_replaces_target_atomically(tmp_path: Path) -> None:
    output = tmp_path / "nested" / "costs.json"

    assert write_costs((49, 99), output) == output
    assert json.loads(output.read_text(encoding="utf-8")) == [49, 99]

    with pytest.raises(ValueError, match="positive integers"):
        write_costs((1, 0), output)
